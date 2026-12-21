"""
cot_blend.py -- the standard ~8% grounded-CoT slice for terse SFT corpora
=========================================================================

Task #242's fixed-budget A/B (docs/research/COT_AB_VERDICT.md) proved that
swapping ~8% of a terse corpus's rows for grounded reason-then-``<move>`` CoT
rows makes the TERSE engine genuinely stronger at the SAME data budget
(sampled match 0.20 -> 0.36 beyond the +/-0.14 noise bar, sampled completion
60% -> 84%, greedy completion 34% -> 60%). This module is the one place that
standard lives so future corpus builds don't silently regress to pure terse:

* ``DEFAULT_COT_KEY``      -- the best-evidenced registry CoT slice (the exact
                              slice the A/B proved).
* ``DEFAULT_COT_FRACTION`` -- 0.08 (~8% of the corpus).
* ``blend_cot_slice()``    -- fixed-budget blend: replaces the LAST N rows of
                              an already-built corpus with N CoT rows pulled
                              from the dataset registry, then reshuffles. The
                              corpus row count is unchanged (the proven design
                              swaps rows, it does not add them).

Opting out must be EXPLICIT: pass/env ``COT_FRACTION=0``. A missing registry
slice is a hard failure, never a silent pure-terse fallback.

Two axes of this blend are CLOSED
---------------------------------
Neither should be re-opened by intuition; both were settled at a fixed token
budget against the same benchmark:

* HOW MUCH -- ~8% is the peak (docs/research/COTDOSE_VERDICT.md). 16% and 24%
  buy survival while losing on match score.
* WHERE -- interleaving (the reshuffle above) is as good as any ordering
  (docs/research/COTORDER_VERDICT.md). Three arms trained the identical row
  multiset for one epoch at a constant learning rate, differing only in
  placement: a commentary-first stage lost (sampled match -0.12 vs the
  interleaved control) and a front-weighted decaying dose landed inside the
  noise band even after escalation to 150+150 games (+0.03, band +/-0.08).
  The commentary-first stage also destroyed the CoT interface outright
  (greedy legality 96% -> 32%). Position is worth nothing here.

So the remaining commentary lever is SUPPLY -- more unique rows -- which is
what the overflow strategies below are about.

Scarce supply (task #403)
-------------------------
Human commentary is the best CoT regularizer we have and it is finite: the
mined corpus tops out around 160k unique rows, so any corpus past ~2M rows
wants more blend rows than exist. What the builder does then used to be an
accident of ``min(slice_rows, budget)`` -- the blend silently shrank. It is
now an explicit, reported, registry-recorded choice:

* ``raw``    -- **the default** since the raw-text A/B
  (docs/research/RAWTEXT_VERDICT.md, task #434) landed MATCH: raw prose chunks
  from the same sources regularize terse strength as well as structured rows,
  and raw supply is ~100x the structured yield, so the repetition ceiling
  (COMMREP_VERDICT.md) stops binding. The unique structured rows are kept
  whole; the shortfall is topped up with token-accounted raw chunks from the
  ``rawtext_chunks_v1`` registry slice (``COT_RAW_KEY``). Overflow rows are
  completion-only LM rows and are NOT a CoT interface -- they are reported
  separately and must never widen ``SFT_MODES``.
* ``repeat`` -- repeat the unique slice (capped at ``COT_MAX_REPEATS``, 4) to
  fill the budget. The previous default, settled by the repetition A/B in
  docs/research/COMMREP_VERDICT.md: at a 4x shortfall it was the only arm that
  kept the CoT interface intact, while shrinking wrecked it (-9.5pp greedy
  legality, -20pp grounded claims) for no gain in game strength. Kept behind
  ``COT_FILL=repeat`` for byte-reproducible rebuilds of older corpora.
* ``shrink`` -- use the unique rows only; the shortfall stays terse.
* ``pad``    -- top the budget up from a second slice (``COT_PAD_KEY``).

Every build prints unique supply vs budget and the strategy used, and records
the same under ``blend:<corpus>`` in the dataset registry.
"""

from __future__ import annotations

import json
import os
import random
import re
import time

from chess_trainer import consumption_ledger
from chess_trainer import dataset_registry

# The default blend source: the agreement-filtered on-policy CoT slice
# (task #541, docs/research/AGREE_COT_VERDICT.md). The fixed-budget A/B vs a
# commentary-repeat control passed every adoption guard (CoT guard vs parent,
# terse sampled/argmax match within the +/-0.20 band, explain groundedness
# 0.907 at serving temperature, ladder 1436 vs 1386 within the 60-Elo tie
# band) -- and unlike the exhausted commentary corpus its supply is RENEWABLE:
# traces are sampled from the shipped checkpoint and kept only when they
# conclude the policy's own cp-gated argmax move (regeneration recipe in
# ``agree_cot_run.py``). The repeated-commentary control failed its own CoT
# guard (grounded 0.727 vs parent 0.825), so re-serving repeats is no longer
# the safe default. Override per-run with COT_KEY: the commentary slice
# "commentary_cot_cp15_v9" (previous default, COMMREP/RAWTEXT-era) and the gpt
# slice "mixfrontier2_cot_gpt-5.6-luna_cp15_mp40_s20000" remain available for
# byte-reproducible rebuilds of older corpora.
DEFAULT_COT_KEY = "agreecot_commscale5_cp15_s41000"
DEFAULT_COT_FRACTION = 0.08

# What to do when the blend budget exceeds the slice's unique supply.
# Settled twice:
# * the scarce-commentary repetition A/B (docs/research/COMMREP_VERDICT.md)
#   proved repeat > shrink for protecting the CoT interface;
# * the raw-text A/B (docs/research/RAWTEXT_VERDICT.md) then landed MATCH --
#   raw prose from the same sources regularizes terse strength as well as
#   structured rows -- with the pre-registered consequence that raw chunks
#   replace repeat-fill as the overflow, because raw supply (~100x the
#   structured yield from the same bytes) makes the <=4x repeat ceiling
#   irrelevant. Override per-run with COT_FILL (raw | repeat | shrink | pad).
DEFAULT_FILL_STRATEGY = "raw"
FILL_STRATEGIES = ("raw", "repeat", "shrink", "pad")
# Data-constrained scaling work puts the useful ceiling for repeated data at
# ~4 passes; past that, repeats stop buying anything.
DEFAULT_MAX_REPEATS = 4
# The registry slice raw overflow pulls from (COT_RAW_KEY): the raw chess
# prose chunks mined by chess_trainer/rawtext_pipeline.py from the same
# sources as the structured commentary slice.
DEFAULT_RAW_KEY = "rawtext_chunks_v4"
# Token accounting for the overflow: how many unique CoT rows are sampled to
# estimate the tokens-per-row the shortfall would have carried, and how much
# of that token target the raw pool must be able to cover.
RAW_SAMPLE_ROWS = 2000
RAW_MIN_FILL = 0.9


def _count_rows(path: str) -> int:
    n = 0
    with open(path) as f:
        for line in f:
            if line.strip():
                n += 1
    return n


def pull_cot_slice(cot_key: str, out_path: str) -> int:
    """Pull a CoT slice from the dataset registry; hard-fail if unavailable."""
    if os.path.exists(out_path):
        return _count_rows(out_path)
    meta = out_path.replace(".jsonl", ".meta.json")
    dataset_registry.pull(cot_key, out_path, meta)
    if not os.path.exists(out_path):
        raise SystemExit(
            f"CoT slice {cot_key!r} could not be pulled from the dataset "
            "registry. Refusing to fall back to a pure-terse corpus -- the "
            "~8% CoT blend is the standard (COT_AB_VERDICT.md); set "
            "COT_FRACTION=0 explicitly if pure terse is truly intended."
        )
    return _count_rows(out_path)


def _read_rows(path: str, limit: int | None = None) -> list[str]:
    rows: list[str] = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(line)
            if limit is not None and len(rows) >= limit:
                break
    return rows


def _tokenizer():
    """The model's tokenizer, via the raw-text pipeline (loaded once there)."""
    from chess_trainer import rawtext_pipeline
    return rawtext_pipeline.get_tokenizer()


def _row_token_split(lines: list[str], tok) -> tuple[list[int], list[int]]:
    """(prompt tokens, completion tokens) per JSONL row.

    The split matters: SFT masks the loss to the completion, so *completion*
    tokens are the training signal a slice actually delivers. A structured CoT
    row carries most of its tokens in the prompt (the board) and only ~15% in
    the completion; a raw prose row is ~99% completion. Reporting rows -- or
    even total tokens -- therefore says almost nothing about dose.
    """
    prompts, completions = [], []
    for ln in lines:
        obj = json.loads(ln)
        prompts.append(obj.get("prompt", ""))
        completions.append(obj.get("completion", ""))
    lp = [len(x) for x in tok(prompts, add_special_tokens=False)["input_ids"]]
    lc = [len(x) for x in tok(completions, add_special_tokens=False)["input_ids"]]
    return lp, lc


def _row_tokens(lines: list[str], tok) -> list[int]:
    """Total (prompt + completion) tokens per JSONL row."""
    lp, lc = _row_token_split(lines, tok)
    return [a + b for a, b in zip(lp, lc)]


def select_raw_overflow(
    unique: list[str],
    shortfall: int,
    raw_pool: list[str],
    *,
    raw_key: str,
    tokenizer=None,
    seed: int = 0,
    sample_rows: int = RAW_SAMPLE_ROWS,
    min_fill: float = RAW_MIN_FILL,
    rows_target: int | None = None,
) -> tuple[list[str], dict]:
    """Pick raw chunks worth the tokens the shortfall CoT rows would have cost.

    The raw A/B matched *tokens*, not rows (a raw ~512-token chunk carries
    ~1.7x a commentary row's total tokens), so the overflow is token-accounted:
    the target is ``shortfall x mean-total-tokens-per-unique-CoT-row``, and
    chunks are drawn (seeded shuffle) until the running total lands closest to
    it. Hard-fails when the pool covers < ``min_fill`` of the target -- a
    half-filled budget must never be silent.

    ``rows_target`` switches to a ROW budget instead: exactly that many chunks
    (seeded shuffle, so the choice is reproducible) with no token target at
    all. That is what a raw-only slice needs -- there are no structured rows to
    derive a token target from, and the slice size is set by how much
    never-trained supply exists, not by what a structured slice would have
    cost.
    """
    if not raw_pool:
        raise SystemExit(
            f"[cot_blend] raw-overflow slice {raw_key!r} is EMPTY; refusing a "
            "silent shortfall (use COT_FILL=repeat|shrink|pad instead)."
        )
    tok = tokenizer or _tokenizer()
    lens_p, lens_c = _row_token_split(raw_pool, tok)
    lens = [a + b for a, b in zip(lens_p, lens_c)]
    order = list(range(len(raw_pool)))
    random.Random(seed).shuffle(order)

    if rows_target is not None:
        if rows_target > len(raw_pool):
            raise SystemExit(
                f"[cot_blend] raw slice {raw_key!r} holds {len(raw_pool):,} "
                f"rows < the {rows_target:,}-row budget; refusing to repeat "
                "rows to cover the gap."
            )
        chosen = sorted(order[:rows_target])
        mean_cot_tokens = 0.0
        target = None
    else:
        sample = unique[:sample_rows]
        mean_cot_tokens = sum(_row_tokens(sample, tok)) / max(1, len(sample))
        target = int(round(mean_cot_tokens * shortfall))
        chosen = []
        running = 0
        for i in order:
            cost = lens[i]
            if running + cost > target and chosen:
                # Stop at whichever side of the target lands closer.
                if abs(running + cost - target) < abs(running - target):
                    chosen.append(i)
                    running += cost
                break
            chosen.append(i)
            running += cost
        if running < min_fill * target:
            raise SystemExit(
                f"[cot_blend] raw-overflow slice {raw_key!r} too small: "
                f"{running:,} tokens available vs a {target:,}-token target "
                f"(needs >= {min_fill:.0%}). Rebuild the raw slice with more "
                "sources, or fall back with COT_FILL=repeat."
            )
    rows = [raw_pool[i] for i in chosen]
    return rows, {
        "raw_key": raw_key,
        "raw_overflow_rows": len(rows),
        "raw_overflow_tokens": sum(lens[i] for i in chosen),
        "raw_overflow_loss_tokens": sum(lens_c[i] for i in chosen),
        "raw_target_tokens": target,
        "raw_target_rows": rows_target,
        "raw_pool_rows": len(raw_pool),
        "structured_mean_tokens": round(mean_cot_tokens, 1),
        "structured_tokens_est": int(round(mean_cot_tokens * len(unique))),
    }


def fill_cot_budget(
    unique: list[str],
    budget: int,
    *,
    strategy: str,
    max_repeats: int,
    pad_rows: list[str] | None = None,
    pad_key: str | None = None,
    raw_pool: list[str] | None = None,
    raw_key: str | None = None,
    tokenizer=None,
    seed: int = 0,
    raw_only: bool = False,
) -> tuple[list[str], dict]:
    """Fill a CoT row budget from a finite unique supply.

    Pure function so the shortfall policy is testable without building a
    corpus. Returns ``(rows, report_fields)``; ``rows`` may be SHORTER than
    ``budget`` when the strategy deliberately leaves the remainder terse
    (``shrink``, or ``repeat`` hitting its cap), or a DIFFERENT length under
    ``raw`` (the overflow is token-accounted, and raw chunks carry more
    tokens per row than CoT rows).

    ``raw_only`` builds the whole slice from raw prose with ZERO structured
    rows -- the case where structured supply is absent or *deliberately
    excluded* (task #496: every structured row the lineage could draw has
    already been trained on, so re-serving them would repeat data). It is
    opt-in: with ``raw_only=False`` an empty structured supply stays a hard
    failure, because for every other campaign it means a broken slice.
    """
    base = {
        "repeats": 1,
        "repeat_capped": False,
        "pad_key": None,
        "pad_rows": 0,
        "raw_key": None,
        "raw_overflow_rows": 0,
        "raw_overflow_tokens": 0,
        "raw_only": False,
    }
    supply = len(unique)
    if strategy not in FILL_STRATEGIES:
        raise SystemExit(
            f"[cot_blend] unknown COT_FILL={strategy!r}; expected one of "
            f"{', '.join(FILL_STRATEGIES)}."
        )
    if raw_only:
        if strategy != "raw":
            raise SystemExit(
                f"[cot_blend] raw-only slices need COT_FILL=raw (got "
                f"{strategy!r}): the whole budget comes from the raw pool."
            )
        if supply:
            raise SystemExit(
                f"[cot_blend] raw-only was requested but {supply:,} structured "
                "rows were supplied; a raw-only slice must carry none."
            )
        if raw_pool is None or not raw_key:
            raise SystemExit(
                "[cot_blend] raw-only needs the raw slice (COT_RAW_KEY, "
                f"default {DEFAULT_RAW_KEY!r}) pulled and passed in."
            )
        raw_rows, raw_report = select_raw_overflow(
            [], budget, raw_pool, raw_key=raw_key, tokenizer=tokenizer,
            seed=seed, rows_target=budget,
        )
        return raw_rows, {
            **base,
            # The promotion gate keys off fill_strategy == "raw" with
            # raw_overflow_rows > 0 (checkpoints._find_raw_overflow_marker); a
            # slice that is *entirely* raw is the strongest case for that gate,
            # so it must keep firing. raw_only records the distinction.
            "fill_strategy": "raw",
            "raw_only": True,
            "unique_cot_rows": 0,
            "shortfall_rows": budget,
            **raw_report,
        }
    if budget > 0 and supply <= 0:
        # An empty slice is the same failure as a missing one: no fill
        # strategy can conjure rows, and the corpus would silently ship pure
        # terse. Say so instead of dividing by zero (repeat) or returning an
        # empty blend (shrink/pad).
        raise SystemExit(
            f"[cot_blend] the CoT slice is EMPTY (0 rows) but the blend budget "
            f"is {budget:,} rows -- no fill strategy can cover that, and a "
            "corpus must never silently ship pure terse. Rebuild or re-pull "
            "the slice, or opt out explicitly with COT_FRACTION=0."
        )
    if supply >= budget:
        return unique[:budget], {
            **base,
            "fill_strategy": "unique",
            "unique_cot_rows": budget,
            "shortfall_rows": 0,
        }

    shortfall = budget - supply
    if strategy == "shrink":
        return list(unique), {
            **base,
            "fill_strategy": "shrink",
            "unique_cot_rows": supply,
            "shortfall_rows": shortfall,
        }

    if strategy == "repeat":
        want_repeats = -(-budget // supply)  # ceil
        repeats = min(max_repeats, want_repeats)
        rows = (unique * repeats)[:budget]
        return rows, {
            **base,
            "fill_strategy": "repeat",
            "unique_cot_rows": supply,
            "repeats": repeats,
            "repeat_capped": repeats < want_repeats,
            "shortfall_rows": shortfall,
        }

    if strategy == "raw":
        if raw_pool is None or not raw_key:
            raise SystemExit(
                "[cot_blend] COT_FILL=raw needs the raw-overflow slice "
                f"(COT_RAW_KEY, default {DEFAULT_RAW_KEY!r}) pulled and "
                "passed in; refusing to guess."
            )
        raw_rows, raw_report = select_raw_overflow(
            unique, shortfall, raw_pool, raw_key=raw_key,
            tokenizer=tokenizer, seed=seed,
        )
        return list(unique) + raw_rows, {
            **base,
            "fill_strategy": "raw",
            "unique_cot_rows": supply,
            "shortfall_rows": shortfall,
            **raw_report,
        }

    # pad
    pad_rows = pad_rows or []
    if not pad_key:
        raise SystemExit(
            "[cot_blend] COT_FILL=pad needs COT_PAD_KEY (the registry slice "
            "that tops the budget up); refusing to guess."
        )
    if len(pad_rows) < shortfall:
        raise SystemExit(
            f"[cot_blend] pad slice {pad_key} has {len(pad_rows):,} rows < the "
            f"{shortfall:,}-row shortfall; refusing a half-filled budget "
            "(use COT_FILL=repeat or COT_FILL=shrink instead)."
        )
    return list(unique) + pad_rows[:shortfall], {
        **base,
        "fill_strategy": "pad",
        "unique_cot_rows": supply,
        "pad_key": pad_key,
        "pad_rows": shortfall,
        "shortfall_rows": shortfall,
    }


# Loss-bearing tokens per structured commentary row, measured by the raw A/B
# (docs/research/rawtext_results.json: 47.0 of a 318-token row). Used only to
# express a slice's dose as the *equivalent structured row fraction* -- the
# unit every prior dose verdict is written in -- when the slice itself carries
# no structured rows to measure.
STRUCTURED_LOSS_TOKENS_PER_ROW = 47.0


def _token_accounting(slice_struct: list[str], fill_report: dict,
                      terse_rows: int, *, tokenizer=None,
                      sample_rows: int = RAW_SAMPLE_ROWS) -> dict:
    """Loss-bearing tokens the slice delivers, and its intensity per terse row.

    A row percentage is not a dose. A structured commentary row is ~318 tokens
    of which ~15% are loss-bearing; a raw prose chunk is ~539 tokens at ~99%.
    So 8% structured rows and 5% raw rows differ ~7x in training signal while
    looking comparable on a row count -- the confusion this reporting exists to
    make impossible.

    Structured tokens are estimated from a sample (the slice is homogeneous and
    can be millions of rows); raw tokens are the exact counts measured during
    selection.
    """
    tok = tokenizer or _tokenizer()
    n_struct = len(slice_struct)
    if n_struct:
        sample = slice_struct[:sample_rows]
        lp, lc = _row_token_split(sample, tok)
        mean_total = sum(a + b for a, b in zip(lp, lc)) / len(sample)
        mean_loss = sum(lc) / len(sample)
        struct = {
            "rows": n_struct,
            "total_tokens": int(round(mean_total * n_struct)),
            "loss_tokens": int(round(mean_loss * n_struct)),
            "mean_total_tokens": round(mean_total, 1),
            "mean_loss_tokens": round(mean_loss, 1),
            "measured": f"sampled({len(sample):,} rows)",
        }
    else:
        mean_loss = STRUCTURED_LOSS_TOKENS_PER_ROW
        struct = {"rows": 0, "total_tokens": 0, "loss_tokens": 0,
                  "mean_total_tokens": 0.0, "mean_loss_tokens": 0.0,
                  "measured": "n/a (no structured rows)"}

    n_raw = fill_report.get("raw_overflow_rows", 0)
    raw = {
        "rows": n_raw,
        "total_tokens": fill_report.get("raw_overflow_tokens", 0),
        "loss_tokens": fill_report.get("raw_overflow_loss_tokens", 0),
        "measured": "exact" if n_raw else "n/a (no raw rows)",
    }
    if n_raw:
        raw["mean_total_tokens"] = round(raw["total_tokens"] / n_raw, 1)
        raw["mean_loss_tokens"] = round(raw["loss_tokens"] / n_raw, 1)

    loss = struct["loss_tokens"] + raw["loss_tokens"]
    total = struct["total_tokens"] + raw["total_tokens"]
    intensity = loss / max(1, terse_rows)
    # The dose in the unit prior verdicts used: the structured row fraction
    # that would deliver the same loss-bearing signal per terse row.
    ratio = intensity / max(1e-9, mean_loss or STRUCTURED_LOSS_TOKENS_PER_ROW)
    return {
        "structured": struct,
        "raw": raw,
        "slice_rows": n_struct + n_raw,
        "slice_total_tokens": total,
        "slice_loss_tokens": loss,
        "terse_rows": terse_rows,
        "loss_tokens_per_terse_row": round(intensity, 2),
        "equivalent_structured_row_fraction": round(ratio / (1.0 + ratio), 4),
        "structured_loss_tokens_per_row_ref": round(
            mean_loss or STRUCTURED_LOSS_TOKENS_PER_ROW, 1),
    }


def _slice_token_share(fill_report: dict, n_structured: int) -> dict:
    """Structured vs raw-overflow vs repeat-copy token shares within the slice.

    Unique structured rows and their repeat copies are identically
    distributed, so their split is row-proportional; the raw share comes from
    the measured token counts of ``select_raw_overflow``.
    """
    n_unique = fill_report["unique_cot_rows"]
    n_repeat = max(0, n_structured - n_unique - fill_report["pad_rows"])
    if fill_report["fill_strategy"] == "raw":
        s = fill_report["structured_tokens_est"]
        r = fill_report["raw_overflow_tokens"]
        denom = max(1, s + r)
        return {"structured": round(s / denom, 4),
                "raw_overflow": round(r / denom, 4),
                "repeat_copies": 0.0}
    denom = max(1, n_structured)
    return {"structured": round((n_structured - n_repeat) / denom, 4),
            "raw_overflow": 0.0,
            "repeat_copies": round(n_repeat / denom, 4)}


# --------------------------------------------------------------------------- #
# Repeat-factor guard (task #482)
# --------------------------------------------------------------------------- #
# The 5x scale run blended 8% CoT into 10M rows from a ~163k-row slice. It did
# so *per shard*: five 2M-row shards, each with a 160k budget that unique
# supply covered, so every shard truthfully reported "fill=unique, repeats=1,
# shortfall=0" -- and the same 163k rows went into all five. The trainer saw
# each row ~5 times and no per-call check could have noticed, because no
# single call repeated anything.
#
# The guard therefore counts *campaign-wide structured emission*, not
# per-call repeats: how many rows drawn from the CoT slice the training run
# will see in total, divided by the slice's unique supply. Shards of one
# corpus are attributed to one campaign (the corpus path with a trailing
# ``.shardN`` / ``_chunkN`` stripped), each shard keyed by its own path so a
# rebuilt shard replaces rather than double-counts its contribution.
DEFAULT_LEDGER_PATH = "chess-trainer/artifacts/cot_blend_ledger.json"


def ledger_path() -> str:
    """Read at call time: tests redirect it with ``COT_BLEND_LEDGER``."""
    return os.environ.get("COT_BLEND_LEDGER", DEFAULT_LEDGER_PATH)
# Above this many passes over the unique slice, a build stops instead of
# quietly repeating. 2x is deliberately below the <=4x repeat ceiling settled
# in COMMREP_VERDICT.md: that verdict was about surviving a shortfall, not
# about a shortfall being fine. Raise it explicitly (and it is recorded in
# the blend report) when a repetition is genuinely intended.
DEFAULT_MAX_REPEAT_FACTOR = 2.0
LEDGER_TTL_DAYS = 30

_SHARD_SUFFIX_RE = re.compile(r"[._-](shard|chunk|part)\d+$", re.IGNORECASE)


def campaign_key(corpus_path: str) -> str:
    """Group shards of one corpus into a single campaign.

    ``.../commscale5_corpus.jsonl.shard3`` -> ``.../commscale5_corpus.jsonl``.
    The directory stays in the key: two campaigns that happen to name their
    corpus the same thing in different directories are different campaigns,
    and collapsing them would make the guard fire on the innocent one.
    Override with ``COT_BLEND_CAMPAIGN`` when a builder writes shard corpora
    under unrelated names.
    """
    explicit = os.environ.get("COT_BLEND_CAMPAIGN")
    if explicit:
        return explicit
    path = os.path.abspath(corpus_path)
    head, name = os.path.split(path)
    prev = None
    while prev != name:
        prev = name
        name = _SHARD_SUFFIX_RE.sub("", name)
    return os.path.join(head, name)


def _ledger_read() -> dict:
    try:
        with open(ledger_path()) as f:
            led = json.load(f)
    except (OSError, json.JSONDecodeError, ValueError):
        return {}
    cutoff = time.time() - LEDGER_TTL_DAYS * 86400
    return {k: v for k, v in led.items()
            if isinstance(v, dict) and v.get("at", 0) >= cutoff}


def _ledger_write(led: dict) -> None:
    path = ledger_path()
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(led, f, indent=2, sort_keys=True)
    os.replace(tmp, path)


def check_repeat_factor(corpus_path: str, cot_key: str, supply: int,
                        structured_rows: int, *, max_factor: float | None = None,
                        explicit_repeats: int = 1, record: bool = True) -> dict:
    """Report -- and if necessary refuse -- the campaign-wide repeat factor.

    ``structured_rows`` is how many rows this call takes from the CoT slice
    (raw-overflow and pad rows come from other slices and are excluded: they
    are not repetitions of this supply).

    ``explicit_repeats`` is how many passes the caller *asked* for in this
    part -- ``COT_FILL=repeat`` declares its own repetition ceiling, and
    refusing it would just be refusing a documented, deliberately chosen
    strategy. The guard exists for repetition nobody asked for, which is what
    cross-shard accumulation is: a shard blending ``fill=unique`` declares one
    pass, so five of them still trip the default ceiling.
    """
    if max_factor is None:
        max_factor = float(os.environ.get(
            "COT_MAX_REPEAT_FACTOR", str(DEFAULT_MAX_REPEAT_FACTOR)))
    max_factor = max(max_factor, float(explicit_repeats))
    camp = campaign_key(corpus_path)
    led = _ledger_read()
    entry = led.get(f"{camp}::{cot_key}") or {"parts": {}, "supply": supply}
    parts = dict(entry.get("parts", {}))
    if os.environ.get("COT_BLEND_CAMPAIGN_RESET") == "1":
        parts = {}
    parts[os.path.abspath(corpus_path)] = structured_rows
    emitted = sum(parts.values())
    factor = emitted / max(supply, 1)

    shown = os.path.basename(camp)
    print(f"[cot_blend] repeat factor: campaign {shown!r} will show the trainer "
          f"{emitted:,} rows from {cot_key} ({supply:,} unique across "
          f"{len(parts)} corpus part(s)) = {factor:.2f}x passes over the slice "
          f"(ceiling {max_factor:.2f}x)")
    if factor > max_factor + 1e-9:
        raise SystemExit(
            f"[cot_blend] REFUSING to repeat the CoT slice {factor:.2f}x.\n"
            f"  campaign          {camp}\n"
            f"  slice             {cot_key} ({supply:,} unique rows)\n"
            f"  parts blended     {len(parts)} "
            f"({', '.join(os.path.basename(p) for p in sorted(parts))})\n"
            f"  rows to be shown  {emitted:,}  ->  {factor:.2f}x passes\n"
            f"  ceiling           {max_factor:.2f}x (COT_MAX_REPEAT_FACTOR)\n"
            "\nA repeated blend makes the run's result impossible to read: a "
            "data effect and a repetition effect are the same number. This is "
            "exactly how the 5x scale corpus shipped ~5x-repeated commentary "
            "while every shard reported 'unique'.\n"
            "Options, in order of preference:\n"
            "  1. harvest more supply (chess_trainer.commentary_harvest_run) "
            "and point COT_KEY at the bigger slice;\n"
            "  2. lower COT_FRACTION, or shrink the corpus, so the budget fits "
            "unique supply;\n"
            "  3. COT_FILL=raw -- fill the shortfall with raw prose overflow "
            "instead of repeats (only helps within one part, not across "
            "shards);\n"
            "  4. accept it deliberately: COT_MAX_REPEAT_FACTOR=<n>, which is "
            "recorded in the blend report so the result stays readable.\n"
            "  (COT_BLEND_CAMPAIGN_RESET=1 clears a stale ledger entry when "
            "a campaign is genuinely being rebuilt from scratch.)"
        )
    if record:
        led[f"{camp}::{cot_key}"] = {"parts": parts, "supply": supply,
                                     "at": time.time(), "factor": round(factor, 4)}
        _ledger_write(led)
    return {"campaign": camp,
            "campaign_parts": len(parts),
            "campaign_structured_rows": emitted,
            "repeat_factor": round(factor, 4),
            "max_repeat_factor": max_factor}


def _ledger_freshness(corpus_path: str, cot: list[str], fill_report: dict,
                      n_from_slice: int, *, cot_key: str | None,
                      slice_rows: int, raw_only: bool,
                      declare: bool = True) -> dict:
    """Gate the blended rows against everything prior runs already trained on.

    Two lanes come out of one blend and both are checked: the structured rows
    (identified by canonical FEN) and the raw-prose overflow (identified by the
    normalised-completion hash raw_freshness already computes). Repetition the
    caller *chose* -- the ``COT_FILL=repeat`` allowance, or an explicit
    ``CONSUMPTION_DECLARE_REPEATS`` -- is permitted and quantified; repetition
    nobody asked for stops the build, because that is the whole point.

    Returns ``fresh_rows`` / ``repeated_rows`` for the corpus report, and (when
    recording) declares the rows in the corpus' sidecar manifest so training on
    it later records exactly this consumption.
    """
    n_raw = fill_report.get("raw_overflow_rows", 0)
    n_pad = fill_report.get("pad_rows", 0)
    structured = cot[:n_from_slice] if not raw_only else []
    raw_rows = cot[len(cot) - n_raw:] if n_raw else []

    env_declared = consumption_ledger.declared_repeats_from_env()
    # COT_FILL=repeat is a declaration: the recipe deliberately repeats up to
    # COT_MAX_REPEATS because shrinking the slice damages the CoT interface.
    fill_declared = max(0, len(structured) - fill_report.get("unique_cot_rows", 0)) \
        if fill_report.get("fill_strategy") == "repeat" else 0

    parts: list[dict] = []
    sets: list[dict] = []
    fresh = repeated = 0
    if structured and cot_key:
        ids = consumption_ledger.row_ids(structured, consumption_ledger.SCHEME_FEN)
        rep = consumption_ledger.assert_fresh(
            cot_key, ids, pool_rows=slice_rows or None,
            declared_repeats=env_declared + fill_declared,
            label=os.path.basename(corpus_path))
        parts.append(rep)
        fresh += rep["fresh_rows"]
        repeated += rep["repeated_rows"]
        sets.append({"key": cot_key, "scheme": consumption_ledger.SCHEME_FEN,
                     "rows": len(structured), "ids": ids,
                     "declared_repeats": rep["repeated_rows"] if rep["repeated_rows"] else 0,
                     "note": f"cot_blend {fill_report.get('fill_strategy')} fill"})
    raw_key = fill_report.get("raw_key")
    if raw_rows and raw_key:
        ids = consumption_ledger.row_ids(raw_rows, consumption_ledger.SCHEME_RAWKEY)
        rep = consumption_ledger.assert_fresh(
            raw_key, ids, declared_repeats=env_declared,
            label=os.path.basename(corpus_path))
        parts.append(rep)
        fresh += rep["fresh_rows"]
        repeated += rep["repeated_rows"]
        sets.append({"key": raw_key, "scheme": consumption_ledger.SCHEME_RAWKEY,
                     "rows": len(raw_rows), "ids": ids,
                     "declared_repeats": rep["repeated_rows"] if rep["repeated_rows"] else 0,
                     "note": "cot_blend raw overflow"})
    if n_pad and fill_report.get("pad_key"):
        # Pad rows come from a third slice; counted, not identified.
        sets.append({"key": fill_report["pad_key"],
                     "scheme": consumption_ledger.SCHEME_OPAQUE,
                     "rows": n_pad, "note": "cot_blend pad fill"})

    if declare and sets:
        consumption_ledger.declare(corpus_path, sets=sets)
    return {
        "slice_fresh_rows": fresh,
        "slice_repeated_rows": repeated,
        "slice_declared_repeats": env_declared + fill_declared,
        "slice_freshness": parts,
    }


def blend_cot_slice(
    corpus_path: str,
    *,
    cot_key: str | None = None,
    fraction: float | None = None,
    shuffle_seed: int = 0,
    slice_out: str | None = None,
    fill: str | None = None,
    max_repeats: int | None = None,
    pad_key: str | None = None,
    raw_key: str | None = None,
    record: bool | None = None,
    tokenizer=None,
    raw_only: bool | None = None,
    budget_rows: int | None = None,
    raw_pool_path: str | None = None,
) -> dict:
    """Swap the tail of ``corpus_path`` for CoT rows at a fixed row budget.

    Returns a report dict (cot_key, cot_rows, cot_fraction, total_rows, plus
    the supply/budget/fill-strategy provenance). ``fraction`` (or env
    ``COT_FRACTION``) <= 0 is the explicit opt-out.

    When the budget exceeds the slice's unique supply the ``fill`` strategy
    (env ``COT_FILL``) decides: ``raw`` (the default -- token-accounted raw
    prose overflow from ``raw_key`` / ``COT_RAW_KEY``), ``repeat`` (capped at
    ``max_repeats`` / ``COT_MAX_REPEATS``), ``shrink``, or ``pad`` from
    ``pad_key`` / ``COT_PAD_KEY``. The choice is printed and recorded in the
    dataset registry -- never silent.

    Under ``raw`` the swapped tail is ``budget`` rows but the replacement is
    ``unique + raw_overflow`` rows (token-, not row-, matched), so the corpus
    row count can change; ``total_rows`` in the report is the count actually
    written. Raw overflow rows are completion-only LM text and are NOT a CoT
    interface: ``cot_rows`` counts structured rows only, and ``modes`` is
    unchanged by the overflow (SFT_MODES must stay terse-only for that share).

    ``raw_only`` (env ``COT_RAW_ONLY``) builds the slice from raw prose with no
    structured rows at all, for the case where structured supply is spent and
    re-serving it would repeat already-trained data. The corpus keeps its row
    count (a row budget, not a token target), ``modes`` drops to terse-only,
    and the caller may pass ``raw_pool_path`` to supply a pool it has already
    proven fresh instead of the whole registry slice. ``budget_rows`` sets the
    slice size directly when the dose is decided by available supply rather
    than by a row fraction.
    """
    if cot_key is None:
        cot_key = os.environ.get("COT_KEY", DEFAULT_COT_KEY)
    if fraction is None:
        fraction = float(os.environ.get("COT_FRACTION", str(DEFAULT_COT_FRACTION)))
    if fill is None:
        fill = os.environ.get("COT_FILL", DEFAULT_FILL_STRATEGY)
    if max_repeats is None:
        max_repeats = int(os.environ.get("COT_MAX_REPEATS", str(DEFAULT_MAX_REPEATS)))
    if pad_key is None:
        pad_key = os.environ.get("COT_PAD_KEY") or None
    if raw_key is None:
        raw_key = os.environ.get("COT_RAW_KEY", DEFAULT_RAW_KEY)
    if record is None:
        record = os.environ.get("COT_BLEND_RECORD", "1") != "0"
    if raw_only is None:
        raw_only = os.environ.get("COT_RAW_ONLY", "0") not in ("", "0", "false", "False")
    if raw_only:
        fill = "raw"

    total = _count_rows(corpus_path)
    if fraction <= 0:
        print(
            "[cot_blend] COT_FRACTION=0 -- EXPLICIT pure-terse corpus "
            "(standard is ~8% CoT; see docs/research/COT_AB_VERDICT.md)."
        )
        return {"cot_key": None, "cot_rows": 0, "cot_fraction": 0.0,
                "total_rows": total, "opted_out": True,
                "modes": ["terse"]}

    if raw_only:
        # No structured slice is pulled at all: the point of a raw-only blend
        # is that every structured row available has already been trained on.
        cot_key, slice_rows, unique = None, 0, []
    else:
        if slice_out is None:
            slice_out = os.path.join(
                os.path.dirname(corpus_path) or ".", f"cot_slice_{cot_key}.jsonl"
            )
        slice_rows = pull_cot_slice(cot_key, slice_out)

    budget = budget_rows if budget_rows is not None else int(round(fraction * total))
    if budget <= 0:
        raise SystemExit(
            f"[cot_blend] computed 0 CoT rows (fraction={fraction}, "
            f"total={total:,}); refusing a silent pure-terse corpus."
        )
    if budget > total:
        raise SystemExit(
            f"[cot_blend] slice budget {budget:,} rows > the {total:,}-row "
            "corpus; refusing to swap out more rows than exist."
        )

    if not raw_only:
        unique = _read_rows(
            slice_out, limit=budget if slice_rows >= budget else None)
    pad_lines: list[str] = []
    if slice_rows < budget and fill == "pad" and pad_key:
        pad_out = os.path.join(
            os.path.dirname(corpus_path) or ".", f"cot_slice_{pad_key}.jsonl"
        )
        pull_cot_slice(pad_key, pad_out)
        pad_lines = _read_rows(pad_out, limit=budget - slice_rows)
    raw_pool: list[str] | None = None
    if slice_rows < budget and fill == "raw":
        if raw_pool_path:
            # A caller-supplied pool: rows it has already proven were never
            # trained on. Trusting the registry slice instead would re-serve
            # the rows a prior run consumed, since the slice keys are
            # cumulative supersets.
            raw_pool = _read_rows(raw_pool_path)
            print(f"[cot_blend] raw pool from {raw_pool_path} "
                  f"({len(raw_pool):,} caller-supplied rows).")
        else:
            raw_out = os.path.join(
                os.path.dirname(corpus_path) or ".",
                f"raw_overflow_{raw_key}.jsonl",
            )
            pull_cot_slice(raw_key, raw_out)
            raw_pool = _read_rows(raw_out)

    cot, fill_report = fill_cot_budget(
        unique, budget, strategy=fill, max_repeats=max_repeats,
        pad_rows=pad_lines, pad_key=pad_key,
        raw_pool=raw_pool, raw_key=raw_key,
        tokenizer=tokenizer, seed=shuffle_seed, raw_only=raw_only,
    )
    n_cot = len(cot)
    if n_cot <= 0:
        raise SystemExit(
            f"[cot_blend] computed 0 CoT rows (fraction={fraction}, "
            f"total={total:,}); refusing a silent pure-terse corpus."
        )

    # Raw-overflow and pad rows come from other slices; only rows drawn from
    # THIS slice count as passes over its unique supply.
    n_from_slice = (n_cot - fill_report.get("raw_overflow_rows", 0)
                    - fill_report.get("pad_rows", 0))
    if raw_only:
        # Nothing is drawn from a structured slice, so there is no supply to
        # make passes over. The raw pool's own no-repeat guarantee is the
        # caller's (raw_freshness.fresh_rows / assert_no_repeats): a raw-only
        # slice never repeats a row *within* itself, since selection is a
        # subset of a deduplicated pool.
        repeat_report = {"campaign": campaign_key(corpus_path),
                         "campaign_parts": 1,
                         "campaign_structured_rows": 0,
                         "repeat_factor": 0.0,
                         "max_repeat_factor": 0.0}
    else:
        repeat_report = check_repeat_factor(
            corpus_path, cot_key, slice_rows, n_from_slice,
            explicit_repeats=fill_report.get("repeats", 1), record=record)

    # The ledger gate. check_repeat_factor above sees only *this* campaign's
    # cross-shard emission; the ledger sees every completed run, which is what
    # makes it safe to point a build at a cumulative-superset slice key. The
    # rows are also declared into the corpus' sidecar manifest, so if this
    # corpus is ever trained on, the trainer records exactly what was consumed.
    freshness = _ledger_freshness(
        corpus_path, cot, fill_report, n_from_slice,
        cot_key=cot_key, slice_rows=slice_rows, raw_only=raw_only,
        declare=record)

    lines = _read_rows(corpus_path)
    if fill_report["fill_strategy"] == "raw":
        # The raw overflow is token-matched, not row-matched: the full budget
        # tail of terse rows is swapped out, and what goes in is the unique
        # structured rows plus however many raw chunks the token target
        # bought. The corpus row count changes; the token budget does not.
        removed = budget
    else:
        removed = n_cot
    blended = lines[: total - removed] + cot
    new_total = total - removed + n_cot
    assert len(blended) == new_total, (len(blended), new_total)
    random.Random(shuffle_seed).shuffle(blended)
    tmp = corpus_path + ".tmp"
    with open(tmp, "w") as f:
        f.write("\n".join(blended) + "\n")
    os.replace(tmp, corpus_path)

    # Raw overflow rows are completion-only LM text, NOT CoT interface rows:
    # they never count toward cot_rows / cot_fraction.
    n_raw = fill_report.get("raw_overflow_rows", 0)
    n_structured = n_cot - n_raw
    report = {
        "cot_key": cot_key,
        "cot_rows": n_structured,
        "cot_fraction": round(n_structured / new_total, 4),
        "total_rows": new_total,
        "opted_out": False,
        # Supply-vs-budget provenance: which of raw/repeat/shrink/pad filled
        # the blend, and how short the unique supply was. Unrecoverable from
        # the corpus bytes afterwards, so it is reported and registry-recorded.
        "budget_rows": budget,
        "budget_fraction": round(budget / total, 4),
        "unique_supply_rows": slice_rows,
        "requested_fill": fill,
        "max_repeats": max_repeats,
        **fill_report,
        # Campaign-wide repetition, the number the 5x scale run could not see:
        # how many passes over the unique slice the whole training run makes,
        # summed across every shard/part of this corpus.
        **repeat_report,
        # Freshness against the consumption ledger: how many of these rows no
        # completed run has ever trained on, and how many repeat (declared, or
        # the build would not have got this far).
        **freshness,
        # Slice composition provenance: structured rows vs raw-overflow rows
        # vs repeat copies, with the slice's internal token shares (repeat and
        # unique rows are identically distributed, so their share is
        # row-proportional; the raw share is measured).
        "structured_rows": n_structured,
        "repeat_copy_rows": max(0, n_structured - fill_report["unique_cot_rows"]
                                - fill_report["pad_rows"]),
        "slice_token_share": _slice_token_share(fill_report, n_structured),
        # Dose in loss-bearing tokens, reported next to the row fraction so a
        # row percentage can never stand in for training signal again: raw
        # prose carries ~11x a structured row's loss tokens, so equal row
        # shares are wildly unequal doses.
        "slice_tokens": _token_accounting(
            cot[: n_cot - n_raw], fill_report, new_total - n_cot,
            tokenizer=tokenizer),
        # The registry modes this corpus produces: a blend checkpoint answers
        # BOTH the terse play prompt and the CoT explain prompt. Orchestrators
        # forward this to the trainer via SFT_MODES so every blend checkpoint
        # registers as dual-format with no backfill. A raw-only slice has no
        # structured rows, so it teaches no CoT interface: terse only.
        "modes": ["terse"] if raw_only else ["terse", "cot"],
    }
    report["loss_tokens_per_terse_row"] = \
        report["slice_tokens"]["loss_tokens_per_terse_row"]

    if raw_only:
        acct = report["slice_tokens"]
        print(f"[cot_blend] RAW-ONLY slice: {n_raw:,} raw prose chunks "
              f"({n_raw / max(1, new_total) * 100:.2f}% of rows) from "
              f"{fill_report['raw_key']} and ZERO structured rows -- "
              f"{acct['slice_loss_tokens']:,} loss-bearing tokens, "
              f"{acct['loss_tokens_per_terse_row']:.1f} per terse row "
              f"(= {acct['equivalent_structured_row_fraction']*100:.1f}% "
              "structured-equivalent dose). No CoT interface rows: this "
              "corpus registers terse-only.")
    elif fill_report["shortfall_rows"]:
        strategy = fill_report["fill_strategy"]
        if strategy == "raw":
            detail = (f"TOPPED UP with {n_raw:,} raw prose chunks "
                      f"({fill_report['raw_overflow_tokens']:,} tokens vs the "
                      f"{fill_report['raw_target_tokens']:,}-token target) "
                      f"from {fill_report['raw_key']} -- completion-only LM "
                      "rows, NOT a CoT interface (SFT_MODES stays terse for "
                      "that share)")
        elif strategy == "repeat":
            detail = (f"REPEATED the {slice_rows:,} unique rows "
                      f"x{fill_report['repeats']}"
                      + (" (capped by COT_MAX_REPEATS; remainder left terse)"
                         if fill_report["repeat_capped"] else ""))
        elif strategy == "shrink":
            detail = (f"SHRANK the blend to the {slice_rows:,} unique rows "
                      f"({report['cot_fraction']*100:.1f}% instead of "
                      f"{fraction*100:.1f}%); remainder left terse")
        else:
            detail = (f"PADDED {fill_report['pad_rows']:,} rows from "
                      f"{fill_report['pad_key']}")
        print(f"[cot_blend] SHORTFALL: budget {budget:,} rows > unique supply "
              f"{slice_rows:,} rows ({cot_key}) -- {detail}.")
    if raw_only:
        print(f"[cot_blend] blended {n_raw:,} raw rows into {corpus_path} "
              f"({new_total:,} rows, unchanged; fill=raw-only).")
    else:
        print(f"[cot_blend] blended {n_structured:,} CoT rows "
              f"({report['cot_fraction']*100:.1f}%)"
              + (f" + {n_raw:,} raw-overflow chunks" if n_raw else "")
              + f" from {cot_key} into {corpus_path} ({new_total:,} rows, fixed "
              f"budget; fill={fill_report['fill_strategy']}, "
              f"{fill_report['unique_cot_rows']:,} unique).")
    print(f"[cot_blend] freshness: {report['slice_fresh_rows']:,} never-trained "
          f"rows, {report['slice_repeated_rows']:,} repeated "
          f"(declared {report['slice_declared_repeats']:,}).")

    if record:
        name = os.path.basename(corpus_path).replace(".jsonl", "")
        dataset_registry.record_blend(name, report)
    return report
