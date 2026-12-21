"""
cotdose_run.py -- how much grounded human commentary is too much?
=================================================================

Task #426. The ~8% grounded-CoT blend is the only corpus lever that has
repeatedly beaten its alternatives beyond noise: at a fixed budget it lifted
the TERSE engine (+0.21 sampled match, COT_AB_VERDICT.md), and the
human-commentary slice beat every synthetic provenance we tried (0.54 vs 0.36
sampled match, COMMREP/COT_AB). But 8% itself was adopted from a single A/B
against 0%; it has never been swept *upward* at production scale from the
current champion. If the dose-response curve is still rising at 8%, raising the
builder default is the cheapest model-side gain left. If it is flat, that
closes the fraction axis and leaves supply (the OCR classics unlock) as the
only commentary lever -- equally decision-relevant.

Design (the fixed-budget continuation geometry of the egsweep / commrep
campaigns, so results are comparable across campaigns):

* **Parent:** the registry default ``commscale5_sft``
  (``commscale5_sft-3e25da17``), continued from its *state* checkpoint -- every
  arm warm-starts from identical weights + optimizer state.
* **Arms (fixed budget, identical hyperparameters, one seed, one shared terse
  pool, trained CONCURRENTLY -- see ``train_lanes``):** ``cot8`` (0.08, the
  incumbent control), ``cot16``
  (0.16), ``cot24`` (0.24). Each arm gets a 400k-row corpus and trains the same
  prefix of it -- ``COTDOSE_MAX_STEPS`` examples (see below), which is what
  keeps the comparison fixed-budget.
* **The only difference between arms is the CoT row fraction.** Terse rows come
  from ONE shuffled pool and the CoT rows are nested prefixes of ONE shuffled
  commentary pool (cot8's 32k rows are the first rows of cot16's 64k, which are
  the first rows of cot24's 96k), so dose is not confounded with which rows or
  which commentary source an arm happens to draw.
* **Corpora are built by the production builder** (``cot_blend``), so the sweep
  measures the code path the verdict configures and each arm's
  supply-vs-budget provenance lands in the dataset registry under
  ``blend:<corpus>``. Repeat-fill stays at the adopted default (cap x4,
  COMMREP_VERDICT); a fraction whose budget would need MORE than x4 of current
  unique supply is refused outright -- that arm waits for the supply unlock
  rather than being shrunk or padded into a different experiment.
* **Token share is first-class.** A CoT row is several times longer than a
  terse one, so a row fraction badly understates what a dose actually spends:
  the ratio is MEASURED here with the parent's own tokenizer over both pools
  rather than assumed. Every arm reports rows and tokens, and the verdict
  prints them side by side -- a dose win that is really a token-budget win
  must be visible as such.
* **Benches per arm:** the standard 50+50 wide bench (greedy + sampled), the
  always-score argmax bench (what the app actually ships), and the frozen-pack
  CoT interface run through ``cot_guard`` against the parent -- the regularizer
  health diagnostic. Move-quality metrics are read next to completion rate and
  forfeit ply, because arms that survive longer face harder positions.

**Decision rule (pre-registered, before any arm was trained):**

1. The incumbent 8% control keeps the builder default unless a higher dose
   *earns* the change -- the asymmetry is deliberate (verdict_fallback).
2. Primary axis: wide-bench **sampled match score** vs the control. A candidate
   must beat the control by at least the bench's noise band (~2 SE).
3. Secondary guards, both required: the arm's CoT interface passes
   ``cot_guard`` against the parent, and its always-score argmax match score is
   not below the control's by more than the noise band (a dose that buys
   sampled strength while costing the shipped policy is not a win).
4. If no candidate clears (2) and (3), the recommendation is "keep 8%", and the
   verdict says so with the token-share cost that buying nothing would have
   incurred.

Verdict: ``docs/research/COTDOSE_VERDICT.md``. No arm is promoted to serving
default by this campaign; promotion is a separate, explicit decision.

Launch (arm-file guarded, one-shot)::

    touch chess-trainer/artifacts/.arm-cotdose
    # then restart the launcher workflow

Once in flight (campaign doc says in_progress) a restart resumes WITHOUT the
arm file; only a fresh campaign requires arming.

Env (all defaulted):
  COTDOSE_TOTAL_ROWS    400000   per-arm corpus size (rows built + pushed)
  COTDOSE_MAX_STEPS     1250     per-arm EXPOSURE in steps (0 = whole corpus);
                                 1250 x 128 = 160k examples, the budget
                                 COT_AB/COMMREP used, identical per arm
  COTDOSE_FRACTIONS     0.08,0.16,0.24   the dose ladder (first = control)
  COT_KEY               commentary_cot_cp15_v7   commentary source slice
  COTDOSE_TERSE_KEY     egsweep_eg30_dataset_s400000   shared terse pool source
  COTDOSE_TOPUP_KEY     egsweep_ctl_dataset_s400000    tops the pool up to TOTAL
  COTDOSE_ARGMAX_GAMES  50       always-score (shipped policy) bench per arm
  RESUME_FROM_POINTER   commscale5_sft
  PARENT_ID             commscale5_sft-3e25da17
  LORA_RANK             128      must match the lineage
  WIDE_BENCH_GAMES      50       per-arm final gate
  SFT_BATCH_SIZE        128
  RUN_ID                cotdose
"""

from __future__ import annotations

import json
import os
import random
import signal
import subprocess
import sys
import time

_DEFAULTS = {
    "COTDOSE_TOTAL_ROWS":   "400000",
    # Exposure per arm, in TRAINING STEPS (0 = the whole corpus, one epoch).
    # The corpora are 400k rows, but each arm trains on the first 160,000
    # examples (1,250 x 128) of its own uniformly shuffled corpus -- identical
    # for every arm, and the same per-arm budget the two campaigns that
    # produced this lane's standing results used (COT_AB_TOTAL_ROWS and
    # COMMREP_TOTAL_ROWS are both 160,000). Capping the pass instead of
    # rebuilding smaller corpora keeps the arms nested and keeps the work an
    # interrupted arm already did: composition is a property of the shuffle,
    # so a prefix of the batches carries the arm's dose exactly.
    "COTDOSE_MAX_STEPS":    "1250",
    "COTDOSE_FRACTIONS":    "0.08,0.16,0.24",
    "COT_KEY":              "commentary_cot_cp15_v7",
    "COTDOSE_TERSE_KEY":    "egsweep_eg30_dataset_s400000",
    "COTDOSE_TOPUP_KEY":    "egsweep_ctl_dataset_s400000",
    "COTDOSE_ARGMAX_GAMES": "50",
    "COTDOSE_TOKEN_SAMPLE": "2000",
    "RESUME_FROM_POINTER":  "commscale5_sft",
    "PARENT_ID":            "commscale5_sft-3e25da17",
    "LORA_RANK":            "128",
    "WIDE_BENCH_GAMES":     "50",
    "SFT_BATCH_SIZE":       "128",
    # Latency-hiding only: how many fb/optim pairs stay in flight. It changes
    # no math (same batches, same order, same gradients), so it is safe to
    # raise mid-campaign; it exists here because this campaign ran through a
    # provider slowdown where each round trip, not the compute, was the cost.
    "SFT_PIPELINE_DEPTH":   "12",
    "SFT_EPOCHS":           "1",
    "SFT_BENCH_EVERY":      "1000",
    "SFT_CHECKPOINT_EVERY": "250",
    "RUN_ID":               "cotdose",
}
for _k, _v in _DEFAULTS.items():
    os.environ.setdefault(_k, _v)
# The orchestrator must NOT run under a namespace: per-arm prefixes are passed
# explicitly to the trainer subprocesses.
os.environ.pop("CKPT_PREFIX", None)
# Every arm's fraction is passed explicitly; a stray ambient COT_FRACTION /
# COT_FILL must never decide an arm's corpus.
os.environ.pop("COT_FRACTION", None)
os.environ.pop("COT_FILL", None)

ART          = "chess-trainer/artifacts"
ARM_FILE     = f"{ART}/.arm-cotdose"
TOTAL        = int(os.environ["COTDOSE_TOTAL_ROWS"])
COT_KEY      = os.environ["COT_KEY"]
TERSE_KEY    = os.environ["COTDOSE_TERSE_KEY"]
TOPUP_KEY    = os.environ["COTDOSE_TOPUP_KEY"]
RESUME_FROM  = os.environ["RESUME_FROM_POINTER"]
PARENT_ID    = os.environ["PARENT_ID"]
BATCH        = int(os.environ["SFT_BATCH_SIZE"])
MAX_STEPS    = int(os.environ["COTDOSE_MAX_STEPS"])
_FULL_STEPS  = (int(os.environ["COTDOSE_TOTAL_ROWS"]) +
                int(os.environ["SFT_BATCH_SIZE"]) - 1) // int(
                    os.environ["SFT_BATCH_SIZE"])
STEPS_PER_ARM = min(_FULL_STEPS, MAX_STEPS) if MAX_STEPS else _FULL_STEPS
RUN_ID       = os.environ["RUN_ID"]
ARGMAX_GAMES = int(os.environ["COTDOSE_ARGMAX_GAMES"])
SEED         = 426          # one seed for pools, sub-slices and shuffles
MAX_REPEATS  = 4            # the adopted repeat-fill cap (COMMREP_VERDICT)

FRACTIONS: list[float] = [float(x) for x in
                          os.environ["COTDOSE_FRACTIONS"].split(",") if x.strip()]
if len(FRACTIONS) < 2:
    raise SystemExit("COTDOSE_FRACTIONS needs at least a control and one dose.")
if len(set(FRACTIONS)) != len(FRACTIONS):
    raise SystemExit(f"COTDOSE_FRACTIONS has duplicates: {FRACTIONS}")
for _f in FRACTIONS:
    if not (0.0 < _f < 0.9):
        raise SystemExit(f"COTDOSE_FRACTIONS entry {_f} out of range (0, 0.9).")


def _arm_name(fraction: float) -> str:
    return f"cot{round(fraction * 100):02d}"


def _arm_prefix(fraction: float) -> str:
    return f"cd{round(fraction * 100):02d}_"


# (name, checkpoint prefix, cot fraction, blend budget rows)
ARMS: list[tuple[str, str, float, int]] = [
    (_arm_name(f), _arm_prefix(f), f, int(round(f * TOTAL))) for f in FRACTIONS
]
if len({p for _, p, _, _ in ARMS}) != len(ARMS):
    raise SystemExit(f"arm prefixes collide: {[p for _, p, _, _ in ARMS]}")
CONTROL   = ARMS[0][0]            # the incumbent default -- never a candidate
MAX_BUDGET = max(b for _, _, _, b in ARMS)

CAMPAIGN_PATH = f"{ART}/cotdose_campaign.json"
TERSE_SRC     = f"{ART}/cotdose_terse_src.jsonl"
TOPUP_SRC     = f"{ART}/cotdose_topup_src.jsonl"
TERSE_POOL    = f"{ART}/cotdose_terse_pool.jsonl"
RESULTS_PATH  = "chess-trainer/docs/research/cotdose_results.json"
VERDICT_PATH  = "chess-trainer/docs/research/COTDOSE_VERDICT.md"

from chess_trainer import bench_lanes            # noqa: E402
from chess_trainer import checkpoints            # noqa: E402
from chess_trainer import cot_blend              # noqa: E402
from chess_trainer import cot_guard              # noqa: E402
from chess_trainer import dataset_registry       # noqa: E402
from chess_trainer import train_lanes            # noqa: E402
from chess_trainer import verdict_fallback       # noqa: E402
from chess_trainer import verdict_tables         # noqa: E402
from chess_trainer.config import Config          # noqa: E402
from chess_trainer.pointer_file import (         # noqa: E402
    update_json_atomic, write_json_atomic)
from chess_trainer.run_status import RunStatus    # noqa: E402

COT_POOL_KEY  = f"{COT_KEY}_shufmix{MAX_BUDGET}_seed{SEED}"
COT_POOL_PATH = f"{ART}/cotdose_cot_pool.jsonl"


def _corpus_path(arm: str) -> str:
    return f"{ART}/cotdose_{arm}_dataset.jsonl"


# --------------------------------------------------------------------------- #
# small JSON helpers (atomic write; tolerant read)
# --------------------------------------------------------------------------- #
def _read_json(path: str) -> dict | None:
    if not os.path.exists(path):
        return None
    try:
        with open(path) as f:
            return json.load(f)
    except (OSError, json.JSONDecodeError):
        return None


def _write_json(path: str, obj: dict) -> None:
    """Publish a campaign document atomically (unique tmp + fsync + rename).

    The old shared ``path + ".tmp"`` name was safe only while one process
    wrote these files. Arms train in parallel lanes now, so two writers could
    race -- one renames the temp file away and the other's ``os.replace``
    raises FileNotFoundError, or worse, a half-written document lands.
    """
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    write_json_atomic(path, obj)


def _count_rows(path: str) -> int:
    n = 0
    with open(path) as f:
        for line in f:
            if line.strip():
                n += 1
    return n


def _update_campaign(**fields) -> dict:
    """Merge ``fields`` into the campaign doc under the cross-process lock.

    Several lanes of one campaign can touch this document (and a lane's own
    child may too), so the whole read-modify-write cycle is serialized --
    an unlocked cycle drops the other writer's fields even when each
    individual write is atomic.
    """
    def mutate(doc: dict) -> dict:
        doc.update(fields)
        doc.setdefault("started",
                       time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))
        return doc

    return update_json_atomic(CAMPAIGN_PATH, mutate, label="cotdose campaign")


def _check_launch_allowed() -> bool:
    campaign = _read_json(CAMPAIGN_PATH)
    if campaign and campaign.get("state") == "in_progress":
        print(f"Resuming in-flight campaign ({CAMPAIGN_PATH}); no arm file needed.")
        if os.path.exists(ARM_FILE):
            os.remove(ARM_FILE)
        return True
    if not os.path.exists(ARM_FILE):
        print(
            "Disarmed launcher: refusing to start a FRESH campaign.\n"
            f"To launch intentionally:\n  touch {ARM_FILE}\n  restart this workflow."
        )
        return False
    os.remove(ARM_FILE)
    print(f"Arm file found and removed: {ARM_FILE}")
    return True


# --------------------------------------------------------------------------- #
# Phase 0: supply pre-flight -- a dose we cannot honestly build is refused
# --------------------------------------------------------------------------- #
def supply_verdict(budget: int, supply: int, max_repeats: int = MAX_REPEATS) -> dict:
    """Can this dose be built from ``supply`` unique rows under the x4 cap?

    Pure so the rule is testable: a budget within supply is ``unique``, a
    budget within ``max_repeats`` x supply is ``repeat`` (the adopted fill),
    and anything beyond is ``blocked`` -- that arm waits for the supply unlock
    instead of being silently shrunk or padded into a different experiment.
    """
    if supply <= 0:
        return {"buildable": False, "fill": "blocked", "repeats_needed": None,
                "shortfall_rows": budget}
    repeats_needed = -(-budget // supply)  # ceil
    if repeats_needed <= 1:
        fill = "unique"
    elif repeats_needed <= max_repeats:
        fill = "repeat"
    else:
        fill = "blocked"
    return {"buildable": fill != "blocked", "fill": fill,
            "repeats_needed": repeats_needed,
            "shortfall_rows": max(0, budget - supply)}


def _preflight_supply() -> dict:
    """Check every arm's budget against the real unique commentary supply."""
    entry = dataset_registry.get_entry(COT_KEY)
    if not entry:
        raise SystemExit(
            f"Commentary slice {COT_KEY!r} is not in the dataset registry; "
            "refusing to guess its size (the dose ladder is defined against "
            "unique supply).")
    supply = int(entry.get("rows") or 0)
    arms = {}
    blocked = []
    for arm, _, frac, budget in ARMS:
        v = supply_verdict(budget, supply)
        arms[arm] = {"fraction": frac, "budget_rows": budget, **v}
        if not v["buildable"]:
            blocked.append(
                f"{arm} ({frac:.0%} = {budget:,} rows) needs "
                f"x{v['repeats_needed']} of the {supply:,} unique rows")
    if blocked:
        raise SystemExit(
            "Refusing to build a dose the current commentary supply cannot "
            f"honestly fill (cap x{MAX_REPEATS}, COMMREP_VERDICT): "
            + "; ".join(blocked)
            + ". That arm waits for the supply unlock (OCR classics) instead "
              "of being shrunk or padded.")
    print(f"[0/6] supply pre-flight: {supply:,} unique rows in {COT_KEY}; "
          + ", ".join(f"{a} {d['budget_rows']:,} rows ({d['fill']})"
                      for a, d in arms.items()))
    return {"cot_key": COT_KEY, "unique_supply_rows": supply,
            "max_repeats": MAX_REPEATS, "arms": arms}


# --------------------------------------------------------------------------- #
# Phase 1: seed every arm's state pointer from the shared parent
# --------------------------------------------------------------------------- #
def _seed_pointers() -> str:
    src = checkpoints.load_pointer(RESUME_FROM)
    if not src:
        raise SystemExit(f"Resume source pointer {RESUME_FROM!r} not found.")
    checkpoints.require_state_checkpoint(src, RESUME_FROM)
    for _, prefix, _, _ in ARMS:
        name = prefix + "sft"
        existing = checkpoints.load_pointer(name)
        if existing:
            print(f"[1/6] {name} already seeded -> {existing}")
            continue
        checkpoints.save_pointer(name, src)
        print(f"[1/6] Seeded {name} from {RESUME_FROM}: {src}")
    return src


# --------------------------------------------------------------------------- #
# Phase 2: ONE shuffled commentary pool; arms take nested prefixes of it
# --------------------------------------------------------------------------- #
def _build_cot_pool() -> dict:
    """A seed-shuffled ``MAX_BUDGET``-row sub-slice of the commentary slice.

    The source slice is built additively (annotated PGNs, then Lichess studies,
    then transcripts, then books), so its row ORDER is grouped by provenance.
    The blend builder takes the first N rows of whatever slice it is handed --
    so handing it the raw slice would confound dose with commentary source
    (the 8% arm would see only the oldest source). Shuffling once here makes
    every arm's prefix an unbiased sample of the same mix, and nests them
    exactly: cot8's rows are the first rows of cot16's, which are the first
    rows of cot24's.
    """
    meta = COT_POOL_PATH.replace(".jsonl", ".meta.json")
    if os.path.exists(COT_POOL_PATH) and _count_rows(COT_POOL_PATH) == MAX_BUDGET:
        dataset_registry.ensure_pushed(COT_POOL_KEY, COT_POOL_PATH, meta, params={})
        print(f"[2/6] commentary pool ready ({MAX_BUDGET:,} rows).")
        return {"cot_pool_key": COT_POOL_KEY, "cot_pool_rows": MAX_BUDGET}
    if (dataset_registry.pull(COT_POOL_KEY, COT_POOL_PATH, meta)
            and _count_rows(COT_POOL_PATH) == MAX_BUDGET):
        print(f"[2/6] commentary pool {COT_POOL_KEY} pulled "
              f"({MAX_BUDGET:,} rows).")
        return {"cot_pool_key": COT_POOL_KEY, "cot_pool_rows": MAX_BUDGET}

    src = f"{ART}/cotdose_cot_src.jsonl"
    if not os.path.exists(src):
        dataset_registry.pull(COT_KEY, src, src.replace(".jsonl", ".meta.json"))
    if not os.path.exists(src):
        raise SystemExit(
            f"Commentary slice {COT_KEY!r} could not be pulled from the dataset "
            "registry; refusing to regenerate it (the sweep needs exact bytes).")
    with open(src) as f:
        rows = [ln.strip() for ln in f if ln.strip()]
    if len(rows) < MAX_BUDGET:
        raise SystemExit(
            f"{COT_KEY} has {len(rows):,} rows < the {MAX_BUDGET:,}-row pool "
            "the largest dose needs.")
    random.Random(SEED).shuffle(rows)
    rows = rows[:MAX_BUDGET]
    tmp = COT_POOL_PATH + ".tmp"
    with open(tmp, "w") as f:
        f.write("\n".join(rows) + "\n")
    os.replace(tmp, COT_POOL_PATH)
    params = {"source_key": COT_KEY, "seed": SEED,
              "order": "shuffled (nested prefixes = unbiased dose ladder)"}
    with open(meta, "w") as f:
        json.dump({"rows": MAX_BUDGET, **params}, f, indent=2)
    dataset_registry.push(COT_POOL_KEY, COT_POOL_PATH, meta, rows=MAX_BUDGET,
                          exhausted=False, params=params)
    print(f"[2/6] built commentary pool {COT_POOL_KEY}: {MAX_BUDGET:,} rows.")
    return {"cot_pool_key": COT_POOL_KEY, "cot_pool_rows": MAX_BUDGET}


# --------------------------------------------------------------------------- #
# Phase 3: one shared terse pool (CoT rows stripped out)
# --------------------------------------------------------------------------- #
def _is_cot_row(obj: dict) -> bool:
    return obj.get("prompt", "").rstrip().endswith("Reasoning:")


def _strip_cot(path: str) -> tuple[list[str], int]:
    kept, dropped = [], 0
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            if _is_cot_row(json.loads(line)):
                dropped += 1
                continue
            kept.append(line)
    return kept, dropped


def _pull_corpus(key: str, dest: str) -> str:
    if not os.path.exists(dest):
        dataset_registry.pull(key, dest, dest.replace(".jsonl", ".meta.json"))
    if not os.path.exists(dest):
        raise SystemExit(
            f"Corpus {key!r} could not be pulled from the dataset registry; "
            "refusing to build a different pool (the arms must share bytes).")
    return dest


def _build_terse_pool() -> dict:
    """Pure-terse rows for every arm, from registry corpora, in one order.

    The main source is the ~30%-endgame arm of the endgame-composition sweep --
    the composition the next production build is meant to use -- with its own
    8% CoT blend stripped, so the only CoT rows in this campaign are the ones
    under test. Stripping leaves 8% short of the row budget, so the remainder
    is topped up from the sweep's general-only control corpus. Both are fresh
    for this lineage's parent (``commscale5_sft`` predates them) and, more
    importantly, IDENTICAL across arms -- which is what the sweep needs.
    """
    if os.path.exists(TERSE_POOL) and _count_rows(TERSE_POOL) == TOTAL:
        print(f"[3/6] terse pool ready ({TOTAL:,} rows).")
        prior = (_read_json(CAMPAIGN_PATH) or {}).get("corpus_report") or {}
        return prior.get("terse_pool") or {"terse_key": TERSE_KEY,
                                           "terse_pool_rows": TOTAL}
    kept, dropped = _strip_cot(_pull_corpus(TERSE_KEY, TERSE_SRC))
    main_rows, topup_rows, topup_dropped = len(kept), 0, 0
    if len(kept) < TOTAL:
        topup_rows = TOTAL - len(kept)
        extra, topup_dropped = _strip_cot(_pull_corpus(TOPUP_KEY, TOPUP_SRC))
        if len(extra) < topup_rows:
            raise SystemExit(
                f"Top-up corpus {TOPUP_KEY} has {len(extra):,} terse rows < the "
                f"{topup_rows:,} needed to reach {TOTAL:,}.")
        random.Random(SEED).shuffle(extra)
        kept += extra[:topup_rows]
    if len(kept) < TOTAL:
        raise SystemExit(f"Terse pool short: {len(kept):,} rows < {TOTAL:,}.")
    random.Random(SEED).shuffle(kept)
    kept = kept[:TOTAL]
    tmp = TERSE_POOL + ".tmp"
    with open(tmp, "w") as f:
        f.write("\n".join(kept) + "\n")
    os.replace(tmp, TERSE_POOL)

    # Endgame provenance: the sources' registry params say how many Syzygy rows
    # each corpus carried, scaled by the share of it we kept.
    eg = 0.0
    for key, kept_rows, src_total in (
            (TERSE_KEY, main_rows, None), (TOPUP_KEY, topup_rows, None)):
        if not kept_rows:
            continue
        params = ((dataset_registry.get_entry(key) or {}).get("params") or {})
        rows_total = src_total or int((dataset_registry.get_entry(key) or {})
                                      .get("rows") or 0)
        eg_rows = float(params.get("endgame_rows") or 0)
        if rows_total:
            eg += eg_rows * (kept_rows / rows_total)
    out = {"terse_key": TERSE_KEY, "terse_pool_rows": TOTAL,
           "terse_rows_from_main": main_rows, "terse_rows_from_topup": topup_rows,
           "topup_key": TOPUP_KEY if topup_rows else None,
           "terse_cot_rows_stripped": dropped + topup_dropped,
           "endgame_rows_estimated": int(round(eg)),
           "endgame_fraction_estimated": round(eg / TOTAL, 4) if TOTAL else None}
    print(f"[3/6] terse pool: {TOTAL:,} rows "
          f"({main_rows:,} from {TERSE_KEY} + {topup_rows:,} from {TOPUP_KEY}; "
          f"{dropped + topup_dropped:,} pre-existing CoT rows stripped; "
          f"~{out['endgame_fraction_estimated']:.1%} endgame) -> {TERSE_POOL}")
    return out


# --------------------------------------------------------------------------- #
# Phase 4: build the arm corpora THROUGH the production blend builder
# --------------------------------------------------------------------------- #
def _build_corpora(cot_pool: dict, pool: dict, supply: dict) -> dict:
    campaign = _read_json(CAMPAIGN_PATH) or {}
    report = campaign.get("corpus_report")
    if report and all(os.path.exists(_corpus_path(a)) and
                      _count_rows(_corpus_path(a)) == TOTAL for a, _, _, _ in ARMS):
        print(f"[4/6] Arm corpora already built ({TOTAL:,} rows each); skipping.")
        return report

    with open(TERSE_POOL) as f:
        terse = [ln.strip() for ln in f if ln.strip()][:TOTAL]
    if len(terse) < TOTAL:
        raise SystemExit(f"Terse pool short: {len(terse):,} < {TOTAL:,}.")

    arms_meta: dict[str, dict] = {}
    for arm, _, frac, budget in ARMS:
        path = _corpus_path(arm)
        rows = list(terse)
        random.Random(SEED).shuffle(rows)  # same seed: same schedule geometry
        tmp = path + ".tmp"
        with open(tmp, "w") as f:
            f.write("\n".join(rows) + "\n")
        os.replace(tmp, path)
        # The production builder does the tail swap, so the sweep exercises the
        # exact code path the verdict configures. Handing it the shuffled pool
        # (whose first `budget` rows it takes) is what nests the arms.
        blend = cot_blend.blend_cot_slice(
            path,
            cot_key=COT_POOL_KEY,
            fraction=frac,
            shuffle_seed=SEED,
            slice_out=COT_POOL_PATH,
            fill="repeat",
            max_repeats=MAX_REPEATS,
        )
        if blend["cot_rows"] != budget:
            raise SystemExit(
                f"arm {arm}: builder blended {blend['cot_rows']:,} CoT rows, "
                f"expected {budget:,} -- the dose ladder must be exact.")
        meta_path = path.replace(".jsonl", ".meta.json")
        params = {"arm": arm, "cot_fraction": frac, "cot": blend,
                  "terse_source_key": TERSE_KEY, "topup_source_key": TOPUP_KEY,
                  "shuffle_seed": SEED, "budget_rows": budget,
                  "cot_pool_key": COT_POOL_KEY,
                  "unique_supply_rows": supply["unique_supply_rows"],
                  "supply_fill": supply["arms"][arm]["fill"],
                  "repeats_needed_at_this_budget":
                      supply["arms"][arm]["repeats_needed"]}
        with open(meta_path, "w") as f:
            json.dump({"rows": TOTAL, "params": params}, f, indent=2)
        dataset_registry.push(f"cotdose_{arm}_dataset_s{TOTAL}", path, meta_path,
                              rows=TOTAL, exhausted=False, params=params)
        arms_meta[arm] = params
        print(f"  arm {arm}: {TOTAL - blend['cot_rows']:,} terse + "
              f"{blend['cot_rows']:,} CoT rows ({blend['cot_fraction']:.1%}, "
              f"fill={blend['fill_strategy']})")

    report = {
        "total_rows": TOTAL,
        "control_arm": CONTROL,
        "fractions": {a: f for a, _, f, _ in ARMS},
        "budget_rows": {a: b for a, _, _, b in ARMS},
        "max_repeats": MAX_REPEATS,
        "cot_pool": cot_pool,
        "terse_pool": pool,
        "supply": supply,
        "arms": arms_meta,
        "steps_per_arm": STEPS_PER_ARM,
        "trained_examples_per_arm": STEPS_PER_ARM * BATCH,
        "disjointness": (
            "every arm draws its terse rows from ONE shuffled pool and its CoT "
            "rows from nested prefixes of ONE shuffled commentary pool, so the "
            "arms differ ONLY in the CoT row fraction"),
    }
    _update_campaign(corpus_report=report)
    return report


# --------------------------------------------------------------------------- #
# Token-share accounting: a CoT row is not a terse row
# --------------------------------------------------------------------------- #
def token_shares(cot_rows: dict[str, int], total_rows: int,
                 terse_tokens: float, cot_tokens: float) -> dict[str, dict]:
    """Per-arm CoT token share from mean tokens/row (pure, so it is testable)."""
    out: dict[str, dict] = {}
    for arm, n_cot in cot_rows.items():
        n_terse = total_rows - n_cot
        t_cot = n_cot * cot_tokens
        t_terse = n_terse * terse_tokens
        total = t_cot + t_terse
        out[arm] = {
            "cot_rows": n_cot,
            "row_fraction": round(n_cot / total_rows, 4) if total_rows else None,
            "cot_tokens": int(round(t_cot)),
            "total_tokens": int(round(total)),
            "token_share": round(t_cot / total, 4) if total else None,
        }
    return out


def _mean_tokens(tokenizer, path: str, limit: int) -> tuple[float, float]:
    """(mean tokens/row, mean chars/row) over the first ``limit`` rows."""
    n = chars = tokens = 0
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            text = obj.get("prompt", "") + obj.get("completion", "")
            chars += len(text)
            if tokenizer is not None:
                tokens += len(tokenizer.encode(text, add_special_tokens=False))
            n += 1
            if n >= limit:
                break
    if not n:
        return 0.0, 0.0
    return (tokens / n if tokenizer is not None else chars / 4.0 / n), chars / n


def _token_accounting(sampler_path: str) -> dict:
    """Measure what a dose actually costs in tokens, not just rows.

    Cached in the campaign doc: it is a fixed property of the corpora, and a
    restart must not pay for a tokenizer round-trip again.
    """
    cached = (_read_json(CAMPAIGN_PATH) or {}).get("token_accounting")
    if cached:
        return cached
    limit = int(os.environ["COTDOSE_TOKEN_SAMPLE"])
    tokenizer, method = None, "tokenizer"
    try:
        from chess_trainer.tinker_io import ResilientSamplingClient
        tokenizer = ResilientSamplingClient(model_path=sampler_path).get_tokenizer()
    except Exception as e:  # never let accounting sink a finished campaign
        method = "approx_chars_over_4"
        print(f"  token accounting: tokenizer unavailable ({type(e).__name__}: "
              f"{e}); falling back to a chars/4 estimate.")
    terse_tok, terse_chars = _mean_tokens(tokenizer, TERSE_POOL, limit)
    cot_tok, cot_chars = _mean_tokens(tokenizer, COT_POOL_PATH, limit)
    acct = {
        "method": method,
        "sample_rows": limit,
        "terse_tokens_per_row": round(terse_tok, 1),
        "cot_tokens_per_row": round(cot_tok, 1),
        "cot_over_terse": round(cot_tok / terse_tok, 2) if terse_tok else None,
        "terse_chars_per_row": round(terse_chars, 1),
        "cot_chars_per_row": round(cot_chars, 1),
        "arms": token_shares({a: b for a, _, _, b in ARMS}, TOTAL,
                             terse_tok, cot_tok),
    }
    print(f"  token accounting ({method}): terse {acct['terse_tokens_per_row']} "
          f"tok/row, CoT {acct['cot_tokens_per_row']} tok/row "
          f"(x{acct['cot_over_terse']}); token share "
          + ", ".join(f"{a} {d['token_share']:.1%}"
                      for a, d in acct["arms"].items()))
    _update_campaign(token_accounting=acct)
    return acct


# --------------------------------------------------------------------------- #
# Phase 5: train the arms in parallel lanes (standard campaign env contract)
# --------------------------------------------------------------------------- #
# Arms are independent by construction (own prefix, corpus, status doc, run
# doc), so they fan out across TRAIN_LANES instead of running one after
# another -- a three-arm sweep used to cost the SUM of its arms in wall-clock
# where it should cost the MAX. TRAIN_LANES=1 is the old serial order.
# A multi-hour campaign outlives its provider's bad days. The first launch of
# this sweep died on arm 1 because Tinker started answering 500 to every
# session call mid-run: a provider outage, nothing to fix in the corpus or the
# trainer, but it cost the whole campaign because a non-zero child exit was
# treated as fatal. Outages are now a DELAY, not a failure -- the orchestrator
# waits for the provider to answer again and re-runs the arm, which resumes
# from its own durable state checkpoint and pre-tokenized cache.
TRAIN_ATTEMPTS      = int(os.environ.get("COTDOSE_TRAIN_ATTEMPTS", "10"))
PROVIDER_WAIT_SECS  = int(os.environ.get("COTDOSE_PROVIDER_WAIT_SECS", "21600"))
PROBE_EVERY_SECS    = int(os.environ.get("COTDOSE_PROBE_EVERY_SECS", "300"))

# Probed in a SUBPROCESS on purpose: creating a training client opens a session
# with a heartbeat thread, and a probe that leaked one per attempt would spam
# the campaign log with dying-session warnings for the rest of the run.
_PROBE_SRC = (
    "import sys;"
    "from chess_trainer.tinker_io import make_service_client;"
    "from chess_trainer.checkpoints import require_state_checkpoint;"
    "make_service_client().create_training_client_from_state("
    "require_state_checkpoint(sys.argv[1], 'provider probe'));"
    "print('provider ok')"
)


def _probe_provider(state_path: str) -> tuple[bool, str]:
    """Can we still open a training session? (bool, short detail)."""
    try:
        p = subprocess.run([sys.executable, "-c", _PROBE_SRC, state_path],
                           capture_output=True, text=True, timeout=240)
    except subprocess.TimeoutExpired:
        return False, "probe timed out after 240s"
    if p.returncode == 0:
        return True, "ok"
    tail = (p.stderr or p.stdout or "").strip().splitlines()
    return False, (tail[-1][:200] if tail else f"exit {p.returncode}")


def _wait_for_provider(state_path: str, rs: RunStatus, arm: str) -> bool:
    """Block until the provider answers again, or the wait budget runs out."""
    deadline = time.time() + PROVIDER_WAIT_SECS
    attempt = 0
    while True:
        attempt += 1
        ok, detail = _probe_provider(state_path)
        if ok:
            if attempt > 1:
                print(f"  provider healthy again after {attempt} probes; "
                      f"resuming arm {arm}.")
            return True
        left = deadline - time.time()
        if left <= 0:
            print(f"  provider still unavailable after "
                  f"{PROVIDER_WAIT_SECS / 3600:.1f}h ({detail}); giving up.")
            return False
        print(f"  provider unavailable ({detail}); waiting "
              f"{PROBE_EVERY_SECS}s before probe {attempt + 1} "
              f"({left / 3600:.1f}h of budget left).")
        rs.update(phase=f"waiting_provider_{arm}", force=True)
        time.sleep(min(PROBE_EVERY_SECS, max(1.0, left)))


def _arm_status_path(arm: str) -> str:
    return f"{ART}/cotdose_{arm}_sft_status.json"


def _adopt_arm(job: train_lanes.TrainJob) -> dict | None:
    """Has this arm already been trained -- in this workspace or any other?

    Two durable records, checked in order: the arm's own trainer status file,
    and the git-tracked registry (which is all a *fresh* workspace has). This
    is what makes reboot-resume concurrent: every arm is tested independently,
    so the lanes re-launch every incomplete arm at once instead of walking the
    old serial order until the first unfinished one.
    """
    status = train_lanes.adopt(job)
    if status is not None:
        return status
    for e in checkpoints.list_checkpoints(include_archived=True):
        cd = (e.get("metrics") or {}).get("cotdose") or {}
        if cd.get("arm") == job.arm and cd.get("run") == RUN_ID \
                and e.get("sampler_path"):
            return {"done": True, "checkpoint_id": e["id"],
                    "sampler_path": e["sampler_path"]}
    return None


def _train_jobs(steps: int) -> list[train_lanes.TrainJob]:
    """Every arm as an independent training lane.

    Each arm already owns its checkpoint prefix, corpus, trainer status file
    and (now) run doc, so nothing about them is ordered -- the serial loop was
    an accident of how the campaign was written, and it cost a full arm's
    wall-clock per extra dose.
    """
    return [
        train_lanes.TrainJob(
            arm=arm, prefix=prefix, steps=steps,
            dataset_path=_corpus_path(arm),
            status_path=_arm_status_path(arm),
            run_id=f"{RUN_ID}_{arm}", campaign=RUN_ID,
            label=f"{RUN_ID}:{arm}",
            env=(
                ("SFT_RESUME", "1"),        # continue the seeded arm pointer
                ("SFT_MODES", "terse,cot"),  # every arm carries a CoT blend
            ),
        )
        for arm, prefix, _, _ in ARMS
    ]


def _train_arms(steps: int, rs: RunStatus) -> dict[str, dict]:
    """Train every arm concurrently (up to TRAIN_LANES) and return their docs."""
    jobs = _train_jobs(steps)
    print(f"[5/6] Training {len(jobs)} arm(s) ({steps:,} steps, batch {BATCH}) "
          f"across up to {train_lanes.lane_count()} lane(s) ...")

    def preflight(job: train_lanes.TrainJob) -> bool:
        # The provider is global: probe from wherever this arm actually got
        # to, and treat an outage as a delay for the whole campaign.
        state = (checkpoints.load_pointer(f"{job.prefix}sft")
                 or checkpoints.load_pointer(RESUME_FROM))
        return _wait_for_provider(state, rs, job.arm)

    return train_lanes.run_trainings(jobs, rs=rs, max_attempts=TRAIN_ATTEMPTS,
                                     adopt_fn=_adopt_arm, preflight=preflight)


# --------------------------------------------------------------------------- #
# Phase 6: benches
# --------------------------------------------------------------------------- #
def _restore_prior_bench(ckpt_id: str, arm: str, key: str, games: int) -> None:
    """Re-annotate the registry from a prior results doc, if it has this bench.

    A fresh-workspace resume may have the git-tracked results doc but a
    registry entry without the annotation; merging it back makes the bench
    adoptable (``bench_lanes.adopt``) instead of replayed.
    """
    entry = checkpoints.get_checkpoint(ckpt_id) or {}
    existing = (entry.get("metrics") or {}).get(key)
    if existing and existing.get("games", 0) >= games:
        return
    prior = ((_read_json(RESULTS_PATH) or {}).get("arms") or {}).get(arm) or {}
    if (prior.get("checkpoint_id") == ckpt_id
            and (prior.get(key) or {}).get("games", 0) >= games):
        print(f"  {key} restored from prior results doc for {ckpt_id}.")
        checkpoints.merge_metrics(ckpt_id, {key: prior[key]})


def _bench_jobs(arms_out: dict) -> list["bench_lanes.BenchJob"]:
    """The campaign's whole wide-bench tail as fan-out-able lane jobs.

    Two jobs per arm: the standard 50+50 wide bench and the always-score
    argmax bench (the shipped policy). The checkpoints are frozen, each
    (checkpoint, key) pair has its own resume cache and run doc, so the jobs
    are independent -- ``bench_lanes.run_benches`` scores up to BENCH_LANES of
    them at once and adopts anything an out-of-band pre-warm lane already
    finished. BENCH_LANES=1 is the old serial tail.
    """
    wb_games = int(os.environ["WIDE_BENCH_GAMES"])
    jobs: list[bench_lanes.BenchJob] = []
    for arm, _, _, _ in ARMS:
        out = arms_out[arm]
        _restore_prior_bench(out["checkpoint_id"], arm, "wide_bench", wb_games)
        _restore_prior_bench(out["checkpoint_id"], arm, "wide_bench_argmax",
                             ARGMAX_GAMES)
        jobs.append(bench_lanes.BenchJob(
            checkpoint_id=out["checkpoint_id"],
            sampler_path=out["sampler_path"],
            key="wide_bench", games=wb_games, label=f"{arm}:wide_bench",
            campaign=RUN_ID))
        jobs.append(bench_lanes.BenchJob(
            checkpoint_id=out["checkpoint_id"],
            sampler_path=out["sampler_path"],
            key="wide_bench_argmax", games=ARGMAX_GAMES,
            env=(("WIDE_BENCH_ARGMAX", "1"),),
            label=f"{arm}:wide_bench_argmax", campaign=RUN_ID))
    return jobs


def _cot_interface_bench(ckpt_id: str, sampler_path: str) -> dict:
    """CoT-prompt interface metrics on the frozen pack, cached on the entry.

    Greedy for the legality/format/regret axes and the model's own serving
    temperature for the sampled legality -- groundedness read at greedy alone
    overstates what the explain mode actually ships.
    """
    entry = checkpoints.get_checkpoint(ckpt_id) or {}
    existing = (entry.get("metrics") or {}).get("cot_interface")
    if existing:
        print(f"  cot interface bench already annotated on {ckpt_id}; skipping.")
        return existing
    import math

    from chess_trainer import frozen_eval
    from chess_trainer.tinker_io import (ResilientSamplingClient,
                                         batch_sample_moves,
                                         make_sampling_params)

    pack = frozen_eval.load_pack(frozen_eval.build_pack())
    sampling_client = ResilientSamplingClient(model_path=sampler_path)
    tokenizer = sampling_client.get_tokenizer()

    def sample_fn(prompts, n, temperature):
        params = make_sampling_params(temperature=temperature, cot=True)
        groups = batch_sample_moves(sampling_client, tokenizer, prompts, n, params)
        return [[s.text for s in g] for g in groups]

    metrics = frozen_eval.evaluate_pack(sample_fn, pack, sampled_n=1)
    metrics = {k: (None if isinstance(v, float) and not math.isfinite(v) else v)
               for k, v in metrics.items()}
    prior = (checkpoints.get_checkpoint(ckpt_id) or {}).get("metrics") or {}
    checkpoints.annotate_checkpoint(
        ckpt_id, metrics={**prior, "cot_interface": metrics})
    return metrics


# --------------------------------------------------------------------------- #
# Verdict
# --------------------------------------------------------------------------- #
def _noise_threshold(games: int) -> float:
    # Cross-bench gap (arm minus control, independently measured benches):
    # the band is the SE of the DIFFERENCE -- sqrt(2) wider than the old
    # one-arm band, which over-called BEAT/LOSE (task #500 shared rule).
    from chess_trainer import ab_stats

    return ab_stats.cross_arm_threshold(games)


def _metric(arms_out: dict, arm: str, key: str, policy: str, field: str) -> float:
    v = ((arms_out.get(arm, {}).get(key) or {}).get(policy) or {}).get(field)
    return float("nan") if v is None else float(v)


def _decide(arms_out: dict, thr: float) -> tuple[str, list[str]]:
    """The pre-registered rule. Returns (recommended arm, notes).

    The incumbent control keeps the builder default unless a higher dose beats
    it on sampled match beyond the noise band AND passes both secondary guards
    (CoT interface vs the parent; shipped-policy argmax not worse beyond
    noise). Raising the default costs real tokens, so the burden of proof sits
    with the challenger.
    """
    notes: list[str] = []
    ctl_sampled = _metric(arms_out, CONTROL, "wide_bench", "sampled", "match_score")
    ctl_argmax = _metric(arms_out, CONTROL, "wide_bench_argmax", "greedy",
                         "match_score")
    if arms_out.get(CONTROL, {}).get("cot_guard_ok") is False:
        notes.append(
            f"NOTE: the {CONTROL} control itself failed the CoT interface guard "
            "vs the parent -- read the whole sweep as a continuation-health "
            "signal, not just a dose signal")

    def gain(arm: str) -> float | None:
        v = _metric(arms_out, arm, "wide_bench", "sampled", "match_score")
        if v != v or ctl_sampled != ctl_sampled:
            return None
        return v - ctl_sampled

    def guard_ok(arm: str) -> bool:
        ok = True
        if arms_out.get(arm, {}).get("cot_guard_ok") is False:
            notes.append(f"{arm}: CoT interface guard vs the parent FAILED "
                         f"({arms_out[arm].get('cot_guard')})")
            ok = False
        a = _metric(arms_out, arm, "wide_bench_argmax", "greedy", "match_score")
        if a == a and ctl_argmax == ctl_argmax and (a - ctl_argmax) < -thr:
            notes.append(
                f"{arm}: shipped-policy (always-score argmax) match "
                f"{a - ctl_argmax:+.2f} vs {CONTROL}, worse than the "
                f"±{thr:.2f} noise band")
            ok = False
        return ok

    candidates = [a for a, _, _, _ in ARMS if a != CONTROL]
    ranked = sorted(candidates,
                    key=lambda a: (-(gain(a) if gain(a) is not None else -9e9)))
    winner, picked_notes = verdict_fallback.pick_guarded_winner(
        ranked, gain, guard_ok, thr)
    notes.extend(picked_notes)
    if winner is None:
        notes.append(
            f"dose-response is FLAT at this budget: no fraction above "
            f"{CONTROL} earns its extra tokens, so the builder default stays "
            f"at {dict((a, f) for a, _, f, _ in ARMS)[CONTROL]:.0%}")
        return CONTROL, notes
    # Task #456 corroboration guards (shared with every campaign): the win
    # must be ordered along the dose axis (a lone interior dose clearing the
    # bar is variance, not a dose response -- though a top dose that genuinely
    # LOSES is a real peaked response, so it does not veto), and any Elo
    # ladder ratings on the arms must agree on which arm is best.
    winner, corro, corro_notes = verdict_fallback.corroborate(
        winner, thr,
        axis_points=[(a, _metric(arms_out, a, "wide_bench", "sampled",
                                 "match_score"))
                     for a, _, _, _ in ARMS],
        control=CONTROL,
        ratings={a: verdict_fallback.registry_elo(
                     (arms_out.get(a) or {}).get("checkpoint_id"))
                 for a, _, _, _ in ARMS},
        label="dose")
    notes.extend(corro_notes)
    if winner is None:
        notes.append(
            f"the bench win did not survive corroboration; the builder "
            f"default stays with {CONTROL}")
        return CONTROL, notes
    notes.append(f"{winner} beats {CONTROL} on sampled match beyond the "
                 f"±{thr:.2f} noise band and clears both secondary guards")
    return winner, notes


def _write_verdict(report: dict, arms_out: dict, parent_iface: dict,
                   acct: dict, winner: str, notes: list[str]) -> str:
    games = int(os.environ["WIDE_BENCH_GAMES"])
    thr = _noise_threshold(games)
    names = [a for a, _, _, _ in ARMS]
    frac_of = {a: f for a, _, f, _ in ARMS}
    win_frac = frac_of[winner]
    changed = winner != CONTROL

    def _m(arm, key, pol, field):
        return _metric(arms_out, arm, key, pol, field)

    def _row(label, key, pol, field, fmt="{:.0%}"):
        cells = " | ".join(
            (fmt.format(_m(a, key, pol, field)) if _m(a, key, pol, field) == _m(a, key, pol, field)
             else "--") for a in names)
        return f"| {label} | {cells} |"

    def _iface_row(label, key, fmt="{:.0%}"):
        cells = []
        for a in names:
            v = (arms_out.get(a, {}).get("cot_interface") or {}).get(key)
            cells.append(fmt.format(v) if isinstance(v, (int, float)) else "--")
        pv = (parent_iface or {}).get(key)
        parent_cell = fmt.format(pv) if isinstance(pv, (int, float)) else "--"
        return f"| {label} | {parent_cell} | " + " | ".join(cells) + " |"

    def _acct(a, field, fmt="{:.1%}"):
        v = ((acct.get("arms") or {}).get(a) or {}).get(field)
        return fmt.format(v) if isinstance(v, (int, float)) else "--"

    supply = (report.get("supply") or {})
    unique = supply.get("unique_supply_rows") or 0
    header = " | ".join(f"{a} ({frac_of[a]:.0%}{'*' if a == CONTROL else ''})"
                        for a in names)
    lines = [
        "# Commentary-dose ceiling: 8% vs 16% vs 24% (task #426)",
        "",
        (f"**Recommended corpus-build default: `{win_frac:.0%}` CoT rows** "
         + ("(RAISED from 8% -- `cot_blend.DEFAULT_COT_FRACTION`)."
            if changed else
            "(UNCHANGED -- `cot_blend.DEFAULT_COT_FRACTION` stays where it was).")),
        "",
        f"- Parent: `{RESUME_FROM}` (`{PARENT_ID}`), continued from state; "
        f"{TOTAL:,}-row corpus per arm, of which the first "
        f"{STEPS_PER_ARM * BATCH:,} examples ({STEPS_PER_ARM:,} steps) were "
        f"trained -- the same exposure for every arm, and the same per-arm "
        f"budget COT_AB/COMMREP used. Rank {os.environ['LORA_RANK']}, batch "
        f"{BATCH}, identical hyperparameters, one shuffle seed ({SEED}).",
        f"- Terse pool: ONE shuffled pool of {TOTAL:,} rows "
        f"(`{TERSE_KEY}` with its own 8% blend stripped, topped up from "
        f"`{TOPUP_KEY}`), ~"
        f"{(report.get('terse_pool') or {}).get('endgame_fraction_estimated', 0):.0%}"
        " endgame; identical across arms.",
        f"- CoT rows: nested prefixes of ONE shuffled "
        f"{report.get('cot_pool', {}).get('cot_pool_rows', 0):,}-row pool drawn "
        f"from `{COT_KEY}` ({unique:,} unique rows), so cot8's rows are the "
        "first rows of cot16's, which are the first rows of cot24's -- dose is "
        "not confounded with commentary source.",
        f"- Gate per arm: {games}+{games}-game wide bench (noise band "
        f"~±{thr:.2f} on rates/match) + a {ARGMAX_GAMES}-game always-score "
        "argmax bench (the shipped policy) + the frozen-pack CoT interface run "
        "through `cot_guard` against the parent.",
        f"- `*` = control (the incumbent 8% default). Raising the default "
        "requires beating it beyond noise, not merely tying it.",
        "",
        "## Dose response: rows AND tokens",
        "",
        "A CoT row is not a terse row. At the same *row* budget a higher "
        "fraction spends a much larger share of the training tokens on "
        "commentary, and that cost is the thing a flat curve is buying nothing "
        "with.",
        "",
        f"| | {header} |",
        "|---|" + "---:|" * len(names),
        "| CoT rows | " + " | ".join(_acct(a, "cot_rows", "{:,}") for a in names) + " |",
        "| CoT row fraction | " + " | ".join(_acct(a, "row_fraction") for a in names) + " |",
        "| **CoT token share** | " + " | ".join(_acct(a, "token_share") for a in names) + " |",
        "| corpus tokens | " + " | ".join(_acct(a, "total_tokens", "{:,}") for a in names) + " |",
        "",
        f"Measured on the actual corpora ({acct.get('method')}, "
        f"{acct.get('sample_rows'):,}-row sample): a commentary row costs "
        f"{acct.get('cot_tokens_per_row')} tokens vs "
        f"{acct.get('terse_tokens_per_row')} for a terse row "
        f"(x{acct.get('cot_over_terse')}).",
        "",
        f"## Wide bench ({games}+{games} games per arm)",
        "",
        f"| metric | {header} |",
        "|---|" + "---:|" * len(names),
        _row("sampled match score", "wide_bench", "sampled", "match_score", "{:.2f}"),
        _row("sampled completion", "wide_bench", "sampled", "completion_rate"),
        _row("sampled blunder rate", "wide_bench", "sampled", "blunder_rate"),
        _row("sampled severe blunders", "wide_bench", "sampled", "severe_blunder_rate"),
        _row("greedy match score", "wide_bench", "greedy", "match_score", "{:.2f}"),
        _row("greedy completion", "wide_bench", "greedy", "completion_rate"),
        _row("greedy blunder rate", "wide_bench", "greedy", "blunder_rate"),
        _row("greedy median forfeit ply", "wide_bench", "greedy",
             "median_forfeit_ply", "{:.0f}"),
        "",
        "Move-quality numbers are survival-confounded across arms that finish "
        "different fractions of their games: read them next to completion rate "
        "and forfeit ply, not alone.",
        "",
        f"## Shipped policy: always-score argmax ({ARGMAX_GAMES} games per arm)",
        "",
        f"| metric | {header} |",
        "|---|" + "---:|" * len(names),
        _row("argmax match score", "wide_bench_argmax", "greedy", "match_score",
             "{:.2f}"),
        _row("argmax completion", "wide_bench_argmax", "greedy", "completion_rate"),
        _row("argmax blunder rate", "wide_bench_argmax", "greedy", "blunder_rate"),
        _row("argmax severe blunders", "wide_bench_argmax", "greedy",
             "severe_blunder_rate"),
        "",
        "Forfeit-free by construction (every ply plays a scored legal move), so "
        "this half is NOT survival-confounded -- it is the honest cross-arm "
        "read of how the app would actually play.",
        "",
        "## CoT interface (frozen pack; the regularizer's own health)",
        "",
        "| metric | parent | " + " | ".join(names) + " |",
        "|---|---:|" + "---:|" * len(names),
        _iface_row("greedy legal rate", "greedy_legal_rate"),
        _iface_row("greedy format ok", "greedy_format_ok_rate"),
        _iface_row("sampled legal rate (serving temp)", "sampled_legal_rate"),
        _iface_row("grounded claim rate", "grounded_claim_rate"),
        _iface_row("avg reason chars", "avg_reason_chars", "{:.0f}"),
        _iface_row("mean regret (cp)", "mean_regret_cp", "{:.0f}"),
        "",
        "| arm | cot_guard vs parent | detail |",
        "|---|---|---|",
    ]
    for a in names:
        ok = arms_out.get(a, {}).get("cot_guard_ok")
        lines.append(f"| {a} | {'PASS' if ok else 'FAIL' if ok is False else '--'} "
                     f"| {arms_out.get(a, {}).get('cot_guard')} |")
    lines += ["", "## Decision", ""]
    lines += [f"- {n}." for n in notes]
    lines += [
        "",
        "## What this changes",
        "",
        (f"- `cot_blend.DEFAULT_COT_FRACTION = {win_frac}`; the next production "
         "corpus build takes the higher dose."
         if changed else
         "- Nothing in the builder: `cot_blend.DEFAULT_COT_FRACTION` stays at "
         f"{frac_of[CONTROL]:.0%}. `COT_FRACTION=` still overrides per run."),
        ("- The fraction axis is now set by measurement: higher doses are "
         "worth their tokens."
         if changed else
         "- The fraction axis is CLOSED: at this parent and budget, more "
         "commentary rows buy nothing beyond noise, so the remaining "
         "commentary lever is SUPPLY (unlocking the big annotated classics "
         "with OCR), not fraction."),
        "",
        "## Interactions to carry forward",
        "",
        f"- **Supply.** {unique:,} unique commentary rows cover "
        f"{win_frac:.0%} of a corpus only up to "
        f"{int(unique / win_frac):,} rows. A 2M-row production build at "
        f"{win_frac:.0%} needs {int(win_frac * 2_000_000):,} rows = "
        f"x{max(1, -(-int(win_frac * 2_000_000) // max(unique, 1)))} of current "
        f"supply, i.e. repeat-fill (cap x{MAX_REPEATS}, COMMREP_VERDICT). This "
        "sweep ran entirely on UNIQUE rows, so it measures dose, not "
        "dose-under-repetition -- the OCR supply unlock is what would let a "
        "higher dose ship unique at production scale.",
        "- **Endgame composition.** CoT rows displace terse rows "
        "proportionally, so at "
        f"{frac_of[names[-1]]:.0%} the pool's ~"
        f"{(report.get('terse_pool') or {}).get('endgame_fraction_estimated', 0):.0%}"
        " endgame share falls to ~"
        f"{(report.get('terse_pool') or {}).get('endgame_fraction_estimated', 0) * (1 - frac_of[names[-1]]):.0%}"
        " of the corpus. Any future dose change moves the endgame fraction too "
        "(EGSWEEP_VERDICT owns that axis).",
        "- **Capacity pilot.** Its corpus recipe should take "
        f"{win_frac:.0%} as the blend default; if the pilot changes rank or "
        "row budget, the token-share column above is the number to hold "
        "constant when comparing.",
        "",
        "## Prior evidence this reconciles with",
        "",
        "- The original 8% adoption (COT_AB_VERDICT) was 8% vs 0% at a fixed "
        "budget: it proved the regularizer exists, not that 8% is optimal.",
        "- An earlier, smaller dose probe (160k rows, an older parent, the v3 "
        "slice) also found 16%/24% inside its noise band. This sweep repeats "
        "that question at 2.5x the budget, from the current default parent, on "
        "the largest commentary slice, and with the shipped-policy bench the "
        "older probe did not run.",
        "",
        "## Caveats",
        "",
        f"- {games}+{games} games per arm: differences inside ±{thr:.2f} are "
        "ties. This sweep is powered to catch a dose that clearly moves "
        "strength, not to split hairs between two working ones.",
        "- One parent, one budget, one epoch. A dose that is flat as a "
        "*continuation* of an already-CoT-trained parent could still differ "
        "when training from scratch -- untested here.",
        "- Fractions above 24% were not tried; the curve is only mapped over "
        "the range that current supply can fill unique at this budget.",
        "",
        "No arm is promoted to serving default by this campaign; promotion is "
        "a separate, explicit decision.",
        "",
        "(Auto-generated at campaign completion.)",
    ]
    text = "\n".join(lines) + "\n"
    verdict_tables.write(VERDICT_PATH, text)
    print(f"\n{text}")
    return (f"corpus-build CoT fraction -> {win_frac:.0%}"
            + ("" if changed else " (unchanged)"))


# --------------------------------------------------------------------------- #
# One instance only
# --------------------------------------------------------------------------- #
def _process_table() -> list[tuple[int, int, int, str]]:
    """``(pid, ppid, start_ticks, cmdline)`` for every process we can read."""
    out = []
    for entry in os.listdir("/proc"):
        if not entry.isdigit():
            continue
        pid = int(entry)
        try:
            with open(f"/proc/{pid}/cmdline", "rb") as f:
                cmd = f.read().replace(b"\0", b" ").decode(errors="replace")
            with open(f"/proc/{pid}/stat", "rb") as f:
                stat = f.read().decode(errors="replace")
        except OSError:
            continue                       # process exited while we looked
        # comm can contain spaces/parens: everything after the LAST ')'.
        tail = stat.rpartition(")")[2].split()
        if len(tail) < 20:
            continue
        out.append((pid, int(tail[1]), int(tail[19]), cmd))
    return out


def _runs_module(cmd: str, module: str) -> bool:
    """True for ``python ... -m <module>`` -- and nothing else.

    Substring matching is not good enough here: the launcher *shell* has the
    module name in its command line, and so does any ``python -c`` snippet
    that imports it. Killing either would be much worse than the duplicate
    this guard exists to prevent.
    """
    tok = cmd.split()
    if not tok or "python" not in os.path.basename(tok[0]):
        return False
    return "-m" in tok and module in tok


def stale_instances(table, me: int, my_start: int) -> list[int]:
    """PIDs of OLDER campaign processes and their trainer children, kids first.

    A workflow restart is supposed to replace this campaign, but a restart
    that fails to reap the previous process leaves two campaigns training the
    same arm: both write the same run doc and the same per-arm status file,
    both burn provider time, and both register a checkpoint for the arm. Only
    processes that started before this one are victims, so two instances
    racing at startup cannot kill each other -- the newest always wins. This
    process's own ancestors are never victims: the launcher shell is older
    than us by construction, and killing it would take the workflow's
    supervisor (and us) down with it.
    """
    parent_of = {pid: ppid for pid, ppid, _s, _c in table}
    ancestors, walk = set(), parent_of.get(me)
    while walk and walk not in ancestors:
        ancestors.add(walk)
        walk = parent_of.get(walk)
    victims = [pid for pid, _ppid, start, cmd in table
               if pid != me and pid not in ancestors and start < my_start
               and _runs_module(cmd, "chess_trainer.cotdose_run")]
    kids = [pid for pid, ppid, _start, cmd in table
            if ppid in victims and _runs_module(cmd, "chess_trainer.sft_train")]
    # The launcher shell of a stale campaign is a supervisor: kill only its
    # python child and it immediately starts another one. It has to go first,
    # and it can only ever be a shell that is NOT one of our own ancestors.
    shells: list[int] = []
    for pid, ppid, _start, _cmd in table:
        if pid in victims and ppid > 1 and ppid != me \
                and ppid not in ancestors and ppid not in shells:
            shells.append(ppid)
    # Supervisor first (no respawns), then trainers (no orphans), then the
    # campaigns themselves.
    return shells + kids + victims


def _terminate_stale_instances() -> None:
    table = _process_table()
    me = os.getpid()
    mine = [s for pid, _p, s, _c in table if pid == me]
    victims = stale_instances(table, me, mine[0] if mine else 1 << 62)
    if not victims:
        return
    print(f"Found {len(victims)} stale campaign process(es) {victims} -- a "
          f"previous launch was not reaped; terminating so only this one runs.")
    for pid in victims:
        try:
            os.kill(pid, signal.SIGTERM)
        except OSError:
            pass
    deadline = time.time() + 30
    while time.time() < deadline:
        alive = [p for p in victims if os.path.exists(f"/proc/{p}")]
        if not alive:
            return
        time.sleep(1)
    for pid in [p for p in victims if os.path.exists(f"/proc/{p}")]:
        print(f"  {pid} ignored SIGTERM; killing.")
        try:
            os.kill(pid, signal.SIGKILL)
        except OSError:
            pass


# --------------------------------------------------------------------------- #
# main
# --------------------------------------------------------------------------- #
def main() -> None:
    _terminate_stale_instances()
    if not _check_launch_allowed():
        sys.exit(0)

    cfg = Config()
    steps_per_arm = STEPS_PER_ARM
    total_steps = steps_per_arm * len(ARMS)
    print("=" * 70)
    print(f"COMMENTARY-DOSE SWEEP  arms="
          f"{[(a, f'{f:.0%}') for a, _, f, _ in ARMS]}  corpus={TOTAL:,}/arm  "
          f"exposure={steps_per_arm * BATCH:,} ex/arm ({steps_per_arm:,} steps)  "
          f"from {RESUME_FROM}  rank={cfg.lora_rank} batch={cfg.sft_batch_size} "
          f"lr={cfg.sft_learning_rate}")
    print("=" * 70)
    _update_campaign(state="in_progress", arms=[a for a, _, _, _ in ARMS],
                     control=CONTROL, total_rows=TOTAL,
                     fractions={a: f for a, _, f, _ in ARMS})

    rs = RunStatus(RUN_ID, kind="sft", phase="preflight",
                   total_steps=total_steps,
                   bench_every=int(os.environ["SFT_BENCH_EVERY"]))
    try:
        supply = _preflight_supply()
        rs.update(phase="seed_pointers", force=True)
        _seed_pointers()
        rs.update(phase="corpora", force=True)
        cot_pool = _build_cot_pool()
        pool = _build_terse_pool()
        report = _build_corpora(cot_pool, pool, supply)

        parent_entry = checkpoints.get_checkpoint(PARENT_ID)
        if not parent_entry:
            raise SystemExit(f"Parent registry entry {PARENT_ID!r} not found.")
        acct = _token_accounting(parent_entry["sampler_path"])

        # One tokenizer fetch for the whole campaign: every lane's first act
        # is to pull the base tokenizer, and cold concurrent processes would
        # otherwise race N identical downloads into one cache directory.
        train_lanes.warm_tokenizer(checkpoints.load_pointer(RESUME_FROM))

        trained = _train_arms(steps_per_arm, rs)
        arms_out: dict[str, dict] = {}
        for arm, _, frac, budget in ARMS:
            status = trained[arm]
            arms_out[arm] = {"checkpoint_id": status["checkpoint_id"],
                             "sampler_path": status["sampler_path"],
                             "cot_fraction": frac, "cot_rows": budget}

        rs.update(phase="bench", force=True)
        parent_iface = _cot_interface_bench(PARENT_ID,
                                            parent_entry["sampler_path"])

        # The wide-bench tail fans out across bench lanes (task #446): the
        # checkpoints are frozen, so up to BENCH_LANES of these run at once,
        # and anything an out-of-band pre-warm lane already finished is
        # adopted instead of replayed. BENCH_LANES=1 keeps the old serial
        # tail as the fallback when no spare lane is free.
        bench_results = bench_lanes.run_benches(_bench_jobs(arms_out), rs=rs)
        for arm, _, _, _ in ARMS:
            out = arms_out[arm]
            print(f"\nFinishing arm {arm} ({out['checkpoint_id']}) ...")
            out["wide_bench"] = bench_results[
                (out["checkpoint_id"], "wide_bench")]
            out["wide_bench_argmax"] = bench_results[
                (out["checkpoint_id"], "wide_bench_argmax")]
            out["cot_interface"] = _cot_interface_bench(
                out["checkpoint_id"], out["sampler_path"])
            guard, ok = cot_guard.cot_guard(parent_iface, out["cot_interface"])
            out["cot_guard"], out["cot_guard_ok"] = guard, ok

        thr = _noise_threshold(int(os.environ["WIDE_BENCH_GAMES"]))
        winner, notes = _decide(arms_out, thr)
        rec = _write_verdict(report, arms_out, parent_iface, acct, winner, notes)

        for arm, _, frac, budget in ARMS:
            out = arms_out[arm]
            wb = out.get("wide_bench") or {}
            share = ((acct.get("arms") or {}).get(arm) or {}).get("token_share")
            share_txt = f", token share {share:.0%}" if share is not None else ""
            # merge=True: the label + the cotdose record land in ONE locked
            # cycle. Reading metrics here and passing the hand-merged dict
            # back would race the sibling arms' bench annotations.
            checkpoints.annotate_checkpoint(
                out["checkpoint_id"], merge=True,
                label=(f"CoT-dose sweep arm {arm} ({frac:.0%} = {budget:,} CoT "
                       f"rows of {TOTAL // 1000}k{share_txt}, from "
                       f"{RESUME_FROM}) sampled match "
                       f"{((wb.get('sampled') or {}).get('match_score'))}"),
                metrics={"cotdose": {"arm": arm, "run": RUN_ID,
                                     "cot_fraction": frac,
                                     "cot_rows": budget,
                                     "token_share": share,
                                     "cot_guard": out.get("cot_guard"),
                                     "cot_guard_ok": out.get("cot_guard_ok")}},
            )

        slim = {}
        for a, o in arms_out.items():
            iface = o.get("cot_interface") or {}
            slim[a] = {k: v for k, v in o.items() if k != "cot_interface"}
            slim[a]["cot_interface"] = {k: v for k, v in iface.items()
                                        if k != "per_position"}
        # The corpus report is written at BUILD time, when a full pass over
        # the corpus was still the plan. Exposure is a training property, so
        # stamp what was actually trained -- otherwise the results doc quietly
        # contradicts the verdict about how much of each corpus was seen.
        _write_json(RESULTS_PATH, {
            "corpus_report": {**report,
                              "corpus_steps_full": _FULL_STEPS,
                              "steps_per_arm": STEPS_PER_ARM,
                              "exposure_examples_per_arm": STEPS_PER_ARM * BATCH},
            "token_accounting": acct,
            "parent_id": PARENT_ID,
            "parent_cot_interface": {k: v for k, v in (parent_iface or {}).items()
                                     if k != "per_position"},
            "control_arm": CONTROL,
            "arms": slim,
            "noise_threshold": thr,
            "recommended_arm": winner,
            "recommended_fraction": dict((a, f) for a, _, f, _ in ARMS)[winner],
            "decision_notes": notes,
        })
        _update_campaign(state="done", recommendation=rec,
                         recommended_arm=winner)
        rs.finish(note=f"cotdose complete: {rec}")
        print(f"\nCampaign complete: {rec}")
    except (Exception, SystemExit) as e:
        if not (isinstance(e, SystemExit) and e.code in (0, None)):
            rs.fail(str(e))
        raise


if __name__ == "__main__":
    main()
