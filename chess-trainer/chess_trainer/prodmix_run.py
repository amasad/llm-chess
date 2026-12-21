"""
prodmix_run.py -- production continuation with the proven ~8% CoT blend baked in
--------------------------------------------------------------------------------

Task #261. The task-#242 fixed-budget A/B (docs/research/COT_AB_VERDICT.md)
proved that swapping ~8% of terse rows for grounded reason-then-``<move>`` CoT
rows makes the TERSE engine genuinely stronger at the SAME data budget. The
shipped lineage's corpora are still pure terse; this campaign bakes the proven
blend into the next production-scale run:

* **Parent:** the ``mix_sft`` state checkpoint -- the strongest SFT lineage on
  the 50+50 wide bench (sampled match 0.49) -- continued, never restarted.
* **Corpus (fixed budget, the exact proven recipe):** ``PRODMIX_TOTAL_ROWS``
  (default 160k) = fresh terse cache-tail rows starting at whatever
  :mod:`chess_trainer.consumption_ledger` says is untrained. ``GENERAL_OFFSET_ROWS``
  (default 25,060,000, this campaign's own historical offset) is only a floor
  hint: it was "past every row consumed by all prior lineages" the day it was
  written and has been overtaken many times since, so the build resolves it
  against the ledger's high-water mark and raises it rather than trusting it.
  Rows are disjoint by the cache's append-only dedup-by-FEN construction; the
  offset is what makes that disjointness real. The LAST ~8% is swapped for the registry CoT
  slice via :mod:`chess_trainer.cot_blend` (default: the A/B-validated
  ``commentary_cot_cp15_v3``; the original gpt slice
  ``mixfrontier2_cot_gpt-5.6-luna_cp15_mp40_s20000`` stays available via
  ``COT_KEY`` for byte-reproducible rebuilds).
* **Gate:** the standard 50+50 wide bench. PASS = sampled match score at or
  above the pure-terse equivalent (the A/B's terse control arm, same budget,
  read from docs/research/cot_ab_results.json).

Phases (each resumable; campaign doc mirrors cot_ab_run):

  0. Arm-file gate / in-flight campaign resume.
  1. Seed ``prodmix_sft`` state pointer from ``mix_sft`` (registry default
     never touched).
  2. Build the blended corpus (terse tail pull/top-up + cot_blend swap).
  3. Train with SFT_RESUME=1 under the standard run doc (``prodmix_sft``).
  4. 50+50 wide bench, verdict markdown vs the pure-terse equivalent,
     milestone annotation.

Launch (arm-file guarded workflow "Prodmix SFT Run")::

    touch chess-trainer/artifacts/.arm-prodmix
    # then restart the workflow

Endgame recipe (task #392, docs/research/EGSWEEP_VERDICT.md): new campaigns
default to the proven ~30%% pre-blend endgame fraction -- a fresh Syzygy seed
lineage (``PRODMIX_EG_SEED_BASE``), FEN-deduped against every prior endgame
cache and the general slice, mirrored to object storage, mixed before the CoT
blend. Legacy campaign names (prodmix/commscale/commscale5) pin
``PRODMIX_EG_FRACTION=0`` for byte-reproducibility. When the fraction is > 0
the wide-bench gate's primary axis is GREEDY completion+match vs the baseline
(the shipped policy is greedy+rescue; a sampled-match-only guard can invert
the recommendation).

Env (all defaulted):
  PRODMIX_TOTAL_ROWS     160000     fixed row budget
  PRODMIX_EG_FRACTION    0.30       pre-blend endgame fraction (legacy names: 0)
  PRODMIX_EG_SEED_BASE   3000       fresh Syzygy cache seed lineage
  PRODMIX_EG_CHUNK_ROWS  60000      rows per endgame cache chunk (loss cap)
  PRODMIX_SHUFFLE_SEED   392        mixed-corpus shuffle seed
  COT_KEY                cot_blend.DEFAULT_COT_KEY (agreement slice since the
                         AGREE_COT verdict; commentary_cot_cp15_v9 for
                         byte-reproducible rebuilds of older corpora)
  COT_FRACTION           0.08       (cot_blend standard; capped by slice size)
  GENERAL_OFFSET_ROWS    25060000   floor hint only -- the consumption ledger's
                                    high-water mark wins if it is higher
                                    (GENERAL_OFFSET_PIN=1 to rebuild history)
  RESUME_FROM_POINTER    mix_sft
  LORA_RANK              128        must match the lineage
  PUBLIC_MIN_DEPTH       20         must match the cache key
  WIDE_BENCH_GAMES       50         final gate
  SFT_BATCH_SIZE         128
  SFT_BENCH_EVERY        500
  RUN_ID                 prodmix_sft
"""

from __future__ import annotations

import json
import os
import random
import subprocess
import sys
import time

# PRODMIX_NAME namespaces a whole campaign (arm file, checkpoint prefix,
# campaign/corpus/status/results paths, run id), so this driver is reusable
# for follow-on production continuations (e.g. the task-#279 commentary-scale
# run: PRODMIX_NAME=commscale). Default keeps the original prodmix campaign
# byte-identical.
NAME = os.environ.get("PRODMIX_NAME", "prodmix")

# The endgame-composition sweep (docs/research/EGSWEEP_VERDICT.md, task #371)
# proved greedy completion peaks at ~30% pre-blend endgame fraction; future
# corpus builds default to it. Legacy campaigns predate the recipe and must
# stay byte-reproducible, so they pin 0 unless explicitly overridden.
_LEGACY_PURE_TAIL = {"prodmix", "commscale", "commscale5"}
if NAME in _LEGACY_PURE_TAIL:
    os.environ.setdefault("PRODMIX_EG_FRACTION", "0")

_DEFAULTS = {
    "PRODMIX_EG_FRACTION":  "0.30",    # EGSWEEP-proven default (pre-blend)
    "PRODMIX_EG_SEED_BASE": "3000",    # fresh Syzygy cache seed lineage
    "PRODMIX_EG_CHUNK_ROWS": "60000",  # rows per endgame cache chunk
    "PRODMIX_SHUFFLE_SEED": "392",     # mixed-corpus shuffle (eg fraction > 0)
    "PRODMIX_TOTAL_ROWS":   "160000",
    "GENERAL_OFFSET_ROWS":  "25060000",
    "RESUME_FROM_POINTER":  "mix_sft",
    "LORA_RANK":            "128",
    "PUBLIC_MIN_DEPTH":     "20",
    "WIDE_BENCH_GAMES":     "50",
    "SFT_BATCH_SIZE":       "128",
    "SFT_EPOCHS":           "1",
    "SFT_BENCH_EVERY":      "500",
    "SFT_CHECKPOINT_EVERY": "250",
    "RUN_ID":               f"{NAME}_sft",
}
for k, v in _DEFAULTS.items():
    os.environ.setdefault(k, v)
# The orchestrator itself must NOT run under a namespace: the prefix is passed
# explicitly to the trainer subprocess.
os.environ.pop("CKPT_PREFIX", None)

ART         = "chess-trainer/artifacts"
ARM_FILE    = f"{ART}/.arm-{NAME}"
PREFIX      = f"{NAME}_"
TOTAL       = int(os.environ["PRODMIX_TOTAL_ROWS"])
GEN_OFFSET  = int(os.environ["GENERAL_OFFSET_ROWS"])
MIN_DEPTH   = int(os.environ["PUBLIC_MIN_DEPTH"])
RESUME_FROM = os.environ["RESUME_FROM_POINTER"]
BATCH       = int(os.environ["SFT_BATCH_SIZE"])
RUN_ID      = os.environ["RUN_ID"]
# Optional: a registry id whose metrics.wide_bench is the comparison baseline
# (e.g. the parent checkpoint). Empty = the A/B's pure-terse arm (original).
BASELINE_ID = os.environ.get("PRODMIX_BASELINE_ID", "").strip()

# Endgame composition (the EGSWEEP ~30% recipe; 0 = legacy pure-tail corpus).
EG_FRACTION  = float(os.environ["PRODMIX_EG_FRACTION"])
if not (0.0 <= EG_FRACTION < 0.9):
    raise SystemExit(f"PRODMIX_EG_FRACTION={EG_FRACTION} out of range [0, 0.9): "
                     "must leave room for general rows and the CoT blend.")
EG_ROWS      = int(round(EG_FRACTION * TOTAL))
EG_SEED_BASE = int(os.environ["PRODMIX_EG_SEED_BASE"])
EG_CHUNK     = int(os.environ["PRODMIX_EG_CHUNK_ROWS"])
SHUFFLE_SEED = int(os.environ["PRODMIX_SHUFFLE_SEED"])
EG_SLICE_OUT = f"{ART}/{NAME}_endgame_slice.jsonl"

CAMPAIGN_PATH = f"{ART}/{NAME}_campaign.json"
CORPUS_OUT    = f"{ART}/{NAME}_dataset.jsonl"
STATUS_PATH   = f"{ART}/{NAME}_sft_status.json"
RESULTS_PATH  = f"chess-trainer/docs/research/{NAME}_results.json"
VERDICT_PATH  = f"chess-trainer/docs/research/{NAME.upper()}_VERDICT.md"
AB_RESULTS    = "chess-trainer/docs/research/cot_ab_results.json"

from chess_trainer import checkpoints
from chess_trainer import consumption_ledger
from chess_trainer import cot_blend
from chess_trainer import dataset_registry
from chess_trainer import public_data_pipeline as general
from chess_trainer import tablebase_pipeline as endgame
from chess_trainer import verdict_tables
from chess_trainer.config import Config
from chess_trainer.data_pipeline import Example
from chess_trainer.run_status import RunStatus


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
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=2)
    os.replace(tmp, path)


def _count_rows(path: str) -> int:
    n = 0
    with open(path) as f:
        for line in f:
            if line.strip():
                n += 1
    return n


def _update_campaign(**fields) -> dict:
    doc = _read_json(CAMPAIGN_PATH) or {}
    doc.update(fields)
    doc.setdefault("started", time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))
    _write_json(CAMPAIGN_PATH, doc)
    return doc

def _claim_lane() -> bool:
    """Refuse to start when another LIVE process tree already owns this
    campaign's run (task #477: a launcher restart while the previous tree is
    still alive must not produce two writers interleaving one result)."""
    from chess_trainer import run_status

    try:
        run_status.acquire_lease(RUN_ID)
    except run_status.LeaseHeldError as e:
        print(f"REFUSING TO START: {e}")
        return False
    return True
def _check_launch_allowed() -> bool:
    campaign = _read_json(CAMPAIGN_PATH)
    if campaign and campaign.get("state") == "in_progress":
        print(f"Resuming in-flight campaign ({CAMPAIGN_PATH}); no arm file needed.")
        if not _claim_lane():
            return False
        if os.path.exists(ARM_FILE):
            os.remove(ARM_FILE)
        return True
    if not os.path.exists(ARM_FILE):
        print(
            "Disarmed launcher: refusing to start a FRESH campaign.\n"
            f"To launch intentionally:\n  touch {ARM_FILE}\n  restart this workflow."
        )
        return False
    if not _claim_lane():
        return False
    os.remove(ARM_FILE)
    print(f"Arm file found and removed: {ARM_FILE}")
    return True


# --------------------------------------------------------------------------- #
# Phase 1: seed the state pointer from the parent
# --------------------------------------------------------------------------- #
def _seed_pointer() -> str:
    src = checkpoints.load_pointer(RESUME_FROM)
    if not src:
        raise SystemExit(f"Resume source pointer {RESUME_FROM!r} not found.")
    checkpoints.require_state_checkpoint(src, RESUME_FROM)
    name = PREFIX + "sft"
    existing = checkpoints.load_pointer(name)
    if existing:
        print(f"[1/4] {name} already seeded -> {existing}")
    else:
        checkpoints.save_pointer(name, src)
        print(f"[1/4] Seeded {name} from {RESUME_FROM}: {src}")
    return src


# --------------------------------------------------------------------------- #
# Phase 2: build the blended corpus (terse tail + cot_blend standard swap)
# --------------------------------------------------------------------------- #
def _general_cache_path(need_total: int) -> str:
    source = os.environ.get("PUBLIC_DATA_URL", general.DEFAULT_PUBLIC_URL)
    cache_path, meta_path = general._cache_paths(source, MIN_DEPTH)
    key = general._cache_key(source, MIN_DEPTH)
    dataset_registry.pull(key, cache_path, meta_path)
    if not os.path.exists(cache_path):
        raise SystemExit(
            f"General cache {cache_path} missing and not recoverable from "
            f"object storage (key {key}). Refusing to rebuild blind."
        )
    rows = _count_rows(cache_path)
    if rows < GEN_OFFSET:
        raise SystemExit(
            f"General cache has {rows:,} rows < the offset ({GEN_OFFSET:,}); "
            "this is not the cache the prior runs trained from. Refusing."
        )
    if rows >= need_total:
        print(f"  general cache has {rows:,} rows (need {need_total:,}); no top-up.")
        return cache_path
    print(f"  topping up general cache {rows:,} -> {need_total:,} rows ...")
    seen: set[int] = set()
    with open(cache_path) as f:
        for line in f:
            line = line.strip()
            if line:
                try:
                    seen.add(hash(json.loads(line)["fen"]))
                except (json.JSONDecodeError, KeyError):
                    pass

    class _H:
        def __contains__(self, s: str) -> bool:
            return hash(s) in seen

        def add(self, s: str) -> None:
            seen.add(hash(s))

    added = 0
    with open(cache_path, "a") as cf:
        for ex in general._stream_examples(source, MIN_DEPTH, _H()):
            cf.write(ex.to_json() + "\n")
            added += 1
            if rows + added >= need_total:
                break
        else:
            raise SystemExit(
                f"Public DB ran dry at {rows + added:,} rows (< {need_total:,})."
            )
    total = rows + added
    with open(meta_path, "w") as mf:
        json.dump({"source": source, "min_depth": MIN_DEPTH,
                   "rows": total, "exhausted": False}, mf)
    dataset_registry.push(key, cache_path, meta_path, rows=total, exhausted=False,
                          params={"source": source, "min_depth": MIN_DEPTH})
    print(f"  top-up done: +{added:,} rows")
    return cache_path

def _piece_count(fen: str) -> int:
    return sum(c.isalpha() for c in fen.split(" ", 1)[0])


def _resolve_gen_offset() -> dict:
    """Where the terse tail may actually start, per the consumption ledger.

    ``GENERAL_OFFSET_ROWS`` is a *hint*: every one of these constants was
    correct the day it was written and rotted afterwards -- this campaign's own
    default is documented as "past every row consumed by all prior lineages",
    which stopped being true several campaigns ago. So the ledger's high-water
    mark wins, loudly, and the resolved offset is what the build (and the
    report) uses. The constant is left at its historical value on purpose:
    renumbering it is what produced the rot, and ``consumption_ledger
    reconcile`` reports the drift for every campaign at once.
    """
    global GEN_OFFSET
    GEN_OFFSET, ev = consumption_ledger.resolve_offset(
        GEN_OFFSET, rows=TOTAL - EG_ROWS, label=NAME)
    return ev


def _build_corpus(rs: RunStatus) -> dict:
    campaign = _read_json(CAMPAIGN_PATH) or {}
    report = campaign.get("corpus_report")
    if report and os.path.exists(CORPUS_OUT) and _count_rows(CORPUS_OUT) == TOTAL:
        # Resuming into training on a corpus built earlier (possibly before
        # this file was declared at all). Recover its interval from its own
        # report: without this the trainer records only a lower bound, the
        # mark never advances, and the next campaign re-reads these rows.
        consumption_ledger.declare_reused(
            CORPUS_OUT, report, rows=TOTAL - EG_ROWS, label=NAME)
        print(f"[2/4] Corpus already built ({TOTAL:,} rows); skipping.")
        return report

    offset_evidence = _resolve_gen_offset()
    print(f"[2/4] Building corpus: {TOTAL - EG_ROWS:,} fresh terse tail rows "
          f"[{GEN_OFFSET:,}, +{TOTAL - EG_ROWS:,})"
          + (f" + {EG_ROWS:,} fresh Syzygy rows ({EG_FRACTION*100:.0f}% "
             "pre-blend, EGSWEEP recipe)" if EG_ROWS else "")
          + " then the standard CoT swap ...")
    eg_lines: list[str] = []
    if EG_ROWS:
        _build_endgame_slice(rs)
        with open(EG_SLICE_OUT) as f:
            eg_lines = [ln.strip() for ln in f if ln.strip()]
        if len(eg_lines) < EG_ROWS:
            raise SystemExit(
                f"Endgame slice short: {len(eg_lines):,} < {EG_ROWS:,}.")
        eg_lines = eg_lines[:EG_ROWS]

    n_general = TOTAL - EG_ROWS
    cache_path = _general_cache_path(GEN_OFFSET + n_general)
    resample = EG_ROWS > 0 and general._realistic_counters_enabled(None)
    terse: list[str] = []
    with open(cache_path) as f:
        i = 0
        for line in f:
            line = line.strip()
            if not line:
                continue
            if i >= GEN_OFFSET + n_general:
                break
            if i >= GEN_OFFSET:
                if resample:
                    obj = json.loads(line)
                    line = general.realistic_counter_example(
                        Example(**obj)).to_json()
                terse.append(line)
            i += 1
    if len(terse) < n_general:
        raise SystemExit(f"Terse tail came up short: {len(terse):,} < "
                         f"{n_general:,}.")

    # Declare what training on this corpus will consume, before the blend adds
    # its own set-lane declaration. Declaring costs nothing if the run never
    # happens -- only a *completed* trainer promotes it into the ledger.
    consumption_ledger.declare(
        CORPUS_OUT,
        intervals=[{"lane": offset_evidence["lane"],
                    "start": GEN_OFFSET, "rows": n_general}],
        note=f"{NAME} terse tail; {offset_evidence['rule']}")

    rows = terse + eg_lines
    if EG_ROWS:
        random.Random(SHUFFLE_SEED).shuffle(rows)
    tmp = CORPUS_OUT + ".tmp"
    with open(tmp, "w") as f:
        f.write("\n".join(rows) + "\n")
    os.replace(tmp, CORPUS_OUT)

    # The standard fixed-budget swap + shuffle (hard-fails rather than silently
    # producing a pure-terse corpus).
    cot_report = cot_blend.blend_cot_slice(
        CORPUS_OUT, slice_out=f"{ART}/{NAME}_cot_slice.jsonl", shuffle_seed=0
    )
    if cot_report.get("opted_out"):
        raise SystemExit(f"{NAME} is a CoT-blend production run; COT_FRACTION=0 "
                         "makes no sense here.")

    post_blend_eg = round(EG_FRACTION * (1 - cot_report["cot_fraction"]), 4)
    report = {
        "total_rows": TOTAL,
        "general_rows": n_general,
        "endgame_rows": EG_ROWS,
        "endgame_fraction": EG_FRACTION,
        "post_blend_endgame_fraction": post_blend_eg,
        "endgame_slice_key": _eg_slice_key() if EG_ROWS else None,
        "shuffle_seed": SHUFFLE_SEED if EG_ROWS else None,
        "realistic_counters": resample,
        "general_offset": GEN_OFFSET,
        "general_offset_evidence": offset_evidence,
        "cot": cot_report,
        "fresh_rows": cot_report.get("slice_fresh_rows", 0) + n_general + EG_ROWS,
        "repeated_rows": cot_report.get("slice_repeated_rows", 0)
        + offset_evidence.get("declared_repeat_rows", 0),
        "steps": (TOTAL + BATCH - 1) // BATCH,
        "disjointness": (
            "general = cache tail rows [offset, offset+general_rows) of the "
            "append-only dedup-by-FEN general cache; the offset must be past "
            "every prior lineage's consumption"
            + ("; endgame = fresh seed-lineage Syzygy rows FEN-deduped "
               "against every prior endgame_seed* cache and all <=5-piece "
               "general FENs in [0, offset+total)" if EG_ROWS else "")
        ),
    }
    if EG_ROWS:
        meta_path = CORPUS_OUT.replace(".jsonl", ".meta.json")
        with open(meta_path, "w") as f:
            json.dump({"rows": TOTAL, "params": report}, f, indent=2)
        dataset_registry.push(f"{NAME}_dataset_s{TOTAL}", CORPUS_OUT, meta_path,
                              rows=TOTAL, exhausted=False, params=report)
    _update_campaign(corpus_report=report)
    return report


# --------------------------------------------------------------------------- #
# Phase 3: train (standard campaign env contract)
# --------------------------------------------------------------------------- #
def _train(steps: int, rs: RunStatus) -> dict:
    status = _read_json(STATUS_PATH)
    if status and status.get("done") and status.get("checkpoint_id"):
        print(f"[3/4] Already trained (ckpt {status['checkpoint_id']}); skipping.")
        return status
    print(f"[3/4] Training ({steps:,} steps, batch {BATCH}, prefix {PREFIX}) ...")
    env = dict(os.environ)
    env.update({
        "CKPT_PREFIX":      PREFIX,
        "SFT_DATASET_PATH": CORPUS_OUT,
        "SFT_STATUS_PATH":  STATUS_PATH,
        "RUN_ID":           RUN_ID,
        "RUN_TOTAL_STEPS":  str(steps),
        "RUN_STEP_OFFSET":  "0",
        "RUN_FINISH":       "0",
        "SFT_RESUME":       "1",  # continue the seeded state pointer
        # Blend campaigns register dual-format checkpoints automatically:
        # sft_train forwards this to register_checkpoint(modes=...), so the
        # explain picker sees the new checkpoint with no backfill.
        "SFT_MODES":        "terse,cot",
    })
    env.pop("DATASET_PATH", None)
    rs.update(phase="train", force=True)
    proc = subprocess.run(
        [sys.executable, "-u", "-m", "chess_trainer.sft_train"], env=env
    )
    if proc.returncode != 0:
        raise SystemExit(f"trainer exited with {proc.returncode}")
    status = _read_json(STATUS_PATH)
    if not (status and status.get("done") and status.get("checkpoint_id")
            and status.get("sampler_path")):
        raise SystemExit(
            f"trainer returned 0 but {STATUS_PATH} is not marked done with a "
            "checkpoint; refusing to guess."
        )
    return status


# --------------------------------------------------------------------------- #
# Phase 4: wide bench + verdict vs the pure-terse equivalent
# --------------------------------------------------------------------------- #
def _run_wide_bench(ckpt_id: str, sampler_path: str) -> dict | None:
    games = int(os.environ["WIDE_BENCH_GAMES"])
    entry = checkpoints.get_checkpoint(ckpt_id) or {}
    existing = (entry.get("metrics") or {}).get("wide_bench")
    if existing and existing.get("games", 0) >= games:
        print(f"  wide bench already annotated on {ckpt_id}; skipping.")
        return existing
    env = dict(os.environ)
    env.pop("CKPT_PREFIX", None)
    env.update({
        "WIDE_BENCH_SAMPLER": sampler_path,
        "WIDE_BENCH_CHECKPOINT_ID": ckpt_id,
        "WIDE_BENCH_GAMES": str(games),
        "RUN_ID": f"widebench_{ckpt_id}",
    })
    proc = subprocess.run(
        [sys.executable, "-u", "-m", "chess_trainer.wide_bench"], env=env
    )
    if proc.returncode != 0:
        raise SystemExit(f"wide_bench for {ckpt_id} exited with {proc.returncode}")
    entry = checkpoints.get_checkpoint(ckpt_id) or {}
    return (entry.get("metrics") or {}).get("wide_bench")


def _terse_equivalent() -> tuple[str, dict] | tuple[None, None]:
    """The comparison baseline: PRODMIX_BASELINE_ID's own 50+50 wide bench
    when set (e.g. the parent checkpoint), else the A/B's pure-terse arm."""
    if BASELINE_ID:
        entry = checkpoints.get_checkpoint(BASELINE_ID) or {}
        wb = (entry.get("metrics") or {}).get("wide_bench")
        if not wb:
            raise SystemExit(
                f"PRODMIX_BASELINE_ID={BASELINE_ID} has no metrics.wide_bench")
        return BASELINE_ID, wb
    ab = _read_json(AB_RESULTS) or {}
    arm = (ab.get("arms") or {}).get("terse") or {}
    wb = arm.get("wide_bench")
    if wb:
        return arm.get("checkpoint_id", "abt"), wb
    return None, None


def _g(d, *ks):
    for k in ks:
        d = (d or {}).get(k, {})
    return d if isinstance(d, (int, float)) else float("nan")


def _write_verdict(report: dict, ckpt_id: str, wb: dict,
                   terse_id: str | None, terse_wb: dict | None) -> str:
    games = int(os.environ["WIDE_BENCH_GAMES"])
    sam = _g(wb, "sampled", "match_score")
    t_sam = _g(terse_wb, "sampled", "match_score")
    if EG_ROWS:
        # Endgame-recipe builds: the shipped policy is greedy+rescue argmax,
        # so GREEDY completion/match is the primary axis (EGSWEEP_VERDICT.md;
        # a sampled-match guard alone can invert the recommendation).
        g_cmp = _g(wb, "greedy", "completion_rate")
        t_cmp = _g(terse_wb, "greedy", "completion_rate")
        g_m = _g(wb, "greedy", "match_score")
        t_m = _g(terse_wb, "greedy", "match_score")
        ok = (terse_wb is None) or (
            g_cmp == g_cmp and g_cmp >= t_cmp and g_m == g_m and g_m >= t_m)
        rec = (
            f"PASS -- greedy completion {g_cmp:.0%} >= baseline {t_cmp:.0%} "
            f"and greedy match {g_m:.2f} >= {t_m:.2f} (primary axis under the "
            f"shipped greedy+rescue policy); sampled match {sam:.2f} vs "
            f"{t_sam:.2f} is a watch-item, not a gate."
            if ok else
            f"REGRESSION -- greedy completion {g_cmp:.0%} vs baseline "
            f"{t_cmp:.0%}, greedy match {g_m:.2f} vs {t_m:.2f}: the endgame "
            "recipe did not hold on the primary axis; investigate before "
            "adopting this checkpoint."
        )
    else:
        # Task #394 rule (see chess_trainer.verdict_fallback): single-arm gate --
        # PASS requires the blend arm to hold the primary metric vs the pure-terse
        # control; on failure the verdict keeps the status quo (investigate, do
        # not adopt). No fallback arm exists to walk to.
        ok = (terse_wb is None) or (sam == sam and sam >= t_sam)
        rec = (
            f"PASS -- production blend checkpoint wide-benches sampled match "
            f"{sam:.2f} >= pure-terse equivalent {t_sam:.2f}; the ~8% CoT blend is "
            "baked into the production lineage."
            if ok else
            f"REGRESSION -- sampled match {sam:.2f} < pure-terse equivalent "
            f"{t_sam:.2f}; investigate before adopting this checkpoint."
        )

    def _row(name, *ks, fmt="{:.0%}"):
        cells = []
        for w in (terse_wb, wb):
            v = _g(w, *ks)
            try:
                cells.append(fmt.format(v))
            except (ValueError, TypeError):
                cells.append("n/a")
        return f"| {name} | {cells[0]} | {cells[1]} |"

    cot = report.get("cot") or {}
    eg_line = (
        f"- Endgame recipe: {report.get('endgame_rows', 0):,} fresh Syzygy rows "
        f"({(report.get('endgame_fraction') or 0)*100:.0f}% pre-blend, "
        f"{(report.get('post_blend_endgame_fraction') or 0)*100:.1f}% "
        f"post-blend; slice `{report.get('endgame_slice_key')}`) -- the "
        "EGSWEEP-proven ~30% default (docs/research/EGSWEEP_VERDICT.md)."
    ) if report.get("endgame_rows") else None
    lines = [
        f"# {NAME.capitalize()} verdict (production continuation with the ~8% CoT blend"
        + (" + ~30% endgame recipe)" if report.get("endgame_rows") else ")"),
        "",
        f"- Parent: `{RESUME_FROM}`; budget {report['total_rows']:,} fresh rows, "
        f"1 epoch, rank {os.environ['LORA_RANK']}, batch {BATCH}.",
        *([eg_line] if eg_line else []),
        f"- Blend: {cot.get('cot_rows', 0):,} CoT rows "
        f"({(cot.get('cot_fraction') or 0)*100:.1f}%) from `{cot.get('cot_key')}` "
        "(the cot_blend standard).",
        f"- Checkpoint: `{ckpt_id}`; gate: {games}+{games}-game wide bench vs the "
        f"pure-terse equivalent (`{terse_id}`, same budget/lineage depth-1).",
        "",
        f"## Verdict: **{rec}**",
        "",
        f"| metric | baseline | {NAME} |",
        "|---|---:|---:|",
        _row("greedy completion", "greedy", "completion_rate"),
        _row("greedy match score", "greedy", "match_score", fmt="{:.2f}"),
        _row("sampled completion", "sampled", "completion_rate"),
        _row("sampled match score", "sampled", "match_score", fmt="{:.2f}"),
        _row("sampled blunder rate", "sampled", "blunder_rate"),
        _row("sampled severe blunders", "sampled", "severe_blunder_rate"),
        "",
        "Corpus-build standard: `chess_trainer/cot_blend.py` (default ~8% CoT, "
        "explicit COT_FRACTION=0 to opt out) -- wired into `scale_run.py` so "
        "future lanes cannot silently regress to pure terse.",
        "",
        "(Auto-generated at campaign completion.)",
    ]
    text = "\n".join(lines) + "\n"
    verdict_tables.write(VERDICT_PATH, text)
    print(f"\n{text}")
    return rec


# --------------------------------------------------------------------------- #
# main
# --------------------------------------------------------------------------- #
def main() -> None:
    if not _check_launch_allowed():
        sys.exit(0)

    cfg = Config()
    print("=" * 70)
    print(f"{NAME.upper()}  budget={TOTAL:,} rows  parent={RESUME_FROM}  "
          f"rank={cfg.lora_rank} batch={cfg.sft_batch_size} "
          f"lr={cfg.sft_learning_rate}")
    print("=" * 70)
    _update_campaign(state="in_progress")

    steps = (TOTAL + BATCH - 1) // BATCH
    rs = RunStatus(RUN_ID, kind="sft", phase="seed_pointer",
                   total_steps=steps,
                   bench_every=int(os.environ["SFT_BENCH_EVERY"]))
    try:
        _seed_pointer()
        rs.update(phase="corpus", force=True)
        report = _build_corpus(rs)

        status = _train(steps, rs)
        ckpt_id = status["checkpoint_id"]
        sampler_path = status["sampler_path"]

        print(f"\n[4/4] Wide bench ({ckpt_id}) ...")
        rs.update(phase="wide_bench", force=True)
        wb = _run_wide_bench(ckpt_id, sampler_path)
        if not wb:
            raise SystemExit("wide bench left no annotation.")

        terse_id, terse_wb = _terse_equivalent()
        rec = _write_verdict(report, ckpt_id, wb, terse_id, terse_wb)

        cot = report.get("cot") or {}
        checkpoints.annotate_checkpoint(
            ckpt_id,
            label=(f"{NAME.capitalize()} ({report['total_rows']//1000}k rows, "
                   f"{(report.get('endgame_fraction') or 0)*100:.0f}% endgame, "
                   f"{(cot.get('cot_fraction') or 0)*100:.0f}% CoT blend, from "
                   f"{RESUME_FROM}, rank-{cfg.lora_rank}) wide sampled match "
                   f"{(wb.get('sampled') or {}).get('match_score')}"),
            metrics={"prodmix": {"corpus_report": report}},
        )

        _write_json(RESULTS_PATH, {
            "corpus_report": report,
            "checkpoint_id": ckpt_id,
            "wide_bench": wb,
            "terse_equivalent": {"checkpoint_id": terse_id, "wide_bench": terse_wb},
            "verdict": rec,
            "verdict_path": VERDICT_PATH,
        })
        _update_campaign(state="done", verdict=rec, checkpoint_id=ckpt_id)
        rs.finish(note=rec)
        print(f"\n{NAME.upper()}_COMPLETE  results -> {RESULTS_PATH}")
    except BaseException as e:
        rs.fail(error=f"{type(e).__name__}: {e}")
        raise


def _prior_endgame_keys() -> list[str]:
    """Every prior endgame cache lineage in the git-tracked dataset registry,
    excluding our own seed lineage (>= EG_SEED_BASE)."""
    keys = []
    for entry in dataset_registry.list_datasets():
        key = entry.get("key") or ""
        if not key.startswith("endgame_seed"):
            continue
        try:
            seed = int(key[len("endgame_seed"):].split("_")[0])
        except ValueError:
            continue
        if seed < EG_SEED_BASE or seed >= EG_SEED_BASE + 1000:
            keys.append(key)
    return sorted(keys)

def _eg_slice_key() -> str:
    return f"{NAME}_endgame_slice_seed{EG_SEED_BASE}_s{EG_ROWS}"

def _build_endgame_slice(rs: RunStatus) -> dict:
    """Fresh, provably-disjoint Syzygy slice (egsweep_run pattern): a NEW seed
    lineage, FEN-deduped against every prior endgame cache AND every <=5-piece
    FEN in general rows [0, offset+TOTAL); chunked caches cap restart loss."""
    meta_path = EG_SLICE_OUT.replace(".jsonl", ".meta.json")
    existing = _read_json(meta_path)
    if (existing and existing.get("rows") == EG_ROWS
            and os.path.exists(EG_SLICE_OUT)
            and _count_rows(EG_SLICE_OUT) == EG_ROWS):
        dataset_registry.ensure_pushed(_eg_slice_key(), EG_SLICE_OUT, meta_path,
                                       params=existing.get("params") or {})
        print(f"  endgame slice already built ({EG_ROWS:,} rows); skipping.")
        return existing
    if dataset_registry.pull(_eg_slice_key(), EG_SLICE_OUT, meta_path):
        got = _count_rows(EG_SLICE_OUT)
        if got == EG_ROWS:
            print(f"  endgame slice pulled from object storage ({got:,} rows).")
            return _read_json(meta_path) or {"rows": got}
        print(f"  pulled slice has {got:,} rows != {EG_ROWS:,}; rebuilding.")

    print(f"  building fresh Syzygy slice: {EG_ROWS:,} rows, seed lineage "
          f"{EG_SEED_BASE}+, deduped against every prior endgame cache and "
          "the general cache's <=5-piece FENs ...")
    t0 = time.time()

    excl: set[str] = set()
    prior_keys = _prior_endgame_keys()
    for key in prior_keys:
        cache_path = os.path.join(endgame._cache_dir(), key + ".jsonl")
        mp = os.path.join(endgame._cache_dir(), key + ".meta.json")
        if not os.path.exists(cache_path):
            dataset_registry.pull(key, cache_path, mp)
        if not os.path.exists(cache_path):
            raise SystemExit(
                f"Prior endgame cache {key} not recoverable from object "
                "storage; cannot prove the new slice disjoint. Refusing.")
        with open(cache_path) as f:
            for line in f:
                line = line.strip()
                if line:
                    excl.add(json.loads(line)["fen"])
    n_prior = len(excl)
    print(f"  prior endgame FENs excluded: {n_prior:,} "
          f"(from {len(prior_keys)} caches)")

    need_total = GEN_OFFSET + TOTAL
    cache_path = _general_cache_path(need_total)
    n_small = 0
    with open(cache_path) as f:
        for i, line in enumerate(f):
            if i >= need_total:
                break
            line = line.strip()
            if not line:
                continue
            fen = json.loads(line)["fen"]
            if _piece_count(fen) <= 5:
                if fen not in excl:
                    n_small += 1
                excl.add(fen)
    print(f"  <=5-piece general FENs excluded: {n_small:,} "
          f"(scan of {need_total:,} rows, {time.time()-t0:.0f}s)")
    rs.update(phase="endgame_slice", force=True,
              metrics={"excluded_fens": len(excl)})

    syzygy_path = os.environ.get("SYZYGY_PATH", endgame.DEFAULT_SYZYGY_PATH)
    endgame.ensure_tablebases(syzygy_path)
    accepted = 0
    chunk_seeds: list[int] = []
    tmp = EG_SLICE_OUT + ".tmp"
    with open(tmp, "w") as out:
        seed_i = EG_SEED_BASE
        while accepted < EG_ROWS:
            if seed_i >= EG_SEED_BASE + 200:
                raise SystemExit(
                    f"Endgame generation exhausted at {accepted:,}/{EG_ROWS:,} "
                    "rows after 200 chunk seeds; refusing a short slice.")
            want = min(EG_CHUNK, EG_ROWS - accepted)
            got = 0
            for ex in endgame.generate_examples(
                num_positions=want, syzygy_path=syzygy_path, seed=seed_i,
                seen_fens=excl,
            ):
                out.write(ex.to_json() + "\n")
                got += 1
            accepted += got
            chunk_seeds.append(seed_i)
            print(f"  chunk seed {seed_i}: +{got:,} rows "
                  f"({accepted:,}/{EG_ROWS:,} total, "
                  f"{(time.time()-t0)/60:.0f} min)", flush=True)
            rs.update(phase="endgame_slice", force=True,
                      metrics={"endgame_rows": accepted})
            seed_i += 1
    os.replace(tmp, EG_SLICE_OUT)

    params = {
        "seed_base": EG_SEED_BASE, "chunk_seeds": chunk_seeds,
        "chunk_rows": EG_CHUNK, "win_bias": 0.75,
        "excluded_prior_endgame_fens": n_prior,
        "excluded_small_general_fens": n_small,
        "general_scan_rows": need_total,
        "prior_endgame_keys": prior_keys,
    }
    meta = {"rows": EG_ROWS, "params": params,
            "gen_hours": round((time.time() - t0) / 3600, 2)}
    with open(meta_path, "w") as f:
        json.dump(meta, f, indent=2)
    dataset_registry.push(_eg_slice_key(), EG_SLICE_OUT, meta_path,
                          rows=EG_ROWS, exhausted=False, params=params)
    print(f"  slice done: {EG_ROWS:,} rows in {meta['gen_hours']:.1f} h "
          f"(seeds {chunk_seeds[0]}..{chunk_seeds[-1]}) -> {EG_SLICE_OUT}")
    return meta


if __name__ == "__main__":
    main()
