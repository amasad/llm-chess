"""
phasespec_run.py -- phase specialists + a serving router vs one generalist
===========================================================================

Task #441. Every composition sweep we have run keeps hitting the same wall:
one model spends one budget of capacity across openings, middlegames and
endgames. The endgame-fraction sweep peaked around 30% and then a production
endgame-heavy mix *regressed* against its endgame-rich parent -- the signature
of a capacity trade, not of bad data. We have answered that by sweeping
fractions again and again.

Specialists dodge the trade: train three continuations on phase-restricted
pools and pick the checkpoint per position at serving time. This campaign runs
the controlled version of that idea.

Design
------
* **Parent:** the production champion (registry default ``commscale5_sft``),
  continued from its *state* checkpoint -- all four arms warm-start from the
  same weights and optimizer state.
* **Arms** (``B`` = ``PHASESPEC_ARM_ROWS``, default 250k):

  - ``op``  -- B rows, opening positions only
  - ``mg``  -- B rows, middlegame positions only
  - ``eg``  -- B rows, endgame positions only
  - ``gen`` -- **3B rows: the union of the three pools**, shuffled

  ``gen`` is the whole experiment. Three specialists trained on 3B rows total
  must be compared against a generalist trained on the *combined* budget, not
  against the current default -- otherwise any win is just more data. Same
  parent, same recipe, same shuffle seed, same ~8% CoT blend, 1 epoch each.
* **Pools:** one deterministic phase rule (:mod:`chess_trainer.game_phase`,
  the same function the serving router calls) applied to a fresh tail of the
  general Lichess-eval cache. All three pools come from that one source --
  *not* Syzygy for the endgame arm -- so the arms differ only in phase, not in
  provenance.
* **Router:** ``phase_router`` picks the specialist per position with ``gen``
  as the fallback, behind a flag. Benched and laddered as a policy against
  ``gen`` playing alone.
* **Measurement:** wide bench per arm + per-phase bench splits for every arm
  (did each specialist beat the generalist *inside its own phase*?), a router
  bench, two Elo ladders (router vs generalist), and a handoff check -- do
  blunders cluster within a couple of plies of a phase switch, and does the
  generalist (which switches nothing) show the same pattern?
* **Verdict:** ``docs/research/PHASE_ROUTER_VERDICT.md``. BEAT -> adopt routing
  and spec a wider specialist set. MATCH -> the capacity trade is not what
  limits us. LOSE -> one model is the right shape and the lane closes. No arm
  is promoted and the router does NOT ship on by default.

A caveat that belongs in every reading of the result
----------------------------------------------------
The Lichess eval corpus stores positions, not games: it has no true ply.
``public_data_pipeline.resample_counters`` invents plausible move counters
(deterministically per FEN), and the phase rule reads ply off those counters.
So the ply half of a training row's label is a *resampled* counter -- while at
serving the router reads the real one. Material (men and non-pawn material) is
ground truth on both sides. The endgame pool is therefore the most trustworthy
of the three, and a null result on the opening arm is partly a statement about
counter resampling. This is written into the verdict, not hidden in a comment.

Launch (arm-file guarded workflow "Phase Router Run")::

    touch chess-trainer/artifacts/.arm-phasespec
    # then restart the workflow

Once in flight (campaign doc says in_progress) a restart resumes WITHOUT the
arm file; only a fresh campaign requires arming.

Env (all defaulted):
  PHASESPEC_ARM_ROWS      250000    rows per specialist (generalist gets 3x)
  PHASESPEC_MAX_SCAN_ROWS 12000000  cap on the cache scan that fills the pools
                                    (openings are the rare phase -- measured at
                                    ~3.4% of the corpus, so ~7.3M rows must be
                                    read to fill a 250k opening pool)
  GENERAL_OFFSET_ROWS     41320000  cache rows consumed by all prior lineages
  PHASESPEC_STOP_AFTER    ""        pools|corpora|train|bench -- stop cleanly
  PHASESPEC_CKPT_EVERY    150       durable-resume cadence inside each arm
  PHASESPEC_TRAIN_ATTEMPTS 8        resumable trainer deaths tolerated per arm
  RESUME_FROM_POINTER     commscale5_sft          parent state pointer
  PARENT_ID               commscale5_sft-3e25da17 registry baseline entry
  COT_KEY                 commentary_cot_cp15_v5  production blend slice
  LORA_RANK               128       must match the lineage
  PUBLIC_MIN_DEPTH        20        must match the cache key
  WIDE_BENCH_GAMES        40        per-arm gate
  ELO_GAMES               30        games per ladder rung
  SFT_BATCH_SIZE          128
  RUN_ID                  phasespec
"""

from __future__ import annotations

import json
import os
import random
import subprocess
import sys
import time

_DEFAULTS = {
    "PHASESPEC_ARM_ROWS":     "250000",
    "PHASESPEC_MAX_SCAN_ROWS": "12000000",
    "GENERAL_OFFSET_ROWS":    "41320000",
    "PHASESPEC_STOP_AFTER":   "",
    "PHASESPEC_CKPT_EVERY":   "150",
    "PHASESPEC_TRAIN_ATTEMPTS": "8",
    "RESUME_FROM_POINTER":    "commscale5_sft",
    "PARENT_ID":              "commscale5_sft-3e25da17",
    "COT_KEY":                "commentary_cot_cp15_v5",
    "LORA_RANK":              "128",
    "PUBLIC_MIN_DEPTH":       "20",
    "WIDE_BENCH_GAMES":       "40",
    "ELO_GAMES":              "30",
    "SFT_BATCH_SIZE":         "128",
    "SFT_EPOCHS":             "1",
    "SFT_BENCH_EVERY":        "1000",
    "SFT_CHECKPOINT_EVERY":   "250",
    "RUN_ID":                 "phasespec",
}
for k, v in _DEFAULTS.items():
    os.environ.setdefault(k, v)
# The orchestrator itself must NOT run under a namespace: per-arm prefixes are
# passed explicitly to the trainer subprocesses.
os.environ.pop("CKPT_PREFIX", None)

ART         = "chess-trainer/artifacts"
ARM_FILE    = f"{ART}/.arm-phasespec"
ARM_ROWS    = int(os.environ["PHASESPEC_ARM_ROWS"])
MAX_SCAN    = int(os.environ["PHASESPEC_MAX_SCAN_ROWS"])
GEN_OFFSET  = int(os.environ["GENERAL_OFFSET_ROWS"])
MIN_DEPTH   = int(os.environ["PUBLIC_MIN_DEPTH"])
RESUME_FROM = os.environ["RESUME_FROM_POINTER"]
PARENT_ID   = os.environ["PARENT_ID"]
BATCH       = int(os.environ["SFT_BATCH_SIZE"])
RUN_ID      = os.environ["RUN_ID"]
STOP_AFTER  = os.environ["PHASESPEC_STOP_AFTER"].strip().lower()
SHUFFLE_SEED = 441  # one seed for every arm: identical schedule geometry

from chess_trainer import consumption_ledger
from chess_trainer import checkpoints
from chess_trainer import cot_blend
from chess_trainer import dataset_registry
from chess_trainer import game_phase
from chess_trainer import phase_report
from chess_trainer import public_data_pipeline as general
from chess_trainer import sft_train
from chess_trainer import verdict_tables
from chess_trainer.config import Config
from chess_trainer.data_pipeline import Example
from chess_trainer.run_status import RunStatus
from chess_trainer.pointer_file import write_json_atomic

# (arm, ckpt prefix, phase or None for the generalist, rows, corpus path)
SPECIALISTS = [
    ("op", "phop_", "opening"),
    ("mg", "phmg_", "middlegame"),
    ("eg", "pheg_", "endgame"),
]
GEN_ARM = ("gen", "phgn_", None)
ARMS = [
    (a, p, ph, ARM_ROWS if ph else ARM_ROWS * len(SPECIALISTS),
     f"{ART}/phasespec_{a}_dataset.jsonl")
    for a, p, ph in [*SPECIALISTS, GEN_ARM]
]
ARM_BY_NAME = {a: (a, p, ph, n, c) for a, p, ph, n, c in ARMS}
GEN_ROWS = ARM_ROWS * len(SPECIALISTS)

CAMPAIGN_PATH = f"{ART}/phasespec_campaign.json"
POOL_PATH     = {ph: f"{ART}/phasespec_pool_{ph}.jsonl" for _, _, ph in SPECIALISTS}
RESULTS_PATH  = "chess-trainer/docs/research/phase_router_results.json"
VERDICT_PATH  = "chess-trainer/docs/research/PHASE_ROUTER_VERDICT.md"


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
        json.dump(obj, f, indent=2, allow_nan=False)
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


def _stop_here(stage: str) -> bool:
    """Honour PHASESPEC_STOP_AFTER: exit cleanly with the campaign still
    in_progress, so a later restart resumes without re-arming. Used to overlap
    the multi-GB cache pull and the pool scan with the rest of the work."""
    if STOP_AFTER and STOP_AFTER == stage:
        print(f"\nPHASESPEC_STOP_AFTER={stage}: stopping cleanly after this "
              "stage. The campaign stays in_progress -- restart the workflow "
              "(no arm file needed) to continue.")
        return True
    return False


# --------------------------------------------------------------------------- #
# Phase 1: seed every arm's state pointer from the shared parent
# --------------------------------------------------------------------------- #
def _seed_pointers() -> str:
    src = checkpoints.load_pointer(RESUME_FROM)
    if not src:
        raise SystemExit(f"Resume source pointer {RESUME_FROM!r} not found.")
    checkpoints.require_state_checkpoint(src, RESUME_FROM)
    for arm, prefix, _, _, _ in ARMS:
        name = prefix + "sft"
        existing = checkpoints.load_pointer(name)
        if existing:
            print(f"[1/6] {name} already seeded -> {existing}")
            continue
        checkpoints.save_pointer(name, src)
        print(f"[1/6] Seeded {name} ({arm}) from {RESUME_FROM}: {src}")
    return src


# --------------------------------------------------------------------------- #
# Phase 2: phase-labelled pools from one general cache tail
# --------------------------------------------------------------------------- #
def _general_cache_path() -> str:
    source = os.environ.get("PUBLIC_DATA_URL", general.DEFAULT_PUBLIC_URL)
    cache_path, meta_path = general._cache_paths(source, MIN_DEPTH)
    key = general._cache_key(source, MIN_DEPTH)
    dataset_registry.pull(key, cache_path, meta_path)
    if not os.path.exists(cache_path):
        raise SystemExit(
            f"General cache {cache_path} missing and not recoverable from "
            f"object storage (key {key}). Refusing to rebuild blind."
        )
    return cache_path


def _pool_key(phase: str) -> str:
    return f"phasespec_pool_{phase}_o{GEN_OFFSET}_s{ARM_ROWS}"


def _pools_ready() -> bool:
    return all(os.path.exists(POOL_PATH[ph]) and _count_rows(POOL_PATH[ph]) == ARM_ROWS
               for _, _, ph in SPECIALISTS)


def _declare_scan(report: dict | None) -> None:
    """Declare the general-cache scan a pool report records, on every exit.

    This campaign's consumption is the whole *scan*, not the pool rows it kept:
    the phase filter reads a block of the general cache and discards most of
    it, and a discarded row is spent either way. The scan length is only known
    once the pools exist, so every path that leaves the pool phase with pools
    already in hand -- built, restored from object storage, or reused -- has to
    declare it. A resume exit that declares nothing is how a freshness gate
    stops working: training completes, the trainer has only a lower bound to
    record, and the mark never moves.
    """
    rows = (report or {}).get("scanned_rows")
    if rows:
        consumption_ledger.declare_general(
            [c for _, _, _, _, c in ARMS],
            report.get("general_offset", GEN_OFFSET), rows,
            note="phasespec_run phase-filtered scan of the general tail")


def _build_pools(rs: RunStatus) -> dict:
    campaign = _read_json(CAMPAIGN_PATH) or {}
    report = campaign.get("pool_report")

    # The ledger, not this module's historical constant, decides where the
    # fresh terse tail starts: GENERAL_OFFSET_ROWS was correct the day it
    # was written and every later run moved the mark past it. A resumed run
    # keeps the offset its existing pools were scanned from.
    global GEN_OFFSET
    if isinstance(report.get("general_offset") if report else None, int):
        GEN_OFFSET = report["general_offset"]
    else:
        GEN_OFFSET = consumption_ledger.campaign_offset(
            GEN_OFFSET, rows=0, label='phasespec_run')
    _declare_scan(report)
    if report and _pools_ready():
        print(f"[2/6] Phase pools already built ({ARM_ROWS:,} rows each); skipping.")
        return report

    # Try object storage first -- a rebuilt workspace should not redo a
    # multi-million-row scan.
    pulled = 0
    for _, _, ph in SPECIALISTS:
        meta_path = POOL_PATH[ph].replace(".jsonl", ".meta.json")
        if os.path.exists(POOL_PATH[ph]) and _count_rows(POOL_PATH[ph]) == ARM_ROWS:
            pulled += 1
            continue
        if dataset_registry.pull(_pool_key(ph), POOL_PATH[ph], meta_path):
            if _count_rows(POOL_PATH[ph]) == ARM_ROWS:
                pulled += 1
    if pulled == len(SPECIALISTS) and report:
        print(f"[2/6] Phase pools restored from object storage.")
        return report

    # The phase rule reads ply off the FEN's move counters. The Lichess eval
    # corpus normalises those to "0 1", so WITHOUT counter resampling every
    # full-material row would label "opening" and the pools would be garbage.
    # Refuse rather than build a corpus that quietly encodes that bug.
    resample = general._realistic_counters_enabled(None)
    if not resample:
        raise SystemExit(
            "Realistic counters are disabled (PUBLIC_REALISTIC_COUNTERS=0), but "
            "the phase rule reads ply from the FEN counters -- with normalised "
            "'0 1' counters every full-material position labels 'opening'. "
            "Refusing to build phase pools from unlabellable rows."
        )

    lim = game_phase.boundaries()
    print(f"[2/6] Scanning the general cache for {ARM_ROWS:,} rows of each "
          f"phase (offset {GEN_OFFSET:,}, cap {MAX_SCAN:,} rows) ...")
    print(f"  phase rule: {lim.describe()}")
    t0 = time.time()
    cache_path = _general_cache_path()

    outs = {}
    counts = {ph: 0 for _, _, ph in SPECIALISTS}
    seen = {ph: 0 for _, _, ph in SPECIALISTS}
    tmp_paths = {ph: POOL_PATH[ph] + ".tmp" for _, _, ph in SPECIALISTS}
    scanned = 0
    label_of = game_phase.phase_of_fen
    resample_fen = general.resample_counters
    try:
        for _, _, ph in SPECIALISTS:
            os.makedirs(os.path.dirname(POOL_PATH[ph]) or ".", exist_ok=True)
            outs[ph] = open(tmp_paths[ph], "w")
        with open(cache_path) as f:
            for i, line in enumerate(f):
                if i < GEN_OFFSET:
                    continue
                scanned = i - GEN_OFFSET + 1
                if scanned > MAX_SCAN:
                    break
                line = line.strip()
                if not line:
                    continue
                obj = json.loads(line)
                # Label off the RESAMPLED counters -- the same FEN the row will
                # actually carry into training. Resampling is deterministic per
                # FEN, so the label and the stored row can never disagree.
                fen = resample_fen(obj["fen"])
                phase = label_of(fen, lim)
                seen[phase] = seen.get(phase, 0) + 1
                if counts.get(phase, ARM_ROWS) >= ARM_ROWS:
                    continue
                ex = general.realistic_counter_example(Example(**obj))
                assert ex.fen == fen, (ex.fen, fen)
                outs[phase].write(ex.to_json() + "\n")
                counts[phase] += 1
                if all(counts[p] >= ARM_ROWS for p in counts):
                    break
                if scanned % 250_000 == 0:
                    print(f"  scanned {scanned:,}: " +
                          " ".join(f"{p}={counts[p]:,}" for p in counts) +
                          f"  ({(time.time()-t0)/60:.0f} min)", flush=True)
                    rs.update(phase="pools", force=True,
                              metrics={f"pool_{p}": counts[p] for p in counts})
    finally:
        for fh in outs.values():
            fh.close()

    short = [p for p in counts if counts[p] < ARM_ROWS]
    if short:
        for ph in tmp_paths.values():
            try:
                os.remove(ph)
            except OSError:
                pass
        raise SystemExit(
            f"Pool scan exhausted at {scanned:,} rows with "
            + " ".join(f"{p}={counts[p]:,}" for p in counts)
            + f" (need {ARM_ROWS:,} each; short: {', '.join(short)}). "
            "Raise PHASESPEC_MAX_SCAN_ROWS or lower PHASESPEC_ARM_ROWS -- a "
            "short pool would make the arms differ in BUDGET as well as phase, "
            "which is exactly the confound this campaign exists to avoid."
        )
    for _, _, ph in SPECIALISTS:
        os.replace(tmp_paths[ph], POOL_PATH[ph])

    scan_end = GEN_OFFSET + scanned
    natural = {p: round(seen[p] / max(sum(seen.values()), 1), 4) for p in seen}
    report = {
        "rows_per_pool": ARM_ROWS,
        "general_offset": GEN_OFFSET,
        "scanned_rows": scanned,
        "scan_end_row": scan_end,
        "natural_phase_shares": natural,
        "phase_boundaries": lim.as_dict(),
        "realistic_counters": resample,
        "scan_minutes": round((time.time() - t0) / 60, 1),
        "note": (
            "All three pools come from ONE source (the general Lichess-eval "
            "cache tail), filtered by game_phase.phase_of_fen on the resampled "
            "counters -- not Syzygy for the endgame arm -- so the arms differ "
            "only in phase, not in provenance. New high-water mark for future "
            f"lineages: {scan_end:,}."
        ),
    }
    for _, _, ph in SPECIALISTS:
        meta_path = POOL_PATH[ph].replace(".jsonl", ".meta.json")
        params = {**report, "phase": ph}
        write_json_atomic(meta_path, {"rows": ARM_ROWS, "params": params})
        dataset_registry.push(_pool_key(ph), POOL_PATH[ph], meta_path,
                              rows=ARM_ROWS, exhausted=False, params=params)
        print(f"  pool {ph}: {ARM_ROWS:,} rows -> {POOL_PATH[ph]} "
              f"(natural share {natural.get(ph, 0)*100:.1f}%)")
    print(f"  scan done: {scanned:,} rows in {report['scan_minutes']:.0f} min; "
          f"new high-water mark {scan_end:,}")
    _update_campaign(pool_report=report)
    return report


# --------------------------------------------------------------------------- #
# Phase 3: arm corpora (specialists = one pool; generalist = the union)
# --------------------------------------------------------------------------- #
def _build_corpora(rs: RunStatus) -> dict:
    campaign = _read_json(CAMPAIGN_PATH) or {}
    report = campaign.get("corpus_report")

    _declare_scan(campaign.get("pool_report"))

    if report and all(os.path.exists(c) and _count_rows(c) == n
                      for _, _, _, n, c in ARMS):
        print("[3/6] Arm corpora already built; skipping.")
        return report

    rs.update(phase="corpora", force=True)
    pools = {}
    for _, _, ph in SPECIALISTS:
        with open(POOL_PATH[ph]) as f:
            pools[ph] = [ln.strip() for ln in f if ln.strip()]
        if len(pools[ph]) < ARM_ROWS:
            raise SystemExit(f"Pool {ph} short: {len(pools[ph]):,} < {ARM_ROWS:,}.")

    arms_meta: dict[str, dict] = {}
    for arm, _, ph, n_rows, path in ARMS:
        if ph:
            rows = list(pools[ph][:ARM_ROWS])
        else:
            # The control: the SAME rows the three specialists saw, pooled.
            # Not "more general data" -- literally their union, so the only
            # difference between gen and {op,mg,eg} is whether one set of
            # weights or three sets absorb them.
            rows = [r for _, _, p in SPECIALISTS for r in pools[p][:ARM_ROWS]]
        if len(rows) != n_rows:
            raise SystemExit(f"arm {arm}: built {len(rows):,} rows, want {n_rows:,}")
        random.Random(SHUFFLE_SEED).shuffle(rows)
        tmp = path + ".tmp"
        with open(tmp, "w") as f:
            f.write("\n".join(rows) + "\n")
        os.replace(tmp, path)
        # Standard ~8% CoT blend (fixed-budget tail swap) on EVERY arm: it is a
        # constant of the recipe, not a variable. The slice is not phase
        # filtered -- doing so would make the arms differ in two ways at once.
        blend = cot_blend.blend_cot_slice(path)
        meta_path = path.replace(".jsonl", ".meta.json")
        params = {
            "arm": arm, "phase": ph or "general", "rows": n_rows,
            "pool_rows_per_phase": ARM_ROWS,
            "cot": blend, "general_offset": GEN_OFFSET,
            "shuffle_seed": SHUFFLE_SEED,
            "source_pools": [p for _, _, p in SPECIALISTS] if ph is None else [ph],
        }
        write_json_atomic(meta_path, {"rows": n_rows, "params": params})
        dataset_registry.push(f"phasespec_{arm}_dataset_s{n_rows}", path, meta_path,
                              rows=n_rows, exhausted=False, params=params)
        arms_meta[arm] = params
        print(f"  arm {arm}: {n_rows:,} rows ({ph or 'union of all three pools'}), "
              f"{blend.get('cot_fraction', 0)*100:.1f}% CoT -> {path}")

    report = {
        "rows_per_specialist": ARM_ROWS,
        "rows_generalist": GEN_ROWS,
        "arms": arms_meta,
        "steps": {a: (n + BATCH - 1) // BATCH for a, _, _, n, _ in ARMS},
        "control": (
            "gen trains on the union of the three specialist pools (3x a "
            "specialist's budget), so specialists and generalist see exactly "
            "the same rows in total -- the comparison isolates capacity "
            "allocation, not data volume"
        ),
    }
    _update_campaign(corpus_report=report)
    return report


# --------------------------------------------------------------------------- #
# Phase 4: train the arms serially (standard campaign env contract)
# --------------------------------------------------------------------------- #
def _train_arm(arm: str, prefix: str, corpus: str, steps: int,
               step_offset: int, total_steps: int, rs: RunStatus) -> dict:
    status_path = f"{ART}/phasespec_{arm}_sft_status.json"
    status = _read_json(status_path)
    if status and status.get("done") and status.get("checkpoint_id"):
        print(f"[4/6] Arm {arm} already trained "
              f"(ckpt {status['checkpoint_id']}); skipping.")
        return status
    # Fresh-workspace resume: the git-tracked registry is the durable record.
    for e in checkpoints.list_checkpoints(include_archived=True):
        ps = (e.get("metrics") or {}).get("phasespec") or {}
        if ps.get("arm") == arm and e.get("sampler_path"):
            print(f"[4/6] Arm {arm} already trained per registry "
                  f"({e['id']}); skipping.")
            return {"done": True, "checkpoint_id": e["id"],
                    "sampler_path": e["sampler_path"]}
    print(f"[4/6] Training arm {arm} ({steps:,} steps, batch {BATCH}, "
          f"prefix {prefix}) ...")
    env = dict(os.environ)
    env.update({
        "CKPT_PREFIX":      prefix,
        "SFT_DATASET_PATH": corpus,
        "SFT_STATUS_PATH":  status_path,
        "RUN_ID":           RUN_ID,
        "RUN_TOTAL_STEPS":  str(total_steps),
        "RUN_STEP_OFFSET":  str(step_offset),
        "RUN_FINISH":       "0",
        "SFT_RESUME":       "1",  # continue the seeded per-arm state pointer
        "SFT_MODES":        "terse,cot",  # every arm carries the CoT blend
        # Durable mid-run checkpoints. Without these a wedged or reaped trainer
        # throws away the whole arm; four arms and ~11.7k steps is far too much
        # to re-buy. Every other campaign in this tree sets it -- so does this.
        "SFT_CHECKPOINT_EVERY": os.environ["PHASESPEC_CKPT_EVERY"],
    })
    env.pop("DATASET_PATH", None)
    rs.update(phase=f"train_{arm}", force=True)
    # A Tinker session can wedge mid-arm (the trainer's own watchdog kills it
    # with WEDGE_EXIT), and the box can reap or signal the process. Both are
    # *resumable* deaths: the durable checkpoint above is intact, so starting
    # the trainer again replays only the steps since it. Anything else is a
    # real failure and must stop the campaign rather than loop on it.
    attempts = int(os.environ["PHASESPEC_TRAIN_ATTEMPTS"])
    for attempt in range(1, attempts + 1):
        proc = subprocess.run(
            [sys.executable, "-u", "-m", "chess_trainer.sft_train"], env=env
        )
        if proc.returncode == 0:
            break
        rc = proc.returncode
        resumable = rc == sft_train.WEDGE_EXIT or rc < 0 or rc >= 128
        if not resumable or attempt == attempts:
            raise SystemExit(
                f"arm {arm} trainer exited with {rc}"
                + (f" on attempt {attempt}/{attempts}" if resumable else "")
            )
        print(f"[4/6] arm {arm} trainer died resumably (exit {rc}); resuming "
              f"from its last durable checkpoint "
              f"(attempt {attempt + 1}/{attempts}) ...", flush=True)
        time.sleep(20)
    status = _read_json(status_path)
    if not (status and status.get("done") and status.get("checkpoint_id")
            and status.get("sampler_path")):
        raise SystemExit(
            f"arm {arm} trainer returned 0 but {status_path} is not marked "
            "done with a checkpoint; refusing to guess."
        )
    return status


# --------------------------------------------------------------------------- #
# Phase 5: benches -- per arm, then the router as a policy
# --------------------------------------------------------------------------- #
def _bench_result_path(tag: str) -> str:
    return f"{ART}/runs/phasespec_widebench_{tag}.result.json"


def _run_wide_bench(tag: str, *, ckpt_id: str | None = None,
                    sampler_path: str | None = None,
                    router_spec: str | None = None) -> dict | None:
    """One wide bench (greedy + sampled), for a checkpoint or for the router.

    Returns the result payload written by ``wide_bench`` (metrics plus the
    per-game archive paths the phase splits are computed from)."""
    games = int(os.environ["WIDE_BENCH_GAMES"])
    result_path = _bench_result_path(tag)
    prior = _read_json(result_path)
    if prior and prior.get("games", 0) >= games:
        print(f"  wide bench for {tag} already done ({result_path}); skipping.")
        return prior
    env = dict(os.environ)
    env.pop("CKPT_PREFIX", None)
    env.update({
        "WIDE_BENCH_GAMES": str(games),
        "WIDE_BENCH_RESULT_PATH": result_path,
        "RUN_ID": f"phasespec_widebench_{tag}",
    })
    if router_spec:
        env["WIDE_BENCH_PHASE_ROUTER"] = router_spec
        env.pop("WIDE_BENCH_CHECKPOINT_ID", None)
        env.pop("WIDE_BENCH_SAMPLER", None)
    else:
        env["WIDE_BENCH_CHECKPOINT_ID"] = ckpt_id or ""
        env["WIDE_BENCH_SAMPLER"] = sampler_path or ""
        env.pop("WIDE_BENCH_PHASE_ROUTER", None)
    proc = subprocess.run(
        [sys.executable, "-u", "-m", "chess_trainer.wide_bench"], env=env
    )
    if proc.returncode != 0:
        raise SystemExit(f"wide_bench for {tag} exited with {proc.returncode}")
    result = _read_json(result_path)
    if not result:
        raise SystemExit(f"wide_bench for {tag} returned 0 but wrote no "
                         f"result to {result_path}; refusing to guess.")
    return result


def _phase_splits(result: dict | None) -> dict:
    """Per-phase blunder/cp-loss splits from a bench's archived games."""
    if not result:
        return {}
    out = {}
    for half in ("greedy", "sampled"):
        games = phase_report.load_games(result.get(f"{half}_games_archive") or "")
        if games:
            out[half] = phase_report.split_by_phase(games)
    return out


def _handoff(result: dict | None) -> dict:
    if not result:
        return {}
    games = phase_report.load_games(result.get("greedy_games_archive") or "")
    return phase_report.handoff_profile(games) if games else {}


def _elo_result_path(tag: str) -> str:
    return f"{ART}/runs/phasespec_elo_{tag}.result.json"


def _run_ladder(tag: str, *, ckpt_id: str | None = None,
                router_spec: str | None = None) -> dict | None:
    result_path = _elo_result_path(tag)
    prior = _read_json(result_path)
    if prior and (prior.get("elo") or {}).get("elo") is not None:
        print(f"  elo ladder for {tag} already done ({result_path}); skipping.")
        return prior
    env = dict(os.environ)
    env.pop("CKPT_PREFIX", None)
    env.update({
        "ELO_RESULT_PATH": result_path,
        "RUN_ID": f"phasespec_elo_{tag}",
    })
    if router_spec:
        env["ELO_PHASE_ROUTER"] = router_spec
        env.pop("ELO_CHECKPOINT_ID", None)
        env.pop("ELO_SAMPLER", None)
    else:
        env["ELO_CHECKPOINT_ID"] = ckpt_id or ""
        env.pop("ELO_PHASE_ROUTER", None)
        env.pop("ELO_SAMPLER", None)
    proc = subprocess.run(
        [sys.executable, "-u", "-m", "chess_trainer.elo_ladder"], env=env
    )
    if proc.returncode != 0:
        raise SystemExit(f"elo_ladder for {tag} exited with {proc.returncode}")
    return _read_json(result_path)


# --------------------------------------------------------------------------- #
# Phase 6: verdict
# --------------------------------------------------------------------------- #
def _noise_threshold_rate(games: int) -> float:
    # Cross-bench gap between two arms' rates (independently measured
    # benches): the band is the SE of the DIFFERENCE -- sqrt(2) wider than
    # the old one-arm band (task #500 shared rule).
    from chess_trainer import ab_stats

    return ab_stats.cross_arm_threshold(games)


def _fmt(v, fmt="{:.0%}"):
    return fmt.format(v) if isinstance(v, (int, float)) else "--"


def _write_verdict(pool_report: dict, corpus_report: dict, arms_out: dict,
                   router_out: dict) -> tuple[str, str]:
    games = int(os.environ["WIDE_BENCH_GAMES"])
    thr = _noise_threshold_rate(games)
    cfg = Config()

    def _wb(entry, pol, key):
        return ((entry.get("wide_bench") or {}).get(pol) or {}).get(key)

    gen = arms_out.get("gen", {})
    router = router_out or {}

    # ---- the primary call: router vs generalist -------------------------- #
    r_comp, g_comp = _wb(router, "greedy", "completion_rate"), _wb(gen, "greedy", "completion_rate")
    r_match, g_match = _wb(router, "greedy", "match_score"), _wb(gen, "greedy", "match_score")
    r_bl, g_bl = _wb(router, "greedy", "blunder_rate"), _wb(gen, "greedy", "blunder_rate")
    r_elo = ((router.get("elo") or {}).get("elo") or {}).get("elo")
    g_elo = ((gen.get("elo") or {}).get("elo") or {}).get("elo")

    signals: list[str] = []
    votes: list[str] = []

    def _vote(name, r, g, higher_is_better=True, band=None):
        if r is None or g is None:
            signals.append(f"{name}: not measured")
            return
        d = r - g
        b = thr if band is None else band
        call = ("beat" if (d > b if higher_is_better else d < -b)
                else "lose" if (d < -b if higher_is_better else d > b)
                else "match")
        votes.append(call)
        signals.append(f"{name}: router {r} vs generalist {g} ({d:+.4g}, "
                       f"band ±{b:.4g}) -> {call.upper()}")

    _vote("greedy match score", r_match, g_match, True)
    _vote("greedy completion", r_comp, g_comp, True)
    _vote("greedy blunder rate", r_bl, g_bl, False)
    # An Elo band of 2 SE for a fitted rating is not available here; use a
    # conservative fixed band -- ladders at this game count are ~±50 Elo.
    _vote("shipped-policy Elo", r_elo, g_elo, True, band=50)

    if not votes:
        outcome = "INCONCLUSIVE"
        headline = ("the campaign did not produce a router-vs-generalist "
                    "comparison; no call can be made")
    elif votes.count("beat") > votes.count("lose") and "lose" not in votes:
        outcome = "BEAT"
        headline = ("routing beats the budget-matched generalist -- adopt "
                    "routing and spec a wider specialist set")
    elif votes.count("lose") > votes.count("beat"):
        outcome = "LOSE"
        headline = ("one model is the right shape at this budget; the "
                    "specialist lane closes")
    else:
        outcome = "MATCH"
        headline = ("routing does not move strength: the capacity trade is "
                    "NOT what limits us, so the fraction sweeps should stop "
                    "for a different reason than we assumed")

    # ---- did each specialist beat the generalist inside its phase? ------- #
    gen_split = (gen.get("phase_splits") or {}).get("greedy") or {}
    per_phase_calls = {}
    for arm, _, ph in SPECIALISTS:
        sp = (arms_out.get(arm, {}).get("phase_splits") or {}).get("greedy") or {}
        if sp and gen_split:
            per_phase_calls[ph] = phase_report.compare_phase_splits(sp, gen_split, ph)

    # ---- handoff check ---------------------------------------------------- #
    r_hand = router.get("handoff") or {}
    g_hand = gen.get("handoff") or {}

    names = [a for a, _, _, _, _ in ARMS]
    header = " | ".join(names + ["router"])
    entries = [arms_out.get(a, {}) for a in names] + [router]

    def _row(label, pol, key, fmt="{:.0%}"):
        cells = " | ".join(_fmt(_wb(e, pol, key), fmt) for e in entries)
        return f"| {label} | {cells} |"

    lines = [
        "# Phase specialists + serving router -- verdict (task #441)",
        "",
        f"## Call: **{outcome}** -- {headline}.",
        "",
        f"- Parent: `{RESUME_FROM}` (`{PARENT_ID}`), continued from state. "
        f"Rank {cfg.lora_rank}, batch {BATCH}, 1 epoch, identical recipe and "
        "shuffle seed on all four arms, standard ~8% CoT blend on all four.",
        f"- Specialists: {ARM_ROWS:,} rows each of one phase. Control `gen`: "
        f"{GEN_ROWS:,} rows -- **the union of the three specialist pools**, so "
        "the arms see the same rows in total and the comparison isolates "
        "capacity allocation from data volume.",
        f"- Phase rule (shared by the data builder and the serving router, "
        f"`chess_trainer.game_phase`): {game_phase.boundaries().describe()}.",
        f"- Pools: one general Lichess-eval cache tail at offset "
        f"{pool_report.get('general_offset', GEN_OFFSET):,}, "
        f"{pool_report.get('scanned_rows', 0):,} rows scanned; natural phase "
        f"shares {pool_report.get('natural_phase_shares')}. Not Syzygy for the "
        "endgame arm -- provenance is held constant so only phase varies.",
        f"- Gate: {games}+{games}-game wide bench per arm (noise band "
        f"~±{thr*100:.0f}pp on rates) plus an Elo ladder for the router and "
        "the generalist.",
        "",
        "## Router vs generalist (the primary comparison)",
        "",
    ] + [f"- {s}" for s in signals] + [
        "",
        f"## All arms ({games}+{games} games each)",
        "",
        f"| metric | {header} |",
        "|---|" + "---:|" * (len(names) + 1),
        _row("greedy completion", "greedy", "completion_rate"),
        _row("greedy match score", "greedy", "match_score", "{:.2f}"),
        _row("greedy blunder rate", "greedy", "blunder_rate"),
        _row("greedy severe blunders", "greedy", "severe_blunder_rate"),
        _row("sampled completion", "sampled", "completion_rate"),
        _row("sampled match score", "sampled", "match_score", "{:.2f}"),
        _row("sampled blunder rate", "sampled", "blunder_rate"),
        "",
        "## Did each specialist beat the generalist inside its own phase?",
        "",
        "Greedy-half model moves, graded by cp-loss vs Stockfish best and "
        "bucketed by the phase of the position they were played in. This is "
        "the question the headline number cannot answer.",
        "",
        "| phase | specialist blunder rate | generalist blunder rate | Δ | "
        "band | Δ mean cp-loss | moves (spec/gen) | call |",
        "|---|---:|---:|---:|---:|---:|---:|---|",
    ]
    for _, _, ph in SPECIALISTS:
        c = per_phase_calls.get(ph)
        if not c:
            lines.append(f"| {ph} | -- | -- | -- | -- | -- | -- | not measured |")
            continue
        lines.append(
            f"| {ph} | {_fmt(c['specialist_blunder_rate'])} | "
            f"{_fmt(c['generalist_blunder_rate'])} | "
            f"{_fmt(c['blunder_rate_delta'], '{:+.1%}')} | "
            f"{_fmt(c.get('noise_band'), '±{:.1%}')} | "
            f"{_fmt(c.get('mean_cp_loss_delta'), '{:+.0f}')} | "
            f"{c['specialist_scored_moves']}/{c['generalist_scored_moves']} | "
            f"{c['verdict'].upper()} |")

    lines += [
        "",
        "## Transition check: do blunders cluster around a handoff?",
        "",
        "A handoff is a ply where the phase label changes -- where the router "
        "swaps weights mid-game. The generalist is the control: it crosses "
        "the same boundaries and swaps nothing, so a spike that appears in "
        "both is a property of chess positions, not of routing.",
        "",
        "| policy | near-handoff blunder rate | far blunder rate | Δ | band | "
        "handoffs | clusters? |",
        "|---|---:|---:|---:|---:|---:|---|",
    ]
    for label, h in (("router", r_hand), ("generalist (control)", g_hand)):
        if not h:
            lines.append(f"| {label} | -- | -- | -- | -- | -- | not measured |")
            continue
        lines.append(
            f"| {label} | {_fmt((h.get('near') or {}).get('blunder_rate'))} | "
            f"{_fmt((h.get('far') or {}).get('blunder_rate'))} | "
            f"{_fmt(h.get('near_minus_far'), '{:+.1%}')} | "
            f"{_fmt(h.get('noise_band'), '±{:.1%}')} | "
            f"{h.get('handoffs', '--')} | "
            f"{'YES' if h.get('clusters_at_handoff') else 'no' if h.get('clusters_at_handoff') is not None else '--'} |")

    lines += [
        "",
        "## Caveat: the ply half of a training label is resampled",
        "",
        "The Lichess eval corpus stores positions, not games, so it has no "
        "true ply. `public_data_pipeline.resample_counters` invents plausible "
        "move counters (deterministically per FEN) and the phase rule reads "
        "ply off those counters -- while at serving the router reads the real "
        "one. Material (men, non-pawn material) is ground truth on both sides. "
        "The endgame pool, which is dominated by the material test, is "
        "therefore the most trustworthy of the three; a null result on the "
        "opening arm is partly a statement about counter resampling rather "
        "than about specialisation.",
        "",
        "## What happens next",
        "",
        {
            "BEAT": "Adopt routing: promote the specialists behind the flag, "
                    "then spec a wider specialist set (more phases, or a "
                    "finer split inside the middlegame). The fraction sweeps "
                    "stop being how we buy strength.",
            "MATCH": "The capacity trade is not what limits us. Stop the "
                     "fraction sweeps -- but for this reason, not the one we "
                     "assumed: splitting capacity three ways changes nothing, "
                     "so composition was never the binding constraint.",
            "LOSE": "One model is the right shape at this budget. The "
                    "specialist lane closes; do not re-run it with more "
                    "phases.",
            "INCONCLUSIVE": "Re-run the missing measurements before drawing "
                            "any conclusion from this campaign.",
        }[outcome],
        "",
        "The router stays **off by default** (`ENGINE_PHASE_ROUTER=1` to "
        "enable). No arm is promoted to serving default by this campaign; "
        "promotion is a separate, explicit decision.",
        "",
        f"(Auto-generated at campaign completion. {games}+{games} games per "
        "arm; treat differences inside the noise band as ties.)",
    ]
    text = "\n".join(lines) + "\n"
    verdict_tables.write(VERDICT_PATH, text)
    print(f"\n{text}")
    return outcome, headline


# --------------------------------------------------------------------------- #
# main
# --------------------------------------------------------------------------- #
def main() -> None:
    if not _check_launch_allowed():
        sys.exit(0)

    cfg = Config()
    steps = {a: (n + BATCH - 1) // BATCH for a, _, _, n, _ in ARMS}
    total_steps = sum(steps.values())
    print("=" * 70)
    print(f"PHASE SPECIALISTS + ROUTER  arms={[a for a, _, _, _, _ in ARMS]} "
          f"specialist={ARM_ROWS:,} rows, generalist={GEN_ROWS:,} rows "
          f"(from {RESUME_FROM})  rank={cfg.lora_rank} batch={BATCH} "
          f"lr={cfg.sft_learning_rate}")
    print(f"  phase rule: {game_phase.boundaries().describe()}")
    print("=" * 70)
    _update_campaign(state="in_progress", arms=[a for a, _, _, _, _ in ARMS],
                     rows_per_specialist=ARM_ROWS, rows_generalist=GEN_ROWS)

    rs = RunStatus(RUN_ID, kind="sft", phase="seed_pointers",
                   total_steps=total_steps,
                   bench_every=int(os.environ["SFT_BENCH_EVERY"]))
    try:
        _seed_pointers()
        pool_report = _build_pools(rs)
        if _stop_here("pools"):
            return
        corpus_report = _build_corpora(rs)
        if _stop_here("corpora"):
            return

        arms_out: dict[str, dict] = {}
        offset = 0
        for arm, prefix, ph, n_rows, corpus in ARMS:
            status = _train_arm(arm, prefix, corpus, steps[arm], offset,
                                total_steps, rs)
            offset += steps[arm]
            arms_out[arm] = {"checkpoint_id": status["checkpoint_id"],
                             "sampler_path": status["sampler_path"],
                             "phase": ph or "general", "rows": n_rows}
        _update_campaign(arms_trained={a: arms_out[a]["checkpoint_id"]
                                       for a in arms_out})
        if _stop_here("train"):
            return

        # The router spec: specialists per phase, generalist as the fallback.
        from chess_trainer.phase_router import RouterSpec

        spec = RouterSpec(
            fallback=arms_out["gen"]["checkpoint_id"],
            specialists={ph: arms_out[a]["checkpoint_id"]
                         for a, _, ph in SPECIALISTS},
        )
        spec_str = spec.encode()
        _update_campaign(router_spec=spec.as_dict())
        print(f"\n[5/6] Router spec: {spec_str}")

        rs.update(phase="bench", force=True)
        for arm, _, _, _, _ in ARMS:
            out = arms_out[arm]
            print(f"\n[5/6] Benching arm {arm} ({out['checkpoint_id']}) ...")
            out["wide_bench"] = _run_wide_bench(
                arm, ckpt_id=out["checkpoint_id"],
                sampler_path=out["sampler_path"])
            out["phase_splits"] = _phase_splits(out["wide_bench"])
            out["handoff"] = _handoff(out["wide_bench"])

        print("\n[5/6] Benching the ROUTER as a policy ...")
        router_out: dict = {}
        router_out["spec"] = spec.as_dict()
        router_out["wide_bench"] = _run_wide_bench("router", router_spec=spec_str)
        router_out["phase_splits"] = _phase_splits(router_out["wide_bench"])
        router_out["handoff"] = _handoff(router_out["wide_bench"])
        if _stop_here("bench"):
            _write_json(RESULTS_PATH, {"pool_report": pool_report,
                                       "corpus_report": corpus_report,
                                       "arms": arms_out, "router": router_out})
            return

        print("\n[6/6] Elo ladder: generalist, then the router ...")
        arms_out["gen"]["elo"] = _run_ladder(
            "gen", ckpt_id=arms_out["gen"]["checkpoint_id"])
        router_out["elo"] = _run_ladder("router", router_spec=spec_str)

        outcome, headline = _write_verdict(pool_report, corpus_report,
                                           arms_out, router_out)

        # Registry annotations: the specialist marker is what lets the serving
        # router assemble a spec from the registry instead of copied ids.
        for arm, _, ph, n_rows, _ in ARMS:
            out = arms_out[arm]
            wb = (out.get("wide_bench") or {}).get("greedy") or {}
            prior = (checkpoints.get_checkpoint(out["checkpoint_id"]) or {}
                     ).get("metrics") or {}
            checkpoints.annotate_checkpoint(
                out["checkpoint_id"],
                label=(f"Phase specialist {arm} ({ph or 'generalist control'}, "
                       f"{n_rows//1000}k rows, 8% CoT, from {RESUME_FROM}, "
                       f"rank-{cfg.lora_rank}) greedy completion "
                       f"{wb.get('completion_rate')}"),
                metrics={
                    **prior,
                    "wide_bench": out.get("wide_bench", {}).get("greedy") and {
                        "games": (out.get("wide_bench") or {}).get("games"),
                        "greedy": (out.get("wide_bench") or {}).get("greedy"),
                        "sampled": (out.get("wide_bench") or {}).get("sampled"),
                        "source": "phasespec",
                    },
                    "phase_specialist": {"phase": ph or "general",
                                         "campaign": RUN_ID,
                                         "rows": n_rows},
                    "phasespec": {"arm": arm, "phase": ph or "general",
                                  "rows": n_rows,
                                  "phase_splits": out.get("phase_splits")},
                },
            )

        _write_json(RESULTS_PATH, {
            "pool_report": pool_report,
            "corpus_report": corpus_report,
            "parent_id": PARENT_ID,
            "arms": arms_out,
            "router": router_out,
            "noise_threshold": _noise_threshold_rate(
                int(os.environ["WIDE_BENCH_GAMES"])),
            "outcome": outcome,
            "headline": headline,
        })
        _update_campaign(state="done", outcome=outcome, headline=headline)
        rs.finish(note=f"phasespec complete: {outcome} -- {headline}")
        print(f"\nCampaign complete: {outcome} -- {headline}")
    except (Exception, SystemExit) as e:
        if not (isinstance(e, SystemExit) and e.code in (0, None)):
            rs.fail(str(e))
        raise


if __name__ == "__main__":
    main()
