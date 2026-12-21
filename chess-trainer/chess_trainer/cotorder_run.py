"""
cotorder_run.py -- placement: does commentary-FIRST beat commentary-MIXED?
==========================================================================

The ~8% grounded-commentary blend is the standing corpus default: it lifts
TERSE playing strength at a fixed budget (COT_AB_VERDICT), human commentary
beats every synthetic provenance we tried (COMMREP/COT_AB), and 8% is the peak
of the dose curve (COTDOSE_VERDICT). Every one of those results was measured
with the slice *interleaved*: the builder swaps a tail of terse rows for
commentary rows and reshuffles, and the trainer reshuffles again before
batching, so the ~8% is a **concurrent share** spread uniformly across the run.

Nobody has ever tested **placement**. This campaign holds the commentary token
budget fixed -- the same rows, to the byte -- and moves only *where in the run*
they sit:

* ``mixed``     -- today's standard: uniform ~8% throughout (the CONTROL).
* ``staged``    -- a commentary-ONLY opening stage (12,800 rows / 100 steps),
                   checkpointed, then a pure-terse phase continued from that
                   *training state* (147,200 rows / 1,150 steps).
* ``frontload`` -- one corpus whose commentary density decays linearly from
                   2x the dose to zero across the run (mean = the same 8%).

Centre of mass of the commentary tokens: ~0.50 of the run (mixed), ~0.33
(frontload), ~0.04 (staged). Same rows, same tokens, same optimizer steps.

What the answer is worth
------------------------
Two facts shape the experiment rather than the other way round. Unique
structured commentary supply is exhausted at ~163k rows, so a commentary-only
stage can only ever be a *warm-up*, never the dominant phase. And
pure-commentary diets damage the model: on two bases they peaked at ~6.4k-12.8k
rows and then collapsed (river_comm_scale, RIVER_SFT). So the naive "huge
commentary stage, then everything else" is not on the table.

What IS open, and has never been measured, is whether a commentary-first stage
leaves a **residue in the terse policy** -- a better initialization -- even
after the interface is gone. Settling it either unlocks placement as a lever
(which the dose sweep could not reach: a staged phase is a 100% dose) or closes
the axis for good.

Why the comparison is clean
---------------------------
* The trainer runs a CONSTANT learning rate, no warmup, no decay, so ordering
  is not confounded by a schedule -- and front-loading cannot borrow the
  high-LR advantage curriculum ordering usually exploits.
* The three corpora are provably **permutations of one multiset of rows**: the
  control corpus is built by the production builder (``cot_blend``) and the
  other two arms are re-orderings of the control's own lines. The campaign
  hashes each arm's sorted line digests and refuses to train unless they match.
* ``SFT_SHUFFLE=0`` on every arm: the corpus file order IS the training order.
  Without it the trainer's own reshuffle would train three copies of ``mixed``.
* Arms run ONE AT A TIME (``lanes=1``): placement is a within-parent
  comparison, and over-subscribing the training backend buys nothing here.

Decision rule (pre-registered, before any arm was trained)
----------------------------------------------------------
1. Primary axis: wide-bench **sampled match score** vs the interleaved
   control. A placement arm wins only by beating the control by at least the
   bench's noise band (~2 SE at the resolved game count).
2. Hard guard: the arm's always-score **argmax** match score (the shipped
   policy) may not sit below the control's by more than that band.
3. The frozen-pack **CoT interface guard** is measured and REPORTED for every
   arm, but it does not disqualify: the staged arm is expected to lose the
   interface by construction (1,150 pure-terse steps after the commentary
   stage), and the question here is about the terse residue. What the guard
   does decide is *where a placement win may be applied* -- a win that costs
   the CoT interface is a terse-only recipe, never a dual-interface one.
4. Escalation: if the leader's margin lands INSIDE the 50-game band, the
   leader and the control alone are re-benched at ``COTORDER_ESCALATE_GAMES``
   (150, the count that resolved the original commentary result) and the rule
   is re-applied there.
5. If no arm wins, placement is **neutral**: the interleaved default stands and
   the placement axis is closed in the research notes -- the remaining
   commentary lever is supply, not position.

The staged arm is also benched **at the end of its commentary stage**, before
the terse phase begins, against the shared parent: if the opening stage
collapses the model the way pure-commentary diets did before, that is a result
in itself.

Verdict: ``docs/research/COTORDER_VERDICT.md``. No arm is promoted to serving
default by this campaign; promotion is a separate, explicit decision.

Launch (arm-file guarded, one-shot)::

    touch chess-trainer/artifacts/.arm-cotorder
    # then restart the launcher workflow

Once in flight (campaign doc says in_progress) a restart resumes WITHOUT the
arm file; only a fresh campaign requires arming.

Env (all defaulted):
  COTORDER_TOTAL_ROWS     160000  corpus rows per arm == the exposure window
                                  (one epoch, 1,250 x 128 -- the budget
                                  COT_AB/COMMREP/COTDOSE all used)
  COTORDER_FRACTION       0.08    the settled dose; this campaign moves
                                  POSITION, not fraction
  COT_KEY                 commentary_cot_cp15_v7   commentary source slice
  COTORDER_TERSE_KEY      egsweep_eg30_dataset_s400000   shared terse source
  COTORDER_TOPUP_KEY      egsweep_ctl_dataset_s400000    tops the pool up
  COTORDER_POOL_ROWS      400000  shuffle geometry shared with COTDOSE, so the
                                  terse rows are the same bytes that campaign
                                  drew (we keep the first COTORDER_TOTAL_ROWS)
  COTORDER_ARGMAX_GAMES   50      always-score (shipped policy) bench per arm
  COTORDER_ESCALATE_GAMES 150     the escalated pair bench
  COTORDER_STAGE_ARGMAX   1       also argmax-bench the intermediate checkpoint
  RESUME_FROM_POINTER     commscale5_sft
  PARENT_ID               commscale5_sft-3e25da17
  LORA_RANK               128     must match the lineage
  WIDE_BENCH_GAMES        50      per-arm final gate
  SFT_BATCH_SIZE          128
  RUN_ID                  cotorder
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import random
import signal
import subprocess
import sys
import time

_DEFAULTS = {
    "COTORDER_TOTAL_ROWS":     "160000",
    "COTORDER_FRACTION":       "0.08",
    "COT_KEY":                 "commentary_cot_cp15_v7",
    # The already-built shuffled commentary pool from the dose sweep. Ours is
    # its first COT_BUDGET rows (same slice, same seed, same shuffle), so this
    # is a download shortcut, not a different draw -- see _build_cot_pool.
    "COTORDER_SUPERPOOL_KEY":  "commentary_cot_cp15_v7_shufmix96000_seed426",
    "COTORDER_TERSE_KEY":      "egsweep_eg30_dataset_s400000",
    "COTORDER_TOPUP_KEY":      "egsweep_ctl_dataset_s400000",
    "COTORDER_POOL_ROWS":      "400000",
    "COTORDER_ARGMAX_GAMES":   "50",
    "COTORDER_ESCALATE_GAMES": "150",
    "COTORDER_STAGE_ARGMAX":   "1",
    "COTORDER_TOKEN_SAMPLE":   "2000",
    "RESUME_FROM_POINTER":     "commscale5_sft",
    "PARENT_ID":               "commscale5_sft-3e25da17",
    "LORA_RANK":               "128",
    "WIDE_BENCH_GAMES":        "50",
    "SFT_BATCH_SIZE":          "128",
    # Latency-hiding only: how many fb/optim pairs stay in flight. Same
    # batches, same order, same gradients.
    "SFT_PIPELINE_DEPTH":      "12",
    "SFT_EPOCHS":              "1",
    "SFT_BENCH_EVERY":         "1000",
    "SFT_CHECKPOINT_EVERY":    "250",
    "RUN_ID":                  "cotorder",
}
for _k, _v in _DEFAULTS.items():
    os.environ.setdefault(_k, _v)
# The orchestrator must NOT run under a namespace: per-arm prefixes are passed
# explicitly to the trainer subprocesses.
os.environ.pop("CKPT_PREFIX", None)
# The dose is passed explicitly; a stray ambient COT_FRACTION / COT_FILL must
# never decide this campaign's corpora.
os.environ.pop("COT_FRACTION", None)
os.environ.pop("COT_FILL", None)

ART          = "chess-trainer/artifacts"
ARM_FILE     = f"{ART}/.arm-cotorder"
TOTAL        = int(os.environ["COTORDER_TOTAL_ROWS"])
FRACTION     = float(os.environ["COTORDER_FRACTION"])
COT_KEY      = os.environ["COT_KEY"]
SUPERPOOL_KEY = os.environ["COTORDER_SUPERPOOL_KEY"]
TERSE_KEY    = os.environ["COTORDER_TERSE_KEY"]
TOPUP_KEY    = os.environ["COTORDER_TOPUP_KEY"]
POOL_ROWS    = int(os.environ["COTORDER_POOL_ROWS"])
RESUME_FROM  = os.environ["RESUME_FROM_POINTER"]
PARENT_ID    = os.environ["PARENT_ID"]
BATCH        = int(os.environ["SFT_BATCH_SIZE"])
RUN_ID       = os.environ["RUN_ID"]
ARGMAX_GAMES = int(os.environ["COTORDER_ARGMAX_GAMES"])
ESCALATE_GAMES = int(os.environ["COTORDER_ESCALATE_GAMES"])
STAGE_ARGMAX = os.environ["COTORDER_STAGE_ARGMAX"] != "0"
SEED         = 426          # the dose sweep's seed: same pools, same bytes
MAX_REPEATS  = 4            # the adopted repeat-fill cap (COMMREP_VERDICT)

if not (0.0 < FRACTION < 0.9):
    raise SystemExit(f"COTORDER_FRACTION {FRACTION} out of range (0, 0.9).")
COT_BUDGET   = int(round(FRACTION * TOTAL))     # 12,800 commentary rows
TERSE_ROWS   = TOTAL - COT_BUDGET               # 147,200 terse rows
if COT_BUDGET <= 0 or TERSE_ROWS <= 0:
    raise SystemExit(f"degenerate split: {COT_BUDGET} CoT / {TERSE_ROWS} terse.")
# Exposure: exactly one epoch of the corpus, so "ordering" is defined over
# precisely the rows that get trained. The staged arm splits the SAME step
# budget into its two phases.
STEPS_TOTAL  = (TOTAL + BATCH - 1) // BATCH             # 1,250
STAGE_STEPS  = (COT_BUDGET + BATCH - 1) // BATCH        #   100
TERSE_STEPS  = (TERSE_ROWS + BATCH - 1) // BATCH        # 1,150

# Arm names (the three comparable arms) and the intermediate checkpoint.
MIXED, STAGED, FRONT = "mixed", "staged", "frontload"
STAGE_A = "staged_cot"          # end of the commentary stage: measured, not an arm
CONTROL = MIXED
ARM_NAMES = [MIXED, STAGED, FRONT]
BENCH_TARGETS = ARM_NAMES + [STAGE_A]
PREFIX = {MIXED: "co_mix_", STAGED: "co_stg_", FRONT: "co_fwd_",
          STAGE_A: "co_cot_"}
# Serial training order: the control first (its number is what everything is
# measured against), then the staged pair (B continues from A's state), then
# the front-weighted arm.
TRAIN_ORDER = [MIXED, STAGE_A, STAGED, FRONT]
STEPS = {MIXED: STEPS_TOTAL, STAGE_A: STAGE_STEPS, STAGED: TERSE_STEPS,
         FRONT: STEPS_TOTAL}
ORDER_DESC = {
    MIXED: "interleaved: uniform ~8% commentary throughout (today's standard)",
    STAGE_A: "commentary-only opening stage (the staged arm at its midpoint)",
    STAGED: "pure terse, continued from the commentary stage's training state",
    FRONT: "front-weighted: commentary density decays linearly from 2x to 0",
}

CAMPAIGN_PATH = f"{ART}/cotorder_campaign.json"
TERSE_SRC     = f"{ART}/cotorder_terse_src.jsonl"
TOPUP_SRC     = f"{ART}/cotorder_topup_src.jsonl"
TERSE_POOL    = f"{ART}/cotorder_terse_pool.jsonl"
COT_POOL_PATH = f"{ART}/cotorder_cot_pool.jsonl"
RESULTS_PATH  = "chess-trainer/docs/research/cotorder_results.json"
VERDICT_PATH  = "chess-trainer/docs/research/COTORDER_VERDICT.md"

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

COT_POOL_KEY = f"{COT_KEY}_shufmix{COT_BUDGET}_seed{SEED}"

# The pre-registered rule, written into the campaign doc BEFORE any arm trains
# and reprinted in the verdict.
RULE = (
    "Primary axis: wide-bench SAMPLED match score vs the interleaved control. "
    "A placement arm wins only if it beats the control by at least the bench's "
    "noise band (~2 SE) at the resolved game count. Hard guard: its "
    "always-score argmax match score may not be below the control's by more "
    "than that band. The frozen-pack CoT interface guard is REPORTED for every "
    "arm but does not disqualify -- the staged arm is expected to lose the "
    "interface by construction, and the question is about the terse residue; "
    "what the guard decides is where a placement win may be APPLIED. If the "
    f"leader's margin lands inside the band at {os.environ['WIDE_BENCH_GAMES']} "
    f"games, the leader and the control alone are re-benched at "
    f"{ESCALATE_GAMES} games and the rule is re-applied there. If no arm wins, "
    "placement is neutral: the interleaved default stands and the placement "
    "axis is closed."
)


def _corpus_path(arm: str) -> str:
    return f"{ART}/cotorder_{arm}_dataset.jsonl"


def _arm_status_path(arm: str) -> str:
    return f"{ART}/cotorder_{arm}_sft_status.json"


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
    write_json_atomic(path, obj)


def _count_rows(path: str) -> int:
    n = 0
    with open(path) as f:
        for line in f:
            if line.strip():
                n += 1
    return n


def _read_lines(path: str) -> list[str]:
    with open(path) as f:
        return [ln.strip() for ln in f if ln.strip()]


def _write_lines(path: str, lines: list[str]) -> None:
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        f.write("\n".join(lines) + "\n")
    os.replace(tmp, path)


def _update_campaign(**fields) -> dict:
    """Merge ``fields`` into the campaign doc under the cross-process lock."""
    def mutate(doc: dict) -> dict:
        doc.update(fields)
        doc.setdefault("started",
                       time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))
        return doc

    return update_json_atomic(CAMPAIGN_PATH, mutate, label="cotorder campaign")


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
# Placement geometry (pure -- this is the thing under test)
# --------------------------------------------------------------------------- #
def frontload_positions(total: int, n_cot: int) -> list[int]:
    """Slots for a commentary dose that decays LINEARLY to zero.

    Density starts at ``2f`` and falls to 0 at the end of the run, where
    ``f = n_cot / total`` -- so the mean dose, and therefore the token budget,
    is exactly the interleaved control's. Positions come from the inverse CDF
    of that ramp: ``C(x) = 2f(x - x^2/2total)`` commentary rows fall in the
    first ``x`` slots, so the k-th row goes at
    ``total * (1 - sqrt(1 - (k+0.5)/n_cot))``. Collisions (possible only where
    the ramp is densest) take the next free slot.
    """
    if total <= 0 or n_cot <= 0:
        return []
    if n_cot >= total:
        return list(range(total))
    taken: set[int] = set()
    for k in range(n_cot):
        u = (k + 0.5) / n_cot
        pos = int(total * (1.0 - math.sqrt(max(0.0, 1.0 - u))))
        pos = min(max(pos, 0), total - 1)
        while pos in taken and pos < total - 1:
            pos += 1
        while pos in taken and pos > 0:
            pos -= 1
        taken.add(pos)
    return sorted(taken)


def segment_shares(flags: list[bool], segments: int = 10,
                   cot_weight: float = 1.0,
                   terse_weight: float = 1.0) -> list[float]:
    """Commentary share within each equal segment of the training order.

    With the default weights this is the row share; pass measured mean tokens
    per row to get the TOKEN share, which is the honest one (a commentary row
    costs ~2.8x a terse row).
    """
    n = len(flags)
    out: list[float] = []
    for i in range(segments):
        lo, hi = (i * n) // segments, ((i + 1) * n) // segments
        seg = flags[lo:hi]
        if not seg:
            out.append(0.0)
            continue
        cot = sum(1 for f in seg if f) * cot_weight
        terse = sum(1 for f in seg if not f) * terse_weight
        out.append(round(cot / (cot + terse), 4) if (cot + terse) else 0.0)
    return out


def centre_of_mass(flags: list[bool]) -> float | None:
    """Where the commentary sits, as a fraction of the run (0 = start)."""
    idx = [i for i, f in enumerate(flags) if f]
    if not idx or len(flags) < 2:
        return None
    return round(sum(idx) / len(idx) / (len(flags) - 1), 4)


def _line_digest(lines: list[str]) -> str:
    """Order-independent digest of a multiset of corpus rows."""
    h = sorted(hashlib.sha256(ln.encode()).hexdigest() for ln in lines)
    return hashlib.sha256("".join(h).encode()).hexdigest()


def multiset_digest(paths: list[str]) -> str:
    lines: list[str] = []
    for p in paths:
        lines.extend(_read_lines(p))
    return _line_digest(lines)


# --------------------------------------------------------------------------- #
# Phase 0: supply pre-flight
# --------------------------------------------------------------------------- #
def _preflight_supply() -> dict:
    """The commentary budget must be fillable from UNIQUE rows.

    Placement is only interpretable if every arm sees the same rows once: a
    repeat-filled slice would put duplicate rows at different distances from
    each other in different arms, which is a second variable.
    """
    entry = dataset_registry.get_entry(COT_KEY)
    if not entry:
        raise SystemExit(
            f"Commentary slice {COT_KEY!r} is not in the dataset registry; "
            "refusing to guess its size.")
    supply = int(entry.get("rows") or 0)
    if supply < COT_BUDGET:
        raise SystemExit(
            f"{COT_KEY} has {supply:,} unique rows < the {COT_BUDGET:,} this "
            "campaign needs. Placement must be tested on unique rows -- a "
            "repeat-filled slice makes duplicate spacing a second variable.")
    print(f"[0/6] supply pre-flight: {supply:,} unique rows in {COT_KEY}; "
          f"budget {COT_BUDGET:,} rows ({FRACTION:.0%} of {TOTAL:,}) is unique.")
    return {"cot_key": COT_KEY, "unique_supply_rows": supply,
            "budget_rows": COT_BUDGET, "fill": "unique"}


# --------------------------------------------------------------------------- #
# Phase 1: seed the from-parent arms' state pointers
# --------------------------------------------------------------------------- #
def _parent_state() -> str:
    src = checkpoints.load_pointer(RESUME_FROM)
    if not src:
        raise SystemExit(f"Resume source pointer {RESUME_FROM!r} not found.")
    checkpoints.require_state_checkpoint(src, RESUME_FROM)
    return src


def _seed_pointers() -> str:
    """Seed every arm that starts from the shared parent.

    The staged arm's SECOND phase is deliberately not seeded here: it must
    continue from the commentary stage's own training state, which does not
    exist yet (see :func:`_seed_staged_pointer`).
    """
    src = _parent_state()
    for arm in (MIXED, STAGE_A, FRONT):
        name = PREFIX[arm] + "sft"
        existing = checkpoints.load_pointer(name)
        if existing:
            print(f"[1/6] {name} already seeded -> {existing}")
            continue
        checkpoints.save_pointer(name, src)
        print(f"[1/6] Seeded {name} from {RESUME_FROM}: {src}")
    return src


def _seed_staged_pointer(stage_status: dict) -> str:
    """Point the staged arm's terse phase at the commentary stage's STATE.

    This is what makes the staged arm a continuation rather than a second
    fine-tune: the adapter *and* the Adam state carry over, and the learning
    rate is the same constant every other arm trains at.
    """
    name = PREFIX[STAGED] + "sft"
    existing = checkpoints.load_pointer(name)
    if existing:
        print(f"  staged phase 2 already seeded -> {existing}")
        return existing
    state = (stage_status or {}).get("state_path") or \
        checkpoints.load_pointer(PREFIX[STAGE_A] + "sft")
    if not state:
        raise SystemExit(
            "The commentary stage finished but left no training state to "
            f"continue from ({PREFIX[STAGE_A]}sft is empty).")
    # The terse phase must continue from the commentary stage's *training*
    # state, never a sampler snapshot (shared fail-closed check).
    checkpoints.require_state_checkpoint(state, PREFIX[STAGE_A] + "sft")
    checkpoints.save_pointer(name, state)
    print(f"  staged phase 2 seeded from the commentary stage: {state}")
    return state


# --------------------------------------------------------------------------- #
# Phase 2: the commentary pool (identical bytes for every arm)
# --------------------------------------------------------------------------- #
def _build_cot_pool() -> dict:
    """A seed-shuffled ``COT_BUDGET``-row sub-slice of the commentary slice.

    Same slice, same seed and the same shuffle the dose sweep used, so these
    rows are the first rows of that campaign's pool -- placement is measured on
    the same commentary the dose curve was measured on. The bigger pool is
    tried first purely as a download shortcut: its prefix is bit-identical to
    reshuffling the source slice here.
    """
    meta = COT_POOL_PATH.replace(".jsonl", ".meta.json")
    if os.path.exists(COT_POOL_PATH) and _count_rows(COT_POOL_PATH) == COT_BUDGET:
        dataset_registry.ensure_pushed(COT_POOL_KEY, COT_POOL_PATH, meta, params={})
        print(f"[2/6] commentary pool ready ({COT_BUDGET:,} rows).")
        return {"cot_pool_key": COT_POOL_KEY, "cot_pool_rows": COT_BUDGET}
    if (dataset_registry.pull(COT_POOL_KEY, COT_POOL_PATH, meta)
            and _count_rows(COT_POOL_PATH) == COT_BUDGET):
        print(f"[2/6] commentary pool {COT_POOL_KEY} pulled ({COT_BUDGET:,} rows).")
        return {"cot_pool_key": COT_POOL_KEY, "cot_pool_rows": COT_BUDGET}

    rows: list[str] = []
    source = SUPERPOOL_KEY
    superpool = f"{ART}/cotorder_cot_superpool.jsonl"
    if SUPERPOOL_KEY and dataset_registry.pull(
            SUPERPOOL_KEY, superpool, superpool.replace(".jsonl", ".meta.json")):
        pool = _read_lines(superpool)
        if len(pool) >= COT_BUDGET:
            rows = pool[:COT_BUDGET]
            print(f"[2/6] took the first {COT_BUDGET:,} rows of {SUPERPOOL_KEY} "
                  "(same slice, same seed, same shuffle).")
    if not rows:
        source = COT_KEY
        src = f"{ART}/cotorder_cot_src.jsonl"
        if not os.path.exists(src):
            dataset_registry.pull(COT_KEY, src, src.replace(".jsonl", ".meta.json"))
        if not os.path.exists(src):
            raise SystemExit(
                f"Commentary slice {COT_KEY!r} could not be pulled from the "
                "dataset registry; refusing to regenerate it (the campaign "
                "needs exact bytes).")
        rows = _read_lines(src)
        if len(rows) < COT_BUDGET:
            raise SystemExit(
                f"{COT_KEY} has {len(rows):,} rows < the {COT_BUDGET:,}-row pool.")
        random.Random(SEED).shuffle(rows)
        rows = rows[:COT_BUDGET]
    _write_lines(COT_POOL_PATH, rows)
    params = {"source_key": source, "slice_key": COT_KEY, "seed": SEED,
              "order": "shuffled once; identical rows for every placement arm"}
    with open(meta, "w") as f:
        json.dump({"rows": COT_BUDGET, **params}, f, indent=2)
    dataset_registry.push(COT_POOL_KEY, COT_POOL_PATH, meta, rows=COT_BUDGET,
                          exhausted=False, params=params)
    print(f"[2/6] built commentary pool {COT_POOL_KEY}: {COT_BUDGET:,} rows.")
    return {"cot_pool_key": COT_POOL_KEY, "cot_pool_rows": COT_BUDGET}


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
    """Pure-terse rows for every arm, in one order.

    Built with the dose sweep's geometry (same sources, same top-up, same
    ``POOL_ROWS``-row shuffle at the same seed) and then truncated to this
    campaign's ``TOTAL``, so the terse rows here are the first rows of the ones
    that campaign trained on. The source's own 8% CoT blend is stripped first:
    the only commentary in this experiment is the slice under test.
    """
    if os.path.exists(TERSE_POOL) and _count_rows(TERSE_POOL) == TOTAL:
        print(f"[3/6] terse pool ready ({TOTAL:,} rows).")
        prior = (_read_json(CAMPAIGN_PATH) or {}).get("corpus_report") or {}
        return prior.get("terse_pool") or {"terse_key": TERSE_KEY,
                                           "terse_pool_rows": TOTAL}
    kept, dropped = _strip_cot(_pull_corpus(TERSE_KEY, TERSE_SRC))
    main_rows, topup_rows, topup_dropped = len(kept), 0, 0
    if len(kept) < POOL_ROWS:
        topup_rows = POOL_ROWS - len(kept)
        extra, topup_dropped = _strip_cot(_pull_corpus(TOPUP_KEY, TOPUP_SRC))
        if len(extra) < topup_rows:
            raise SystemExit(
                f"Top-up corpus {TOPUP_KEY} has {len(extra):,} terse rows < the "
                f"{topup_rows:,} needed to reach {POOL_ROWS:,}.")
        random.Random(SEED).shuffle(extra)
        kept += extra[:topup_rows]
    if len(kept) < TOTAL:
        raise SystemExit(f"Terse pool short: {len(kept):,} rows < {TOTAL:,}.")
    random.Random(SEED).shuffle(kept)
    kept = kept[:TOTAL]
    _write_lines(TERSE_POOL, kept)

    eg = 0.0
    for key, rows_kept in ((TERSE_KEY, main_rows), (TOPUP_KEY, topup_rows)):
        if not rows_kept:
            continue
        entry = dataset_registry.get_entry(key) or {}
        params = entry.get("params") or {}
        rows_total = int(entry.get("rows") or 0)
        eg_rows = float(params.get("endgame_rows") or 0)
        if rows_total:
            # scaled twice: the share of the source we kept, then the share of
            # the POOL_ROWS-row shuffle this campaign actually keeps.
            eg += eg_rows * (rows_kept / rows_total) * (TOTAL / POOL_ROWS)
    out = {"terse_key": TERSE_KEY, "terse_pool_rows": TOTAL,
           "shuffle_pool_rows": POOL_ROWS,
           "terse_rows_from_main": main_rows, "terse_rows_from_topup": topup_rows,
           "topup_key": TOPUP_KEY if topup_rows else None,
           "terse_cot_rows_stripped": dropped + topup_dropped,
           "endgame_rows_estimated": int(round(eg)),
           "endgame_fraction_estimated": round(eg / TOTAL, 4) if TOTAL else None}
    print(f"[3/6] terse pool: {TOTAL:,} rows kept from a {POOL_ROWS:,}-row "
          f"shuffle ({main_rows:,} from {TERSE_KEY} + {topup_rows:,} from "
          f"{TOPUP_KEY}; {dropped + topup_dropped:,} pre-existing CoT rows "
          f"stripped; ~{out['endgame_fraction_estimated']:.1%} endgame).")
    return out


# --------------------------------------------------------------------------- #
# Phase 4: three orderings of ONE multiset of rows
# --------------------------------------------------------------------------- #
def _split_control(path: str) -> tuple[list[str], list[str]]:
    """The control corpus's own rows, split into (commentary, terse).

    Deriving the other arms from the CONTROL's lines -- rather than rebuilding
    them from the pools -- is what makes "same rows, different order" true by
    construction instead of by argument.
    """
    cot, terse = [], []
    for line in _read_lines(path):
        (cot if _is_cot_row(json.loads(line)) else terse).append(line)
    return cot, terse


def _build_corpora(cot_pool: dict, pool: dict, supply: dict) -> dict:
    campaign = _read_json(CAMPAIGN_PATH) or {}
    report = campaign.get("corpus_report")
    expected = {MIXED: TOTAL, STAGE_A: COT_BUDGET, STAGED: TERSE_ROWS,
                FRONT: TOTAL}
    if report and all(os.path.exists(_corpus_path(a)) and
                      _count_rows(_corpus_path(a)) == n
                      for a, n in expected.items()):
        print("[4/6] Arm corpora already built; skipping.")
        return report

    # (a) the control, built by the PRODUCTION builder so the interleaved arm
    #     is literally the corpus the standard recipe produces.
    mixed_path = _corpus_path(MIXED)
    _write_lines(mixed_path, _read_lines(TERSE_POOL)[:TOTAL])
    blend = cot_blend.blend_cot_slice(
        mixed_path,
        cot_key=COT_POOL_KEY,
        fraction=FRACTION,
        shuffle_seed=SEED,
        slice_out=COT_POOL_PATH,
        fill="repeat",              # supply == budget, so nothing repeats
        max_repeats=MAX_REPEATS,
    )
    if blend["cot_rows"] != COT_BUDGET or blend["total_rows"] != TOTAL:
        raise SystemExit(
            f"builder produced {blend['cot_rows']:,} CoT rows in "
            f"{blend['total_rows']:,} (expected {COT_BUDGET:,} in {TOTAL:,}) -- "
            "the placement arms must be permutations of an exact budget.")

    # (b) the same rows, re-ordered.
    cot_rows, terse_rows = _split_control(mixed_path)
    if len(cot_rows) != COT_BUDGET or len(terse_rows) != TERSE_ROWS:
        raise SystemExit(
            f"control corpus splits into {len(cot_rows):,} CoT + "
            f"{len(terse_rows):,} terse rows; expected {COT_BUDGET:,} + "
            f"{TERSE_ROWS:,}.")
    _write_lines(_corpus_path(STAGE_A), cot_rows)      # phase 1: commentary only
    _write_lines(_corpus_path(STAGED), terse_rows)     # phase 2: pure terse

    slots = set(frontload_positions(TOTAL, COT_BUDGET))
    if len(slots) != COT_BUDGET:
        raise SystemExit(f"front-weighted schedule placed {len(slots):,} rows, "
                         f"expected {COT_BUDGET:,}.")
    ci, ti, front = iter(cot_rows), iter(terse_rows), []
    for i in range(TOTAL):
        front.append(next(ci) if i in slots else next(ti))
    _write_lines(_corpus_path(FRONT), front)

    # (c) the proof: all three arms are permutations of ONE multiset.
    digests = {
        MIXED: multiset_digest([_corpus_path(MIXED)]),
        STAGED: multiset_digest([_corpus_path(STAGE_A), _corpus_path(STAGED)]),
        FRONT: multiset_digest([_corpus_path(FRONT)]),
    }
    if len(set(digests.values())) != 1:
        raise SystemExit(
            f"the arms are NOT permutations of the same rows: {digests}. "
            "Refusing to train -- the comparison would confound placement "
            "with composition.")
    print(f"[4/6] all three arms hash to one row multiset "
          f"({digests[MIXED][:16]}...): {TERSE_ROWS:,} terse + "
          f"{COT_BUDGET:,} commentary rows, different order only.")

    # (d) where the commentary sits, per arm.
    def flags_of(paths: list[str]) -> list[bool]:
        out: list[bool] = []
        for p in paths:
            out.extend(_is_cot_row(json.loads(ln)) for ln in _read_lines(p))
        return out

    order_flags = {
        MIXED: flags_of([_corpus_path(MIXED)]),
        STAGED: flags_of([_corpus_path(STAGE_A), _corpus_path(STAGED)]),
        FRONT: flags_of([_corpus_path(FRONT)]),
    }
    placement = {a: {"row_share_by_decile": segment_shares(f),
                     "centre_of_mass": centre_of_mass(f)}
                 for a, f in order_flags.items()}
    for a in ARM_NAMES:
        print(f"  {a}: commentary centre of mass "
              f"{placement[a]['centre_of_mass']:.3f} of the run; deciles "
              + " ".join(f"{s:.0%}" for s in
                         placement[a]["row_share_by_decile"]))

    # (e) register every corpus with its placement provenance.
    arms_meta: dict[str, dict] = {}
    for arm in BENCH_TARGETS:
        path = _corpus_path(arm)
        rows = _count_rows(path)
        params = {"arm": arm, "campaign": RUN_ID, "order": ORDER_DESC[arm],
                  "cot_fraction": FRACTION, "cot_budget_rows": COT_BUDGET,
                  "terse_rows": TERSE_ROWS, "rows": rows,
                  "cot": blend if arm == MIXED else None,
                  "terse_source_key": TERSE_KEY, "topup_source_key": TOPUP_KEY,
                  "cot_pool_key": COT_POOL_KEY, "shuffle_seed": SEED,
                  "row_multiset_digest": digests.get(
                      arm if arm in digests else STAGED),
                  "trained_in_file_order": True}
        meta_path = path.replace(".jsonl", ".meta.json")
        with open(meta_path, "w") as f:
            json.dump({"rows": rows, "params": params}, f, indent=2)
        dataset_registry.push(f"cotorder_{arm}_dataset_s{rows}", path, meta_path,
                              rows=rows, exhausted=False, params=params)
        arms_meta[arm] = params
        print(f"  corpus {arm}: {rows:,} rows -> {path}")

    report = {
        "total_rows": TOTAL,
        "control_arm": CONTROL,
        "cot_fraction": FRACTION,
        "cot_budget_rows": COT_BUDGET,
        "terse_rows": TERSE_ROWS,
        "row_multiset_digest": digests[MIXED],
        "arm_digests": digests,
        "placement": placement,
        "cot_pool": cot_pool,
        "terse_pool": pool,
        "supply": supply,
        "arms": arms_meta,
        "steps": dict(STEPS),
        "steps_per_arm": STEPS_TOTAL,
        "trained_examples_per_arm": STEPS_TOTAL * BATCH,
        "identity": (
            "the three arms are permutations of ONE multiset of rows (equal "
            "sorted-line digests), trained in FILE ORDER (SFT_SHUFFLE=0) for "
            "exactly one epoch at a constant learning rate -- so the only "
            "difference between them is where the commentary sits"),
    }
    _update_campaign(corpus_report=report)
    return report


# --------------------------------------------------------------------------- #
# Token accounting: the budgets are provably equal
# --------------------------------------------------------------------------- #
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


def token_budget(terse_tokens: float, cot_tokens: float,
                 cot_rows: int = COT_BUDGET,
                 terse_rows: int = TERSE_ROWS) -> dict:
    """The one budget every arm trains (pure, so it is testable)."""
    t_cot = cot_rows * cot_tokens
    t_terse = terse_rows * terse_tokens
    total = t_cot + t_terse
    return {
        "cot_rows": cot_rows, "terse_rows": terse_rows,
        "row_fraction": round(cot_rows / (cot_rows + terse_rows), 4)
        if (cot_rows + terse_rows) else None,
        "cot_tokens": int(round(t_cot)),
        "terse_tokens": int(round(t_terse)),
        "total_tokens": int(round(total)),
        "token_share": round(t_cot / total, 4) if total else None,
    }


def _token_accounting(sampler_path: str, report: dict) -> dict:
    """Measure the shared budget, and the token profile of each ordering."""
    cached = (_read_json(CAMPAIGN_PATH) or {}).get("token_accounting")
    if cached:
        return cached
    limit = int(os.environ["COTORDER_TOKEN_SAMPLE"])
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
    budget = token_budget(terse_tok, cot_tok)

    # The same tokens, differently placed: token share per decile of the run.
    profile = {}
    for arm in ARM_NAMES:
        paths = ([_corpus_path(STAGE_A), _corpus_path(STAGED)]
                 if arm == STAGED else [_corpus_path(arm)])
        flags: list[bool] = []
        for p in paths:
            flags.extend(_is_cot_row(json.loads(ln)) for ln in _read_lines(p))
        profile[arm] = {
            "token_share_by_decile": segment_shares(
                flags, cot_weight=cot_tok or 1.0, terse_weight=terse_tok or 1.0),
            "centre_of_mass": centre_of_mass(flags),
        }
    acct = {
        "method": method,
        "sample_rows": limit,
        "terse_tokens_per_row": round(terse_tok, 1),
        "cot_tokens_per_row": round(cot_tok, 1),
        "cot_over_terse": round(cot_tok / terse_tok, 2) if terse_tok else None,
        "terse_chars_per_row": round(terse_chars, 1),
        "cot_chars_per_row": round(cot_chars, 1),
        "shared_budget": budget,
        "placement": profile,
        "equal_by_construction": report.get("row_multiset_digest"),
    }
    print(f"  token accounting ({method}): terse {acct['terse_tokens_per_row']} "
          f"tok/row, commentary {acct['cot_tokens_per_row']} tok/row "
          f"(x{acct['cot_over_terse']}); every arm trains "
          f"{budget['total_tokens']:,} tokens, {budget['token_share']:.1%} of "
          "them commentary")
    _update_campaign(token_accounting=acct)
    return acct


# --------------------------------------------------------------------------- #
# Phase 5: train the arms ONE AT A TIME
# --------------------------------------------------------------------------- #
TRAIN_ATTEMPTS      = int(os.environ.get("COTORDER_TRAIN_ATTEMPTS", "10"))
PROVIDER_WAIT_SECS  = int(os.environ.get("COTORDER_PROVIDER_WAIT_SECS", "21600"))
PROBE_EVERY_SECS    = int(os.environ.get("COTORDER_PROBE_EVERY_SECS", "300"))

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


def _adopt_arm(job: train_lanes.TrainJob) -> dict | None:
    """Has this arm already been trained -- in this workspace or any other?"""
    status = train_lanes.adopt(job)
    if status is not None:
        return status
    for e in checkpoints.list_checkpoints(include_archived=True):
        cd = (e.get("metrics") or {}).get("cotorder") or {}
        if cd.get("arm") == job.arm and cd.get("run") == RUN_ID \
                and e.get("sampler_path"):
            return {"done": True, "checkpoint_id": e["id"],
                    "sampler_path": e["sampler_path"]}
    return None


def _train_job(arm: str) -> train_lanes.TrainJob:
    env = [
        ("SFT_RESUME", "1"),         # continue the seeded pointer
        # The whole experiment: the corpus file order IS the training order.
        # With the trainer's own reshuffle on, all three arms would be `mixed`.
        ("SFT_SHUFFLE", "0"),
    ]
    if arm == STAGE_A:
        # A 100-step phase never reaches the campaign's 250-step checkpoint
        # interval, so give it one of its own -- a restart mid-stage should not
        # start over, and phase 2 needs this state to continue from.
        env.append(("SFT_CHECKPOINT_EVERY", "50"))
    return train_lanes.TrainJob(
        arm=arm, prefix=PREFIX[arm], steps=STEPS[arm],
        dataset_path=_corpus_path(arm),
        status_path=_arm_status_path(arm),
        run_id=f"{RUN_ID}_{arm}", campaign=RUN_ID,
        label=f"{RUN_ID}:{arm}", env=tuple(env),
    )


def _train_arms(rs: RunStatus) -> dict[str, dict]:
    """Train every arm in sequence and return their status docs.

    Serial on purpose. The lanes machinery still does the work (adoption,
    liveness, retry, provider preflight) -- it is just handed one job at a
    time, because another campaign may hold the second lane and because
    placement is a within-parent comparison that gains nothing from
    concurrency.
    """
    out: dict[str, dict] = {}
    print(f"[5/6] Training {len(TRAIN_ORDER)} run(s) one at a time "
          f"({STEPS_TOTAL:,} steps per arm, batch {BATCH}) ...")

    def preflight(job: train_lanes.TrainJob) -> bool:
        state = (checkpoints.load_pointer(f"{job.prefix}sft")
                 or checkpoints.load_pointer(RESUME_FROM))
        return _wait_for_provider(state, rs, job.arm)

    for arm in TRAIN_ORDER:
        if arm == STAGED:
            _seed_staged_pointer(out.get(STAGE_A) or {})
        print(f"\n--- {arm}: {ORDER_DESC[arm]} ({STEPS[arm]:,} steps) ---")
        rs.update(phase=f"train_{arm}", force=True)
        got = train_lanes.run_trainings(
            [_train_job(arm)], lanes=1, rs=rs, max_attempts=TRAIN_ATTEMPTS,
            adopt_fn=_adopt_arm, preflight=preflight)
        out[arm] = got[arm]
    return out


# --------------------------------------------------------------------------- #
# Phase 6: benches
# --------------------------------------------------------------------------- #
def _restore_prior_bench(ckpt_id: str, arm: str, key: str, games: int) -> None:
    """Re-annotate the registry from a prior results doc, if it has this bench."""
    entry = checkpoints.get_checkpoint(ckpt_id) or {}
    existing = (entry.get("metrics") or {}).get(key)
    if existing and existing.get("games", 0) >= games:
        return
    prior = ((_read_json(RESULTS_PATH) or {}).get("arms") or {}).get(arm) or {}
    if (prior.get("checkpoint_id") == ckpt_id
            and (prior.get(key) or {}).get("games", 0) >= games):
        print(f"  {key} restored from prior results doc for {ckpt_id}.")
        checkpoints.merge_metrics(ckpt_id, {key: prior[key]})


def _bench_jobs(arms_out: dict, games: int,
                targets: list[str] | None = None) -> list[bench_lanes.BenchJob]:
    """The wide-bench tail: the same gate for every arm, plus the midpoint."""
    jobs: list[bench_lanes.BenchJob] = []
    for arm in (targets or BENCH_TARGETS):
        out = arms_out[arm]
        _restore_prior_bench(out["checkpoint_id"], arm, "wide_bench", games)
        jobs.append(bench_lanes.BenchJob(
            checkpoint_id=out["checkpoint_id"], sampler_path=out["sampler_path"],
            key="wide_bench", games=games, label=f"{arm}:wide_bench",
            campaign=RUN_ID))
        if arm == STAGE_A and not STAGE_ARGMAX:
            continue
        _restore_prior_bench(out["checkpoint_id"], arm, "wide_bench_argmax",
                             ARGMAX_GAMES)
        jobs.append(bench_lanes.BenchJob(
            checkpoint_id=out["checkpoint_id"], sampler_path=out["sampler_path"],
            key="wide_bench_argmax", games=ARGMAX_GAMES,
            env=(("WIDE_BENCH_ARGMAX", "1"),),
            label=f"{arm}:wide_bench_argmax", campaign=RUN_ID))
    return jobs


def _cot_interface_bench(ckpt_id: str, sampler_path: str) -> dict:
    """CoT-prompt interface metrics on the frozen pack, cached on the entry."""
    entry = checkpoints.get_checkpoint(ckpt_id) or {}
    existing = (entry.get("metrics") or {}).get("cot_interface")
    if existing:
        print(f"  cot interface bench already annotated on {ckpt_id}; skipping.")
        return existing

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


def _gain(arms_out: dict, arm: str) -> float | None:
    """Sampled match score vs the control (the primary axis)."""
    v = _metric(arms_out, arm, "wide_bench", "sampled", "match_score")
    c = _metric(arms_out, CONTROL, "wide_bench", "sampled", "match_score")
    if v != v or c != c:
        return None
    return v - c


def leading_candidate(arms_out: dict) -> str | None:
    """The best-scoring placement arm on the primary axis (may be behind)."""
    scored = [(g, a) for a in ARM_NAMES if a != CONTROL
              for g in [_gain(arms_out, a)] if g is not None]
    return max(scored)[1] if scored else None


def needs_escalation(arms_out: dict, thr: float) -> bool:
    """Is the leader's margin too small for this bench size to call?

    Inside the band -- ahead or behind -- means the bench cannot resolve it,
    which is exactly the case more games can fix. A leader that is behind by
    MORE than the band is already resolved: placement lost.
    """
    leader = leading_candidate(arms_out)
    if leader is None:
        return False
    g = _gain(arms_out, leader)
    return g is not None and abs(g) < thr


def _decide(arms_out: dict, thr: float) -> tuple[str, list[str]]:
    """The pre-registered rule. Returns (recommended arm, notes)."""
    notes: list[str] = []
    ctl_argmax = _metric(arms_out, CONTROL, "wide_bench_argmax", "greedy",
                         "match_score")

    def gain(arm: str) -> float | None:
        return _gain(arms_out, arm)

    def guard_ok(arm: str) -> bool:
        a = _metric(arms_out, arm, "wide_bench_argmax", "greedy", "match_score")
        if a == a and ctl_argmax == ctl_argmax and (a - ctl_argmax) < -thr:
            notes.append(
                f"{arm}: shipped-policy (always-score argmax) match "
                f"{a - ctl_argmax:+.2f} vs {CONTROL}, worse than the "
                f"±{thr:.2f} noise band")
            return False
        return True

    # Reported, never disqualifying (see the module docstring's rule 3).
    for arm in ARM_NAMES:
        if arms_out.get(arm, {}).get("cot_guard_ok") is False:
            notes.append(
                f"{arm}: CoT interface guard vs the parent FAILED "
                f"({arms_out[arm].get('cot_guard')}) -- reported, not "
                "disqualifying; it limits where this ordering may be applied")

    candidates = [a for a in ARM_NAMES if a != CONTROL]
    ranked = sorted(candidates,
                    key=lambda a: (-(gain(a) if gain(a) is not None else -9e9)))
    winner, picked_notes = verdict_fallback.pick_guarded_winner(
        ranked, gain, guard_ok, thr)
    notes.extend(picked_notes)
    if winner is None:
        notes.append(
            "PLACEMENT IS NEUTRAL at this budget: neither a commentary-first "
            "stage nor a front-weighted decaying dose beats interleaving "
            "beyond noise, so the builder keeps interleaving and the placement "
            "axis is CLOSED -- the remaining commentary lever is supply, not "
            "position")
        return CONTROL, notes
    # Task #456 corroboration guard (shared with every campaign): placement is
    # a categorical axis, so there is no ordering to check, but any Elo ladder
    # ratings on the arms must still agree with the bench about which arm is
    # best -- a bench win the ladder reverses is "not corroborated", not a win.
    winner, corro, corro_notes = verdict_fallback.corroborate(
        winner, thr,
        control=CONTROL,
        ratings={a: verdict_fallback.registry_elo(
                     (arms_out.get(a) or {}).get("checkpoint_id"))
                 for a in ARM_NAMES},
        label="placement")
    notes.extend(corro_notes)
    if winner is None:
        notes.append(
            f"the bench win did not survive corroboration; the builder "
            f"keeps {CONTROL}")
        return CONTROL, notes
    notes.append(f"{winner} beats {CONTROL} on sampled match beyond the "
                 f"±{thr:.2f} noise band and clears the shipped-policy guard")
    return winner, notes


def _write_verdict(report: dict, arms_out: dict, parent_iface: dict,
                   parent_bench: dict, acct: dict, winner: str,
                   notes: list[str], games: int, escalation: dict) -> str:
    thr = _noise_threshold(games)
    names = ARM_NAMES
    changed = winner != CONTROL

    def _m(arm, key, pol, field):
        return _metric(arms_out, arm, key, pol, field)

    def _row(label, key, pol, field, fmt="{:.0%}", arms=None):
        # Every table here leads with a parent column, so the parent cell is
        # part of the row -- omit it and the arm numbers silently shift one
        # column left and get read against the wrong headers.
        arms = arms or names
        cells = " | ".join(
            (fmt.format(_m(a, key, pol, field))
             if _m(a, key, pol, field) == _m(a, key, pol, field) else "--")
            for a in arms)
        return f"| {label} | {_parent(key, pol, field, fmt)} | {cells} |"

    def _iface_row(label, key, fmt="{:.0%}", arms=None):
        arms = arms or names
        cells = []
        for a in arms:
            v = (arms_out.get(a, {}).get("cot_interface") or {}).get(key)
            cells.append(fmt.format(v) if isinstance(v, (int, float)) else "--")
        pv = (parent_iface or {}).get(key)
        parent_cell = fmt.format(pv) if isinstance(pv, (int, float)) else "--"
        return f"| {label} | {parent_cell} | " + " | ".join(cells) + " |"

    def _pgames(arm):
        g = (arms_out.get(arm, {}).get("wide_bench") or {}).get("games")
        return f"{g}" if g else "--"

    def _parent(key, pol, field, fmt="{:.0%}"):
        v = ((parent_bench.get(key) or {}).get(pol) or {}).get(field)
        return fmt.format(v) if isinstance(v, (int, float)) else "--"

    def _stage(key, pol, field, fmt="{:.0%}"):
        v = _metric(arms_out, STAGE_A, key, pol, field)
        return fmt.format(v) if v == v else "--"

    budget = acct.get("shared_budget") or {}
    placement = report.get("placement") or {}
    header = " | ".join(f"{a}{'*' if a == CONTROL else ''}" for a in names)
    lines = [
        "# Commentary placement: interleaved vs commentary-first vs "
        "front-weighted",
        "",
        (f"**Recommended ordering: `{winner}`** "
         + ("-- placement BEATS interleaving; the corpus builder should emit "
            "this order."
            if changed else
            "(UNCHANGED -- interleaving stays the builder default; placement "
            "is closed FOR CONTINUATIONS, the regime every production corpus "
            "build runs in. Ordering from a FRESH BASE is deliberately left "
            "open -- see Caveats).")),
        "",
        f"- Parent: `{RESUME_FROM}` (`{PARENT_ID}`), continued from state. "
        f"Every arm trains the SAME {TOTAL:,} rows for exactly one epoch "
        f"({STEPS_TOTAL:,} steps x batch {BATCH}) at rank "
        f"{os.environ['LORA_RANK']} and a constant learning rate -- no warmup, "
        "no decay, so ordering is not confounded by a schedule (and "
        "front-loading cannot borrow a high-LR head start).",
        f"- **Same rows, to the byte.** All three arms hash to one row "
        f"multiset (`{str(report.get('row_multiset_digest'))[:16]}...`): "
        f"{report.get('terse_rows', 0):,} terse + "
        f"{report.get('cot_budget_rows', 0):,} commentary rows drawn from "
        f"`{COT_KEY}`. The control is built by the production builder "
        "(`cot_blend`); the other two arms are re-orderings of the control's "
        "own lines, and the campaign refuses to train if the digests differ.",
        "- **The corpus file order IS the training order** (`SFT_SHUFFLE=0`). "
        "The trainer normally reshuffles before batching, which would have "
        "made all three arms the interleaved control.",
        f"- Gate per arm: {games}+{games}-game wide bench (noise band "
        f"~±{thr:.2f}) + a {ARGMAX_GAMES}-game always-score argmax bench (the "
        "shipped policy) + the frozen-pack CoT interface run through "
        "`cot_guard` against the parent.",
        f"- `*` = control (today's interleaved standard). Arms ran one at a "
        "time.",
        "",
        "## Pre-registered rule",
        "",
        f"> {RULE}",
        "",
        "## The three orderings",
        "",
        "| | " + header + " |",
        "|---|" + "---:|" * len(names),
        "| ordering | " + " | ".join(
            ("interleaved" if a == MIXED else
             "commentary block first" if a == STAGED else
             "front-weighted, decaying") for a in names) + " |",
        "| commentary centre of mass | " + " | ".join(
            (f"{(placement.get(a) or {}).get('centre_of_mass'):.2f}"
             if isinstance((placement.get(a) or {}).get("centre_of_mass"), float)
             else "--") for a in names) + " |",
        "| commentary rows | " + " | ".join(
            f"{report.get('cot_budget_rows', 0):,}" for _ in names) + " |",
        "| corpus tokens | " + " | ".join(
            f"{budget.get('total_tokens', 0):,}" for _ in names) + " |",
        "| commentary token share | " + " | ".join(
            (f"{budget.get('token_share'):.1%}"
             if budget.get("token_share") is not None else "--")
            for _ in names) + " |",
        "",
        f"Measured on the actual corpora ({acct.get('method')}, "
        f"{acct.get('sample_rows'):,}-row sample): a commentary row costs "
        f"{acct.get('cot_tokens_per_row')} tokens vs "
        f"{acct.get('terse_tokens_per_row')} for a terse row "
        f"(x{acct.get('cot_over_terse')}) -- which is why the budget is stated "
        "in tokens and held identical, not in rows.",
        "",
        "Commentary ROW share by decile of the run (this is the whole "
        "experiment):",
        "",
        "| arm | " + " | ".join(f"d{i + 1}" for i in range(10)) + " |",
        "|---|" + "---:|" * 10,
    ]
    for a in names:
        deciles = (placement.get(a) or {}).get("row_share_by_decile") or []
        cells = " | ".join(f"{s:.0%}" for s in deciles) or "--"
        lines.append(f"| {a} | {cells} |")
    lines += [
        "",
        f"## Wide bench ({games}+{games} games per arm)",
        "",
        f"| metric | parent | {header} |",
        "|---|---:|" + "---:|" * len(names),
        "| games | " + f"{(parent_bench.get('wide_bench') or {}).get('games', '--')}"
        + " | " + " | ".join(_pgames(a) for a in names) + " |",
        f"| **sampled match score** | {_parent('wide_bench', 'sampled', 'match_score', '{:.2f}')} | "
        + " | ".join(("{:.2f}".format(_m(a, "wide_bench", "sampled", "match_score"))
                      if _m(a, "wide_bench", "sampled", "match_score") ==
                      _m(a, "wide_bench", "sampled", "match_score") else "--")
                     for a in names) + " |",
        f"| sampled completion | {_parent('wide_bench', 'sampled', 'completion_rate')} | "
        + " | ".join(("{:.0%}".format(_m(a, "wide_bench", "sampled", "completion_rate"))
                      if _m(a, "wide_bench", "sampled", "completion_rate") ==
                      _m(a, "wide_bench", "sampled", "completion_rate") else "--")
                     for a in names) + " |",
        _row("sampled blunder rate", "wide_bench", "sampled", "blunder_rate"),
        _row("sampled severe blunders", "wide_bench", "sampled",
             "severe_blunder_rate"),
        f"| greedy match score | {_parent('wide_bench', 'greedy', 'match_score', '{:.2f}')} | "
        + " | ".join(("{:.2f}".format(_m(a, "wide_bench", "greedy", "match_score"))
                      if _m(a, "wide_bench", "greedy", "match_score") ==
                      _m(a, "wide_bench", "greedy", "match_score") else "--")
                     for a in names) + " |",
        f"| greedy completion | {_parent('wide_bench', 'greedy', 'completion_rate')} | "
        + " | ".join(("{:.0%}".format(_m(a, "wide_bench", "greedy", "completion_rate"))
                      if _m(a, "wide_bench", "greedy", "completion_rate") ==
                      _m(a, "wide_bench", "greedy", "completion_rate") else "--")
                     for a in names) + " |",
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
        f"| metric | parent | {header} |",
        "|---|---:|" + "---:|" * len(names),
        f"| argmax match score | {_parent('wide_bench_argmax', 'greedy', 'match_score', '{:.2f}')} | "
        + " | ".join(("{:.2f}".format(_m(a, "wide_bench_argmax", "greedy", "match_score"))
                      if _m(a, "wide_bench_argmax", "greedy", "match_score") ==
                      _m(a, "wide_bench_argmax", "greedy", "match_score") else "--")
                     for a in names) + " |",
        _row("argmax completion", "wide_bench_argmax", "greedy",
             "completion_rate"),
        _row("argmax blunder rate", "wide_bench_argmax", "greedy",
             "blunder_rate"),
        _row("argmax severe blunders", "wide_bench_argmax", "greedy",
             "severe_blunder_rate"),
        "",
        "Forfeit-free by construction (every ply plays a scored legal move), so "
        "this half is NOT survival-confounded -- it is the honest cross-arm "
        "read of how the app would actually play.",
        "",
        "## The commentary stage on its own (the staged arm's midpoint)",
        "",
        "Benched after the commentary-only phase and BEFORE the terse phase, "
        "so the staged arm's starting point is measured rather than assumed. "
        "Pure-commentary diets have collapsed models before (60% -> 25% -> 10% "
        "legality on two other bases), which is why this column exists.",
        "",
        "| metric | parent | after the commentary stage |",
        "|---|---:|---:|",
        f"| sampled match score | {_parent('wide_bench', 'sampled', 'match_score', '{:.2f}')} "
        f"| {_stage('wide_bench', 'sampled', 'match_score', '{:.2f}')} |",
        f"| sampled completion | {_parent('wide_bench', 'sampled', 'completion_rate')} "
        f"| {_stage('wide_bench', 'sampled', 'completion_rate')} |",
        f"| greedy match score | {_parent('wide_bench', 'greedy', 'match_score', '{:.2f}')} "
        f"| {_stage('wide_bench', 'greedy', 'match_score', '{:.2f}')} |",
        f"| greedy completion | {_parent('wide_bench', 'greedy', 'completion_rate')} "
        f"| {_stage('wide_bench', 'greedy', 'completion_rate')} |",
        f"| argmax match score | {_parent('wide_bench_argmax', 'greedy', 'match_score', '{:.2f}')} "
        f"| {_stage('wide_bench_argmax', 'greedy', 'match_score', '{:.2f}')} |",
        f"| CoT greedy legal rate | "
        f"{'{:.0%}'.format(parent_iface['greedy_legal_rate']) if isinstance((parent_iface or {}).get('greedy_legal_rate'), float) else '--'} "
        f"| {'{:.0%}'.format((arms_out.get(STAGE_A, {}).get('cot_interface') or {}).get('greedy_legal_rate')) if isinstance((arms_out.get(STAGE_A, {}).get('cot_interface') or {}).get('greedy_legal_rate'), float) else '--'} |",
        "",
        "## CoT interface (frozen pack; reported, not disqualifying)",
        "",
        "| metric | parent | " + " | ".join(names + [STAGE_A]) + " |",
        "|---|---:|" + "---:|" * (len(names) + 1),
        _iface_row("greedy legal rate", "greedy_legal_rate",
                   arms=names + [STAGE_A]),
        _iface_row("greedy format ok", "greedy_format_ok_rate",
                   arms=names + [STAGE_A]),
        _iface_row("sampled legal rate (serving temp)", "sampled_legal_rate",
                   arms=names + [STAGE_A]),
        _iface_row("grounded claim rate", "grounded_claim_rate",
                   arms=names + [STAGE_A]),
        _iface_row("avg reason chars", "avg_reason_chars", "{:.0f}",
                   arms=names + [STAGE_A]),
        _iface_row("mean regret (cp)", "mean_regret_cp", "{:.0f}",
                   arms=names + [STAGE_A]),
        "",
        "| arm | cot_guard vs parent | detail |",
        "|---|---|---|",
    ]
    for a in names + [STAGE_A]:
        ok = arms_out.get(a, {}).get("cot_guard_ok")
        lines.append(f"| {a} | {'PASS' if ok else 'FAIL' if ok is False else '--'} "
                     f"| {arms_out.get(a, {}).get('cot_guard')} |")
    lines += ["", "## Decision", ""]
    lines += [f"- {n}." for n in notes]
    if escalation.get("arm"):
        lines += [
            "",
            f"- Escalated: `{escalation['arm']}` and the control were "
            f"re-benched at {escalation.get('games')} games because the "
            f"{escalation.get('from_games')}-game margin "
            f"({escalation.get('margin'):+.2f}) sat inside that bench's "
            f"±{escalation.get('from_threshold'):.2f} band. The rule was "
            "re-applied at the larger count.",
        ]
    elif escalation.get("skipped_reason"):
        lines += ["", f"- No escalation: {escalation['skipped_reason']}."]
    lines += [
        "",
        "## What this changes",
        "",
        ("- The corpus builder should emit the winning ORDER, not just the "
         "winning fraction; `cot_blend` currently swaps a tail and reshuffles, "
         "and the trainer reshuffles again, so shipping this needs "
         "`SFT_SHUFFLE=0` plus an ordered builder."
         if changed else
         "- Nothing in the builder: commentary stays interleaved and "
         "`SFT_SHUFFLE` stays at its default (reshuffle ON). The staged mode "
         "and the ordering knob remain available for future curriculum work; "
         "nothing depends on them."),
        ("- Placement joins dose as a measured axis."
         if changed else
         "- **Placement is CLOSED for continuations.** Position was worth "
         "nothing beyond noise at this budget, so no future *continuation* "
         "should re-open it by intuition. In this regime the remaining "
         "commentary lever is SUPPLY (more unique rows), not POSITION and not "
         "FRACTION (COTDOSE_VERDICT closed that at 8%)."),
        ("- **Left open on purpose: ordering from a fresh base.** Every arm "
         "here continues from a parent that already absorbed ~8% interleaved "
         "commentary across its whole lineage, so a commentary-first block is "
         "a tail on a saturated model, not an initialization. That version of "
         "the question is untested and expensive (see Caveats); it is parked "
         "for a future run, not closed by this one."),
        "",
        "## Caveats",
        "",
        f"- {games}+{games} games per arm: differences inside ±{thr:.2f} are "
        "ties. The leading arm was escalated when its margin fell inside the "
        f"{os.environ['WIDE_BENCH_GAMES']}-game band, which is the only way a "
        "small real effect could have been caught here.",
        "- One parent, one budget, one epoch, one seed. A single-seed A/B "
        "cannot separate a small placement effect from run-to-run variance; "
        "what it can do -- and did -- is bound how large any effect can be.",
        f"- **A continuation, not a from-scratch run.** Every arm starts from "
        f"`{RESUME_FROM}`, matching the whole family of fixed-budget "
        "commentary A/Bs (the CoT A/B, the dose sweep, the fill A/B and the "
        "raw-text A/B are all 160k-400k-row continuations) so these numbers "
        "sit beside the existing 8% control. Re-running the three orderings "
        "on a fresh base is not a drop-in swap: the from-scratch lineage "
        "reads sampled match 0.04 at 10M rows, so at this budget all three "
        "arms would sit on the bench floor and resolve nothing. That "
        "experiment needs millions of rows per arm and completion/legality as "
        "its primary metric -- which is why it is parked rather than run.",
        "- The commentary stage is 8% of the run by construction (that is the "
        "settled dose). A LONGER commentary stage is not what this measured, "
        "and prior pure-commentary scaling says it would collapse the model, "
        "not help it.",
        "- Terse-first / commentary-last was deliberately not run: the final "
        "phase is known to dominate the interface, so that ordering trades "
        "terse strength for chain-of-thought and answers a different question.",
        "",
        "No arm is promoted to serving default by this campaign; promotion is "
        "a separate, explicit decision.",
        "",
        "(Auto-generated at campaign completion.)",
    ]
    text = "\n".join(lines) + "\n"
    verdict_tables.write(VERDICT_PATH, text)
    print(f"\n{text}")
    return (f"commentary placement -> {winner}"
            + ("" if changed else " (unchanged: interleaved; axis closed)"))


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
        tail = stat.rpartition(")")[2].split()
        if len(tail) < 20:
            continue
        out.append((pid, int(tail[1]), int(tail[19]), cmd))
    return out


def _runs_module(cmd: str, module: str) -> bool:
    """True for ``python ... -m <module>`` -- and nothing else."""
    tok = cmd.split()
    if not tok or "python" not in os.path.basename(tok[0]):
        return False
    return "-m" in tok and module in tok


def stale_instances(table, me: int, my_start: int) -> list[int]:
    """PIDs of OLDER campaign processes and their trainer children, kids first."""
    parent_of = {pid: ppid for pid, ppid, _s, _c in table}
    ancestors, walk = set(), parent_of.get(me)
    while walk and walk not in ancestors:
        ancestors.add(walk)
        walk = parent_of.get(walk)
    victims = [pid for pid, _ppid, start, cmd in table
               if pid != me and pid not in ancestors and start < my_start
               and _runs_module(cmd, "chess_trainer.cotorder_run")]
    kids = [pid for pid, ppid, _start, cmd in table
            if ppid in victims and _runs_module(cmd, "chess_trainer.sft_train")]
    shells: list[int] = []
    for pid, ppid, _start, _cmd in table:
        if pid in victims and ppid > 1 and ppid != me \
                and ppid not in ancestors and ppid not in shells:
            shells.append(ppid)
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
def _collect_benches(arms_out: dict, games: int, rs: RunStatus,
                     targets: list[str] | None = None) -> None:
    """Run (or adopt) every gate for ``targets`` and fold it into arms_out."""
    results = bench_lanes.run_benches(_bench_jobs(arms_out, games, targets),
                                      rs=rs)
    for arm in (targets or BENCH_TARGETS):
        out = arms_out[arm]
        out["wide_bench"] = results[(out["checkpoint_id"], "wide_bench")]
        if (out["checkpoint_id"], "wide_bench_argmax") in results:
            out["wide_bench_argmax"] = results[
                (out["checkpoint_id"], "wide_bench_argmax")]


def _escalate(arms_out: dict, thr: float, rs: RunStatus) -> dict:
    """Re-bench the leading arm and the control at the larger game count.

    The decision is recorded in the campaign doc BEFORE the re-bench, because
    the 150-game annotation overwrites the 50-game one: a restart must escalate
    the same pair, not re-derive it from numbers that have since changed.
    """
    prior = (_read_json(CAMPAIGN_PATH) or {}).get("escalation") or {}
    if prior.get("arm"):
        leader = prior["arm"]
        print(f"  escalation already decided: {leader} vs {CONTROL} at "
              f"{prior.get('games')} games.")
    else:
        if not needs_escalation(arms_out, thr):
            leader = leading_candidate(arms_out)
            g = _gain(arms_out, leader) if leader else None
            reason = (
                f"the leading arm ({leader}) is {g:+.2f} vs the control, "
                f"outside the ±{thr:.2f} band, so more games cannot change the "
                "call" if leader and g is not None else
                "no placement arm produced a comparable sampled match score")
            print(f"  no escalation: {reason}")
            return {"skipped_reason": reason}
        leader = leading_candidate(arms_out)
        prior = {"arm": leader, "games": ESCALATE_GAMES,
                 "from_games": int(os.environ["WIDE_BENCH_GAMES"]),
                 "from_threshold": round(thr, 4),
                 "margin": round(_gain(arms_out, leader), 4)}
        _update_campaign(escalation=prior)
        print(f"  escalating {leader} and {CONTROL} to {ESCALATE_GAMES} games: "
              f"the {prior['from_games']}-game margin ({prior['margin']:+.2f}) "
              f"is inside the ±{thr:.2f} band.")
    rs.update(phase="bench_escalated", force=True)
    _collect_benches(arms_out, ESCALATE_GAMES, rs, targets=[CONTROL, leader])
    return prior


def main() -> None:
    _terminate_stale_instances()
    if not _check_launch_allowed():
        sys.exit(0)

    cfg = Config()
    total_steps = sum(STEPS[a] for a in TRAIN_ORDER)
    print("=" * 70)
    print(f"COMMENTARY PLACEMENT A/B  arms={ARM_NAMES}  corpus={TOTAL:,}/arm "
          f"({COT_BUDGET:,} commentary rows = {FRACTION:.0%})  "
          f"exposure={STEPS_TOTAL * BATCH:,} ex/arm  from {RESUME_FROM}  "
          f"rank={cfg.lora_rank} batch={cfg.sft_batch_size} "
          f"lr={cfg.sft_learning_rate}")
    print("=" * 70)
    _update_campaign(state="in_progress", arms=ARM_NAMES, control=CONTROL,
                     total_rows=TOTAL, cot_fraction=FRACTION,
                     cot_budget_rows=COT_BUDGET, rule=RULE,
                     orderings=ORDER_DESC)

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
        acct = _token_accounting(parent_entry["sampler_path"], report)

        # One tokenizer fetch for the whole campaign.
        train_lanes.warm_tokenizer(checkpoints.load_pointer(RESUME_FROM))

        trained = _train_arms(rs)
        arms_out: dict[str, dict] = {}
        for arm in BENCH_TARGETS:
            status = trained[arm]
            arms_out[arm] = {"checkpoint_id": status["checkpoint_id"],
                             "sampler_path": status["sampler_path"],
                             "order": ORDER_DESC[arm],
                             "steps": STEPS[arm]}

        rs.update(phase="bench", force=True)
        parent_iface = _cot_interface_bench(PARENT_ID,
                                            parent_entry["sampler_path"])
        games = int(os.environ["WIDE_BENCH_GAMES"])
        _collect_benches(arms_out, games, rs)
        # Snapshot the first round before any escalation overwrites the
        # registry annotation, so both game counts survive in the results doc.
        base_bench = {a: arms_out[a].get("wide_bench") for a in BENCH_TARGETS}
        _update_campaign(bench_first_round=base_bench)

        for arm in BENCH_TARGETS:
            out = arms_out[arm]
            print(f"\nCoT interface for {arm} ({out['checkpoint_id']}) ...")
            out["cot_interface"] = _cot_interface_bench(
                out["checkpoint_id"], out["sampler_path"])
            guard, ok = cot_guard.cot_guard(parent_iface, out["cot_interface"])
            out["cot_guard"], out["cot_guard_ok"] = guard, ok

        thr = _noise_threshold(games)
        escalation = _escalate(arms_out, thr, rs)
        if escalation.get("arm"):
            games = ESCALATE_GAMES
            thr = _noise_threshold(games)
        for arm in BENCH_TARGETS:
            arms_out[arm]["wide_bench_first_round"] = base_bench.get(arm)

        winner, notes = _decide(arms_out, thr)
        parent_bench = {k: (parent_entry.get("metrics") or {}).get(k) or {}
                        for k in ("wide_bench", "wide_bench_argmax")}
        rec = _write_verdict(report, arms_out, parent_iface, parent_bench, acct,
                             winner, notes, games, escalation)

        for arm in BENCH_TARGETS:
            out = arms_out[arm]
            wb = out.get("wide_bench") or {}
            checkpoints.annotate_checkpoint(
                out["checkpoint_id"], merge=True,
                label=(f"Commentary-placement arm {arm} ({ORDER_DESC[arm]}; "
                       f"{COT_BUDGET:,} commentary rows of {TOTAL // 1000}k, "
                       f"from {RESUME_FROM}) sampled match "
                       f"{((wb.get('sampled') or {}).get('match_score'))}"),
                metrics={"cotorder": {"arm": arm, "run": RUN_ID,
                                      "order": ORDER_DESC[arm],
                                      "cot_fraction": FRACTION,
                                      "cot_rows": COT_BUDGET,
                                      "steps": STEPS[arm],
                                      "cot_guard": out.get("cot_guard"),
                                      "cot_guard_ok": out.get("cot_guard_ok")}},
            )

        slim = {}
        for a, o in arms_out.items():
            iface = o.get("cot_interface") or {}
            slim[a] = {k: v for k, v in o.items() if k != "cot_interface"}
            slim[a]["cot_interface"] = {k: v for k, v in iface.items()
                                        if k != "per_position"}
        _write_json(RESULTS_PATH, {
            "corpus_report": report,
            "token_accounting": acct,
            "parent_id": PARENT_ID,
            "parent_wide_bench": parent_bench,
            "parent_cot_interface": {k: v for k, v in (parent_iface or {}).items()
                                     if k != "per_position"},
            "control_arm": CONTROL,
            "rule": RULE,
            "arms": slim,
            "resolved_games": games,
            "noise_threshold": thr,
            "escalation": escalation,
            "recommended_arm": winner,
            "placement_matters": winner != CONTROL,
            "decision_notes": notes,
        })
        _update_campaign(state="done", recommendation=rec,
                         recommended_arm=winner)
        rs.finish(note=f"cotorder complete: {rec}")
        print(f"\nCampaign complete: {rec}")
    except (Exception, SystemExit) as e:
        if not (isinstance(e, SystemExit) and e.code in (0, None)):
            rs.fail(str(e))
        raise


if __name__ == "__main__":
    main()
