"""
commrep_run.py -- stretching scarce human commentary: the repetition A/B
========================================================================

Task #403. Human commentary is the best CoT regularizer we have (the
commentary slice beat the gpt-generated slice beyond noise, sampled match 0.54
vs 0.36 -- COT_AB_VERDICT.md) and it is genuinely finite: after mining
annotated PGNs, Lichess studies, author exports, broadcasts, books and CC
YouTube transcripts the corpus holds ~163k unique rows, and supply-side
additions are deep into diminishing returns.

The standard ~8% blend therefore runs out: a 2M-row corpus already wants
160k CoT rows, and the next big run (the ~30% endgame recipe) is exactly that
regime. When the budget outgrows supply the builder can repeat commentary
rows, pad with a slice that failed the CoT gate, or shrink the blend -- and
until now it silently shrank (``min(slice_rows, budget)``). This campaign
measures which is right, at a fixed budget, and encodes the answer.

Design (the fixed-budget A/B geometry the cot_ab / egsweep campaigns use):

* **Parent:** production champion ``commscale5_sft`` (registry default
  ``commscale5_sft-3e25da17``), continued from its *state* checkpoint -- every
  arm warm-starts from the same weights + optimizer state.
* **Simulated scarcity:** the blend budget is 8% of 160k = 12,800 rows and the
  arms' unique supply is capped at 3,200 rows -- a 4x shortfall, the worst
  case the data-constrained scaling literature still calls "nearly as good as
  fresh data". Scarcity is simulated (a seeded sub-slice) rather than real
  because the real 163k supply only binds above ~2M rows/corpus, which is a
  ~20x more expensive experiment; what transfers is the *repetition factor*,
  not the absolute row count.
* **Arms (fixed 160k-row budget each, identical hyperparameters, same shuffle
  seed, same terse pool, trained serially):**

  - ``rep4``   -- the 3,200 unique rows repeated x4 to fill the 12,800-row
    budget (``COT_FILL=repeat``).
  - ``shrink`` -- the 3,200 unique rows only; the other 9,600 budget rows stay
    ordinary terse rows (``COT_FILL=shrink``: today's silent behaviour).
  - ``fresh``  -- 12,800 unique commentary rows: the no-scarcity **reference
    ceiling**, not a candidate default (by definition unavailable when supply
    is short). ``fresh - winner`` is the measured cost of scarcity.
  - ``gptpad`` -- optional third leg (``COMMREP_GPTPAD=1``): 3,200 commentary
    rows + 9,600 rows of the gpt slice that failed the CoT gate.

  The slices are NESTED (the 3,200 are the first rows of the 12,800) and every
  arm's terse rows are a prefix of ONE shared pool, so arms differ only in what
  fills the blend budget.
* **Corpora are built by the production builder** (``cot_blend``), so the A/B
  tests the code path the verdict configures, and each arm's supply/budget/
  fill provenance lands in the dataset registry under ``blend:<corpus>``.
* **Benches per arm:** the standard 50+50 wide bench (greedy + shipped sampled
  policy: completion, match score, blunder rates) plus the CoT-interface bench
  on the frozen pack (legal/format rate, reason chars, groundedness, paired
  regret) run through ``cot_guard`` against the parent -- protecting that
  interface is the blend's whole job.

**Decision rule (pre-registered, before any arm was trained):**

1. Candidates are the *available-under-scarcity* strategies: ``rep4``,
   ``shrink`` (and ``gptpad`` when armed). ``fresh`` is a reference only.
2. Any candidate whose CoT interface fails ``cot_guard`` vs the parent is
   disqualified -- the blend exists to protect that interface.
3. Primary axis: wide-bench **sampled match score**. If one surviving
   candidate leads the others beyond the bench's noise band, it wins.
4. If the survivors are within noise of each other, the tie-break is CoT
   interface health (greedy CoT legal rate, then grounded claim rate). Still
   tied inside 5pp -> ``repeat``, because filling the budget keeps the corpus
   at the ~8% composition the blend standard was actually validated at, while
   shrinking silently changes it.

The winner becomes ``cot_blend.DEFAULT_FILL_STRATEGY``; the losers stay
available behind explicit ``COT_FILL=`` opt-ins. Verdict:
``docs/research/COMMREP_VERDICT.md``. No arm is promoted to serving default.

Launch (arm-file guarded; the campaign is finished, so it no longer owns a
workflow -- point any spare launcher workflow at ``chess_trainer.commrep_run``
to re-run it, e.g. for the unmeasured gpt-padded arm)::

    touch chess-trainer/artifacts/.arm-commrep
    # then restart that workflow

Once in flight (campaign doc says in_progress) a restart resumes WITHOUT the
arm file; only a fresh campaign requires arming.

Env (all defaulted):
  COMMREP_TOTAL_ROWS    160000   fixed per-arm row budget
  COMMREP_SUPPLY_ROWS   3200     simulated unique commentary supply
  COMMREP_GPTPAD        0        add the gpt-padded arm
  COT_KEY               commentary_cot_cp15_v7   commentary source slice
  COT_FRACTION          0.08     the standard blend budget
  COMMREP_PAD_KEY       mixfrontier_cot_gpt-5.6-luna_cp40_mp40_s9000
  COMMREP_TERSE_KEY     egsweep_eg30_dataset_s400000   shared terse pool
  RESUME_FROM_POINTER   commscale5_sft
  PARENT_ID             commscale5_sft-3e25da17
  LORA_RANK             128      must match the lineage
  WIDE_BENCH_GAMES      50       per-arm final gate
  SFT_BATCH_SIZE        128
  RUN_ID                commrep
"""

from __future__ import annotations

import json
import os
import random
import subprocess
import sys
import time

_DEFAULTS = {
    "COMMREP_TOTAL_ROWS":   "160000",
    "COMMREP_SUPPLY_ROWS":  "3200",
    "COMMREP_GPTPAD":       "0",
    "COT_KEY":              "commentary_cot_cp15_v7",
    "COT_FRACTION":         "0.08",
    "COMMREP_PAD_KEY":      "mixfrontier_cot_gpt-5.6-luna_cp40_mp40_s9000",
    "COMMREP_TERSE_KEY":    "egsweep_eg30_dataset_s400000",
    "RESUME_FROM_POINTER":  "commscale5_sft",
    "PARENT_ID":            "commscale5_sft-3e25da17",
    "LORA_RANK":            "128",
    "WIDE_BENCH_GAMES":     "50",
    "SFT_BATCH_SIZE":       "128",
    "SFT_EPOCHS":           "1",
    "SFT_BENCH_EVERY":      "500",
    "SFT_CHECKPOINT_EVERY": "250",
    "RUN_ID":               "commrep",
}
for _k, _v in _DEFAULTS.items():
    os.environ.setdefault(_k, _v)
# The orchestrator must NOT run under a namespace: per-arm prefixes are passed
# explicitly to the trainer subprocesses.
os.environ.pop("CKPT_PREFIX", None)
# Arms set their own fill strategy explicitly; a stray env default must never
# decide an arm's corpus.
os.environ.pop("COT_FILL", None)

ART          = "chess-trainer/artifacts"
ARM_FILE     = f"{ART}/.arm-commrep"
TOTAL        = int(os.environ["COMMREP_TOTAL_ROWS"])
SUPPLY       = int(os.environ["COMMREP_SUPPLY_ROWS"])
COT_KEY      = os.environ["COT_KEY"]
FRACTION     = float(os.environ["COT_FRACTION"])
PAD_SRC_KEY  = os.environ["COMMREP_PAD_KEY"]
TERSE_KEY    = os.environ["COMMREP_TERSE_KEY"]
RESUME_FROM  = os.environ["RESUME_FROM_POINTER"]
PARENT_ID    = os.environ["PARENT_ID"]
BATCH        = int(os.environ["SFT_BATCH_SIZE"])
RUN_ID       = os.environ["RUN_ID"]
WITH_GPTPAD  = os.environ["COMMREP_GPTPAD"] not in ("", "0", "false", "False")
SEED         = 403          # one seed for slices and shuffles: identical geometry
MAX_REPEATS  = 4            # the literature's "still worth it" ceiling

BUDGET       = int(round(FRACTION * TOTAL))
if SUPPLY >= BUDGET:
    raise SystemExit(
        f"COMMREP_SUPPLY_ROWS={SUPPLY:,} >= blend budget {BUDGET:,}: there is "
        "no shortfall to test. Lower the supply or raise the budget.")

# (name, checkpoint prefix, cot slice rows, fill strategy)
ARMS: list[tuple[str, str, int, str]] = [
    ("rep4",   "cmr4_", SUPPLY, "repeat"),
    ("shrink", "cmsh_", SUPPLY, "shrink"),
    ("fresh",  "cmfr_", BUDGET, "unique"),
]
if WITH_GPTPAD:
    ARMS.append(("gptpad", "cmgp_", SUPPLY, "pad"))
# Reference arms are measured but can never become the default.
REFERENCE_ARMS = {"fresh"}

CAMPAIGN_PATH = f"{ART}/commrep_campaign.json"
TERSE_SRC     = f"{ART}/commrep_terse_src.jsonl"
TERSE_POOL    = f"{ART}/commrep_terse_pool.jsonl"
RESULTS_PATH  = "chess-trainer/docs/research/commrep_results.json"
VERDICT_PATH  = "chess-trainer/docs/research/COMMREP_VERDICT.md"

from chess_trainer import checkpoints            # noqa: E402
from chess_trainer import cot_blend              # noqa: E402
from chess_trainer import cot_guard              # noqa: E402
from chess_trainer import dataset_registry       # noqa: E402
from chess_trainer import verdict_tables         # noqa: E402
from chess_trainer.config import Config          # noqa: E402
from chess_trainer.run_status import RunStatus    # noqa: E402


def _corpus_path(arm: str) -> str:
    return f"{ART}/commrep_{arm}_dataset.jsonl"


def _slice_key(rows: int) -> str:
    """Registry key for the nested commentary sub-slices (deterministic)."""
    return f"{COT_KEY}_shufsub{rows}_seed{SEED}"


def _pad_key() -> str:
    return f"{PAD_SRC_KEY}_shufsub{BUDGET - SUPPLY}_seed{SEED}"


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
            print(f"[1/5] {name} already seeded -> {existing}")
            continue
        checkpoints.save_pointer(name, src)
        print(f"[1/5] Seeded {name} from {RESUME_FROM}: {src}")
    return src


# --------------------------------------------------------------------------- #
# Phase 2: the nested CoT sub-slices (deterministic, registry-keyed)
# --------------------------------------------------------------------------- #
def _slice_path(key: str) -> str:
    return f"{ART}/commrep_slice_{key}.jsonl"


def _pull_or_build_subslice(src_key: str, rows: int, key: str,
                            prefix_of: str | None = None) -> str:
    """A seed-deterministic shuffled sub-slice, mirrored under its own key.

    ``prefix_of`` nests slices exactly: the smaller slice is the first ``rows``
    lines of the bigger one, so the scarce-supply arms train on a strict subset
    of what the ``fresh`` reference sees.
    """
    out = _slice_path(key)
    meta = out.replace(".jsonl", ".meta.json")
    if os.path.exists(out) and _count_rows(out) == rows:
        dataset_registry.ensure_pushed(key, out, meta, params={})
        return out
    if dataset_registry.pull(key, out, meta) and _count_rows(out) == rows:
        print(f"[2/5] slice {key} pulled from object storage ({rows:,} rows).")
        return out

    if prefix_of is not None:
        with open(prefix_of) as f:
            lines = [ln.strip() for ln in f if ln.strip()][:rows]
        params = {"source_slice": os.path.basename(prefix_of),
                  "order": "first N rows (nested prefix)"}
    else:
        src = _slice_path(src_key)
        if not os.path.exists(src):
            dataset_registry.pull(src_key, src, src.replace(".jsonl", ".meta.json"))
        if not os.path.exists(src):
            raise SystemExit(
                f"Source slice {src_key!r} could not be pulled from the dataset "
                "registry; refusing to regenerate (the A/B needs exact bytes).")
        with open(src) as f:
            all_lines = [ln.strip() for ln in f if ln.strip()]
        if len(all_lines) < rows:
            raise SystemExit(
                f"Source slice {src_key} has {len(all_lines):,} rows < {rows:,}.")
        idx = sorted(random.Random(SEED).sample(range(len(all_lines)), rows))
        lines = [all_lines[i] for i in idx]
        params = {"source_key": src_key, "seed": SEED,
                  "order": "source order preserved"}
    if len(lines) != rows:
        raise SystemExit(f"slice {key}: built {len(lines):,} rows, want {rows:,}.")
    tmp = out + ".tmp"
    with open(tmp, "w") as f:
        f.write("\n".join(lines) + "\n")
    os.replace(tmp, out)
    with open(meta, "w") as f:
        json.dump({"rows": rows, **params}, f, indent=2)
    dataset_registry.push(key, out, meta, rows=rows, exhausted=False, params=params)
    print(f"[2/5] built slice {key}: {rows:,} rows -> {out}")
    return out


def _build_slices() -> dict:
    fresh_path = _pull_or_build_subslice(COT_KEY, BUDGET, _slice_key(BUDGET))
    _pull_or_build_subslice(COT_KEY, SUPPLY, _slice_key(SUPPLY),
                            prefix_of=fresh_path)
    out = {"commentary_source": COT_KEY,
           "fresh_key": _slice_key(BUDGET), "fresh_rows": BUDGET,
           "supply_key": _slice_key(SUPPLY), "supply_rows": SUPPLY}
    if WITH_GPTPAD:
        _pull_or_build_subslice(PAD_SRC_KEY, BUDGET - SUPPLY, _pad_key())
        out.update({"pad_source": PAD_SRC_KEY, "pad_key": _pad_key(),
                    "pad_rows": BUDGET - SUPPLY})
    return out


# --------------------------------------------------------------------------- #
# Phase 3: one shared terse pool (CoT rows stripped out)
# --------------------------------------------------------------------------- #
def _is_cot_row(obj: dict) -> bool:
    return obj.get("prompt", "").rstrip().endswith("Reasoning:")


def _build_terse_pool() -> dict:
    """Pure-terse rows for every arm, from ONE registry corpus.

    The source is the ~30%-endgame arm of the endgame-composition sweep -- the
    composition the next big run will use -- with its own 8% CoT blend removed
    so the only CoT rows in this campaign are the ones under test. The rows are
    fresh for this lineage's parent (``commscale5_sft`` predates them) and,
    more importantly, IDENTICAL across arms, which is what the A/B needs.
    """
    need = TOTAL  # every arm's corpus is a prefix of this pool
    if os.path.exists(TERSE_POOL) and _count_rows(TERSE_POOL) >= need:
        print(f"[3/5] terse pool ready ({_count_rows(TERSE_POOL):,} rows).")
        return {"terse_key": TERSE_KEY, "terse_pool_rows": _count_rows(TERSE_POOL)}
    if not os.path.exists(TERSE_SRC):
        dataset_registry.pull(TERSE_KEY, TERSE_SRC,
                              TERSE_SRC.replace(".jsonl", ".meta.json"))
    if not os.path.exists(TERSE_SRC):
        raise SystemExit(
            f"Terse source corpus {TERSE_KEY!r} could not be pulled from the "
            "dataset registry; refusing to build a different pool.")
    kept, dropped = [], 0
    with open(TERSE_SRC) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            if _is_cot_row(json.loads(line)):
                dropped += 1
                continue
            kept.append(line)
    if len(kept) < need:
        raise SystemExit(
            f"Terse pool short: {len(kept):,} rows < {need:,} needed.")
    random.Random(SEED).shuffle(kept)
    tmp = TERSE_POOL + ".tmp"
    with open(tmp, "w") as f:
        f.write("\n".join(kept) + "\n")
    os.replace(tmp, TERSE_POOL)
    print(f"[3/5] terse pool: {len(kept):,} rows from {TERSE_KEY} "
          f"({dropped:,} pre-existing CoT rows stripped) -> {TERSE_POOL}")
    return {"terse_key": TERSE_KEY, "terse_pool_rows": len(kept),
            "terse_cot_rows_stripped": dropped}


# --------------------------------------------------------------------------- #
# Phase 4: build the arm corpora THROUGH the production blend builder
# --------------------------------------------------------------------------- #
def _build_corpora(slices: dict, pool: dict) -> dict:
    campaign = _read_json(CAMPAIGN_PATH) or {}
    report = campaign.get("corpus_report")
    if report and all(os.path.exists(_corpus_path(a)) and
                      _count_rows(_corpus_path(a)) == TOTAL for a, _, _, _ in ARMS):
        print(f"[4/5] Arm corpora already built ({TOTAL:,} rows each); skipping.")
        return report

    with open(TERSE_POOL) as f:
        terse = [ln.strip() for ln in f if ln.strip()][:TOTAL]
    if len(terse) < TOTAL:
        raise SystemExit(f"Terse pool short: {len(terse):,} < {TOTAL:,}.")

    arms_meta: dict[str, dict] = {}
    for arm, _, slice_rows, fill in ARMS:
        path = _corpus_path(arm)
        rows = list(terse)
        random.Random(SEED).shuffle(rows)  # same seed: same schedule geometry
        tmp = path + ".tmp"
        with open(tmp, "w") as f:
            f.write("\n".join(rows) + "\n")
        os.replace(tmp, path)
        # The production builder does the tail swap, so this A/B exercises the
        # exact code path the verdict configures.
        key = _slice_key(slice_rows)
        blend = cot_blend.blend_cot_slice(
            path,
            cot_key=key,
            fraction=FRACTION,
            shuffle_seed=SEED,
            slice_out=_slice_path(key),
            fill="repeat" if fill == "unique" else fill,
            max_repeats=MAX_REPEATS,
            pad_key=_pad_key() if fill == "pad" else None,
        )
        if fill == "unique" and blend["fill_strategy"] != "unique":
            raise SystemExit(
                f"arm {arm} was meant to have ample supply but the builder "
                f"reported {blend['fill_strategy']}; check the slice rows.")
        if fill != "unique" and blend["fill_strategy"] != fill:
            raise SystemExit(
                f"arm {arm}: builder used {blend['fill_strategy']}, not {fill}.")
        meta_path = path.replace(".jsonl", ".meta.json")
        params = {"arm": arm, "fill": fill, "cot": blend,
                  "terse_source_key": TERSE_KEY, "shuffle_seed": SEED,
                  "supply_rows": slice_rows, "budget_rows": BUDGET}
        with open(meta_path, "w") as f:
            json.dump({"rows": TOTAL, "params": params}, f, indent=2)
        dataset_registry.push(f"commrep_{arm}_dataset_s{TOTAL}", path, meta_path,
                              rows=TOTAL, exhausted=False, params=params)
        arms_meta[arm] = params
        print(f"  arm {arm}: {TOTAL - blend['cot_rows']:,} terse + "
              f"{blend['cot_rows']:,} CoT rows "
              f"({blend['unique_cot_rows']:,} unique, fill={blend['fill_strategy']})")

    report = {
        "total_rows": TOTAL,
        "budget_rows": BUDGET,
        "cot_fraction": FRACTION,
        "unique_supply_rows": SUPPLY,
        "shortfall_factor": round(BUDGET / SUPPLY, 2),
        "max_repeats": MAX_REPEATS,
        **slices, **pool,
        "arms": arms_meta,
        "steps_per_arm": (TOTAL + BATCH - 1) // BATCH,
        "disjointness": (
            "every arm draws its terse rows from ONE shuffled pool (the "
            f"{TERSE_KEY} corpus with its own CoT blend stripped) and its CoT "
            "rows from nested prefixes of one seeded commentary sub-slice, so "
            "the arms differ ONLY in what fills the blend budget"),
    }
    _update_campaign(corpus_report=report)
    return report


# --------------------------------------------------------------------------- #
# Phase 5: train the arms serially (standard campaign env contract)
# --------------------------------------------------------------------------- #
def _train_arm(arm: str, prefix: str, steps: int, step_offset: int,
               total_steps: int, rs: RunStatus) -> dict:
    status_path = f"{ART}/commrep_{arm}_sft_status.json"
    status = _read_json(status_path)
    if status and status.get("done") and status.get("checkpoint_id"):
        print(f"[5/5] Arm {arm} already trained "
              f"(ckpt {status['checkpoint_id']}); skipping.")
        return status
    # Fresh-workspace resume: the git-tracked registry is the durable record.
    for e in checkpoints.list_checkpoints(include_archived=True):
        cr = (e.get("metrics") or {}).get("commrep") or {}
        if cr.get("arm") == arm and e.get("sampler_path"):
            print(f"[5/5] Arm {arm} already trained per registry "
                  f"({e['id']}); skipping.")
            return {"done": True, "checkpoint_id": e["id"],
                    "sampler_path": e["sampler_path"]}
    print(f"[5/5] Training arm {arm} ({steps:,} steps, batch {BATCH}, "
          f"prefix {prefix}) ...")
    env = dict(os.environ)
    env.update({
        "CKPT_PREFIX":      prefix,
        "SFT_DATASET_PATH": _corpus_path(arm),
        "SFT_STATUS_PATH":  status_path,
        "RUN_ID":           RUN_ID,
        "RUN_TOTAL_STEPS":  str(total_steps),
        "RUN_STEP_OFFSET":  str(step_offset),
        "RUN_FINISH":       "0",
        "SFT_RESUME":       "1",       # continue the seeded per-arm state pointer
        "SFT_MODES":        "terse,cot",  # every arm carries a CoT blend
    })
    env.pop("DATASET_PATH", None)
    rs.update(phase=f"train_{arm}", force=True)
    proc = subprocess.run(
        [sys.executable, "-u", "-m", "chess_trainer.sft_train"], env=env)
    if proc.returncode != 0:
        raise SystemExit(f"arm {arm} trainer exited with {proc.returncode}")
    status = _read_json(status_path)
    if not (status and status.get("done") and status.get("checkpoint_id")
            and status.get("sampler_path")):
        raise SystemExit(
            f"arm {arm} trainer returned 0 but {status_path} is not marked "
            "done with a checkpoint; refusing to guess.")
    return status


# --------------------------------------------------------------------------- #
# Benches
# --------------------------------------------------------------------------- #
def _run_wide_bench(ckpt_id: str, sampler_path: str, arm: str) -> dict | None:
    games = int(os.environ["WIDE_BENCH_GAMES"])
    entry = checkpoints.get_checkpoint(ckpt_id) or {}
    existing = (entry.get("metrics") or {}).get("wide_bench")
    if existing and existing.get("games", 0) >= games:
        print(f"  wide bench already annotated on {ckpt_id}; skipping.")
        return existing
    prior = ((_read_json(RESULTS_PATH) or {}).get("arms") or {}).get(arm) or {}
    if (prior.get("checkpoint_id") == ckpt_id
            and (prior.get("wide_bench") or {}).get("games", 0) >= games):
        print(f"  wide bench restored from prior results doc for {ckpt_id}.")
        checkpoints.annotate_checkpoint(
            ckpt_id, metrics={"wide_bench": prior["wide_bench"]})
        return prior["wide_bench"]
    env = dict(os.environ)
    env.pop("CKPT_PREFIX", None)
    env.update({
        "WIDE_BENCH_SAMPLER": sampler_path,
        "WIDE_BENCH_CHECKPOINT_ID": ckpt_id,
        "WIDE_BENCH_GAMES": str(games),
        "RUN_ID": f"widebench_{ckpt_id}",
    })
    proc = subprocess.run(
        [sys.executable, "-u", "-m", "chess_trainer.wide_bench"], env=env)
    if proc.returncode != 0:
        raise SystemExit(f"wide_bench for {ckpt_id} exited with {proc.returncode}")
    entry = checkpoints.get_checkpoint(ckpt_id) or {}
    return (entry.get("metrics") or {}).get("wide_bench")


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


INTERFACE_TIE_PP = 0.05  # CoT legal/grounded gap that counts as a real difference


def _decide(arms_out: dict, thr: float) -> tuple[str, list[str]]:
    """The pre-registered rule. Returns (winning fill strategy, notes)."""
    notes: list[str] = []
    fill_of = {a: f for a, _, _, f in ARMS}
    candidates = [a for a, _, _, _ in ARMS if a not in REFERENCE_ARMS]

    survivors = []
    for a in candidates:
        guard_ok = arms_out[a].get("cot_guard_ok")
        if guard_ok is False:
            notes.append(
                f"{a} DISQUALIFIED: CoT interface guard failed vs the parent "
                f"({arms_out[a].get('cot_guard')})")
            continue
        survivors.append(a)
    if not survivors:
        notes.append("every candidate failed the CoT interface guard; keeping "
                     "the pre-campaign default (shrink)")
        return "shrink", notes

    def _sampled_match(a):
        v = ((arms_out[a].get("wide_bench") or {}).get("sampled") or {}).get(
            "match_score")
        return float("nan") if v is None else v

    ranked = sorted(survivors, key=lambda a: -_sampled_match(a))
    best = ranked[0]
    if len(ranked) == 1:
        notes.append(f"only {best} cleared the interface guard")
        return fill_of[best], notes

    margin = _sampled_match(best) - _sampled_match(ranked[1])
    if margin == margin and margin >= thr:
        notes.append(
            f"{best} leads {ranked[1]} on sampled match by {margin:+.2f} "
            f"(beyond the ±{thr:.2f} noise band)")
        return fill_of[best], notes

    notes.append(
        f"sampled match is a TIE across {', '.join(ranked)} "
        f"(spread {margin:+.2f} <= ±{thr:.2f}); falling back to the CoT "
        "interface tie-break")

    def _iface(a, key):
        v = (arms_out[a].get("cot_interface") or {}).get(key)
        return float("nan") if v is None else v

    for key, label in (("greedy_legal_rate", "greedy CoT legal rate"),
                       ("grounded_claim_rate", "grounded claim rate")):
        ordered = sorted(ranked, key=lambda a: -_iface(a, key))
        gap = _iface(ordered[0], key) - _iface(ordered[1], key)
        if gap == gap and gap >= INTERFACE_TIE_PP:
            notes.append(f"{ordered[0]} wins the tie-break on {label} "
                         f"({gap:+.1%} vs {ordered[1]})")
            return fill_of[ordered[0]], notes
        notes.append(f"{label}: within {INTERFACE_TIE_PP:.0%} across arms")

    notes.append("full tie -> repeat, per the pre-registered rule (filling the "
                 "budget keeps the corpus at the validated ~8% composition)")
    return "repeat", notes


def _write_verdict(report: dict, arms_out: dict, parent_iface: dict,
                   winner: str, notes: list[str]) -> str:
    games = int(os.environ["WIDE_BENCH_GAMES"])
    thr = _noise_threshold(games)
    names = [a for a, _, _, _ in ARMS]
    fill_of = {a: f for a, _, _, f in ARMS}

    def _m(arm, pol, key):
        v = ((arms_out[arm].get("wide_bench") or {}).get(pol) or {}).get(key)
        return float("nan") if v is None else v

    def _row(label, pol, key, fmt="{:.0%}"):
        cells = " | ".join(
            (fmt.format(_m(a, pol, key)) if _m(a, pol, key) == _m(a, pol, key)
             else "--") for a in names)
        return f"| {label} | {cells} |"

    def _iface_row(label, key, fmt="{:.0%}"):
        cells = []
        for a in names:
            v = (arms_out[a].get("cot_interface") or {}).get(key)
            cells.append(fmt.format(v) if isinstance(v, (int, float)) else "--")
        pv = parent_iface.get(key)
        parent_cell = fmt.format(pv) if isinstance(pv, (int, float)) else "--"
        return f"| {label} | {parent_cell} | " + " | ".join(cells) + " |"

    winner_arm = next((a for a in names if fill_of[a] == winner), None)
    cost = None
    if winner_arm and "fresh" in arms_out:
        d = _m("fresh", "sampled", "match_score") - _m(winner_arm, "sampled", "match_score")
        if d == d:
            cost = d

    header = " | ".join(
        f"{a} ({fill_of[a]}{'*' if a in REFERENCE_ARMS else ''})" for a in names)
    lines = [
        "# Scarce-commentary fill verdict (task #403)",
        "",
        f"**Default when the CoT blend budget exceeds unique supply: "
        f"`{winner}`** (`cot_blend.DEFAULT_FILL_STRATEGY`; the others stay "
        "available via `COT_FILL=`).",
        "",
        f"- Parent: `{RESUME_FROM}` (`{PARENT_ID}`), continued from state; "
        f"{TOTAL:,} rows/arm, 1 epoch, rank {os.environ['LORA_RANK']}, batch "
        f"{BATCH}, identical hyperparameters, same shuffle seed.",
        f"- Budget: {FRACTION:.0%} of {TOTAL:,} = {BUDGET:,} CoT rows; "
        f"simulated unique supply {SUPPLY:,} rows "
        f"(x{report['shortfall_factor']:.0f} shortfall) from `{COT_KEY}`.",
        f"- Terse rows: one shared pool from `{TERSE_KEY}` "
        f"({report.get('terse_cot_rows_stripped', 0):,} pre-existing CoT rows "
        "stripped), identical across arms.",
        f"- Gate: {games}+{games}-game wide bench per arm "
        f"(noise band ~±{thr:.2f} on rates/match) + the frozen-pack CoT "
        "interface run through `cot_guard` against the parent.",
        "- `*` = reference arm: `fresh` shows what the same budget buys when "
        "supply is NOT short, so it is measured but can never be the default.",
        "",
        f"## Wide bench ({games}+{games} games per arm)",
        "",
        f"| metric | {header} |",
        "|---|" + "---:|" * len(names),
        _row("sampled match score", "sampled", "match_score", "{:.2f}"),
        _row("sampled completion", "sampled", "completion_rate"),
        _row("sampled blunder rate", "sampled", "blunder_rate"),
        _row("sampled severe blunders", "sampled", "severe_blunder_rate"),
        _row("greedy match score", "greedy", "match_score", "{:.2f}"),
        _row("greedy completion", "greedy", "completion_rate"),
        _row("greedy blunder rate", "greedy", "blunder_rate"),
        _row("greedy median forfeit ply", "greedy", "median_forfeit_ply", "{:.0f}"),
        "",
        "Move-quality numbers are survival-confounded across arms that finish "
        "different fractions of their games: read them next to completion "
        "rate and forfeit ply, not alone.",
        "",
        "## CoT interface (frozen pack; the blend's actual job)",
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
        ok = arms_out[a].get("cot_guard_ok")
        lines.append(f"| {a} | {'PASS' if ok else 'FAIL' if ok is False else '--'} "
                     f"| {arms_out[a].get('cot_guard')} |")
    lines += [
        "",
        "## Decision",
        "",
    ]
    lines += [f"- {n}." for n in notes]
    if cost is not None:
        lines += [
            "",
            f"Cost of scarcity: the `fresh` reference (12,800 unique rows) is "
            f"{cost:+.2f} sampled match vs the winning strategy "
            f"({'within' if abs(cost) < thr else 'beyond'} the ±{thr:.2f} "
            "noise band).",
        ]
    lines += [
        "",
        "## What changed in the builder",
        "",
        f"- `cot_blend.DEFAULT_FILL_STRATEGY = \"{winner}\"`; "
        "`COT_FILL=repeat|shrink|pad` overrides per run, `COT_MAX_REPEATS` "
        f"caps repetition (default {MAX_REPEATS}), `COT_PAD_KEY` names the "
        "padding slice (padding hard-fails without one).",
        "- Every build prints unique supply vs budget and the fill strategy, "
        "and records them in the dataset registry under `blend:<corpus>`.",
        "",
        "## Caveats",
        "",
        f"- Scarcity is simulated: {SUPPLY:,} unique rows repeated to a "
        f"{BUDGET:,}-row budget reproduces the *repetition factor* of the real "
        "regime (~163k unique rows in a >2M-row corpus), not its absolute "
        "diversity. A 4x repeat of 163k distinct rows is strictly more diverse "
        "than what was tested here, so this is the conservative end.",
        f"- {games}+{games} games per arm: differences inside ±{thr:.2f} are "
        "ties, and this campaign is powered to detect a strategy that *breaks* "
        "the blend, not to split hairs between two working ones.",
        "",
        "No arm is promoted to serving default by this campaign; promotion is "
        "a separate, explicit decision.",
        "",
        "(Auto-generated at campaign completion.)",
    ]
    text = "\n".join(lines) + "\n"
    verdict_tables.write(VERDICT_PATH, text)
    print(f"\n{text}")
    return f"fill strategy -> {winner}"


# --------------------------------------------------------------------------- #
# main
# --------------------------------------------------------------------------- #
def main() -> None:
    if not _check_launch_allowed():
        sys.exit(0)

    cfg = Config()
    steps_per_arm = (TOTAL + BATCH - 1) // BATCH
    total_steps = steps_per_arm * len(ARMS)
    print("=" * 70)
    print(f"SCARCE-COMMENTARY FILL A/B  arms={[a for a, _, _, _ in ARMS]} "
          f"budget={TOTAL:,}/arm  blend={BUDGET:,} rows  supply={SUPPLY:,} "
          f"(x{BUDGET / SUPPLY:.0f} short)  from {RESUME_FROM}  "
          f"rank={cfg.lora_rank} batch={cfg.sft_batch_size} "
          f"lr={cfg.sft_learning_rate}")
    print("=" * 70)
    _update_campaign(state="in_progress", arms=[a for a, _, _, _ in ARMS],
                     total_rows=TOTAL, budget_rows=BUDGET, supply_rows=SUPPLY)

    rs = RunStatus(RUN_ID, kind="sft", phase="seed_pointers",
                   total_steps=total_steps,
                   bench_every=int(os.environ["SFT_BENCH_EVERY"]))
    try:
        _seed_pointers()
        rs.update(phase="corpora", force=True)
        slices = _build_slices()
        pool = _build_terse_pool()
        report = _build_corpora(slices, pool)

        arms_out: dict[str, dict] = {}
        for idx, (arm, prefix, _, fill) in enumerate(ARMS):
            status = _train_arm(arm, prefix, steps_per_arm,
                                idx * steps_per_arm, total_steps, rs)
            arms_out[arm] = {"checkpoint_id": status["checkpoint_id"],
                             "sampler_path": status["sampler_path"],
                             "fill": fill}

        rs.update(phase="bench", force=True)
        parent_entry = checkpoints.get_checkpoint(PARENT_ID)
        if not parent_entry:
            raise SystemExit(f"Parent registry entry {PARENT_ID!r} not found.")
        parent_iface = _cot_interface_bench(PARENT_ID, parent_entry["sampler_path"])

        for arm, _, _, _ in ARMS:
            out = arms_out[arm]
            print(f"\nBenching arm {arm} ({out['checkpoint_id']}) ...")
            out["wide_bench"] = _run_wide_bench(
                out["checkpoint_id"], out["sampler_path"], arm)
            out["cot_interface"] = _cot_interface_bench(
                out["checkpoint_id"], out["sampler_path"])
            guard, ok = cot_guard.cot_guard(parent_iface, out["cot_interface"])
            out["cot_guard"], out["cot_guard_ok"] = guard, ok

        thr = _noise_threshold(int(os.environ["WIDE_BENCH_GAMES"]))
        winner, notes = _decide(arms_out, thr)
        rec = _write_verdict(report, arms_out, parent_iface, winner, notes)

        for arm, _, slice_rows, fill in ARMS:
            out = arms_out[arm]
            wb = out.get("wide_bench") or {}
            prior = (checkpoints.get_checkpoint(out["checkpoint_id"]) or {}
                     ).get("metrics") or {}
            checkpoints.annotate_checkpoint(
                out["checkpoint_id"],
                label=(f"Commentary-fill A/B arm {arm} (fill={fill}, "
                       f"{slice_rows:,} unique CoT rows -> {BUDGET:,}-row "
                       f"budget, {TOTAL // 1000}k rows, from {RESUME_FROM}) "
                       f"sampled match "
                       f"{((wb.get('sampled') or {}).get('match_score'))}"),
                metrics={**prior, "wide_bench": wb,
                         "commrep": {"arm": arm, "fill": fill,
                                     "unique_cot_rows": slice_rows,
                                     "budget_rows": BUDGET,
                                     "cot_guard": out.get("cot_guard"),
                                     "cot_guard_ok": out.get("cot_guard_ok")}},
            )

        slim = {a: {k: v for k, v in o.items() if k != "cot_interface"}
                for a, o in arms_out.items()}
        for a, o in arms_out.items():
            iface = o.get("cot_interface") or {}
            slim[a]["cot_interface"] = {k: v for k, v in iface.items()
                                        if k != "per_position"}
        _write_json(RESULTS_PATH, {
            "corpus_report": report,
            "parent_id": PARENT_ID,
            "parent_cot_interface": {k: v for k, v in parent_iface.items()
                                     if k != "per_position"},
            "arms": slim,
            "noise_threshold": thr,
            "winning_fill_strategy": winner,
            "decision_notes": notes,
        })
        _update_campaign(state="done", recommendation=rec,
                         winning_fill_strategy=winner)
        rs.finish(note=f"commrep complete: {rec}")
        print(f"\nCampaign complete: {rec}")
    except (Exception, SystemExit) as e:
        if not (isinstance(e, SystemExit) and e.code in (0, None)):
            rs.fail(str(e))
        raise


if __name__ == "__main__":
    main()
