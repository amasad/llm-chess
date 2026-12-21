"""
egsweep_run.py -- endgame-composition sweep: find where the fraction saturates
==============================================================================

Task #371. Endgame-heavy data is the best-evidenced completion lever we have
(the 30M continuation's 31.5%%-endgame incremental slice took greedy completion
20%% -> 35-46%%), but the composition curve has only two points (~2%% and
~21-31%%) and volume changed alongside composition in both. This campaign runs
the controlled experiment: at a FIXED budget, from the SAME parent, with
identical hyperparameters, only the endgame fraction of the incremental corpus
moves.

Design (mirrors the cot_ab/mistake_scale fixed-budget A/B geometry):

* **Parent:** the production champion ``commscale5_sft`` (registry default
  ``commscale5_sft-3e25da17``), continued from its *state* checkpoint -- every
  arm warm-starts from the same weights + optimizer state.
* **Arms (fixed ``EGSWEEP_TOTAL_ROWS`` budget each, default 400k):**

  - ``ctl``  -- 0%% added endgame (the natural ~2%% of the general tail): the
    composition control at this budget/parent.
  - ``eg30`` -- 30%% of the pre-blend corpus is fresh Syzygy rows (the 30M
    incremental recipe's neighbourhood).
  - ``eg45`` -- 45%%.
  - ``eg60`` -- 60%%.

  Arms are NESTED for maximal pairing: every arm's general rows are the first
  ``TOTAL - eg_rows`` of the SAME fresh general tail, and every arm's endgame
  rows are the first ``eg_rows`` of the SAME fresh Syzygy slice. Same shuffle
  seed, same LoRA rank/batch/LR, 1 epoch each, trained serially.
* **CoT blend:** every arm gets the standard ~8%% blend
  (:mod:`chess_trainer.cot_blend`, fixed-budget tail swap). The swap runs on
  the *shuffled* mixed corpus, so it removes a proportional mix of general and
  endgame rows -- the post-blend endgame share is ``fraction * 0.92`` and both
  numbers are reported.
* **Disjointness:** general rows are cache tail ``[GENERAL_OFFSET_ROWS,
  +TOTAL)`` -- default offset 38,920,000 = past every row any prior lineage
  consumed (high-water mark: commscale5's 36.92M + 2M). The endgame slice is a
  NEW seed lineage (seed base 2000, chunked caches seed 2000, 2001, ...),
  FEN-deduped against every prior ``endgame_seed*`` registry cache AND every
  <=5-piece FEN in the general cache rows ``[0, offset+TOTAL)``.
* **Benches (per arm):** the standard 50+50 wide bench (greedy + shipped
  sampled policy; completion, match score, blunder rates, median forfeit ply)
  plus a terse-interface frozen-pack eval whose **midgame-stratum regret** is
  compared PAIRED (both-legal intersection) against the parent -- the
  middlegame-strength cost check, immune to the development-eval survival
  confound.
* **Verdict:** ``docs/research/EGSWEEP_VERDICT.md`` -- the composition-vs-
  completion curve, the saturation call, and a recommended default endgame
  fraction for future corpus builds. No arm is promoted to serving default.

Launch (arm-file guarded workflow "Endgame Sweep")::

    touch chess-trainer/artifacts/.arm-egsweep
    # then restart the workflow

Once in flight (campaign doc says in_progress) a restart resumes WITHOUT the
arm file; only a fresh campaign requires arming.

Env (all defaulted):
  EGSWEEP_TOTAL_ROWS     400000     fixed per-arm row budget
  EGSWEEP_FRACTIONS      0,0.30,0.45,0.60   pre-blend endgame fractions
  EGSWEEP_SEED_BASE      2000       fresh Syzygy cache seed lineage
  EGSWEEP_CHUNK_ROWS     60000      rows per endgame cache chunk (loss cap)
  GENERAL_OFFSET_ROWS    38920000   cache rows consumed by all prior lineages
  RESUME_FROM_POINTER    commscale5_sft   parent state pointer for ALL arms
  PARENT_ID              commscale5_sft-3e25da17  registry baseline entry
  COT_KEY                commentary_cot_cp15_v5   (the production blend slice)
  LORA_RANK              128        must match the lineage
  PUBLIC_MIN_DEPTH       20         must match the cache key
  WIDE_BENCH_GAMES       50         per-arm final gate
  SFT_BATCH_SIZE         128
  SFT_BENCH_EVERY        500
  RUN_ID                 egsweep
"""

from __future__ import annotations

import json
import math
import os
import random
import subprocess
import sys
import time

_DEFAULTS = {
    "EGSWEEP_TOTAL_ROWS":   "400000",
    "EGSWEEP_FRACTIONS":    "0,0.30,0.45,0.60",
    "EGSWEEP_SEED_BASE":    "2000",
    "EGSWEEP_CHUNK_ROWS":   "60000",
    "GENERAL_OFFSET_ROWS":  "38920000",
    "RESUME_FROM_POINTER":  "commscale5_sft",
    "PARENT_ID":            "commscale5_sft-3e25da17",
    "COT_KEY":              "commentary_cot_cp15_v5",
    "LORA_RANK":            "128",
    "PUBLIC_MIN_DEPTH":     "20",
    "WIDE_BENCH_GAMES":     "50",
    "SFT_BATCH_SIZE":       "128",
    "SFT_EPOCHS":           "1",
    "SFT_BENCH_EVERY":      "500",
    "SFT_CHECKPOINT_EVERY": "250",
    "RUN_ID":               "egsweep",
}
for k, v in _DEFAULTS.items():
    os.environ.setdefault(k, v)
# The orchestrator itself must NOT run under a namespace: per-arm prefixes are
# passed explicitly to the trainer subprocesses.
os.environ.pop("CKPT_PREFIX", None)

ART         = "chess-trainer/artifacts"
ARM_FILE    = f"{ART}/.arm-egsweep"
TOTAL       = int(os.environ["EGSWEEP_TOTAL_ROWS"])
SEED_BASE   = int(os.environ["EGSWEEP_SEED_BASE"])
CHUNK_ROWS  = int(os.environ["EGSWEEP_CHUNK_ROWS"])
GEN_OFFSET  = int(os.environ["GENERAL_OFFSET_ROWS"])
MIN_DEPTH   = int(os.environ["PUBLIC_MIN_DEPTH"])
RESUME_FROM = os.environ["RESUME_FROM_POINTER"]
PARENT_ID   = os.environ["PARENT_ID"]
BATCH       = int(os.environ["SFT_BATCH_SIZE"])
RUN_ID      = os.environ["RUN_ID"]
SHUFFLE_SEED = 371  # one seed for every arm: identical schedule geometry

FRACTIONS = [float(x) for x in os.environ["EGSWEEP_FRACTIONS"].split(",")]
if sorted(FRACTIONS) != FRACTIONS or len(set(FRACTIONS)) != len(FRACTIONS):
    raise SystemExit(f"EGSWEEP_FRACTIONS must be strictly increasing: {FRACTIONS}")
if FRACTIONS[-1] >= 0.9:
    raise SystemExit("Endgame fraction >= 0.9 leaves no room for the CoT blend "
                     "and general rows; refusing.")


def _arm_name(f: float) -> str:
    return "ctl" if f == 0 else f"eg{round(f * 100):02d}"


def _arm_prefix(f: float) -> str:
    # ctl -> egc_, eg30 -> eg30_, ... (unique per arm; pointer = <prefix>sft)
    return "egc_" if f == 0 else f"eg{round(f * 100):02d}_"


# (name, prefix, fraction, corpus path)
ARMS = [(_arm_name(f), _arm_prefix(f), f, f"{ART}/egsweep_{_arm_name(f)}_dataset.jsonl")
        for f in FRACTIONS]
if len({p for _, p, _, _ in ARMS}) != len(ARMS):
    raise SystemExit("Arm prefixes collide; adjust EGSWEEP_FRACTIONS.")

EG_NEED = max(int(round(f * TOTAL)) for f in FRACTIONS)

CAMPAIGN_PATH = f"{ART}/egsweep_campaign.json"
EG_SLICE_OUT  = f"{ART}/egsweep_endgame_slice.jsonl"
RESULTS_PATH  = "chess-trainer/docs/research/egsweep_results.json"
VERDICT_PATH  = "chess-trainer/docs/research/EGSWEEP_VERDICT.md"

from chess_trainer import consumption_ledger
from chess_trainer import checkpoints
from chess_trainer import cot_blend
from chess_trainer import dataset_registry
from chess_trainer import public_data_pipeline as general
from chess_trainer import tablebase_pipeline as endgame
from chess_trainer import verdict_fallback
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
# Phase 2a: general cache (tail must exist; we never top up blind)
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
    if rows < need_total:
        raise SystemExit(
            f"General cache has {rows:,} rows < needed {need_total:,} "
            f"(offset {GEN_OFFSET:,} + budget {TOTAL:,}). The cache should "
            "already extend past this point; refusing a blind top-up."
        )
    print(f"  general cache has {rows:,} rows (need {need_total:,}); ok.")
    return cache_path


def _piece_count(fen: str) -> int:
    return sum(c.isalpha() for c in fen.split(" ", 1)[0])


# --------------------------------------------------------------------------- #
# Phase 2b: fresh, provably disjoint Syzygy slice (nested across arms)
# --------------------------------------------------------------------------- #
def _slice_key() -> str:
    return f"egsweep_endgame_slice_seed{SEED_BASE}_s{EG_NEED}"


def _prior_endgame_keys() -> list[str]:
    """Every prior endgame cache lineage in the git-tracked dataset registry,
    excluding our own seed lineage (>= SEED_BASE)."""
    keys = []
    for entry in dataset_registry.list_datasets():
        key = entry.get("key") or ""
        if not key.startswith("endgame_seed"):
            continue
        try:
            seed = int(key[len("endgame_seed"):].split("_")[0])
        except ValueError:
            continue
        if seed < SEED_BASE or seed >= SEED_BASE + 1000:
            keys.append(key)
    return sorted(keys)


def _build_endgame_slice(rs: RunStatus) -> dict:
    meta_path = EG_SLICE_OUT.replace(".jsonl", ".meta.json")
    existing = _read_json(meta_path)
    if (existing and existing.get("rows") == EG_NEED
            and os.path.exists(EG_SLICE_OUT)
            and _count_rows(EG_SLICE_OUT) == EG_NEED):
        dataset_registry.ensure_pushed(_slice_key(), EG_SLICE_OUT, meta_path,
                                       params=existing.get("params") or {})
        print(f"[2/5] Endgame slice already built ({EG_NEED:,} rows); skipping.")
        return existing
    if dataset_registry.pull(_slice_key(), EG_SLICE_OUT, meta_path):
        got = _count_rows(EG_SLICE_OUT)
        if got == EG_NEED:
            print(f"[2/5] Endgame slice pulled from object storage ({got:,} rows).")
            return _read_json(meta_path) or {"rows": got}
        print(f"  pulled slice has {got:,} rows != {EG_NEED:,}; rebuilding.")

    print(f"[2/5] Building fresh Syzygy slice: {EG_NEED:,} rows, seed lineage "
          f"{SEED_BASE}+, deduped against every prior endgame cache and the "
          f"general cache's <=5-piece FENs ...")
    t0 = time.time()

    # Exclusion set 1: every FEN in every prior endgame cache lineage.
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

    # Exclusion set 2: every <=5-piece FEN in general rows [0, offset+TOTAL).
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

    # Generate in independent chunk caches (seed 2000, 2001, ...): each chunk
    # is durable + mirrored on completion, capping restart loss at one chunk.
    syzygy_path = os.environ.get("SYZYGY_PATH", endgame.DEFAULT_SYZYGY_PATH)
    endgame.ensure_tablebases(syzygy_path)
    accepted = 0
    chunk_seeds: list[int] = []
    tmp = EG_SLICE_OUT + ".tmp"
    with open(tmp, "w") as out:
        seed_i = SEED_BASE
        while accepted < EG_NEED:
            if seed_i >= SEED_BASE + 200:
                raise SystemExit(
                    f"Endgame generation exhausted at {accepted:,}/{EG_NEED:,} "
                    "rows after 200 chunk seeds; refusing a short slice.")
            want = min(CHUNK_ROWS, EG_NEED - accepted)
            got = 0
            # generate_examples dedupes served rows against `excl` (growing
            # the chunk cache as needed) and mirrors each chunk cache itself.
            for ex in endgame.generate_examples(
                num_positions=want, syzygy_path=syzygy_path, seed=seed_i,
                seen_fens=excl,
            ):
                out.write(ex.to_json() + "\n")
                got += 1
            accepted += got
            chunk_seeds.append(seed_i)
            print(f"  chunk seed {seed_i}: +{got:,} rows "
                  f"({accepted:,}/{EG_NEED:,} total, "
                  f"{(time.time()-t0)/60:.0f} min)", flush=True)
            rs.update(phase="endgame_slice", force=True,
                      metrics={"endgame_rows": accepted})
            seed_i += 1
    os.replace(tmp, EG_SLICE_OUT)

    params = {
        "seed_base": SEED_BASE, "chunk_seeds": chunk_seeds,
        "chunk_rows": CHUNK_ROWS, "win_bias": 0.75,
        "excluded_prior_endgame_fens": n_prior,
        "excluded_small_general_fens": n_small,
        "general_scan_rows": need_total,
        "prior_endgame_keys": prior_keys,
    }
    meta = {"rows": EG_NEED, "params": params,
            "gen_hours": round((time.time() - t0) / 3600, 2)}
    with open(meta_path, "w") as f:
        json.dump(meta, f, indent=2)
    dataset_registry.push(_slice_key(), EG_SLICE_OUT, meta_path,
                          rows=EG_NEED, exhausted=False, params=params)
    print(f"  slice done: {EG_NEED:,} rows in {meta['gen_hours']:.1f} h "
          f"(seeds {chunk_seeds[0]}..{chunk_seeds[-1]}) -> {EG_SLICE_OUT}")
    return meta


# --------------------------------------------------------------------------- #
# Phase 3: build the arm corpora (nested general prefix + nested endgame slice)
# --------------------------------------------------------------------------- #
def _build_corpora(rs: RunStatus) -> dict:
    campaign = _read_json(CAMPAIGN_PATH) or {}
    report = campaign.get("corpus_report")
    # The ledger, not this module's historical constant, decides where the
    # fresh terse tail starts: GENERAL_OFFSET_ROWS was correct the day it
    # was written and every later run moved the mark past it.
    global GEN_OFFSET
    GEN_OFFSET = consumption_ledger.campaign_offset(
        GEN_OFFSET, rows=TOTAL, label='egsweep_run',
        report=report, corpora=[path for _, _, _, path in ARMS])

    if report and all(
        os.path.exists(p) and _count_rows(p) == TOTAL for _, _, _, p in ARMS
    ):
        print(f"[3/5] Arm corpora already built ({TOTAL:,} rows each); skipping.")
        return report

    rs.update(phase="corpora", force=True)
    cache_path = _general_cache_path(GEN_OFFSET + TOTAL)
    resample = general._realistic_counters_enabled(None)
    gen_lines: list[str] = []
    with open(cache_path) as f:
        for i, line in enumerate(f):
            if i >= GEN_OFFSET + TOTAL:
                break
            if i < GEN_OFFSET:
                continue
            line = line.strip()
            if not line:
                continue
            if resample:
                obj = json.loads(line)
                line = general.realistic_counter_example(Example(**obj)).to_json()
            gen_lines.append(line)
    if len(gen_lines) < TOTAL:
        raise SystemExit(f"General tail short: {len(gen_lines):,} < {TOTAL:,}.")

    with open(EG_SLICE_OUT) as f:
        eg_lines = [ln.strip() for ln in f if ln.strip()]
    if len(eg_lines) < EG_NEED:
        raise SystemExit(f"Endgame slice short: {len(eg_lines):,} < {EG_NEED:,}.")

    arms_meta: dict[str, dict] = {}
    for arm, _, frac, path in ARMS:
        e = int(round(frac * TOTAL))
        rows = gen_lines[: TOTAL - e] + eg_lines[:e]
        assert len(rows) == TOTAL, (arm, len(rows))
        random.Random(SHUFFLE_SEED).shuffle(rows)
        tmp = path + ".tmp"
        with open(tmp, "w") as f:
            f.write("\n".join(rows) + "\n")
        os.replace(tmp, path)
        # Standard ~8% CoT blend (fixed-budget tail swap on the SHUFFLED mixed
        # corpus -> removes a proportional general/endgame mix, then reshuffles).
        blend = cot_blend.blend_cot_slice(path)
        post_blend_frac = round(frac * (1 - blend["cot_fraction"]), 4)
        meta_path = path.replace(".jsonl", ".meta.json")
        params = {
            "arm": arm, "endgame_fraction": frac,
            "endgame_rows": e, "general_rows": TOTAL - e,
            "post_blend_endgame_fraction": post_blend_frac,
            "cot": blend, "general_offset": GEN_OFFSET,
            "endgame_slice_key": _slice_key(), "shuffle_seed": SHUFFLE_SEED,
            "realistic_counters": resample,
        }
        with open(meta_path, "w") as f:
            json.dump({"rows": TOTAL, "params": params}, f, indent=2)
        dataset_registry.push(f"egsweep_{arm}_dataset_s{TOTAL}", path, meta_path,
                              rows=TOTAL, exhausted=False, params=params)
        arms_meta[arm] = params
        print(f"  arm {arm}: {TOTAL - e:,} general + {e:,} endgame "
              f"({frac*100:.0f}% pre-blend, {post_blend_frac*100:.1f}% "
              f"post-blend) -> {path}")

    report = {
        "total_rows": TOTAL,
        "general_offset": GEN_OFFSET,
        "endgame_slice_key": _slice_key(),
        "endgame_slice_rows": EG_NEED,
        "arms": arms_meta,
        "steps_per_arm": (TOTAL + BATCH - 1) // BATCH,
        "disjointness": (
            "general = cache tail rows [offset, offset+total) of the "
            "append-only dedup-by-FEN general cache, past every prior "
            "lineage's consumption (high-water: commscale5's 36.92M+2M); "
            "endgame = fresh seed-2000+ Syzygy lineage FEN-deduped against "
            "every prior endgame_seed* cache and all <=5-piece general FENs "
            "in [0, offset+total); arms are nested prefixes of the same two "
            "pools, so they differ ONLY in composition"
        ),
    }
    _update_campaign(corpus_report=report)
    return report


# --------------------------------------------------------------------------- #
# Phase 4: train the arms serially (standard campaign env contract)
# --------------------------------------------------------------------------- #
def _train_arm(arm: str, prefix: str, corpus: str, steps: int,
               step_offset: int, total_steps: int, rs: RunStatus) -> dict:
    status_path = f"{ART}/egsweep_{arm}_sft_status.json"
    status = _read_json(status_path)
    if status and status.get("done") and status.get("checkpoint_id"):
        print(f"[4/5] Arm {arm} already trained "
              f"(ckpt {status['checkpoint_id']}); skipping.")
        return status
    # Fresh-workspace resume: the git-tracked registry is the durable record.
    for e in checkpoints.list_checkpoints(include_archived=True):
        eg = (e.get("metrics") or {}).get("egsweep") or {}
        if eg.get("arm") == arm and e.get("sampler_path"):
            print(f"[4/5] Arm {arm} already trained per registry "
                  f"({e['id']}); skipping.")
            return {"done": True, "checkpoint_id": e["id"],
                    "sampler_path": e["sampler_path"]}
    print(f"[4/5] Training arm {arm} ({steps:,} steps, batch {BATCH}, "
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
    })
    env.pop("DATASET_PATH", None)
    rs.update(phase=f"train_{arm}", force=True)
    proc = subprocess.run(
        [sys.executable, "-u", "-m", "chess_trainer.sft_train"], env=env
    )
    if proc.returncode != 0:
        raise SystemExit(f"arm {arm} trainer exited with {proc.returncode}")
    status = _read_json(status_path)
    if not (status and status.get("done") and status.get("checkpoint_id")
            and status.get("sampler_path")):
        raise SystemExit(
            f"arm {arm} trainer returned 0 but {status_path} is not marked "
            "done with a checkpoint; refusing to guess."
        )
    return status


# --------------------------------------------------------------------------- #
# Phase 5a: 50+50 wide bench per arm (blunder grading on by default)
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
        [sys.executable, "-u", "-m", "chess_trainer.wide_bench"], env=env
    )
    if proc.returncode != 0:
        raise SystemExit(f"wide_bench for {ckpt_id} exited with {proc.returncode}")
    entry = checkpoints.get_checkpoint(ckpt_id) or {}
    return (entry.get("metrics") or {}).get("wide_bench")


# --------------------------------------------------------------------------- #
# Phase 5b: terse-interface frozen-pack eval (the middlegame-regret check)
# --------------------------------------------------------------------------- #
def _terse_pack_eval(ckpt_id: str, sampler_path: str) -> dict:
    """Greedy TERSE-prompt eval over the frozen pack: per-stratum legal rate
    and mean regret, plus per-position records for PAIRED comparisons.
    Cached on the registry entry under metrics.terse_pack."""
    entry = checkpoints.get_checkpoint(ckpt_id) or {}
    existing = (entry.get("metrics") or {}).get("terse_pack")
    if existing:
        print(f"  terse pack eval already annotated on {ckpt_id}; skipping.")
        return existing

    import chess
    from chess_trainer import chess_core, frozen_eval
    from chess_trainer.tinker_io import (ResilientSamplingClient,
                                         batch_sample_moves,
                                         make_sampling_params)

    pack = frozen_eval.load_pack(frozen_eval.build_pack())
    client = ResilientSamplingClient(model_path=sampler_path)
    tokenizer = client.get_tokenizer()
    prompts = [chess_core.render_prompt(chess.Board(r["fen"]), cot=False)
               for r in pack]
    params = make_sampling_params(temperature=0.0, cot=False)
    groups = batch_sample_moves(client, tokenizer, prompts, 1, params)
    texts = [g[0].text for g in groups]

    def _move_cp(board: "chess.Board", moves: dict[str, int],
                 move: "chess.Move") -> int | None:
        # The pack's moves dicts key castling inconsistently: some rows use
        # standard UCI (e1c1) and some the king-to-rook/Chess960 form (e1a1).
        # Try every rendering before giving up (KeyError here killed the
        # first bench-phase attempt).
        for uci in {move.uci(), board.uci(move, chess960=False),
                    board.uci(move, chess960=True)}:
            if uci in moves:
                return moves[uci]
        return None

    per_position: list[dict] = []
    by_stratum: dict[str, dict[str, list]] = {}
    unmatched = 0
    for row, text in zip(pack, texts):
        board = chess.Board(row["fen"])
        moves: dict[str, int] = row["moves"]
        best_cp = max(moves.values())
        parsed = chess_core.parse_move(text, board, cot=False)
        stratum = row.get("stratum", "unknown")
        slot = by_stratum.setdefault(stratum, {"regrets": [], "legal": 0, "n": 0})
        slot["n"] += 1
        if parsed.legal and parsed.move is not None:
            cp = _move_cp(board, moves, parsed.move)
            if cp is None:
                # Legal move missing from the pack's labels: count legality,
                # exclude from regret (also drops out of paired stats).
                unmatched += 1
                slot["legal"] += 1
                per_position.append({"stratum": stratum, "legal": True,
                                     "regret_cp": None})
                continue
            regret = best_cp - cp
            slot["legal"] += 1
            slot["regrets"].append(regret)
            per_position.append({"stratum": stratum, "legal": True,
                                 "regret_cp": regret})
        else:
            per_position.append({"stratum": stratum, "legal": False,
                                 "regret_cp": None})

    strata = {
        s: {
            "positions": v["n"],
            "legal_rate": round(v["legal"] / v["n"], 4),
            "mean_regret_cp": (round(sum(v["regrets"]) / len(v["regrets"]), 1)
                               if v["regrets"] else None),
        }
        for s, v in sorted(by_stratum.items())
    }
    all_regrets = [p["regret_cp"] for p in per_position
                   if p["legal"] and p["regret_cp"] is not None]
    metrics = {
        "positions": len(pack),
        "unmatched_legal_moves": unmatched,
        "greedy_legal_rate": round(
            sum(p["legal"] for p in per_position) / len(pack), 4),
        "mean_regret_cp": (round(sum(all_regrets) / len(all_regrets), 1)
                           if all_regrets else None),
        "strata": strata,
        "per_position": per_position,
    }
    prior = (checkpoints.get_checkpoint(ckpt_id) or {}).get("metrics") or {}
    checkpoints.annotate_checkpoint(ckpt_id,
                                    metrics={**prior, "terse_pack": metrics})
    return metrics


def _paired_midgame_regret(parent: dict, child: dict) -> dict:
    """Paired regret delta (child - parent) on positions BOTH answered legally,
    per stratum. Positive = the child is worse. Immune to the survival
    confound because it conditions on the shared-legal intersection."""
    out: dict[str, dict] = {}
    pp, cp_ = parent.get("per_position") or [], child.get("per_position") or []
    if len(pp) != len(cp_):
        return {"error": f"pack length mismatch ({len(pp)} vs {len(cp_)})"}
    for p, c in zip(pp, cp_):
        if not (p["legal"] and c["legal"]):
            continue
        if p["regret_cp"] is None or c["regret_cp"] is None:
            continue
        s = p.get("stratum", "unknown")
        slot = out.setdefault(s, {"n": 0, "delta_sum": 0.0, "deltas": []})
        slot["n"] += 1
        d = c["regret_cp"] - p["regret_cp"]
        slot["delta_sum"] += d
        if d != 0:
            slot["deltas"].append(d)
    # Task #449: a paired mean can be carried by a fat tail of rare rescues
    # (the two-ply search lesson). Report the median + better/worse/tied of
    # the decisions that actually changed alongside every mean, with a
    # near-even split flagged as a warning.
    from chess_trainer import decision_split

    return {s: {"n": v["n"],
                "mean_regret_delta_cp": round(v["delta_sum"] / v["n"], 1),
                "changed_decisions": decision_split.split_paired_deltas(v["deltas"])}
            for s, v in sorted(out.items()) if v["n"]}


# --------------------------------------------------------------------------- #
# Phase 5c: verdict
# --------------------------------------------------------------------------- #
def _noise_threshold_rate(games: int) -> float:
    # Cross-bench gap between two arms' completion rates (independently
    # measured benches): the band is the SE of the DIFFERENCE -- sqrt(2)
    # wider than the old one-arm band (task #500 shared rule).
    from chess_trainer import ab_stats

    return ab_stats.cross_arm_threshold(games)


MIDGAME_REGRET_GUARD_CP = 20.0  # paired midgame regret cost that flags an arm


def _write_verdict(report: dict, arms_out: dict, parent_pack: dict) -> str:
    games = int(os.environ["WIDE_BENCH_GAMES"])
    thr = _noise_threshold_rate(games)

    def _m(arm, pol, key):
        v = ((arms_out[arm]["wide_bench"] or {}).get(pol) or {}).get(key)
        return float("nan") if v is None else v

    def _mid_delta(arm):
        pr = arms_out[arm].get("paired_regret") or {}
        mg = pr.get("midgame") or {}
        return mg.get("mean_regret_delta_cp")

    names = [a for a, _, _, _ in ARMS]
    fracs = {a: f for a, _, f, _ in ARMS}

    # Primary axis: greedy completion (the completion lever the sweep targets).
    greedy = {a: _m(a, "greedy", "completion_rate") for a in names}
    ctl = names[0]
    best = max(names, key=lambda a: (greedy[a] if greedy[a] == greedy[a] else -1))
    ordered = sorted(names, key=lambda a: fracs[a])
    top_frac_arm = ordered[-1]

    # Guards on the best arm: sampled match within noise of control, and the
    # paired midgame regret cost under the guard.
    guard_notes: list[str] = []
    best_ok = True
    d_sm = _m(best, "sampled", "match_score") - _m(ctl, "sampled", "match_score")
    if d_sm == d_sm and d_sm <= -thr:
        best_ok = False
        guard_notes.append(
            f"arm {best} costs sampled match ({d_sm:+.2f} vs control, beyond "
            f"the ±{thr:.2f} noise band)")
    md = _mid_delta(best)
    if md is not None and md > MIDGAME_REGRET_GUARD_CP:
        best_ok = False
        guard_notes.append(
            f"arm {best} pays {md:+.0f}cp paired midgame regret vs the parent "
            f"(guard {MIDGAME_REGRET_GUARD_CP:.0f}cp)")

    # Saturation call on the greedy-completion curve.
    if best == top_frac_arm:
        second = ordered[-2]
        margin = greedy[best] - greedy[second]
        if margin >= thr:
            sat = (f"**still climbing** -- the top fraction "
                   f"({fracs[best]*100:.0f}%) beats the next point by "
                   f"{margin*100:+.0f}pp (beyond the ±{thr*100:.0f}pp noise "
                   "band); the saturation point is above this sweep's range")
        else:
            sat = (f"**flat at the top** -- {fracs[second]*100:.0f}% and "
                   f"{fracs[best]*100:.0f}% are within noise "
                   f"({margin*100:+.0f}pp); composition saturates around "
                   f"~{fracs[second]*100:.0f}%")
    else:
        higher = [a for a in ordered if fracs[a] > fracs[best]]
        drop = min(greedy[best] - greedy[a] for a in higher)
        beyond = drop >= thr
        sat = (f"**peaks at ~{fracs[best]*100:.0f}%** -- higher fractions "
               f"{'lose' if beyond else 'gain nothing'} "
               f"({-drop*100:+.0f}pp at best, noise ±{thr*100:.0f}pp)")

    # Recommendation (task #394 rule, shared with the other campaign
    # orchestrators): the best arm wins only if it passes every guard; any
    # FALLBACK must both beat the control on the PRIMARY axis (greedy
    # completion) beyond noise AND pass the same guards -- otherwise the
    # verdict is "keep the current default" (the control's fraction), never
    # the next arm down a ranking that ignores the primary axis.
    def _guards_ok(a: str) -> bool:
        d = _m(a, "sampled", "match_score") - _m(ctl, "sampled", "match_score")
        m = _mid_delta(a)
        return (d != d or d > -thr) and (m is None or m <= MIDGAME_REGRET_GUARD_CP)

    rec_arm = best
    if not best_ok:
        fallback_candidates = [
            a for a in sorted(names, key=lambda a: greedy[a] if greedy[a] == greedy[a] else -1,
                              reverse=True)
            if a not in (best, ctl)
        ]
        winner, fb_notes = verdict_fallback.pick_guarded_winner(
            fallback_candidates,
            primary_gain=lambda a: greedy[a] - greedy[ctl],
            guard_ok=_guards_ok,
            thr=thr,
        )
        guard_notes.extend(fb_notes)
        rec_arm = winner if winner is not None else ctl
    # Task #456 corroboration guards (shared with every campaign): a
    # recommendation other than the control must be ordered along the
    # endgame-fraction axis (a lone interior spike with the top fraction back
    # at the control is variance, not a composition response -- a top fraction
    # that genuinely LOSES is a real peak and does not veto), and any Elo
    # ladder ratings on the arms must agree on which arm is best.
    if rec_arm != ctl:
        rec_arm2, _corro, corro_notes = verdict_fallback.corroborate(
            rec_arm, thr,
            axis_points=[(a, greedy[a])
                         for a in sorted(names, key=lambda a: fracs[a])],
            control=ctl,
            ratings={a: verdict_fallback.registry_elo(
                         (arms_out.get(a) or {}).get("checkpoint_id"))
                     for a in names},
            label="fraction")
        guard_notes.extend(corro_notes)
        if rec_arm2 is None:
            rec_arm, best_ok = ctl, False
    rec_frac = fracs[rec_arm]
    keep_default = (not best_ok) and rec_arm == ctl

    def _row(label, pol, key, fmt="{:.0%}"):
        cells = " | ".join(
            (fmt.format(_m(a, pol, key)) if _m(a, pol, key) == _m(a, pol, key)
             else "--") for a in names)
        return f"| {label} | {cells} |"

    header = " | ".join(f"{a} ({fracs[a]*100:.0f}%)" for a in names)
    lines = [
        "# Endgame-composition sweep verdict (task #371)",
        "",
        f"- Parent: `{RESUME_FROM}` (`{PARENT_ID}`), continued from state; "
        f"budget {TOTAL:,} rows/arm, 1 epoch, rank 128, batch {BATCH}, "
        "identical hyperparameters, same shuffle seed, standard ~8% CoT blend.",
        f"- Arms differ ONLY in the endgame fraction of the pre-blend corpus "
        f"(nested prefixes of one fresh general tail at offset "
        f"{GEN_OFFSET:,} and one fresh seed-{SEED_BASE}+ Syzygy slice, "
        "provably disjoint from all prior training rows).",
        f"- Gate: {games}+{games}-game wide bench per arm "
        f"(noise band ~±{thr*100:.0f}pp on rates) + paired terse-interface "
        "frozen-pack regret vs the parent.",
        "",
        f"## The composition curve ({games}+{games} games per arm)",
        "",
        f"| metric | {header} |",
        "|---|" + "---:|" * len(names),
        _row("greedy completion", "greedy", "completion_rate"),
        _row("greedy match score", "greedy", "match_score", "{:.2f}"),
        _row("greedy blunder rate", "greedy", "blunder_rate"),
        _row("greedy severe blunders", "greedy", "severe_blunder_rate"),
        _row("greedy median forfeit ply", "greedy", "median_forfeit_ply", "{:.0f}"),
        _row("greedy avg game plies", "greedy", "avg_game_plies", "{:.0f}"),
        _row("sampled completion", "sampled", "completion_rate"),
        _row("sampled match score", "sampled", "match_score", "{:.2f}"),
        _row("sampled blunder rate", "sampled", "blunder_rate"),
        _row("sampled severe blunders", "sampled", "severe_blunder_rate"),
        "",
        "## Middlegame-strength cost (paired frozen-pack regret vs parent)",
        "",
        "Positive delta = the arm is worse than the parent on positions both",
        "answered legally (survival-confound-free by construction; the raw",
        "development-eval counts are NOT comparable across checkpoints that",
        "forfeit at different plies).",
        "",
        "The mean alone is not trusted (task #449): each arm also reports the",
        "median delta and better/worse/tied split of the changed midgame",
        "decisions, and a near-even split is flagged below the table.",
        "",
        "| arm | midgame Δregret (cp) | median Δ | better/worse/tied | n | tactics Δ | endgame Δ | legal rate |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    split_warnings: list[str] = []
    for a in names:
        pr = arms_out[a].get("paired_regret") or {}
        mg, tc, eg = (pr.get(s) or {} for s in ("midgame", "tactics", "endgame"))
        tp = arms_out[a].get("terse_pack") or {}
        cd = mg.get("changed_decisions") or {}
        bwt = (f"{cd['better']}/{cd['worse']}/{cd['tied']}" if cd else "--")
        lines.append(
            f"| {a} | {mg.get('mean_regret_delta_cp', '--')} | "
            f"{cd.get('median_delta_cp', '--')} | {bwt} | "
            f"{mg.get('n', '--')} | {tc.get('mean_regret_delta_cp', '--')} | "
            f"{eg.get('mean_regret_delta_cp', '--')} | "
            f"{tp.get('greedy_legal_rate', '--')} |")
        if cd.get("warning"):
            split_warnings.append(f"- **{a}** (midgame): {cd['warning']}")
    if split_warnings:
        lines += [""] + split_warnings
    lines += [
        "",
        f"Parent terse-pack baseline: legal rate "
        f"{parent_pack.get('greedy_legal_rate')}, mean regret "
        f"{parent_pack.get('mean_regret_cp')}cp.",
        "",
        "## Saturation call",
        "",
        sat + ".",
        "",
        (f"## Recommendation: **keep the current default** "
         f"(control, ~{rec_frac*100:.0f}%) -- no arm beats control on greedy "
         "completion beyond noise while passing every guard"
         if keep_default else
         f"## Recommended default endgame fraction: "
         f"**~{rec_frac*100:.0f}%** (arm {rec_arm})"),
        "",
    ]
    if guard_notes:
        lines += ["Guard notes: " + "; ".join(guard_notes) + ".", ""]
    lines += [
        "No arm is promoted to serving default by this campaign; promotion is "
        "a separate, explicit decision.",
        "",
        f"(Auto-generated at campaign completion. {games}+{games} games per "
        "arm; treat differences inside the noise band as ties.)",
    ]
    text = "\n".join(lines) + "\n"
    verdict_tables.write(VERDICT_PATH, text)
    print(f"\n{text}")
    if keep_default:
        return (f"keep current default (~{rec_frac*100:.0f}%) -- no "
                "guard-passing arm beats control on the primary axis "
                f"({sat.split('--')[0].strip(' *')})")
    return f"recommend ~{rec_frac*100:.0f}% ({sat.split('--')[0].strip(' *')})"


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
    print(f"ENDGAME-COMPOSITION SWEEP  arms={[a for a, _, _, _ in ARMS]} "
          f"fractions={FRACTIONS} budget={TOTAL:,}/arm "
          f"(from {RESUME_FROM})  rank={cfg.lora_rank} "
          f"batch={cfg.sft_batch_size} lr={cfg.sft_learning_rate}")
    print("=" * 70)
    _update_campaign(state="in_progress", arms=[a for a, _, _, _ in ARMS],
                     fractions=FRACTIONS, total_rows=TOTAL)

    rs = RunStatus(RUN_ID, kind="sft", phase="seed_pointers",
                   total_steps=total_steps,
                   bench_every=int(os.environ["SFT_BENCH_EVERY"]))
    try:
        _seed_pointers()
        _build_endgame_slice(rs)
        report = _build_corpora(rs)

        arms_out: dict[str, dict] = {}
        for idx, (arm, prefix, frac, corpus) in enumerate(ARMS):
            status = _train_arm(arm, prefix, corpus, steps_per_arm,
                                idx * steps_per_arm, total_steps, rs)
            arms_out[arm] = {"checkpoint_id": status["checkpoint_id"],
                             "sampler_path": status["sampler_path"],
                             "endgame_fraction": frac}

        # Parent terse-pack baseline first (paired reference for every arm).
        rs.update(phase="bench", force=True)
        parent_entry = checkpoints.get_checkpoint(PARENT_ID)
        if not parent_entry:
            raise SystemExit(f"Parent registry entry {PARENT_ID!r} not found.")
        parent_pack = _terse_pack_eval(PARENT_ID, parent_entry["sampler_path"])

        for arm, _, frac, _ in ARMS:
            out = arms_out[arm]
            print(f"\n[5/5] Benching arm {arm} ({out['checkpoint_id']}) ...")
            out["wide_bench"] = _run_wide_bench(
                out["checkpoint_id"], out["sampler_path"], arm)
            out["terse_pack"] = _terse_pack_eval(
                out["checkpoint_id"], out["sampler_path"])
            out["paired_regret"] = _paired_midgame_regret(
                parent_pack, out["terse_pack"])

        rec = _write_verdict(report, arms_out, parent_pack)

        for arm, _, frac, _ in ARMS:
            out = arms_out[arm]
            wb = out["wide_bench"] or {}
            prior = (checkpoints.get_checkpoint(out["checkpoint_id"]) or {}
                     ).get("metrics") or {}
            checkpoints.annotate_checkpoint(
                out["checkpoint_id"],
                label=(f"Endgame sweep arm {arm} ({frac*100:.0f}% endgame, "
                       f"{TOTAL//1000}k rows, 8% CoT, from {RESUME_FROM}, "
                       f"rank-{cfg.lora_rank}) greedy completion "
                       f"{((wb.get('greedy') or {}).get('completion_rate'))}"),
                metrics={**prior, "wide_bench": wb,
                         "egsweep": {"arm": arm, "endgame_fraction": frac,
                                     "paired_regret": out["paired_regret"]}},
            )

        # Strip bulky per-position records from the results doc (they stay on
        # the registry annotations).
        slim = {a: {k: v for k, v in o.items() if k != "terse_pack"}
                for a, o in arms_out.items()}
        _write_json(RESULTS_PATH, {
            "corpus_report": report,
            "parent_id": PARENT_ID,
            "parent_pack": {k: v for k, v in parent_pack.items()
                            if k != "per_position"},
            "arms": slim,
            "noise_threshold": _noise_threshold_rate(
                int(os.environ["WIDE_BENCH_GAMES"])),
            "recommendation": rec,
        })
        _update_campaign(state="done", recommendation=rec)
        rs.finish(note=f"egsweep complete: {rec}")
        print(f"\nCampaign complete: {rec}")
    except (Exception, SystemExit) as e:
        if not (isinstance(e, SystemExit) and e.code in (0, None)):
            rs.fail(str(e))
        raise


if __name__ == "__main__":
    main()
