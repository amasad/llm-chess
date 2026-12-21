"""
mix_deep_run.py -- deep-game CoT coverage continuation of the mixed checkpoint
===============================================================================

The mixed-format checkpoint (``mix_sft``) reasons well per position under the
CoT prompt (90% greedy legal, best-ever cp loss ~46, ~92% grounded claims) but
forfeits every full CoT-interface game (0% completion, forfeit plies 6-41).
Its 40k CoT slice came from explore games capped at 40 plies -- openings and
early middlegames only. Hypothesis under test:

    CoT-interface forfeits are a *data-coverage* problem: the model has never
    seen grounded reasoning about deep-game/endgame positions in the CoT
    format. Blending a late-ply CoT slice into a short continuation should
    move CoT completion off 0%. If it doesn't, the wall is structural (the
    same one the dedicated CoT lane hit) and more of the same data won't fix it.

Design (mirrors ``mixed_sft_run`` -- same campaign shape, new namespace):

* **Continuation of the continuation.** Resume from the ``mix_sft`` *state*
  into the isolated ``mixd_`` pointer namespace. Registry default untouched.
* **Late-ply CoT slice.** ``cot_data_pipeline`` explore games run to 200 plies
  (or natural game end) and only positions from ply >= 30 are labeled/emitted
  (``COT_SFT_MIN_PLIES``) -- exactly the region the original slice never saw.
  Rows carry a ``ply`` field so coverage is auditable in the corpus report.
* **Terse anchor, same dose logic.** 180k fresh terse tail rows (cache rows
  [24.16M, 24.34M) -- disjoint from every prior run by the cache's append-only
  construction) + 20k deep CoT traces = 200k rows, 10% CoT.
* **Benched on the question.** Final bench = standard terse 20+20 (did the
  terse interface survive?) + native_eval ``mix_terse``/``mix_cot`` arms
  pointed at the NEW sampler (did CoT completion leave 0%?). The verdict
  writes the data-coverage-vs-structural call explicitly.

Launch (arm-file guarded workflow "Mix Deep Run")::

    touch chess-trainer/artifacts/.arm-mix-deep
    # then restart the workflow

Env (all defaulted):
  CKPT_PREFIX            mixd_            pointer namespace (set before import!)
  RESUME_FROM_POINTER    mix_sft          state pointer we warm-start from
  LORA_RANK              128              must match the lineage
  GENERAL_OFFSET_ROWS    24160000         cache rows consumed by 10M+30M+mixed
  GENERAL_NEW_ROWS       180000           new terse rows (cache tail)
  COT_ROWS               20000            late-ply CoT traces (~10%)
  COT_WORKERS            6                parallel CoT generation processes
  COT_CHUNK_GAMES        8                deep explore games per chunk
  COT_SFT_MAX_PLIES      200              explore-game depth
  COT_SFT_MIN_PLIES      30               only label positions from this ply on
  PUBLIC_MIN_DEPTH       20               must match the cache key
  SFT_BENCH_EVERY        500
  BENCH_GAMES            20
  RESUME_CHECK_GAMES     8
  RUN_ID                 mix_deep
"""

from __future__ import annotations

import json
import os
import random
import statistics
import subprocess
import sys
import time
import uuid

_DEFAULTS = {
    "CKPT_PREFIX":          "mixd_",
    "RESUME_FROM_POINTER":  "mix_sft",
    "LORA_RANK":            "128",
    "GENERAL_OFFSET_ROWS":  "24160000",
    "GENERAL_NEW_ROWS":     "180000",
    "COT_ROWS":             "20000",
    "COT_WORKERS":          "6",
    "COT_CHUNK_GAMES":      "8",
    "COT_SFT_MAX_PLIES":    "200",
    "COT_SFT_MIN_PLIES":    "30",
    "PUBLIC_MIN_DEPTH":     "20",
    "CORPUS_OUT":           "chess-trainer/artifacts/mix_deep_dataset.jsonl",
    "SFT_BATCH_SIZE":       "128",
    "SFT_EPOCHS":           "1",
    "SFT_BENCH_EVERY":      "500",
    "SFT_CHECKPOINT_EVERY": "250",
    "BENCH_GAMES":          "20",
    "RESUME_CHECK_GAMES":   "8",
    "RUN_ID":               "mix_deep",
}
for k, v in _DEFAULTS.items():
    os.environ.setdefault(k, v)

ART           = "chess-trainer/artifacts"
ARM_FILE      = f"{ART}/.arm-mix-deep"
CORPUS_OUT    = os.environ["CORPUS_OUT"]
COT_SLICE_OUT = f"{ART}/mix_deep_cot_slice.jsonl"
COT_CHUNK_DIR = f"{ART}/cache/mix_deep_cot_chunks"
BENCH_GAMES   = int(os.environ["BENCH_GAMES"])
RUN_ID        = os.environ["RUN_ID"]
BATCH         = int(os.environ["SFT_BATCH_SIZE"])
GEN_OFFSET    = int(os.environ["GENERAL_OFFSET_ROWS"])
GEN_NEW       = int(os.environ["GENERAL_NEW_ROWS"])
COT_ROWS      = int(os.environ["COT_ROWS"])
COT_WORKERS   = int(os.environ["COT_WORKERS"])
CHUNK_GAMES   = int(os.environ["COT_CHUNK_GAMES"])
MIN_DEPTH     = int(os.environ["PUBLIC_MIN_DEPTH"])
MIN_PLIES     = int(os.environ["COT_SFT_MIN_PLIES"])
MAX_PLIES     = int(os.environ["COT_SFT_MAX_PLIES"])
RESUME_FROM   = os.environ["RESUME_FROM_POINTER"]
COT_SEED_BASE = 7000  # never collides with prior CoT lineages (0.., 5000..)

CAMPAIGN_PATH = f"{ART}/mix_deep_campaign.json"
REPORT_PATH   = f"{ART}/mix_deep_corpus_report.json"
RESULTS_PATH  = "chess-trainer/docs/research/mix_deep_results.json"
VERDICT_PATH  = "chess-trainer/docs/research/MIX_DEEP_VERDICT.md"

# late imports after env is pinned (checkpoints reads CKPT_PREFIX at import)
from chess_trainer import consumption_ledger
from chess_trainer import checkpoints
from chess_trainer import dataset_registry
from chess_trainer import public_data_pipeline as general
from chess_trainer import stockfish_engine as sf
from chess_trainer import verdict_tables
from chess_trainer.config import Config
from chess_trainer.run_status import RunStatus
from chess_trainer.tinker_io import ResilientSamplingClient, await_future, make_service_client
from chess_trainer.completion_benchmark import run_both_policies, print_report

# Baseline this run is judged against (task: move CoT completion off 0%).
BASELINE_RESULTS = "chess-trainer/docs/research/mixed_sft_results.json"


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
# Phase 1: seed the mixd_ state pointer from the mix_sft final state
# --------------------------------------------------------------------------- #
def _seed_resume_pointer() -> str:
    existing = checkpoints.load_pointer(checkpoints.SFT)
    if existing:
        print(f"[1/5] Resume pointer already seeded: {checkpoints.SFT} -> {existing}")
        return existing
    src = checkpoints.load_pointer(RESUME_FROM)
    if not src:
        raise SystemExit(
            f"Resume source pointer {RESUME_FROM!r} not found in checkpoints.json; "
            "cannot warm-start the deep-CoT continuation."
        )
    checkpoints.require_state_checkpoint(src, RESUME_FROM)
    checkpoints.save_pointer(checkpoints.SFT, src)
    print(f"[1/5] Seeded {checkpoints.SFT} from {RESUME_FROM}: {src}")
    return src


def _resume_check(state_path: str, cfg: Config, rs: RunStatus) -> None:
    campaign = _read_json(CAMPAIGN_PATH) or {}
    if campaign.get("resume_check", {}).get("ok"):
        print("[2/5] Resume check already passed; skipping.")
        return
    games = int(os.environ["RESUME_CHECK_GAMES"])
    print(f"[2/5] Resume check: loading state, saving a sampler, "
          f"benching {games}+{games//2} games ...")
    rs.update(phase="resume_check", force=True)
    sc = make_service_client()
    training_client = sc.create_training_client_from_state(
        checkpoints.require_state_checkpoint(state_path, "resume-check state_path"))
    sampler_result = await_future(
        training_client.save_weights_for_sampler(
            f"mixdeep-resume-check-{uuid.uuid4().hex[:8]}"
        ),
        "save_weights_for_sampler(resume check)",
    )
    sampling_client = ResilientSamplingClient(model_path=sampler_result.path)
    tokenizer = sampling_client.get_tokenizer()
    with sf.open_engine() as engine:
        greedy, sampled = run_both_policies(
            sampling_client, tokenizer, engine, cfg, games, skill_level=0
        )
    print_report(greedy, 0, policy_label="resume-check greedy")
    print_report(sampled, 0, policy_label="resume-check sampled")
    g, s = greedy.as_metrics(), sampled.as_metrics()
    broken = (
        g.get("completion_rate", 0) == 0
        and (g.get("median_forfeit_ply") or 0) < 15
    )
    _update_campaign(resume_check={
        "greedy": g, "sampled": s, "sampler_path": sampler_result.path,
        "ok": not broken, "games": games,
    })
    rs.record_bench(0, greedy=g, sampled=s, source="resume_check",
                    sampler_path=sampler_result.path)
    if broken:
        raise SystemExit(
            "Resume check FAILED: the resumed mix_sft state benches like an "
            f"untrained model (median forfeit ply {g.get('median_forfeit_ply')}). "
            f"Investigate the pointer ({state_path}) before re-arming."
        )
    print(f"  resume check OK: greedy completion "
          f"{g.get('completion_rate', 0)*100:.0f}%, median forfeit ply "
          f"{g.get('median_forfeit_ply')}")


# --------------------------------------------------------------------------- #
# Phase 2a: late-ply CoT slice (parallel seeded chunks, sealed, dedup on merge)
# --------------------------------------------------------------------------- #
def _cot_chunk_path(seed: int) -> str:
    return os.path.join(COT_CHUNK_DIR, f"cot_chunk_seed{seed}.jsonl")


def _gen_cot_chunk(seed: int) -> str:
    """Worker: generate one seeded deep-game CoT chunk to a sealed file."""
    from chess_trainer.config import CONFIG as _CFG
    from chess_trainer import cot_data_pipeline as cdp

    path = _cot_chunk_path(seed)
    if os.path.exists(path):
        return path
    os.makedirs(COT_CHUNK_DIR, exist_ok=True)
    tmp = f"{path}.tmp{os.getpid()}"
    n = 0
    with open(tmp, "w") as f:
        for ex in cdp.generate_cot_examples(_CFG, seed=seed):
            f.write(ex.to_json() + "\n")
            n += 1
    os.replace(tmp, path)  # seal: readers never see a partial chunk
    print(f"  cot chunk seed={seed}: {n} traces", flush=True)
    return path


def _ply_coverage(plies: list[int]) -> dict:
    if not plies:
        return {}
    return {
        "min_ply": min(plies),
        "median_ply": statistics.median(plies),
        "max_ply": max(plies),
        "frac_ply_ge_40": round(sum(p >= 40 for p in plies) / len(plies), 4),
        "frac_ply_ge_80": round(sum(p >= 80 for p in plies) / len(plies), 4),
    }


def _build_cot_slice() -> tuple[int, dict]:
    """Accumulate >= COT_ROWS globally-FEN-deduped late-ply CoT traces."""
    if os.path.exists(COT_SLICE_OUT):
        have = _count_rows(COT_SLICE_OUT)
        if have >= COT_ROWS:
            print(f"[3/5] CoT slice already built ({have:,} rows); skipping.")
            plies = []
            with open(COT_SLICE_OUT) as f:
                for line in f:
                    if line.strip():
                        plies.append(json.loads(line).get("ply", 0))
            return have, _ply_coverage(plies)

    print(f"[3/5] Building late-ply CoT slice: {COT_ROWS:,} traces from plies "
          f"[{MIN_PLIES}, {MAX_PLIES}) ({COT_WORKERS} workers, "
          f"{CHUNK_GAMES} deep games/chunk) ...")
    os.environ["COT_SFT_GAMES"] = str(CHUNK_GAMES)
    t0 = time.time()
    from chess_trainer.procpool import spawn_pool

    seen: set[str] = set()
    rows: list[str] = []
    plies: list[int] = []

    def _merge(path: str) -> None:
        with open(path) as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    obj = json.loads(line)
                    fen = obj["fen"]
                except (json.JSONDecodeError, KeyError):
                    continue
                if fen in seen:
                    continue
                seen.add(fen)
                rows.append(line)
                plies.append(int(obj.get("ply", 0)))

    next_seed = COT_SEED_BASE
    # Sweep chunks a previous (reaped) attempt already sealed.
    if os.path.isdir(COT_CHUNK_DIR):
        for name in sorted(os.listdir(COT_CHUNK_DIR)):
            if name.startswith("cot_chunk_seed") and name.endswith(".jsonl"):
                seed = int(name[len("cot_chunk_seed"):-len(".jsonl")])
                next_seed = max(next_seed, seed + 1)
                _merge(os.path.join(COT_CHUNK_DIR, name))
    print(f"  from cached chunks: {len(rows):,} unique traces")

    with spawn_pool(COT_WORKERS) as pool:
        while len(rows) < COT_ROWS:
            batch_seeds = list(range(next_seed, next_seed + COT_WORKERS))
            next_seed += COT_WORKERS
            for path in pool.map(_gen_cot_chunk, batch_seeds):
                _merge(path)
            rate = len(rows) / max(1e-9, time.time() - t0)
            print(f"  merged: {len(rows):,}/{COT_ROWS:,} unique traces "
                  f"({rate:.0f}/s incl. cache)", flush=True)

    rows, plies = rows[:COT_ROWS], plies[:COT_ROWS]
    tmp = COT_SLICE_OUT + ".tmp"
    with open(tmp, "w") as f:
        f.write("\n".join(rows) + "\n")
    os.replace(tmp, COT_SLICE_OUT)
    cov = _ply_coverage(plies)
    print(f"  CoT slice ready: {len(rows):,} rows in "
          f"{(time.time()-t0)/60:.1f} min -> {COT_SLICE_OUT}  coverage={cov}")

    cfg = Config()
    key = (f"mixdeep_cot_d{os.environ.get('COT_TEACHER_DEPTH', cfg.teacher_depth)}"
           f"_k{os.environ.get('COT_TOP_K', 3)}"
           f"_mp{MAX_PLIES}_minp{MIN_PLIES}_s{COT_SEED_BASE}")
    meta_path = COT_SLICE_OUT.replace(".jsonl", ".meta.json")
    with open(meta_path, "w") as f:
        json.dump({"rows": len(rows), "seed_base": COT_SEED_BASE,
                   "ply_coverage": cov}, f)
    dataset_registry.push(key, COT_SLICE_OUT, meta_path, rows=len(rows),
                          exhausted=False,
                          params={"seed_base": COT_SEED_BASE,
                                  "max_plies": MAX_PLIES,
                                  "min_plies": MIN_PLIES,
                                  "chunk_games": CHUNK_GAMES})
    return len(rows), cov


# --------------------------------------------------------------------------- #
# Phase 2b + 3: terse tail slice, blend, shuffle
# --------------------------------------------------------------------------- #
def _topup_general_cache(need_total: int) -> str:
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


def _build_corpus(cot_rows: int, cov: dict) -> dict:
    report = _read_json(REPORT_PATH)
    # The ledger, not this module's historical constant, decides where the
    # fresh terse tail starts: GENERAL_OFFSET_ROWS was correct the day it
    # was written and every later run moved the mark past it.
    global GEN_OFFSET
    GEN_OFFSET = consumption_ledger.campaign_offset(
        GEN_OFFSET, rows=GEN_NEW, label='mix_deep_run',
        report=report, corpora=[CORPUS_OUT])

    if (
        report
        and os.path.exists(CORPUS_OUT)
        and _count_rows(CORPUS_OUT) == report.get("total_rows")
    ):
        print(f"[4/5] Corpus already built ({report['total_rows']:,} rows); skipping.")
        return report

    print(f"[4/5] Building blended corpus: {GEN_NEW:,} terse tail rows "
          f"+ {cot_rows:,} late-ply CoT traces ...")
    t0 = time.time()
    cache_path = _topup_general_cache(GEN_OFFSET + GEN_NEW)

    lines: list[str] = []
    n_terse = 0
    with open(cache_path) as f:
        i = 0
        for line in f:
            line = line.strip()
            if not line:
                continue
            if i >= GEN_OFFSET + GEN_NEW:
                break
            if i >= GEN_OFFSET:
                lines.append(line)
                n_terse += 1
            i += 1
    if n_terse < GEN_NEW:
        raise SystemExit(f"Terse tail came up short: {n_terse:,} < {GEN_NEW:,}.")

    n_cot = 0
    with open(COT_SLICE_OUT) as f:
        for line in f:
            line = line.strip()
            if line:
                lines.append(line)
                n_cot += 1

    random.Random(0).shuffle(lines)
    os.makedirs(os.path.dirname(CORPUS_OUT), exist_ok=True)
    tmp = CORPUS_OUT + ".tmp"
    with open(tmp, "w") as f:
        f.write("\n".join(lines) + "\n")
    os.replace(tmp, CORPUS_OUT)
    total = len(lines)
    del lines

    report = {
        "out_path": CORPUS_OUT,
        "general_offset": GEN_OFFSET,
        "terse_rows": n_terse,
        "cot_rows": n_cot,
        "cot_ply_coverage": cov,
        "total_rows": total,
        "cot_fraction": round(n_cot / total, 4),
        "steps": (total + BATCH - 1) // BATCH,
        "disjointness": {
            "terse": "cache tail rows [offset, offset+new) of the append-only "
                     "dedup-by-FEN general cache -- disjoint from all prior "
                     "runs' rows [0, offset) by construction",
            "cot": f"deep explore-game lineage, seeds {COT_SEED_BASE}+, plies "
                   f"[{MIN_PLIES}, {MAX_PLIES}); FEN-deduped within the slice",
        },
        "build_minutes": round((time.time() - t0) / 60, 1),
    }
    _write_json(REPORT_PATH, report)
    print(f"  corpus ready: {total:,} rows ({report['cot_fraction']*100:.1f}% CoT) "
          f"in {report['build_minutes']:.1f} min")
    return report


# --------------------------------------------------------------------------- #
# Phase 4: train (single shard, standard campaign env contract)
# --------------------------------------------------------------------------- #
def _train(report: dict, rs: RunStatus) -> dict:
    status_path = f"{ART}/mix_deep_sft_status.json"
    status = _read_json(status_path)
    if status and status.get("done") and status.get("checkpoint_id"):
        print(f"[5/5] Training already done (ckpt {status['checkpoint_id']}); skipping.")
        return status
    total_steps = report["steps"]
    print(f"[5/5] Training {report['total_rows']:,} rows "
          f"({total_steps:,} steps, batch {BATCH}) ...")
    env = dict(os.environ)
    env.update({
        "SFT_DATASET_PATH": CORPUS_OUT,
        "SFT_STATUS_PATH":  status_path,
        "RUN_ID":           RUN_ID,
        "RUN_TOTAL_STEPS":  str(total_steps),
        "RUN_STEP_OFFSET":  "0",
        "RUN_FINISH":       "0",
        "SFT_RESUME":       "1",  # continue the seeded mixd_sft state
    })
    env.pop("DATASET_PATH", None)
    rs.update(total_steps=total_steps, phase="train", force=True)
    proc = subprocess.run(
        [sys.executable, "-u", "-m", "chess_trainer.sft_train"], env=env
    )
    if proc.returncode != 0:
        raise SystemExit(f"trainer exited with {proc.returncode}")
    status = _read_json(status_path)
    if not (status and status.get("done") and status.get("checkpoint_id")
            and status.get("sampler_path")):
        raise SystemExit(
            f"trainer returned 0 but its status file ({status_path}) is not "
            "marked done with a checkpoint; refusing to guess."
        )
    return status


# --------------------------------------------------------------------------- #
# Phase 5: bench both interfaces + the coverage-vs-structural verdict
# --------------------------------------------------------------------------- #
def _run_native_eval_arms() -> dict:
    """Run the native_eval mix arms against the NEW (mixd_) sampler."""
    results_file = os.path.join(ART, "native_eval_results.json")
    env = dict(os.environ)
    env.pop("CKPT_PREFIX", None)  # pointer names are passed explicitly
    env.update({
        "NATIVE_EVAL_MIX": checkpoints.SFT_SAMPLER,  # mixd_sft_sampler
        "NATIVE_EVAL_GAMES": os.environ.get("NATIVE_EVAL_GAMES", "6"),
        "NATIVE_EVAL_POSITIONS": os.environ.get("NATIVE_EVAL_POSITIONS", "20"),
    })
    for arm in ("mix_terse", "mix_cot"):
        env["NATIVE_EVAL_ARM"] = arm
        print(f"\n  native_eval arm: {arm} ...")
        proc = subprocess.run(
            [sys.executable, "-u", "-m", "chess_trainer.native_eval"], env=env
        )
        if proc.returncode != 0:
            raise SystemExit(f"native_eval arm {arm} exited with {proc.returncode}")
    data = _read_json(results_file) or {}
    return {a: data.get(a) for a in ("mix_terse", "mix_cot")}


def _write_verdict(report: dict, g: dict, s: dict, arms: dict, ckpt_id: str) -> str:
    mt = arms.get("mix_terse") or {}
    mc = arms.get("mix_cot") or {}
    base = (_read_json(BASELINE_RESULTS) or {}).get("native_eval_arms", {})
    base_mc = base.get("mix_cot") or {}

    def _get(d, *keys, default=float("nan")):
        for k in keys:
            d = (d or {}).get(k, {})
        return d if isinstance(d, (int, float)) else default

    cot_completion  = _get(mc, "completion", "completion_rate")
    base_completion = _get(base_mc, "completion", "completion_rate")
    terse_legal     = _get(mt, "move_quality", "legal_rate")
    cot_legal       = _get(mc, "move_quality", "legal_rate")
    cot_chars       = _get(mc, "cost", "avg_reason_chars")
    cot_ground      = _get(mc, "cost", "grounded_claim_rate")

    kept_terse = terse_legal == terse_legal and terse_legal >= 0.95
    still_reasons = (cot_chars == cot_chars and cot_chars >= 100
                     and cot_legal == cot_legal and cot_legal >= 0.60)
    moved = cot_completion == cot_completion and cot_completion > 0

    if moved and kept_terse:
        rec = ("DATA-COVERAGE -- late-ply CoT traces moved CoT completion off "
               f"0% (now {cot_completion*100:.0f}%); the wall was missing "
               "deep-game coverage, not the format")
    elif moved:
        rec = ("PARTIAL -- CoT completion moved off 0% but terse legality "
               "regressed; coverage helps yet the dose needs retuning")
    elif still_reasons:
        rec = ("STRUCTURAL -- deep-game CoT coverage did NOT move completion "
               "off 0% while per-move reasoning stayed intact; the CoT "
               "interface's full-game wall is not a data-coverage problem")
    else:
        rec = ("INCONCLUSIVE -- the continuation damaged the CoT interface "
               "itself (reasoning or legality collapsed); the coverage "
               "question was not cleanly tested")

    cov = report.get("cot_ply_coverage") or {}
    lines = [
        "# Deep-game CoT coverage verdict: can the reasoning interface finish games?",
        "",
        f"- Run: `{RUN_ID}` -> milestone `{ckpt_id}` (continued from `{RESUME_FROM}`)",
        f"- Corpus: {report['terse_rows']:,} terse + {report['cot_rows']:,} "
        f"late-ply CoT ({report['cot_fraction']*100:.1f}% CoT), traces from "
        f"plies [{MIN_PLIES}, {MAX_PLIES}), median ply "
        f"{cov.get('median_ply', 'n/a')}, {cov.get('frac_ply_ge_80', 0)*100:.0f}% "
        "from ply >= 80",
        "",
        "## The question",
        "",
        "`mix_sft` reasons well per position under the CoT prompt but forfeits",
        "every full game (0% completion, forfeit plies 6-41). Its CoT slice only",
        "covered plies 0-40. Does late-ply coverage fix completion?",
        "",
        "## Result (native_eval mix arms, new checkpoint vs mix_sft baseline)",
        "",
        "| metric | mix_sft (baseline) | this run |",
        "|---|---:|---:|",
        f"| CoT completion rate | {base_completion*100:.0f}% | {cot_completion*100:.0f}% |",
        f"| CoT greedy legal rate | {_get(base_mc, 'move_quality', 'legal_rate')*100:.0f}% "
        f"| {cot_legal*100:.0f}% |",
        f"| CoT avg cp loss | {_get(base_mc, 'move_quality', 'avg_cp_loss'):.0f} "
        f"| {_get(mc, 'move_quality', 'avg_cp_loss'):.0f} |",
        f"| CoT avg reasoning chars | {_get(base_mc, 'cost', 'avg_reason_chars'):.0f} "
        f"| {cot_chars:.0f} |",
        f"| CoT grounded-claim rate | {_get(base_mc, 'cost', 'grounded_claim_rate')*100:.0f}% "
        f"| {cot_ground*100:.0f}% |",
        f"| terse greedy legal rate | 100% | {terse_legal*100:.0f}% |",
        "",
        "## Terse interface (20+20 games, did it survive?)",
        "",
        f"- greedy completion {g.get('completion_rate', 0)*100:.0f}%, "
        f"sampled {s.get('completion_rate', 0)*100:.0f}%",
        "",
        f"## Verdict: **{rec}**",
        "",
        "(Auto-generated at campaign completion; baseline numbers from "
        f"`{BASELINE_RESULTS}`.)",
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
    print(f"DEEP-COT COVERAGE SFT  terse={GEN_NEW:,} + cot={COT_ROWS:,} "
          f"(plies [{MIN_PLIES},{MAX_PLIES}), resume from {RESUME_FROM})  "
          f"rank={cfg.lora_rank} batch={cfg.sft_batch_size} "
          f"lr={cfg.sft_learning_rate}")
    print("=" * 70)
    _update_campaign(state="in_progress")

    rs = RunStatus(RUN_ID, kind="sft", phase="seed_pointer",
                   bench_every=int(os.environ["SFT_BENCH_EVERY"]))
    try:
        state_path = _seed_resume_pointer()
        _resume_check(state_path, cfg, rs)

        rs.update(phase="cot_slice", force=True)
        cot_rows, cov = _build_cot_slice()
        rs.update(phase="corpus", force=True)
        report = _build_corpus(cot_rows, cov)

        final = _train(report, rs)
        ckpt_id = final["checkpoint_id"]
        sampler_path = final["sampler_path"]

        print(f"\n[bench] Final terse benchmark ({BENCH_GAMES}+{BENCH_GAMES} games) ...")
        rs.update(phase="benchmark", force=True)
        sampling_client = ResilientSamplingClient(model_path=sampler_path)
        tokenizer = sampling_client.get_tokenizer()
        with sf.open_engine() as engine:
            greedy, sampled = run_both_policies(
                sampling_client, tokenizer, engine, cfg, BENCH_GAMES, skill_level=0
            )
        print_report(greedy, 0, policy_label="greedy")
        n, t = cfg.eval_sampled_samples, cfg.eval_sampled_temperature
        print_report(sampled, 0,
                     policy_label=f"shipped: best-of-{n} legal vote @ T={t}")
        g, s = greedy.as_metrics(), sampled.as_metrics()
        rs.record_bench(report["steps"], greedy=g, sampled=s,
                        source="final", sampler_path=sampler_path)

        print("\n[bench] Both-interface eval (native_eval mix arms) ...")
        arms = _run_native_eval_arms()

        label = (
            f"SFT deep-CoT coverage ({report['terse_rows']//1000}k terse + "
            f"{report['cot_rows']//1000}k late-ply CoT, from {RESUME_FROM}, "
            f"rank-{cfg.lora_rank}) "
            f"greedy={g.get('completion_rate',0)*100:.0f}% "
            f"sampled={s.get('completion_rate',0)*100:.0f}%"
        )
        checkpoints.annotate_checkpoint(ckpt_id, label=label, metrics={
            "corpus": {k: report[k] for k in
                       ("terse_rows", "cot_rows", "total_rows", "cot_fraction",
                        "general_offset", "cot_ply_coverage")},
            "warm_start": RESUME_FROM,
            "provider": "tinker",
            "lora_rank": cfg.lora_rank,
            "batch": cfg.sft_batch_size,
            "learning_rate": cfg.sft_learning_rate,
            "vs_stockfish_skill": 0,
            "games": BENCH_GAMES,
            "greedy": g,
            "sampled": s,
            "native_eval_arms": arms,
        })

        rec = _write_verdict(report, g, s, arms, ckpt_id)
        _write_json(RESULTS_PATH, {
            "checkpoint_id": ckpt_id,
            "sampler_path": sampler_path,
            "corpus_report": report,
            "bench_games": BENCH_GAMES,
            "greedy": g,
            "sampled": s,
            "native_eval_arms": arms,
            "verdict": rec,
            "verdict_path": VERDICT_PATH,
        })
        _update_campaign(state="done", checkpoint_id=ckpt_id, verdict=rec)
        rs.finish(checkpoint_id=ckpt_id, sampler_path=sampler_path)
        print(f"\nMIX_DEEP_COMPLETE  results -> {RESULTS_PATH}")
    except BaseException as e:
        rs.fail(error=f"{type(e).__name__}: {e}")
        raise


if __name__ == "__main__":
    main()
