"""
mix_enriched_run.py -- retrain the SFT mix with enriched-template CoT traces
=============================================================================

Three frontier-distillation attempts for the mix CoT slice all failed the gate
(CoT avg cp loss 101/81/146 vs the templated baseline's 46).  The verdict is that
the templated slice wins because its prose is generated *from* the engine analysis
of the chosen move — every token is move-predictive — while frontier prose is
written *about* the move.

This run enriches the template generator itself with five deterministic tactical-
pattern detectors (all claims derived from FEN + python-chess + Stockfish multipv,
verifiable groundedness ≥ 92%):

  1. Hanging capture  -- captures a piece with 0 defenders
  2. Fork             -- landing piece attacks 2+ valuable enemies simultaneously
  3. Discovered attack -- reveals a blocked slider onto a valuable enemy
  4. Back-rank intrusion -- rook/queen lands on enemy back rank w/ king there
  5. Refutation gap   -- ≥150cp gap from next-best, with a named refutation phrase

Each pattern has ≥3 independently phrased surface variants so the model learns the
tactical concept, not a single sentence.  No frontier API is involved; all traces
are generated locally via ``cot_data_pipeline.generate_cot_examples``.

Gate baseline: ``mix_sft-35d76d5f`` (docs/research/mixed_sft_results.json).
NOTE: the late-ply continuation (task #212, ``mixd_``) regressed CoT cp loss; the
gate compares against the PRE-#212 mix_sft numbers.

Design (mirrors ``mix_frontier_run`` -- same campaign shape, new namespace):

* **Continuation of the baseline.** Resume from the ``mix_sft`` *state* into
  the isolated ``mixe_`` pointer namespace (CKPT_PREFIX=mixe_).
* **Enriched CoT slice.** ~12k template-enriched traces from the same explore-
  position lineage (plies 0-40), FEN-deduped, generated locally in parallel
  sealed chunks.  Each trace now contains at least one grounded tactical insight
  (hanging, fork, discovered, back-rank, or refutation-gap) when the position
  supports it.
* **Terse anchor, same dose.** 180k fresh terse tail rows (cache rows
  [24880000, 25060000) -- disjoint from all prior runs) + ~12k enriched CoT
  traces = ~192k rows, ~6% CoT.
* **Benched on the same gate.** Standard terse 20+20, native_eval ``mix_terse``
  / ``mix_cot`` arms, then the 50-game terse wide bench -- compared row-for-row
  against the mix_sft baseline.

Launch (arm-file guarded -- uses the "Mix Frontier Condensed" workflow slot but
with the MIX_ENRICHED arm file)::

    touch chess-trainer/artifacts/.arm-mix-enriched
    # then restart the "Mix Frontier Condensed" workflow after setting:
    #   FRONTIER_NAMESPACE=mix_enriched

Or run directly::

    FRONTIER_NAMESPACE=mix_enriched \\
    CKPT_PREFIX=mixe_ \\
    RESUME_FROM_POINTER=mix_sft \\
    GENERAL_OFFSET_ROWS=24880000 \\
    COT_SEED_BASE=40000 \\
    RUN_ID=mix_enriched \\
    PYTHONPATH=chess-trainer python -u -m chess_trainer.mix_enriched_run

Env (all defaulted):
  CKPT_PREFIX            mixe_            pointer namespace
  RESUME_FROM_POINTER    mix_sft          state pointer we warm-start from
  LORA_RANK              128              must match the lineage
  GENERAL_OFFSET_ROWS    24880000         cache rows consumed by all prior runs
  GENERAL_NEW_ROWS       180000           new terse rows (cache tail)
  COT_ROWS               12000            enriched CoT traces to generate
  COT_SEED_BASE          40000            seed for explore games (non-colliding)
  COT_SFT_PROCS          4                parallel slice-generation workers
  COT_TEACHER_DEPTH      18               Stockfish depth for CoT labels
  COT_SFT_MAX_PLIES      40               same ply range as original mix slice
  PUBLIC_MIN_DEPTH       20               must match the cache key
  WIDE_BENCH_GAMES       50               final terse wide-bench gate
  SFT_BENCH_EVERY        500
  BENCH_GAMES            20
  RESUME_CHECK_GAMES     8
  RUN_ID                 mix_enriched
"""

from __future__ import annotations

import json
import math
import os
import random
import statistics
import subprocess
import sys
import time
import uuid

from chess_trainer import consumption_ledger
from chess_trainer.procpool import spawn_pool

_DEFAULTS = {
    "CKPT_PREFIX":            "mixe_",
    "RESUME_FROM_POINTER":    "mix_sft",
    "LORA_RANK":              "128",
    "GENERAL_OFFSET_ROWS":    "24880000",
    "GENERAL_NEW_ROWS":       "180000",
    "COT_ROWS":               "12000",
    "COT_SEED_BASE":          "40000",
    "COT_SFT_PROCS":          "4",
    "COT_TEACHER_DEPTH":      "18",
    "COT_SFT_MAX_PLIES":      "40",
    "PUBLIC_MIN_DEPTH":       "20",
    "WIDE_BENCH_GAMES":       "50",
    "SFT_BATCH_SIZE":         "128",
    "SFT_EPOCHS":             "1",
    "SFT_BENCH_EVERY":        "500",
    "SFT_CHECKPOINT_EVERY":   "250",
    "BENCH_GAMES":            "20",
    "RESUME_CHECK_GAMES":     "8",
    "RUN_ID":                 "mix_enriched",
}
for k, v in _DEFAULTS.items():
    os.environ.setdefault(k, v)

NS       = "mix_enriched"
ART      = "chess-trainer/artifacts"
ARM_FILE = f"{ART}/.arm-mix-enriched"

CORPUS_OUT    = os.environ.get("CORPUS_OUT", f"{ART}/{NS}_dataset.jsonl")
COT_SLICE_OUT = f"{ART}/{NS}_cot_slice.jsonl"
COT_CHUNK_DIR = f"{ART}/cache/{NS}_cot_chunks"

BENCH_GAMES   = int(os.environ["BENCH_GAMES"])
RUN_ID        = os.environ["RUN_ID"]
BATCH         = int(os.environ["SFT_BATCH_SIZE"])
GEN_OFFSET    = int(os.environ["GENERAL_OFFSET_ROWS"])
GEN_NEW       = int(os.environ["GENERAL_NEW_ROWS"])
COT_ROWS      = int(os.environ["COT_ROWS"])
PROCS         = int(os.environ["COT_SFT_PROCS"])
COT_SEED_BASE = int(os.environ["COT_SEED_BASE"])
RESUME_FROM   = os.environ["RESUME_FROM_POINTER"]

CAMPAIGN_PATH = f"{ART}/{NS}_campaign.json"
REPORT_PATH   = f"{ART}/{NS}_corpus_report.json"
RESULTS_PATH  = f"chess-trainer/docs/research/{NS}_results.json"
VERDICT_PATH  = f"chess-trainer/docs/research/{NS.upper()}_VERDICT.md"

# Gate baseline (pre-task-212 mix_sft numbers).
BASELINE_RESULTS = "chess-trainer/docs/research/mixed_sft_results.json"

# Late imports after env is pinned (checkpoints reads CKPT_PREFIX at import).
from chess_trainer import checkpoints
from chess_trainer import dataset_registry
from chess_trainer import public_data_pipeline as general
from chess_trainer import stockfish_engine as sf
from chess_trainer import verdict_tables
from chess_trainer.cot_data_pipeline import generate_cot_examples, _load_seen_fens
from chess_trainer.config import Config, CONFIG
from chess_trainer.run_status import RunStatus
from chess_trainer.tinker_io import ResilientSamplingClient, await_future, make_service_client
from chess_trainer.completion_benchmark import run_both_policies, print_report


# --------------------------------------------------------------------------- #
# Small JSON helpers (atomic write; tolerant read)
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
            f"To launch: touch {ARM_FILE}  then restart this workflow."
        )
        return False
    os.remove(ARM_FILE)
    print(f"Arm file found and removed: {ARM_FILE}")
    return True


# --------------------------------------------------------------------------- #
# Phase 1: seed the mixe_ state pointer from the mix_sft final state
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
            "cannot warm-start the enriched-mix continuation."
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
            f"mixenrich-resume-check-{uuid.uuid4().hex[:8]}"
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
# Phase 2: enriched-template CoT slice (parallel sealed chunks)
# --------------------------------------------------------------------------- #

def _cot_chunk_path(seed: int) -> str:
    return os.path.join(COT_CHUNK_DIR, f"enriched_chunk_seed{seed}.jsonl")


def _gen_enriched_chunk(args: tuple[int, int, set[str]]) -> str:
    """Worker: generate one seeded enriched-template chunk to a sealed file.

    Runs in a child process; opens its own Stockfish engine.  Writes a
    ``.stats.json`` sidecar next to the sealed chunk.  Dedupe is chunk-local;
    the merge pass does the global FEN dedupe."""
    import os, json, random
    from chess_trainer.cot_data_pipeline import generate_cot_examples
    from chess_trainer.config import Config

    seed, target, seen_fens = args
    path = _cot_chunk_path(seed)
    if os.path.exists(path):
        return path

    cfg = Config()
    # Override ply range and depth from env (already set in parent).
    rows: list[str] = []
    seen = set(seen_fens)
    for ex in generate_cot_examples(cfg, seed=seed, seen_fens=seen):
        rows.append(ex.to_json())
        if len(rows) >= target:
            break

    tmp = path + f".tmp{os.getpid()}"
    with open(tmp, "w") as f:
        f.write("\n".join(rows) + "\n")
    os.replace(tmp, path)

    stats_path = path.replace(".jsonl", ".stats.json")
    json.dump({"seed": seed, "rows": len(rows)}, open(stats_path, "w"))
    print(f"  enriched chunk seed={seed}: {len(rows):,} traces", flush=True)
    return path


def _ply_coverage(plies: list[int]) -> dict:
    if not plies:
        return {}
    return {
        "min_ply": min(plies),
        "median_ply": int(statistics.median(plies)),
        "max_ply": max(plies),
        "frac_ply_ge_20": round(sum(p >= 20 for p in plies) / len(plies), 4),
        "frac_ply_ge_30": round(sum(p >= 30 for p in plies) / len(plies), 4),
    }


def _slice_ply_coverage(path: str) -> dict:
    plies: list[int] = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line:
                try:
                    plies.append(int(json.loads(line).get("ply", 0)))
                except (json.JSONDecodeError, TypeError):
                    pass
    return _ply_coverage(plies)


def _build_enriched_slice() -> tuple[int, dict]:
    """Generate the enriched CoT slice in parallel sealed chunks.

    Each chunk generates explore games from a different seed; global FEN dedupe
    happens at merge time.  Returns (n_rows, ply_coverage_dict).
    """
    if os.path.exists(COT_SLICE_OUT):
        have = _count_rows(COT_SLICE_OUT)
        if have >= COT_ROWS:
            print(f"[3/5] Enriched CoT slice already built ({have:,} rows); skipping.")
            return have, _slice_ply_coverage(COT_SLICE_OUT)

    os.makedirs(COT_CHUNK_DIR, exist_ok=True)
    # Distribute work: each process generates roughly COT_ROWS / PROCS per seed.
    per_proc = math.ceil(COT_ROWS / PROCS)
    seeds = [COT_SEED_BASE + i for i in range(PROCS)]
    print(f"[3/5] Generating {COT_ROWS:,} enriched CoT traces via {PROCS} procs "
          f"(seeds {seeds[0]}..{seeds[-1]}, {per_proc:,}/proc) ...")

    # Spawn workers (each opens its own engine; no shared state needed).
    args_list = [(seed, per_proc, set()) for seed in seeds]
    with spawn_pool(PROCS) as pool:
        chunk_paths = list(pool.map(_gen_enriched_chunk, args_list))

    # Merge with global FEN dedupe.
    seen_fens: set[str] = set()
    rows: list[str] = []
    plies: list[int] = []
    for cp in chunk_paths:
        if not os.path.exists(cp):
            continue
        with open(cp) as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    obj = json.loads(line)
                    fen = obj["fen"]
                    if fen in seen_fens:
                        continue
                    seen_fens.add(fen)
                    rows.append(line)
                    plies.append(int(obj.get("ply", 0)))
                    if len(rows) >= COT_ROWS:
                        break
                except (json.JSONDecodeError, KeyError):
                    pass
        if len(rows) >= COT_ROWS:
            break

    if not rows:
        raise SystemExit("Enriched CoT slice generation produced 0 rows; refusing.")

    tmp = COT_SLICE_OUT + ".tmp"
    with open(tmp, "w") as f:
        f.write("\n".join(rows) + "\n")
    os.replace(tmp, COT_SLICE_OUT)
    cov = _ply_coverage(plies)
    print(f"  slice ready: {len(rows):,} unique rows, coverage={cov}")

    # Register in dataset registry for reproducibility.
    key = f"mixenriched_cot_s{COT_SEED_BASE}"
    meta_path = COT_SLICE_OUT.replace(".jsonl", ".meta.json")
    _write_json(meta_path, {"rows": len(rows), "ply_coverage": cov,
                             "seed_base": COT_SEED_BASE,
                             "generator": "enriched_template_v1"})
    dataset_registry.push(key, COT_SLICE_OUT, meta_path, rows=len(rows),
                           exhausted=False,
                           params={"generator": "enriched_template_v1",
                                   "seed_base": COT_SEED_BASE})
    return len(rows), cov


# --------------------------------------------------------------------------- #
# Phase 3: build mixed corpus (terse tail + enriched CoT)
# --------------------------------------------------------------------------- #

def _topup_general_cache() -> str:
    """Ensure the general cache has at least GEN_OFFSET + GEN_NEW rows; return path."""
    source = os.environ.get("PUBLIC_DATA_URL", general.DEFAULT_PUBLIC_URL)
    min_depth = int(os.environ["PUBLIC_MIN_DEPTH"])
    cache_path, meta_path = general._cache_paths(source, min_depth)
    key = general._cache_key(source, min_depth)
    dataset_registry.pull(key, cache_path, meta_path)
    if not os.path.exists(cache_path):
        raise SystemExit(
            f"General cache {cache_path} missing and not recoverable from "
            f"object storage (key {key}). Refusing to rebuild blind."
        )
    need_total = GEN_OFFSET + GEN_NEW
    rows = _count_rows(cache_path)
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
        for ex in general._stream_examples(source, min_depth, _H()):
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
        json.dump({"source": source, "min_depth": min_depth,
                   "rows": total, "exhausted": False}, mf)
    dataset_registry.push(key, cache_path, meta_path, rows=total, exhausted=False,
                          params={"source": source, "min_depth": min_depth})
    print(f"  top-up done: +{added:,} rows")
    return cache_path


def _build_corpus(cot_rows: int, cov: dict) -> dict:
    report = _read_json(REPORT_PATH)
    # The ledger, not this module's historical constant, decides where the
    # fresh terse tail starts: GENERAL_OFFSET_ROWS was correct the day it
    # was written and every later run moved the mark past it.
    global GEN_OFFSET
    GEN_OFFSET = consumption_ledger.campaign_offset(
        GEN_OFFSET, rows=GEN_NEW, label='mix_enriched_run',
        report=report, corpora=[CORPUS_OUT])

    if (report and os.path.exists(CORPUS_OUT)
            and _count_rows(CORPUS_OUT) == report.get("total_rows")):
        print(f"[4/5] Corpus already built ({report['total_rows']:,} rows); skipping.")
        return report

    t0 = time.time()
    print(f"[4/5] Building corpus: {GEN_NEW:,} fresh terse rows + "
          f"{cot_rows:,} enriched CoT rows ...")
    cache_path = _topup_general_cache()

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
            if line.strip():
                lines.append(line.strip())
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
            "terse": (f"cache tail rows [{GEN_OFFSET:,}, {GEN_OFFSET + GEN_NEW:,}) "
                      "of the append-only dedup-by-FEN general cache -- disjoint from "
                      "all prior runs' rows by construction"),
            "cot": (f"enriched-template explore-game lineage, seeds {COT_SEED_BASE}+; "
                    "all claims derived from FEN + python-chess + Stockfish multipv; "
                    "FEN-deduped within the slice"),
        },
        "build_minutes": round((time.time() - t0) / 60, 1),
    }
    _write_json(REPORT_PATH, report)
    print(f"  corpus ready: {total:,} rows ({report['cot_fraction']*100:.1f}% CoT) "
          f"in {report['build_minutes']:.1f} min")
    return report


# --------------------------------------------------------------------------- #
# Phase 4: train
# --------------------------------------------------------------------------- #

def _train(report: dict, rs: RunStatus) -> dict:
    status_path = f"{ART}/{NS}_sft_status.json"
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
        "SFT_RESUME":       "1",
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
# Phase 5: bench + gate + verdict
# --------------------------------------------------------------------------- #

def _run_native_eval_arms() -> dict:
    """Run native_eval mix arms against the new (mixe_) sampler."""
    results_file = os.path.join(ART, "native_eval_results.json")
    env = dict(os.environ)
    env.pop("CKPT_PREFIX", None)
    env.update({
        "NATIVE_EVAL_MIX": checkpoints.SFT_SAMPLER,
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


def _run_wide_bench(ckpt_id: str, sampler_path: str) -> dict | None:
    """Standard terse wide-bench gate as a subprocess."""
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
        raise SystemExit(f"wide_bench exited with {proc.returncode}")
    entry = checkpoints.get_checkpoint(ckpt_id) or {}
    return (entry.get("metrics") or {}).get("wide_bench")


def _sample_traces(k: int = 20) -> list[str]:
    """Deterministic qualitative sample from the enriched CoT slice."""
    rows: list[str] = []
    with open(COT_SLICE_OUT) as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line)["completion"])
    rng = random.Random(42)
    return rng.sample(rows, min(k, len(rows)))


def _gate(arms: dict, base_arms: dict) -> tuple[bool, list[str]]:
    """Evaluate the gate vs the pre-#212 mix_sft baseline."""
    mt = arms.get("mix_terse") or {}
    mc = arms.get("mix_cot") or {}
    bt = base_arms.get("mix_terse") or {}
    bc = base_arms.get("mix_cot") or {}

    def _g(d, *ks, default=float("nan")):
        for k in ks:
            d = (d or {}).get(k, {})
        return d if isinstance(d, (int, float)) else default

    checks = []
    t_legal  = _g(mt, "move_quality", "legal_rate")
    bt_legal = _g(bt, "move_quality", "legal_rate")
    t_comp   = _g(mt, "completion", "completion_rate")
    bt_comp  = _g(bt, "completion", "completion_rate")
    ok1 = t_legal >= bt_legal - 0.05 and t_comp >= bt_comp - 0.34
    checks.append((ok1,
        f"terse within noise: legal {t_legal:.0%} vs {bt_legal:.0%} "
        f"(>= -5pp), completion {t_comp:.0%} vs {bt_comp:.0%} (>= -2 games)"))

    c_legal  = _g(mc, "move_quality", "legal_rate")
    bc_legal = _g(bc, "move_quality", "legal_rate")
    ok2 = c_legal >= bc_legal
    checks.append((ok2, f"CoT legal >= baseline: {c_legal:.0%} vs {bc_legal:.0%}"))

    c_cp = _g(mc, "move_quality", "avg_cp_loss")
    ok3 = c_cp == c_cp and c_cp <= 50
    checks.append((ok3, f"CoT avg cp loss <= 50: {c_cp:.0f}"))

    c_gr = _g(mc, "cost", "grounded_claim_rate")
    ok4 = c_gr == c_gr and c_gr >= 0.90
    checks.append((ok4, f"CoT grounded-claim rate >= 90%: {c_gr:.0%}"))

    passed = all(ok for ok, _ in checks)
    return passed, [("PASS  " if ok else "FAIL  ") + msg for ok, msg in checks]


def _write_verdict(report: dict, g: dict, s: dict, arms: dict,
                   wide: dict | None, ckpt_id: str) -> str:
    base      = (_read_json(BASELINE_RESULTS) or {})
    base_arms = base.get("native_eval_arms", {})
    passed, lines_gate = _gate(arms, base_arms)
    mc = arms.get("mix_cot") or {}
    bc = base_arms.get("mix_cot") or {}

    if passed:
        rec = ("GATE PASSED -- enriched-template CoT slice kept/improved the mix "
               "baseline; the five tactical-pattern detectors held move strength")
    else:
        rec = "GATE FAILED -- enriched-template slice did not hold the mix baseline"

    def _g(d, *ks, default=float("nan")):
        for k in ks:
            d = (d or {}).get(k, {})
        return d if isinstance(d, (int, float)) else default

    def _row(name, f, fmt="{:.0%}"):
        va, vb = f(arms), f(base_arms)
        def _c(v):
            try:
                return fmt.format(v)
            except (ValueError, TypeError):
                return str(v)
        return f"| {name} | {_c(va)} | {_c(vb)} |"

    samples = _sample_traces(20)
    lines = [
        "# Enriched-template mix SFT verdict",
        "",
        f"- Run: `{RUN_ID}` -> milestone `{ckpt_id}` (continued from `{RESUME_FROM}`)",
        f"- Corpus: {report['terse_rows']:,} terse + {report['cot_rows']:,} enriched-template "
        f"CoT ({report['cot_fraction']*100:.1f}% CoT), plies {report.get('cot_ply_coverage')}",
        "- Slice generator: deterministic tactical detectors (hanging, fork, discovered, "
        "back-rank, refutation-gap); all claims from FEN + python-chess + Stockfish multipv",
        "",
        "## Gate vs mix_sft baseline (pre-#212 numbers)",
        "",
        *[f"- {l}" for l in lines_gate],
        "",
        f"## Verdict: **{rec}**",
        "",
        "## Side-by-side (native_eval arms; this run vs mix_sft-35d76d5f)",
        "",
        "| metric | enriched mix | baseline mix |",
        "|---|---:|---:|",
        _row("terse legal", lambda a: _g(a.get("mix_terse"), "move_quality", "legal_rate")),
        _row("terse completion", lambda a: _g(a.get("mix_terse"), "completion", "completion_rate")),
        _row("terse avg cp loss", lambda a: _g(a.get("mix_terse"), "move_quality", "avg_cp_loss"), "{:.0f}"),
        _row("CoT legal", lambda a: _g(a.get("mix_cot"), "move_quality", "legal_rate")),
        _row("CoT avg cp loss", lambda a: _g(a.get("mix_cot"), "move_quality", "avg_cp_loss"), "{:.0f}"),
        _row("CoT completion", lambda a: _g(a.get("mix_cot"), "completion", "completion_rate")),
        _row("CoT grounded-claim rate", lambda a: _g(a.get("mix_cot"), "cost", "grounded_claim_rate")),
        _row("CoT avg reasoning chars", lambda a: _g(a.get("mix_cot"), "cost", "avg_reason_chars"), "{:.0f}"),
        _row("CoT avg completion tokens", lambda a: _g(a.get("mix_cot"), "cost", "avg_completion_tokens"), "{:.1f}"),
        "",
        "## Terse benches (this checkpoint)",
        "",
        f"- 20+20: greedy {g.get('completion_rate', 0)*100:.0f}%, "
        f"sampled {s.get('completion_rate', 0)*100:.0f}% "
        f"(baseline mix_sft 20+20: greedy {_g(base, 'greedy', 'completion_rate')*100:.0f}%, "
        f"sampled {_g(base, 'sampled', 'completion_rate')*100:.0f}%)",
    ]
    if wide:
        lines.append(
            f"- wide bench ({wide.get('games')}+{wide.get('games')}): greedy "
            f"{_g(wide, 'greedy', 'completion_rate')*100:.0f}%, sampled "
            f"{_g(wide, 'sampled', 'completion_rate')*100:.0f}%")

    lines += [
        "",
        "## Qualitative trace sample (enriched-template generator, ≥20 traces)",
        "",
        "Each trace below was generated by the enriched template engine.  Traces",
        "containing tactical annotations (hanging, fork, discovered, back-rank,",
        "refutation-gap) are marked in bold where the pattern fired.",
        "",
        "Baseline (original template) sample for contrast:",
        "",
        "> " + (bc.get("samples", ["(none)"])[0] or "").strip().replace("\n", " ")[:400],
        "",
        "Enriched-checkpoint greedy CoT samples:",
        "",
        *[f"> {t.strip()[:600]}".replace("\n", " ")
          for t in (mc.get("samples") or [])],
        "",
        "Training-slice enriched traces (deterministic sample of 20):",
        "",
        *[f"{i+1}. " + t.strip().replace("\n", " ")[:600]
          for i, t in enumerate(samples)],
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
    print(f"ENRICHED-TEMPLATE MIX SFT  terse={GEN_NEW:,} + enriched_cot={COT_ROWS:,} "
          f"(resume from {RESUME_FROM})  rank={cfg.lora_rank} "
          f"batch={cfg.sft_batch_size} lr={cfg.sft_learning_rate}")
    print("=" * 70)
    _update_campaign(state="in_progress")

    rs = RunStatus(RUN_ID, kind="sft", phase="seed_pointer",
                   bench_every=int(os.environ["SFT_BENCH_EVERY"]))
    try:
        state_path = _seed_resume_pointer()
        _resume_check(state_path, cfg, rs)

        rs.update(phase="enriched_slice", force=True)
        cot_rows, cov = _build_enriched_slice()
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
        rs.update(phase="native_eval", force=True)
        arms = _run_native_eval_arms()

        label = (
            f"SFT mix w/ enriched CoT ({report['terse_rows']//1000}k terse + "
            f"{report['cot_rows']//1000}k enriched traces, "
            f"from {RESUME_FROM}, rank-{cfg.lora_rank}) "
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

        print("\n[bench] Terse wide-bench gate ...")
        rs.update(phase="wide_bench", force=True)
        wide = _run_wide_bench(ckpt_id, sampler_path)

        rec = _write_verdict(report, g, s, arms, wide, ckpt_id)
        checkpoints.annotate_checkpoint(
            ckpt_id, label=label + (" [GATE PASSED]" if rec.startswith("GATE PASSED")
                                    else " [GATE FAILED]"))
        _write_json(RESULTS_PATH, {
            "checkpoint_id": ckpt_id,
            "sampler_path": sampler_path,
            "corpus_report": report,
            "bench_games": BENCH_GAMES,
            "greedy": g,
            "sampled": s,
            "native_eval_arms": arms,
            "wide_bench": wide,
            "verdict": rec,
            "verdict_path": VERDICT_PATH,
        })
        _update_campaign(state="done", checkpoint_id=ckpt_id, verdict=rec)
        rs.finish(checkpoint_id=ckpt_id, sampler_path=sampler_path)
        print(f"\nMIX_ENRICHED_COMPLETE  results -> {RESULTS_PATH}")
    except BaseException as e:
        rs.fail(error=f"{type(e).__name__}: {e}")
        raise


if __name__ == "__main__":
    main()
