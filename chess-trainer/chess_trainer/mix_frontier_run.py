"""
mix_frontier_run.py -- retrain the SFT mix with frontier-distilled CoT traces
===============================================================================

The mixed-format checkpoint (``mix_sft``) reasons in *templated* synthetic prose
(``synthesize_reasoning``): board-accurate, but it never states the tactical
motivation ("the queen is attacked, so it must move"). The frontier-distillation
pipeline (``cot_frontier_pipeline``) produces causal, tactically-motivated
traces -- GPT reasons from the grounded position without being told the answer,
and only legal, close-to-best conclusions are kept. This run swaps the mix
recipe's CoT slice for those frontier traces and asks:

    Does a frontier-distilled CoT slice keep (or improve) the mix_sft
    baseline's numbers -- terse interface within noise, CoT legal >= 90%,
    CoT cp loss <= ~50, groundedness held -- while making the traces
    visibly richer (tactical motivation the templates lack)?

Gate baseline: ``mix_sft-35d76d5f`` (docs/research/mixed_sft_results.json).
NOTE: the late-ply continuation (task #212, ``mixd_``) regressed CoT cp loss to
~146; the gate compares against the PRE-#212 mix_sft numbers, not mixd.

Design (mirrors ``mix_deep_run`` -- same campaign shape, new namespace):

* **Continuation of the baseline.** Resume from the ``mix_sft`` *state* into
  the isolated ``mixf_`` pointer namespace. Registry default untouched.
* **Frontier CoT slice.** ~20k rejection-sampled traces over the SAME
  explore-position lineage the original mix slice used (plies 0-40), FEN-
  deduped, generated in sealed parallel chunks with a prompt-budget guard,
  acceptance/cost reported, pushed to the dataset registry.
* **Terse anchor, same dose.** 180k fresh terse tail rows (cache rows
  [24.34M, 24.52M) -- disjoint from every prior run by the cache's append-only
  construction) + 20k frontier traces = 200k rows, 10% CoT.
* **Benched on the gate.** Standard terse 20+20, native_eval ``mix_terse`` /
  ``mix_cot`` arms pointed at the NEW sampler, then the 50-game terse wide
  bench -- all compared row-for-row against the mix_sft baseline.

Launch (arm-file guarded workflow "Mix Frontier Run")::

    touch chess-trainer/artifacts/.arm-mix-frontier
    # then restart the workflow

Strict-gate retry (task #225): the whole campaign is namespaced via
``FRONTIER_NAMESPACE`` so it can be re-run with a tighter rejection gate
without touching the original campaign's files. The strict run additionally
seeds its slice for free by *filtering* the original campaign's traces: set
``FILTER_SOURCE_KEY`` to the prior slice's dataset-registry key and every
trace whose move regrades (fresh Stockfish multipv) within the NEW
``COT_FRONTIER_MAX_CP_LOSS`` -- or is exactly best -- is reused; only the
shortfall is generated with fresh (strictly-gated) frontier prompts.

Condensed-trace retry (task #227): after the loose AND strict gates both
failed on CoT move strength (cp loss 101 / 81 vs baseline 46), the remaining
lever is trace length/format. Set ``CONDENSE_SOURCE_KEY`` to a prior
campaign's slice key and the whole slice is derived for FREE (no OpenAI, no
Stockfish): every accepted trace is condensed to its 1-2 sentence causal
core (``cot_condense``), the moves/labels untouched -- they already passed
the strict cp gate. ``CONDENSE_SOURCE_KEY`` and ``FILTER_SOURCE_KEY`` are
mutually exclusive.

Env (all defaulted):
  FRONTIER_NAMESPACE     mix_frontier     names ALL campaign files + arm file
  FILTER_SOURCE_KEY      (empty)          dataset key to filter-seed the slice from
  CONDENSE_SOURCE_KEY    (empty)          dataset key to condense the whole slice from
  COT_SEED_BASE          9000             explore-game seed base for new chunks
  CKPT_PREFIX            mixf_            pointer namespace (set before import!)
  RESUME_FROM_POINTER    mix_sft          state pointer we warm-start from
  LORA_RANK              128              must match the lineage
  GENERAL_OFFSET_ROWS    24340000         cache rows consumed by all prior runs
  GENERAL_NEW_ROWS       180000           new terse rows (cache tail)
  COT_ROWS               13152            frontier traces (~7%; quota-capped, user-approved)
  FRONTIER_PROCS         4                parallel chunk processes
  COT_FRONTIER_WORKERS   12               OpenAI threads per chunk process
  COT_FRONTIER_GAMES     12               explore games per chunk
  COT_FRONTIER_MAX_PLIES 40               same ply range as the original mix slice
  FRONTIER_MAX_PROMPTS   130000            budget guard: abort past this many calls
  PUBLIC_MIN_DEPTH       20               must match the cache key
  WIDE_BENCH_GAMES       50               final terse wide-bench gate
  SFT_BENCH_EVERY        500
  BENCH_GAMES            20
  RESUME_CHECK_GAMES     8
  RUN_ID                 mix_frontier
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

NS = os.environ.setdefault("FRONTIER_NAMESPACE", "mix_frontier")

_DEFAULTS = {
    "FILTER_SOURCE_KEY":      "",
    "CONDENSE_SOURCE_KEY":    "",
    "COT_SEED_BASE":          "9000",
    "CKPT_PREFIX":            "mixf_",
    "RESUME_FROM_POINTER":    "mix_sft",
    "LORA_RANK":              "128",
    "GENERAL_OFFSET_ROWS":    "24340000",
    "GENERAL_NEW_ROWS":       "180000",
    "COT_ROWS":               "13152",
    "FRONTIER_PROCS":         "4",
    "COT_FRONTIER_WORKERS":   "12",
    "COT_FRONTIER_GAMES":     "12",
    "COT_FRONTIER_MAX_PLIES": "40",
    "FRONTIER_MAX_PROMPTS":   "130000",
    "PUBLIC_MIN_DEPTH":       "20",
    "CORPUS_OUT":             f"chess-trainer/artifacts/{NS}_dataset.jsonl",
    "WIDE_BENCH_GAMES":       "50",
    "SFT_BATCH_SIZE":         "128",
    "SFT_EPOCHS":             "1",
    "SFT_BENCH_EVERY":        "500",
    "SFT_CHECKPOINT_EVERY":   "250",
    "BENCH_GAMES":            "20",
    "RESUME_CHECK_GAMES":     "8",
    "RUN_ID":                 "mix_frontier",
}
for k, v in _DEFAULTS.items():
    os.environ.setdefault(k, v)

ART           = "chess-trainer/artifacts"
ARM_FILE      = f"{ART}/.arm-{NS.replace('_', '-')}"
CORPUS_OUT    = os.environ["CORPUS_OUT"]
COT_SLICE_OUT = f"{ART}/{NS}_cot_slice.jsonl"
COT_CHUNK_DIR = f"{ART}/cache/{NS}_cot_chunks"
BENCH_GAMES   = int(os.environ["BENCH_GAMES"])
RUN_ID        = os.environ["RUN_ID"]
BATCH         = int(os.environ["SFT_BATCH_SIZE"])
GEN_OFFSET    = int(os.environ["GENERAL_OFFSET_ROWS"])
GEN_NEW       = int(os.environ["GENERAL_NEW_ROWS"])
COT_ROWS      = int(os.environ["COT_ROWS"])
PROCS         = int(os.environ["FRONTIER_PROCS"])
CHUNK_GAMES   = int(os.environ["COT_FRONTIER_GAMES"])
MAX_PROMPTS   = int(os.environ["FRONTIER_MAX_PROMPTS"])
MIN_DEPTH     = int(os.environ["PUBLIC_MIN_DEPTH"])
RESUME_FROM   = os.environ["RESUME_FROM_POINTER"]
FILTER_KEY    = os.environ["FILTER_SOURCE_KEY"]
CONDENSE_KEY  = os.environ["CONDENSE_SOURCE_KEY"]
if FILTER_KEY and CONDENSE_KEY:
    raise SystemExit("FILTER_SOURCE_KEY and CONDENSE_SOURCE_KEY are mutually exclusive.")
# Prior CoT lineages used bases 0.., 5000.., 7000.., 9000..; a namespaced
# re-run must pick a fresh, non-colliding base (e.g. 20000).
COT_SEED_BASE = int(os.environ["COT_SEED_BASE"])

CAMPAIGN_PATH = f"{ART}/{NS}_campaign.json"
REPORT_PATH   = f"{ART}/{NS}_corpus_report.json"
RESULTS_PATH  = f"chess-trainer/docs/research/{NS}_results.json"
VERDICT_PATH  = f"chess-trainer/docs/research/{NS.upper()}_VERDICT.md"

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

# Gate baseline (pre-task-212 mix_sft numbers -- see module docstring).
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
# Phase 1: seed the mixf_ state pointer from the mix_sft final state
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
            "cannot warm-start the frontier-mix continuation."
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
            f"mixfrontier-resume-check-{uuid.uuid4().hex[:8]}"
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
# Phase 2a-0: filter-seed the slice from a prior campaign's traces (free rows)
# --------------------------------------------------------------------------- #
def _filter_shard_path(idx: int) -> str:
    return os.path.join(COT_CHUNK_DIR, f"filtered_shard{idx}.jsonl")


def _filter_shard(job: tuple[int, list[str]]) -> str:
    """Worker: regrade one shard of prior-campaign traces against Stockfish and
    keep only rows whose move is exactly best or within the (new, stricter)
    ``COT_FRONTIER_MAX_CP_LOSS``. No frontier prompts are spent. Sealed +
    stats-sidecarred exactly like a generated chunk (``prompts_sent`` = 0)."""
    import chess
    from chess_trainer import cot_frontier_pipeline as fp

    idx, lines = job
    path = _filter_shard_path(idx)
    if os.path.exists(path):
        return path
    knobs = fp._config_knobs(Config())
    scanned = kept = 0
    tmp = f"{path}.tmp{os.getpid()}"
    with open(tmp, "w") as f, sf.open_engine() as engine:
        for line in lines:
            try:
                obj = json.loads(line)
                board = chess.Board(obj["fen"])
                move = chess.Move.from_uci(obj["best_move"])
            except (json.JSONDecodeError, KeyError, ValueError):
                continue
            scanned += 1
            if move not in board.legal_moves:
                continue
            scored = sf.top_moves_with_pv(
                engine, board, k=knobs["top_k"], depth=knobs["depth"]
            )
            if not scored:
                continue
            loss = fp._cp_loss(engine, board, move, scored, scored[0].cp,
                               knobs["depth"])
            if move == scored[0].move or loss <= knobs["max_cp_loss"]:
                f.write(line + "\n")
                kept += 1
    os.replace(tmp, path)
    _write_json(path.replace(".jsonl", ".stats.json"), {
        "positions": scanned, "accepted": kept, "prompts_sent": 0,
        "filtered_from": FILTER_KEY,
    })
    print(f"  filter shard {idx}: kept {kept}/{scanned} "
          f"(gate <= {knobs['max_cp_loss']}cp or exact-best)", flush=True)
    return path


def _build_filtered_seed(merge) -> None:
    """Regrade the FILTER_SOURCE_KEY traces (PROCS parallel sealed shards; each
    shard is resumable independently) and merge the survivors into the slice."""
    if not FILTER_KEY:
        return
    from chess_trainer.procpool import spawn_pool

    if not all(os.path.exists(_filter_shard_path(i)) for i in range(PROCS)):
        os.makedirs(COT_CHUNK_DIR, exist_ok=True)
        src = os.path.join(COT_CHUNK_DIR, "filter_source.jsonl")
        if not os.path.exists(src):
            dataset_registry.pull(FILTER_KEY, src,
                                  src.replace(".jsonl", ".meta.json"))
        if not os.path.exists(src):
            raise SystemExit(
                f"FILTER_SOURCE_KEY {FILTER_KEY!r} could not be pulled from the "
                "dataset registry; refusing to regenerate what filtering gets free."
            )
        with open(src) as f:
            lines = [l.strip() for l in f if l.strip()]
        print(f"  filter-seeding from {FILTER_KEY}: regrading {len(lines):,} "
              f"prior traces on {PROCS} procs ...", flush=True)
        shards = [(i, lines[i::PROCS]) for i in range(PROCS)]
        with spawn_pool(PROCS) as pool:
            list(pool.map(_filter_shard, shards))
    for i in range(PROCS):
        merge(_filter_shard_path(i))


# --------------------------------------------------------------------------- #
# Phase 2a-0b: condense a prior campaign's whole slice (task #227; free rows)
# --------------------------------------------------------------------------- #
def _build_condensed_slice() -> tuple[int, dict, dict]:
    """Derive the ENTIRE slice by condensing CONDENSE_SOURCE_KEY's traces to
    their 1-2 sentence causal core (``cot_condense``). Moves and labels are
    untouched -- they already passed the source campaign's Stockfish gate --
    so no OpenAI prompts and no regrading are spent."""
    from chess_trainer import cot_condense

    if os.path.exists(COT_SLICE_OUT):
        have = _count_rows(COT_SLICE_OUT)
        if have >= min(COT_ROWS, 1):
            print(f"[3/5] Condensed slice already built ({have:,} rows); skipping.")
            return have, _slice_ply_coverage(COT_SLICE_OUT), _aggregate_chunk_stats()

    os.makedirs(COT_CHUNK_DIR, exist_ok=True)
    src = os.path.join(COT_CHUNK_DIR, "condense_source.jsonl")
    if not os.path.exists(src):
        dataset_registry.pull(CONDENSE_KEY, src, src.replace(".jsonl", ".meta.json"))
    if not os.path.exists(src):
        raise SystemExit(
            f"CONDENSE_SOURCE_KEY {CONDENSE_KEY!r} could not be pulled from the "
            "dataset registry; the condensed retry has nothing to derive from."
        )

    seen: set[str] = set()
    rows: list[str] = []
    plies: list[int] = []
    chars_before: list[int] = []
    chars_after: list[int] = []
    with open(src) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
                if obj["fen"] in seen:
                    continue
                out = cot_condense.condense_row(obj)
            except (json.JSONDecodeError, KeyError, ValueError):
                continue
            seen.add(obj["fen"])
            chars_before.append(len(obj["completion"]))
            chars_after.append(len(out["completion"]))
            rows.append(json.dumps(out))
            plies.append(int(obj.get("ply", 0)))
            if len(rows) >= COT_ROWS:
                break
    if not rows:
        raise SystemExit(f"Condensing {CONDENSE_KEY!r} produced 0 rows; refusing.")

    tmp = COT_SLICE_OUT + ".tmp"
    with open(tmp, "w") as f:
        f.write("\n".join(rows) + "\n")
    os.replace(tmp, COT_SLICE_OUT)
    cov = _ply_coverage(plies)
    stats = {
        "positions": len(rows), "accepted": len(rows), "prompts_sent": 0,
        "input_tokens": 0, "output_tokens": 0, "chunks": 0,
        "acceptance_rate": 1.0,
        "condensed_from": CONDENSE_KEY,
        "avg_completion_chars_before": round(statistics.mean(chars_before), 1),
        "avg_completion_chars_after": round(statistics.mean(chars_after), 1),
    }
    print(f"[3/5] Condensed slice ready: {len(rows):,} rows from {CONDENSE_KEY} "
          f"(avg completion chars {stats['avg_completion_chars_before']:.0f} -> "
          f"{stats['avg_completion_chars_after']:.0f})  coverage={cov}")

    key = f"{NS.replace('_', '')}_cot_condensed_s{COT_SEED_BASE}"
    meta_path = COT_SLICE_OUT.replace(".jsonl", ".meta.json")
    with open(meta_path, "w") as f:
        json.dump({"rows": len(rows), "ply_coverage": cov,
                   "generation_stats": stats}, f)
    dataset_registry.push(key, COT_SLICE_OUT, meta_path, rows=len(rows),
                          exhausted=False,
                          params={"condensed_from": CONDENSE_KEY})
    return len(rows), cov, stats


# --------------------------------------------------------------------------- #
# Phase 2a: frontier CoT slice (parallel sealed chunks + budget guard)
# --------------------------------------------------------------------------- #
def _cot_chunk_path(seed: int) -> str:
    return os.path.join(COT_CHUNK_DIR, f"frontier_chunk_seed{seed}.jsonl")


def _gen_frontier_chunk(seed: int) -> str:
    """Worker: rejection-sample one seeded frontier chunk to a sealed file.

    Runs in a child process; opens its own Stockfish engine and its own OpenAI
    sampler thread pool. Writes a ``.stats.json`` sidecar (positions, prompts
    sent, acceptance, token usage) next to the sealed chunk so the parent can
    aggregate acceptance rate and cost. Dedupe here is only chunk-local -- the
    merge pass does the global FEN dedupe."""
    from chess_trainer.config import CONFIG as _CFG
    from chess_trainer import cot_frontier_pipeline as fp

    path = _cot_chunk_path(seed)
    if os.path.exists(path):
        return path
    os.makedirs(COT_CHUNK_DIR, exist_ok=True)
    workers = int(os.environ["COT_FRONTIER_WORKERS"])
    sampler = fp.make_openai_sampler(_CFG.cot_frontier_model, workers=workers)
    stats: dict = {}
    tmp = f"{path}.tmp{os.getpid()}"
    with open(tmp, "w") as f:
        def _sink(rows):
            for ex in rows:
                f.write(ex.to_json() + "\n")
            f.flush()
        with sf.open_engine() as engine:
            fp.generate_frontier_examples(
                engine, _CFG, seed=seed, seen=set(), sampler=sampler,
                sink=_sink, stats=stats,
            )
    os.replace(tmp, path)  # seal: readers never see a partial chunk
    _write_json(path.replace(".jsonl", ".stats.json"), stats)
    print(f"  frontier chunk seed={seed}: accepted {stats.get('accepted', 0)}"
          f"/{stats.get('positions', 0)} "
          f"(prompts {stats.get('prompts_sent', 0)})", flush=True)
    return path


def _aggregate_chunk_stats() -> dict:
    agg = {"positions": 0, "accepted": 0, "prompts_sent": 0,
           "input_tokens": 0, "output_tokens": 0, "chunks": 0}
    if not os.path.isdir(COT_CHUNK_DIR):
        return agg
    for name in os.listdir(COT_CHUNK_DIR):
        if not name.endswith(".stats.json"):
            continue
        s = _read_json(os.path.join(COT_CHUNK_DIR, name)) or {}
        agg["chunks"] += 1
        for k in ("positions", "accepted", "prompts_sent"):
            agg[k] += int(s.get(k, 0))
        u = s.get("usage") or {}
        agg["input_tokens"] += int(u.get("input_tokens", 0))
        agg["output_tokens"] += int(u.get("output_tokens", 0))
    if agg["positions"]:
        agg["acceptance_rate"] = round(agg["accepted"] / agg["positions"], 4)
    return agg


def _ply_coverage(plies: list[int]) -> dict:
    if not plies:
        return {}
    return {
        "min_ply": min(plies),
        "median_ply": statistics.median(plies),
        "max_ply": max(plies),
        "frac_ply_ge_20": round(sum(p >= 20 for p in plies) / len(plies), 4),
        "frac_ply_ge_30": round(sum(p >= 30 for p in plies) / len(plies), 4),
    }


def _slice_ply_coverage(path: str) -> dict:
    plies = []
    with open(path) as f:
        for line in f:
            if line.strip():
                plies.append(int(json.loads(line).get("ply", 0)))
    return _ply_coverage(plies)


def _build_cot_slice() -> tuple[int, dict, dict]:
    """Accumulate >= COT_ROWS globally-FEN-deduped frontier traces.

    Chunks run PROCS at a time under increasing seeds and are individually
    sealed/cached, so a reaped workflow loses at most one in-flight chunk per
    process. A prompt budget (FRONTIER_MAX_PROMPTS, aggregated across sealed
    chunks) guards the OpenAI spend: if it is exhausted before COT_ROWS accepted
    traces exist, the run refuses to continue rather than burn silently."""
    if CONDENSE_KEY:
        return _build_condensed_slice()
    if os.path.exists(COT_SLICE_OUT):
        have = _count_rows(COT_SLICE_OUT)
        if have >= COT_ROWS:
            print(f"[3/5] Frontier slice already built ({have:,} rows); skipping.")
            return have, _slice_ply_coverage(COT_SLICE_OUT), _aggregate_chunk_stats()

    if not os.environ.get("OPENAI_API_KEY"):
        raise SystemExit("OPENAI_API_KEY missing; the frontier slice needs it.")

    print(f"[3/5] Building frontier CoT slice: {COT_ROWS:,} accepted traces "
          f"({PROCS} procs x {os.environ['COT_FRONTIER_WORKERS']} OpenAI threads, "
          f"{CHUNK_GAMES} games/chunk, plies [0, "
          f"{os.environ['COT_FRONTIER_MAX_PLIES']}), budget "
          f"{MAX_PROMPTS:,} prompts) ...")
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

    # Free rows first: survivors of the prior campaign's slice under the new gate.
    _build_filtered_seed(_merge)
    if FILTER_KEY:
        print(f"  from filtered seed: {len(rows):,} reusable traces")

    next_seed = COT_SEED_BASE
    # Sweep chunks a previous (reaped) attempt already sealed.
    if os.path.isdir(COT_CHUNK_DIR):
        for name in sorted(os.listdir(COT_CHUNK_DIR)):
            if name.startswith("frontier_chunk_seed") and name.endswith(".jsonl"):
                seed = int(name[len("frontier_chunk_seed"):-len(".jsonl")])
                next_seed = max(next_seed, seed + 1)
                _merge(os.path.join(COT_CHUNK_DIR, name))
    print(f"  from cached chunks: {len(rows):,} unique traces")

    quota_stop = False
    with spawn_pool(PROCS) as pool:
        while len(rows) < COT_ROWS:
            spent = _aggregate_chunk_stats()
            if spent["prompts_sent"] >= MAX_PROMPTS:
                raise SystemExit(
                    f"Frontier prompt budget exhausted: {spent['prompts_sent']:,} "
                    f">= {MAX_PROMPTS:,} prompts but only {len(rows):,}/"
                    f"{COT_ROWS:,} accepted traces. Acceptance rate "
                    f"{spent.get('acceptance_rate')} -- investigate before "
                    "raising FRONTIER_MAX_PROMPTS and re-arming."
                )
            batch_seeds = list(range(next_seed, next_seed + PROCS))
            next_seed += PROCS
            try:
                for path in pool.map(_gen_frontier_chunk, batch_seeds):
                    _merge(path)
            except Exception as exc:
                exc_str = str(exc)
                if "insufficient_quota" in exc_str or "OpenAI hard error" in exc_str:
                    print(
                        f"\n[WARN] OpenAI quota exhausted during frontier generation "
                        f"({len(rows):,}/{COT_ROWS:,} traces so far). "
                        "Proceeding to train on what we have.",
                        flush=True,
                    )
                    quota_stop = True
                    break
                raise
            rate = len(rows) / max(1e-9, (time.time() - t0) / 3600)
            print(f"  merged: {len(rows):,}/{COT_ROWS:,} unique traces "
                  f"({rate:,.0f}/h incl. cache; prompts so far "
                  f"{spent['prompts_sent']:,})", flush=True)

    rows, plies = rows[:COT_ROWS], plies[:COT_ROWS]
    tmp = COT_SLICE_OUT + ".tmp"
    with open(tmp, "w") as f:
        f.write("\n".join(rows) + "\n")
    os.replace(tmp, COT_SLICE_OUT)
    cov = _ply_coverage(plies)
    stats = _aggregate_chunk_stats()
    print(f"  frontier slice ready: {len(rows):,} rows in "
          f"{(time.time()-t0)/60:.1f} min -> {COT_SLICE_OUT}")
    print(f"  acceptance: {stats.get('acceptance_rate')} over "
          f"{stats['prompts_sent']:,} prompts; tokens in/out "
          f"{stats['input_tokens']:,}/{stats['output_tokens']:,}  coverage={cov}")

    cfg = Config()
    key = (f"{NS.replace('_', '')}_cot_{cfg.cot_frontier_model}"
           f"_cp{cfg.cot_frontier_max_cp_loss}"
           f"_mp{os.environ['COT_FRONTIER_MAX_PLIES']}_s{COT_SEED_BASE}")
    meta_path = COT_SLICE_OUT.replace(".jsonl", ".meta.json")
    with open(meta_path, "w") as f:
        json.dump({"rows": len(rows), "seed_base": COT_SEED_BASE,
                   "ply_coverage": cov, "generation_stats": stats}, f)
    dataset_registry.push(key, COT_SLICE_OUT, meta_path, rows=len(rows),
                          exhausted=False,
                          params={"seed_base": COT_SEED_BASE,
                                  "model": cfg.cot_frontier_model,
                                  "max_cp_loss": cfg.cot_frontier_max_cp_loss,
                                  "max_plies": int(os.environ["COT_FRONTIER_MAX_PLIES"]),
                                  "chunk_games": CHUNK_GAMES})
    return len(rows), cov, stats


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


def _build_corpus(cot_rows: int, cov: dict, gen_stats: dict) -> dict:
    report = _read_json(REPORT_PATH)
    # The ledger, not this module's historical constant, decides where the
    # fresh terse tail starts: GENERAL_OFFSET_ROWS was correct the day it
    # was written and every later run moved the mark past it.
    global GEN_OFFSET
    GEN_OFFSET = consumption_ledger.campaign_offset(
        GEN_OFFSET, rows=GEN_NEW, label='mix_frontier_run',
        report=report, corpora=[CORPUS_OUT])

    if (
        report
        and os.path.exists(CORPUS_OUT)
        and _count_rows(CORPUS_OUT) == report.get("total_rows")
    ):
        print(f"[4/5] Corpus already built ({report['total_rows']:,} rows); skipping.")
        return report

    print(f"[4/5] Building blended corpus: {GEN_NEW:,} terse tail rows "
          f"+ {cot_rows:,} frontier traces ...")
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
        "cot_generation_stats": gen_stats,
        "total_rows": total,
        "cot_fraction": round(n_cot / total, 4),
        "steps": (total + BATCH - 1) // BATCH,
        "disjointness": {
            "terse": "cache tail rows [offset, offset+new) of the append-only "
                     "dedup-by-FEN general cache -- disjoint from all prior "
                     "runs' rows [0, offset) by construction",
            "cot": (f"condensed 1:1 from {CONDENSE_KEY} (same FENs/moves, "
                    "1-2 sentence causal-core traces)" if CONDENSE_KEY else
                    (f"filter-seeded from {FILTER_KEY} (regraded under the "
                     f"current gate) + " if FILTER_KEY else "")
                    + f"fresh frontier explore-game lineage, seeds {COT_SEED_BASE}+, "
                    f"plies [0, {os.environ['COT_FRONTIER_MAX_PLIES']}); "
                    "FEN-deduped within the slice"),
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
        "SFT_RESUME":       "1",  # continue the seeded mixf_sft state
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
# Phase 5: bench both interfaces + wide bench + gate verdict
# --------------------------------------------------------------------------- #
def _run_native_eval_arms() -> dict:
    """Run the native_eval mix arms against the NEW (mixf_) sampler."""
    results_file = os.path.join(ART, "native_eval_results.json")
    env = dict(os.environ)
    env.pop("CKPT_PREFIX", None)  # pointer names are passed explicitly
    env.update({
        "NATIVE_EVAL_MIX": checkpoints.SFT_SAMPLER,  # mixf_sft_sampler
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
    """The standard terse wide-bench gate as a subprocess (reboot-proof via its
    own greedy cache); returns the annotated metrics.wide_bench block."""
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


def _sample_traces(k: int = 12) -> list[str]:
    """A deterministic qualitative sample of the slice's completions."""
    rows = []
    with open(COT_SLICE_OUT) as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line)["completion"])
    rng = random.Random(42)
    return rng.sample(rows, min(k, len(rows)))


def _gate(arms: dict, base_arms: dict) -> tuple[bool, list[str]]:
    """Evaluate the task gate vs the pre-#212 mix_sft baseline. Returns
    (passed, human-readable per-criterion lines)."""
    mt, mc = arms.get("mix_terse") or {}, arms.get("mix_cot") or {}
    bt, bc = base_arms.get("mix_terse") or {}, base_arms.get("mix_cot") or {}

    def _g(d, *ks, default=float("nan")):
        for k in ks:
            d = (d or {}).get(k, {})
        return d if isinstance(d, (int, float)) else default

    checks = []
    # Terse within noise: legal within 5pp of baseline AND completion within
    # 2 games (6-game arm => 33pp) of the baseline's 83%.
    t_legal, bt_legal = _g(mt, "move_quality", "legal_rate"), _g(bt, "move_quality", "legal_rate")
    t_comp,  bt_comp  = _g(mt, "completion", "completion_rate"), _g(bt, "completion", "completion_rate")
    ok1 = t_legal >= bt_legal - 0.05 and t_comp >= bt_comp - 0.34
    checks.append((ok1, f"terse within noise: legal {t_legal:.0%} vs {bt_legal:.0%} "
                        f"(>= -5pp), completion {t_comp:.0%} vs {bt_comp:.0%} (>= -2 games)"))
    # CoT legal >= baseline (90%).
    c_legal, bc_legal = _g(mc, "move_quality", "legal_rate"), _g(bc, "move_quality", "legal_rate")
    ok2 = c_legal >= bc_legal
    checks.append((ok2, f"CoT legal >= baseline: {c_legal:.0%} vs {bc_legal:.0%}"))
    # CoT cp loss <= ~50.
    c_cp = _g(mc, "move_quality", "avg_cp_loss")
    ok3 = c_cp == c_cp and c_cp <= 50
    checks.append((ok3, f"CoT avg cp loss <= 50: {c_cp:.0f}"))
    # Groundedness held (>= 0.90).
    c_gr = _g(mc, "cost", "grounded_claim_rate")
    ok4 = c_gr == c_gr and c_gr >= 0.90
    checks.append((ok4, f"CoT grounded-claim rate >= 90%: {c_gr:.0%}"))
    passed = all(ok for ok, _ in checks)
    return passed, [("PASS  " if ok else "FAIL  ") + msg for ok, msg in checks]


def _write_verdict(report: dict, g: dict, s: dict, arms: dict,
                   wide: dict | None, ckpt_id: str) -> str:
    base = (_read_json(BASELINE_RESULTS) or {})
    base_arms = base.get("native_eval_arms", {})
    passed, lines_gate = _gate(arms, base_arms)
    mc = arms.get("mix_cot") or {}
    bc = base_arms.get("mix_cot") or {}
    rec = ("GATE PASSED -- frontier-distilled CoT slice kept/improved the mix "
           "baseline; re-point tasks #222/#223 at this checkpoint + generator"
           if passed else
           "GATE FAILED -- frontier-distilled slice did not hold the mix baseline")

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

    gen = report.get("cot_generation_stats", {})
    lines = [
        "# Frontier-distilled mix SFT verdict (task: swap the CoT slice)",
        "",
        f"- Run: `{RUN_ID}` -> milestone `{ckpt_id}` (continued from `{RESUME_FROM}`)",
        f"- Corpus: {report['terse_rows']:,} terse + {report['cot_rows']:,} frontier "
        f"CoT ({report['cot_fraction']*100:.1f}% CoT), plies "
        f"{report.get('cot_ply_coverage')}",
        f"- Slice generation: acceptance {gen.get('acceptance_rate')} over "
        f"{gen.get('prompts_sent', 0):,} frontier prompts; tokens in/out "
        f"{gen.get('input_tokens', 0):,}/{gen.get('output_tokens', 0):,} "
        f"(model {Config().cot_frontier_model})",
        "",
        "## Gate vs mix_sft baseline (pre-#212 numbers)",
        "",
        *[f"- {l}" for l in lines_gate],
        "",
        f"## Verdict: **{rec}**",
        "",
        "## Side-by-side (native_eval arms; this run vs mix_sft-35d76d5f)",
        "",
        "| metric | frontier mix | baseline mix |",
        "|---|---:|---:|",
        _row("terse legal", lambda a: _g(a.get('mix_terse'), 'move_quality', 'legal_rate')),
        _row("terse completion", lambda a: _g(a.get('mix_terse'), 'completion', 'completion_rate')),
        _row("terse avg cp loss", lambda a: _g(a.get('mix_terse'), 'move_quality', 'avg_cp_loss'), "{:.0f}"),
        _row("CoT legal", lambda a: _g(a.get('mix_cot'), 'move_quality', 'legal_rate')),
        _row("CoT avg cp loss", lambda a: _g(a.get('mix_cot'), 'move_quality', 'avg_cp_loss'), "{:.0f}"),
        _row("CoT completion (structural 0%)", lambda a: _g(a.get('mix_cot'), 'completion', 'completion_rate')),
        _row("CoT grounded-claim rate", lambda a: _g(a.get('mix_cot'), 'cost', 'grounded_claim_rate')),
        _row("CoT avg reasoning chars", lambda a: _g(a.get('mix_cot'), 'cost', 'avg_reason_chars'), "{:.0f}"),
        _row("CoT avg completion tokens", lambda a: _g(a.get('mix_cot'), 'cost', 'avg_completion_tokens'), "{:.1f}"),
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
        "## Trace quality: what the templates never said",
        "",
        "Baseline (templated) sample, for contrast:",
        "",
        "> " + (bc.get("samples", ["(none)"])[0] or "").strip().replace("\n", " ")[:400],
        "",
        "New-checkpoint greedy CoT samples:",
        "",
        *[f"> {t.strip()[:500]}".replace("\n", " ")
          for t in (mc.get("samples") or [])],
        "",
        "Training-slice frontier traces (deterministic sample):",
        "",
        *[f"{i+1}. " + t.strip().replace("\n", " ")[:600]
          for i, t in enumerate(_sample_traces(12))],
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
    print(f"FRONTIER-MIX SFT  terse={GEN_NEW:,} + frontier_cot={COT_ROWS:,} "
          f"(resume from {RESUME_FROM})  rank={cfg.lora_rank} "
          f"batch={cfg.sft_batch_size} lr={cfg.sft_learning_rate} "
          f"frontier={cfg.cot_frontier_model}")
    print("=" * 70)
    _update_campaign(state="in_progress")

    rs = RunStatus(RUN_ID, kind="sft", phase="seed_pointer",
                   bench_every=int(os.environ["SFT_BENCH_EVERY"]))
    try:
        state_path = _seed_resume_pointer()
        _resume_check(state_path, cfg, rs)

        rs.update(phase="frontier_slice", force=True)
        cot_rows, cov, gen_stats = _build_cot_slice()
        rs.update(phase="corpus", force=True)
        report = _build_corpus(cot_rows, cov, gen_stats)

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
            f"SFT mix w/ frontier CoT ({report['terse_rows']//1000}k terse + "
            f"{report['cot_rows']//1000}k {cfg.cot_frontier_model} traces, "
            f"from {RESUME_FROM}, rank-{cfg.lora_rank}) "
            f"greedy={g.get('completion_rate',0)*100:.0f}% "
            f"sampled={s.get('completion_rate',0)*100:.0f}%"
        )
        checkpoints.annotate_checkpoint(ckpt_id, label=label, metrics={
            "corpus": {k: report[k] for k in
                       ("terse_rows", "cot_rows", "total_rows", "cot_fraction",
                        "general_offset", "cot_ply_coverage",
                        "cot_generation_stats")},
            "warm_start": RESUME_FROM,
            "provider": "tinker",
            "lora_rank": cfg.lora_rank,
            "batch": cfg.sft_batch_size,
            "learning_rate": cfg.sft_learning_rate,
            "frontier_model": cfg.cot_frontier_model,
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
        # Reflect the verdict in the registry label so the entry is self-
        # describing (task contract: label the entry accordingly).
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
        print(f"\nMIX_FRONTIER_COMPLETE  results -> {RESULTS_PATH}")
    except BaseException as e:
        rs.fail(error=f"{type(e).__name__}: {e}")
        raise


if __name__ == "__main__":
    main()
