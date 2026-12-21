"""
mix_selfdistill_run.py -- retrain the SFT mix with SELF-distilled CoT traces
=============================================================================

Both frontier-distillation attempts failed the mix gate (CoT avg cp loss 101
with the cp<=40 rejection gate, 81 with the cp<=15 retry, vs the templated
baseline's 46) because a *foreign trace style* taxes move strength even when
the move labels are strong (see ``MIX_FRONTIER2_VERDICT.md``). This run tries
the recipe that sidesteps the style tax entirely: **rejection-sampled
self-distillation** (STaR-style).

* **Positions come from the model's own games.** CoT rollout games are played
  by the mix checkpoint itself (greedy and sampled waves) against Stockfish
  skill 0, snapshotting positions from ply 0 on (mirroring the on-policy RL
  lever's ``RL_PREFIX_MIN_PLIES=0`` fix -- opening forfeits are covered).
* **Traces come from the model itself.** Per position we draw K CoT
  completions at temperature ~0.8 from the SAME checkpoint and keep only those
  whose ``<move>`` is legal and within ``SD_MAX_CP_LOSS`` (default 15cp) of
  Stockfish's best (or exactly best). Among survivors we prefer the trace with
  the highest grounded-claim rate (``frozen_eval.groundedness``), then the
  lowest cp loss. Traces are in-distribution *by construction*; all filters
  are free local checks (python-chess + Stockfish) -- **zero OpenAI cost**.
* **Everything else is the proven mix campaign shape** (``mix_frontier_run``):
  resume from the ``mix_sft`` state into an isolated pointer namespace
  (``mixsd_``), blend the slice at the proven ~7% share with a fresh terse
  cache tail, train once, bench the standard gate, write the verdict.

Gate (same as the frontier runs, vs the pre-#212 ``mix_sft-35d76d5f``
baseline): terse within noise, CoT legal >= 90%, CoT avg cp loss <= ~50,
groundedness held. Secondary signal recorded win or lose: does sampled CoT
full-game completion move off 0%, and do CoT forfeit plies migrate outward?

Launch (arm-file guarded workflow "Mix Self-Distill")::

    touch chess-trainer/artifacts/.arm-mix-selfdistill
    # then restart the workflow

Env (all defaulted):
  SELFD_NAMESPACE        mix_selfdistill  names ALL campaign files + arm file
  CKPT_PREFIX            mixsd_           pointer namespace (set before import!)
  RESUME_FROM_POINTER    mix_sft          state pointer we warm-start from
  SD_SOURCE_SAMPLER      mix_sft_sampler  sampler we self-distill FROM
  SD_MAX_CP_LOSS         15               rejection gate vs Stockfish best
  SD_SAMPLES             4                CoT candidates per position per round
  SD_ATTEMPTS            2                rejection-sampling rounds
  SD_TEMPERATURE         0.8              trace-sampling temperature
  SD_POSITIONS_PER_CHUNK 400              on-policy positions per sealed chunk
  SD_MAX_PLIES           60               rollout game length cap (forfeits are 7-51)
  SD_DEPTH               (teacher_depth)  Stockfish grading depth
  SD_TOP_K               5                multipv width for grading
  SD_MAX_CHUNKS          120              safety cap on generated chunks
  COT_SEED_BASE          30000            rollout seed base (fresh, non-colliding)
  GENERAL_OFFSET_ROWS    24700000         cache rows consumed by all prior runs
  GENERAL_NEW_ROWS       180000           new terse rows (cache tail)
  COT_ROWS               14000            self-distilled traces (~7.2%)
  SD_PROCS               4                parallel chunk processes
  WIDE_BENCH_GAMES       50               final terse wide-bench gate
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
from dataclasses import replace

NS = os.environ.setdefault("SELFD_NAMESPACE", "mix_selfdistill")

_DEFAULTS = {
    "CKPT_PREFIX":            "mixsd_",
    "RESUME_FROM_POINTER":    "mix_sft",
    "SD_SOURCE_SAMPLER":      "mix_sft_sampler",
    "SD_MAX_CP_LOSS":         "15",
    "SD_SAMPLES":             "4",
    "SD_ATTEMPTS":            "2",
    "SD_TEMPERATURE":         "0.8",
    "SD_POSITIONS_PER_CHUNK": "400",
    "SD_MAX_PLIES":           "60",
    "SD_TOP_K":               "5",
    "SD_MAX_CHUNKS":          "120",
    "SD_PROCS":               "4",
    "LORA_RANK":              "128",
    "COT_SEED_BASE":          "30000",
    "GENERAL_OFFSET_ROWS":    "24700000",
    "GENERAL_NEW_ROWS":       "180000",
    "COT_ROWS":               "14000",
    "PUBLIC_MIN_DEPTH":       "20",
    "CORPUS_OUT":             f"chess-trainer/artifacts/{NS}_dataset.jsonl",
    "WIDE_BENCH_GAMES":       "50",
    "SFT_BATCH_SIZE":         "128",
    "SFT_EPOCHS":             "1",
    "SFT_BENCH_EVERY":        "500",
    "SFT_CHECKPOINT_EVERY":   "250",
    "BENCH_GAMES":            "20",
    "RESUME_CHECK_GAMES":     "8",
    "COT_GAME_BENCH_GAMES":   "12",
    "RUN_ID":                 "mix_selfdistill",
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
PROCS         = int(os.environ["SD_PROCS"])
MAX_CHUNKS    = int(os.environ["SD_MAX_CHUNKS"])
RESUME_FROM   = os.environ["RESUME_FROM_POINTER"]
SOURCE_PTR    = os.environ["SD_SOURCE_SAMPLER"]
COT_SEED_BASE = int(os.environ["COT_SEED_BASE"])
MAX_CP_LOSS   = int(os.environ["SD_MAX_CP_LOSS"])

CAMPAIGN_PATH = f"{ART}/{NS}_campaign.json"
REPORT_PATH   = f"{ART}/{NS}_corpus_report.json"
RESULTS_PATH  = f"chess-trainer/docs/research/{NS}_results.json"
VERDICT_PATH  = f"chess-trainer/docs/research/{NS.upper()}_VERDICT.md"

# late imports after env is pinned (checkpoints reads CKPT_PREFIX at import)
from chess_trainer import consumption_ledger
from chess_trainer import checkpoints
from chess_trainer import dataset_registry
from chess_trainer import stockfish_engine as sf
from chess_trainer.config import Config, CONFIG
from chess_trainer.run_status import RunStatus
from chess_trainer.tinker_io import ResilientSamplingClient, await_future, make_service_client
from chess_trainer.completion_benchmark import run_both_policies, print_report
# Shared campaign helpers (same env-pinning contract: our env defaults are set
# above, so the imported module's env-derived constants match this campaign).
from chess_trainer.mix_frontier_run import (  # noqa: E402
    _read_json, _write_json, _count_rows,
)
from chess_trainer.mix_frontier_run import MIN_DEPTH as _GEN_MIN_DEPTH  # noqa: E402
from chess_trainer import public_data_pipeline as _general  # noqa: E402
from chess_trainer import verdict_tables  # noqa: E402
from chess_trainer.cot_frontier_pipeline import _cp_loss, extract_reasoning

# Gate baseline (pre-task-212 mix_sft numbers -- same gate as the frontier runs).
BASELINE_RESULTS = "chess-trainer/docs/research/mixed_sft_results.json"


# The registry copy of the general cache was pushed at 24,340,000 rows; the two
# frontier runs topped it up locally (24.34M -> 24.52M -> 24.70M) and never
# pushed. The top-up stream is deterministic (same source URL, same in-order
# dedupe-by-FEN scan), so re-topping from the registry copy reproduces those
# tails byte-for-byte. We therefore relax the frontier module's strict
# rows >= GEN_OFFSET guard down to a floor: the registry's pushed row count.
GEN_FLOOR = int(os.environ.get("SD_GEN_FLOOR", "24340000"))


def _topup_general_cache_relaxed(need_total: int) -> str:
    source = os.environ.get("PUBLIC_DATA_URL", _general.DEFAULT_PUBLIC_URL)
    cache_path, meta_path = _general._cache_paths(source, _GEN_MIN_DEPTH)
    key = _general._cache_key(source, _GEN_MIN_DEPTH)
    dataset_registry.pull(key, cache_path, meta_path)
    if not os.path.exists(cache_path):
        raise SystemExit(
            f"General cache {cache_path} missing and not recoverable from "
            f"object storage (key {key}). Refusing to rebuild blind."
        )
    rows = _count_rows(cache_path)
    if rows < GEN_FLOOR:
        raise SystemExit(
            f"General cache has {rows:,} rows < the registry floor "
            f"({GEN_FLOOR:,}); this is not the pushed cache. Refusing."
        )
    if rows >= need_total:
        print(f"  general cache has {rows:,} rows (need {need_total:,}); no top-up.")
        return cache_path
    print(f"  topping up general cache {rows:,} -> {need_total:,} rows "
          "(deterministic stream continuation) ...")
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
        for ex in _general._stream_examples(source, _GEN_MIN_DEPTH, _H()):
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
        json.dump({"source": source, "min_depth": _GEN_MIN_DEPTH,
                   "rows": total, "exhausted": False}, mf)
    dataset_registry.push(key, cache_path, meta_path, rows=total, exhausted=False,
                          params={"source": source, "min_depth": _GEN_MIN_DEPTH})
    print(f"  top-up done: +{added:,} rows")
    return cache_path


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
# Phase 1: seed the mixsd_ state pointer from the mix_sft final state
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
            "cannot warm-start the self-distill continuation."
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
            f"mixselfdistill-resume-check-{uuid.uuid4().hex[:8]}"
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
# Phase 2: the self-distilled CoT slice (parallel sealed chunks, zero OpenAI)
# --------------------------------------------------------------------------- #
def _chunk_path(seed: int) -> str:
    return os.path.join(COT_CHUNK_DIR, f"selfdistill_chunk_seed{seed}.jsonl")


def _sd_cfg(cfg: Config) -> Config:
    """The CoT rollout/harvest config: CoT prompt style, snapshots from ply 0
    (opening forfeits covered), games capped where the forfeits live."""
    return replace(
        cfg,
        rl_cot=True,
        native_thinking=False,
        rl_prefix_min_plies=0,
        rl_prefix_max_plies=int(os.environ["SD_MAX_PLIES"]),
        rl_positions_per_game=6,
    )


def _gen_selfdistill_chunk(seed: int) -> str:
    """Worker: one sealed chunk of self-distilled traces.

    Runs in a child process; opens its own Stockfish engine and Tinker sampling
    client. Half of each chunk's rollout waves are played GREEDY (temperature 0
    -- the games the app/benchmark actually loses) and half SAMPLED at the
    exploration temperature, mirroring "greedy + sampled CoT games". Every
    still-pending position is re-sampled for up to SD_ATTEMPTS rounds of
    SD_SAMPLES candidates; the kept trace is the grounded-est, lowest-cp-loss
    legal survivor. Writes a ``.stats.json`` sidecar next to the sealed chunk.
    """
    import chess  # noqa: F401  (chess_core parses against the live board)
    from chess_trainer import chess_core, rl_env
    from chess_trainer.frozen_eval import groundedness
    from chess_trainer.tinker_io import batch_sample_moves, make_sampling_params
    from chess_trainer.cot_data_pipeline import CoTExample

    path = _chunk_path(seed)
    if os.path.exists(path):
        return path
    os.makedirs(COT_CHUNK_DIR, exist_ok=True)

    cfg = _sd_cfg(Config())
    knobs = {
        "n_positions": int(os.environ["SD_POSITIONS_PER_CHUNK"]),
        "samples": int(os.environ["SD_SAMPLES"]),
        "attempts": int(os.environ["SD_ATTEMPTS"]),
        "temperature": float(os.environ["SD_TEMPERATURE"]),
        "top_k": int(os.environ["SD_TOP_K"]),
        "depth": int(os.environ.get("SD_DEPTH", str(cfg.teacher_depth))),
        "max_cp_loss": MAX_CP_LOSS,
    }
    sampler_path = os.environ["SD_SAMPLER_PATH_RESOLVED"]
    client = ResilientSamplingClient(model_path=sampler_path)
    tokenizer = client.get_tokenizer()

    stats = {"positions": 0, "accepted": 0, "samples_drawn": 0,
             "grounded_ok": 0, "grounded_total": 0, "prompts_sent": 0,
             "source": "self-distill", "sampler": sampler_path}
    tmp = f"{path}.tmp{os.getpid()}"
    with open(tmp, "w") as f, sf.open_engine() as engine:
        half = knobs["n_positions"] // 2
        greedy_sampler = rl_env._make_default_move_sampler(
            client, tokenizer, cfg, temperature=0.0)
        positions = rl_env.generate_onpolicy_positions(
            client, tokenizer, engine, cfg, half, seed=seed,
            move_sampler=greedy_sampler,
        ) + rl_env.generate_onpolicy_positions(
            client, tokenizer, engine, cfg, knobs["n_positions"] - half,
            seed=seed + 500_000,
        )
        # Chunk-local FEN dedupe (the merge pass does the global one).
        uniq: dict[str, chess.Board] = {}
        for p in positions:
            uniq.setdefault(p.board.fen(), p.board)
        boards = list(uniq.values())
        stats["positions"] = len(boards)

        sp = make_sampling_params(cfg, temperature=knobs["temperature"], cot=True)
        pending = []  # (board, scored, best_cp, ply)
        for board in boards:
            scored = sf.top_moves_with_pv(
                engine, board, k=knobs["top_k"], depth=knobs["depth"])
            if scored:
                pending.append((board, scored, scored[0].cp, board.ply()))

        for rnd in range(max(1, knobs["attempts"])):
            if not pending:
                break
            prompts = [chess_core.render_prompt(b, cot=True)
                       for (b, _s, _bc, _p) in pending]
            groups = batch_sample_moves(client, tokenizer, prompts,
                                        knobs["samples"], sp)
            stats["prompts_sent"] += len(prompts)
            stats["samples_drawn"] += len(prompts) * knobs["samples"]
            still = []
            for (board, scored, best_cp, ply), group in zip(pending, groups):
                best = None  # (grounded_frac, -loss, reasoning, move)
                for s in group:
                    parsed = chess_core.parse_cot_move(s.text, board)
                    # format_ok: the fallback-scanner rescue is not a trace that
                    # *concluded* in its move -- exclude it from training data.
                    if not (parsed.legal and parsed.move is not None
                            and parsed.format_ok):
                        continue
                    loss = _cp_loss(engine, board, parsed.move, scored,
                                    best_cp, knobs["depth"])
                    if loss > knobs["max_cp_loss"] and parsed.move != scored[0].move:
                        continue
                    reasoning = extract_reasoning(s.text)
                    if not reasoning:
                        continue
                    ok, tot = groundedness(reasoning, board)
                    gfrac = (ok / tot) if tot else 0.0
                    key = (gfrac, -loss)
                    if best is None or key > best[0]:
                        best = (key, reasoning, parsed.move, ok, tot)
                if best is None:
                    still.append((board, scored, best_cp, ply))
                    continue
                (_k, reasoning, move, g_ok, g_tot) = best
                stats["accepted"] += 1
                stats["grounded_ok"] += g_ok
                stats["grounded_total"] += g_tot
                f.write(CoTExample(
                    prompt=chess_core.render_prompt(board, cot=True),
                    completion=chess_core.render_cot_completion(reasoning, move),
                    best_move=move.uci(),
                    fen=board.fen(),
                    ply=ply,
                ).to_json() + "\n")
            f.flush()
            pending = still
    os.replace(tmp, path)  # seal: readers never see a partial chunk
    if stats["positions"]:
        stats["acceptance_rate"] = round(stats["accepted"] / stats["positions"], 4)
    if stats["grounded_total"]:
        stats["grounded_claim_rate"] = round(
            stats["grounded_ok"] / stats["grounded_total"], 4)
    _write_json(path.replace(".jsonl", ".stats.json"), stats)
    print(f"  selfdistill chunk seed={seed}: accepted {stats['accepted']}"
          f"/{stats['positions']} (grounded "
          f"{stats.get('grounded_claim_rate')})", flush=True)
    return path


def _aggregate_chunk_stats() -> dict:
    agg = {"positions": 0, "accepted": 0, "samples_drawn": 0,
           "grounded_ok": 0, "grounded_total": 0, "chunks": 0,
           "prompts_sent": 0, "input_tokens": 0, "output_tokens": 0}
    if not os.path.isdir(COT_CHUNK_DIR):
        return agg
    for name in os.listdir(COT_CHUNK_DIR):
        if not name.endswith(".stats.json"):
            continue
        s = _read_json(os.path.join(COT_CHUNK_DIR, name)) or {}
        agg["chunks"] += 1
        for k in ("positions", "accepted", "samples_drawn",
                  "grounded_ok", "grounded_total", "prompts_sent"):
            agg[k] += int(s.get(k, 0))
    if agg["positions"]:
        agg["acceptance_rate"] = round(agg["accepted"] / agg["positions"], 4)
    if agg["grounded_total"]:
        agg["grounded_claim_rate"] = round(
            agg["grounded_ok"] / agg["grounded_total"], 4)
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
    """Accumulate >= COT_ROWS globally-FEN-deduped self-distilled traces.

    Chunks run PROCS at a time under increasing seeds and are individually
    sealed/cached, so a reaped workflow loses at most one in-flight chunk per
    process. SD_MAX_CHUNKS guards against an acceptance collapse looping
    forever (there is no dollar budget to burn -- only time)."""
    if os.path.exists(COT_SLICE_OUT):
        have = _count_rows(COT_SLICE_OUT)
        if have >= COT_ROWS:
            print(f"[3/5] Self-distill slice already built ({have:,} rows); skipping.")
            return have, _slice_ply_coverage(COT_SLICE_OUT), _aggregate_chunk_stats()

    src_path = checkpoints.load_pointer(SOURCE_PTR)
    if not src_path:
        raise SystemExit(f"SD_SOURCE_SAMPLER pointer {SOURCE_PTR!r} not found.")
    os.environ["SD_SAMPLER_PATH_RESOLVED"] = src_path
    print(f"[3/5] Building self-distilled CoT slice: {COT_ROWS:,} accepted traces "
          f"from {SOURCE_PTR} ({src_path})\n"
          f"      {PROCS} procs, {os.environ['SD_POSITIONS_PER_CHUNK']} pos/chunk, "
          f"{os.environ['SD_SAMPLES']}x{os.environ['SD_ATTEMPTS']} candidates @ "
          f"T={os.environ['SD_TEMPERATURE']}, gate <= {MAX_CP_LOSS}cp, "
          f"plies [0, {os.environ['SD_MAX_PLIES']})")
    t0 = time.time()
    # The parent has live Tinker (grpc) clients from the resume check; a forked
    # child inherits their locks/threads mid-state and deadlocks in
    # make_service_client. spawn_pool starts fresh interpreters instead --
    # the lesson now lives in the shared helper every trainer lane uses.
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
    if os.path.isdir(COT_CHUNK_DIR):
        for name in sorted(os.listdir(COT_CHUNK_DIR)):
            if name.startswith("selfdistill_chunk_seed") and name.endswith(".jsonl"):
                seed = int(name[len("selfdistill_chunk_seed"):-len(".jsonl")])
                next_seed = max(next_seed, seed + 1)
                _merge(os.path.join(COT_CHUNK_DIR, name))
    print(f"  from cached chunks: {len(rows):,} unique traces")

    with spawn_pool(PROCS) as pool:
        while len(rows) < COT_ROWS:
            done = _aggregate_chunk_stats()["chunks"]
            if done >= MAX_CHUNKS:
                raise SystemExit(
                    f"SD_MAX_CHUNKS exhausted: {done} chunks but only "
                    f"{len(rows):,}/{COT_ROWS:,} accepted traces (acceptance "
                    f"{_aggregate_chunk_stats().get('acceptance_rate')}). "
                    "Investigate before raising SD_MAX_CHUNKS and re-arming."
                )
            batch_seeds = list(range(next_seed, next_seed + PROCS))
            next_seed += PROCS
            for path in pool.map(_gen_selfdistill_chunk, batch_seeds):
                _merge(path)
            rate = len(rows) / max(1e-9, (time.time() - t0) / 3600)
            print(f"  merged: {len(rows):,}/{COT_ROWS:,} unique traces "
                  f"({rate:,.0f}/h incl. cache)", flush=True)

    rows, plies = rows[:COT_ROWS], plies[:COT_ROWS]
    tmp = COT_SLICE_OUT + ".tmp"
    with open(tmp, "w") as f:
        f.write("\n".join(rows) + "\n")
    os.replace(tmp, COT_SLICE_OUT)
    cov = _ply_coverage(plies)
    stats = _aggregate_chunk_stats()
    print(f"  self-distill slice ready: {len(rows):,} rows in "
          f"{(time.time()-t0)/60:.1f} min -> {COT_SLICE_OUT}")
    print(f"  acceptance: {stats.get('acceptance_rate')} over "
          f"{stats['positions']:,} positions ({stats['samples_drawn']:,} samples "
          f"drawn); grounded {stats.get('grounded_claim_rate')}  coverage={cov}")

    key = (f"{NS.replace('_', '')}_cot_selfstar_{SOURCE_PTR}"
           f"_cp{MAX_CP_LOSS}_mp{os.environ['SD_MAX_PLIES']}_s{COT_SEED_BASE}")
    meta_path = COT_SLICE_OUT.replace(".jsonl", ".meta.json")
    with open(meta_path, "w") as f:
        json.dump({"rows": len(rows), "seed_base": COT_SEED_BASE,
                   "ply_coverage": cov, "generation_stats": stats}, f)
    dataset_registry.push(key, COT_SLICE_OUT, meta_path, rows=len(rows),
                          exhausted=False,
                          params={"seed_base": COT_SEED_BASE,
                                  "source_sampler": SOURCE_PTR,
                                  "max_cp_loss": MAX_CP_LOSS,
                                  "samples": int(os.environ["SD_SAMPLES"]),
                                  "attempts": int(os.environ["SD_ATTEMPTS"]),
                                  "temperature": float(os.environ["SD_TEMPERATURE"]),
                                  "max_plies": int(os.environ["SD_MAX_PLIES"])})
    return len(rows), cov, stats


# --------------------------------------------------------------------------- #
# Phase 3: terse tail + blend (same disjointness contract as the mix lineage)
# --------------------------------------------------------------------------- #
def _build_corpus(cot_rows: int, cov: dict, gen_stats: dict) -> dict:
    report = _read_json(REPORT_PATH)
    # The ledger, not this module's historical constant, decides where the
    # fresh terse tail starts: GENERAL_OFFSET_ROWS was correct the day it
    # was written and every later run moved the mark past it.
    global GEN_OFFSET
    GEN_OFFSET = consumption_ledger.campaign_offset(
        GEN_OFFSET, rows=GEN_NEW, label='mix_selfdistill_run',
        report=report, corpora=[CORPUS_OUT])

    if (
        report
        and os.path.exists(CORPUS_OUT)
        and _count_rows(CORPUS_OUT) == report.get("total_rows")
    ):
        print(f"[4/5] Corpus already built ({report['total_rows']:,} rows); skipping.")
        return report

    print(f"[4/5] Building blended corpus: {GEN_NEW:,} terse tail rows "
          f"+ {cot_rows:,} self-distilled traces ...")
    t0 = time.time()
    cache_path = _topup_general_cache_relaxed(GEN_OFFSET + GEN_NEW)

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
            "cot": f"on-policy rollout games from {SOURCE_PTR}, seeds "
                   f"{COT_SEED_BASE}+, plies [0, {os.environ['SD_MAX_PLIES']}); "
                   "FEN-deduped within the slice",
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
        "SFT_RESUME":       "1",  # continue the seeded mixsd_sft state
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
# Phase 5: bench both interfaces + wide bench + CoT games + gate verdict
# --------------------------------------------------------------------------- #
def _run_native_eval_arms() -> dict:
    """Run the native_eval mix arms against the NEW (mixsd_) sampler."""
    results_file = os.path.join(ART, "native_eval_results.json")
    env = dict(os.environ)
    env.pop("CKPT_PREFIX", None)  # pointer names are passed explicitly
    env.update({
        "NATIVE_EVAL_MIX": checkpoints.SFT_SAMPLER,  # mixsd_sft_sampler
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


def _run_cot_game_bench(sampler_path: str, cfg: Config) -> dict:
    """The secondary signal: full CoT-interface games, greedy AND sampled
    (does sampled completion move off 0%? do forfeit plies migrate outward?)."""
    campaign = _read_json(CAMPAIGN_PATH) or {}
    if campaign.get("cot_games"):
        print("  CoT game bench already recorded; skipping.")
        return campaign["cot_games"]
    games = int(os.environ["COT_GAME_BENCH_GAMES"])
    print(f"  CoT-interface game bench ({games}+{games} games) ...")
    cot_cfg = replace(cfg, rl_cot=True, native_thinking=False)
    sampling_client = ResilientSamplingClient(model_path=sampler_path)
    tokenizer = sampling_client.get_tokenizer()
    with sf.open_engine() as engine:
        greedy, sampled = run_both_policies(
            sampling_client, tokenizer, engine, cot_cfg, games, skill_level=0
        )
    print_report(greedy, 0, policy_label="CoT greedy")
    print_report(sampled, 0, policy_label="CoT sampled (best-of-N vote)")
    out = {
        "games": games,
        "greedy": greedy.as_metrics(),
        "sampled": sampled.as_metrics(),
        "greedy_forfeit_plies": sorted(greedy.forfeit_plies),
        "sampled_forfeit_plies": sorted(sampled.forfeit_plies),
    }
    _update_campaign(cot_games=out)
    return out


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
        raise SystemExit(f"wide_bench exited with {proc.returncode}")
    entry = checkpoints.get_checkpoint(ckpt_id) or {}
    return (entry.get("metrics") or {}).get("wide_bench")


def _sample_traces(k: int = 12) -> list[str]:
    rows = []
    with open(COT_SLICE_OUT) as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line)["completion"])
    rng = random.Random(42)
    return rng.sample(rows, min(k, len(rows)))


def _gate(arms: dict, base_arms: dict) -> tuple[bool, list[str]]:
    """The same gate the frontier runs used, vs the pre-#212 mix_sft baseline."""
    mt, mc = arms.get("mix_terse") or {}, arms.get("mix_cot") or {}
    bt, bc = base_arms.get("mix_terse") or {}, base_arms.get("mix_cot") or {}

    def _g(d, *ks, default=float("nan")):
        for k in ks:
            d = (d or {}).get(k, {})
        return d if isinstance(d, (int, float)) else default

    checks = []
    t_legal, bt_legal = _g(mt, "move_quality", "legal_rate"), _g(bt, "move_quality", "legal_rate")
    t_comp,  bt_comp  = _g(mt, "completion", "completion_rate"), _g(bt, "completion", "completion_rate")
    ok1 = t_legal >= bt_legal - 0.05 and t_comp >= bt_comp - 0.34
    checks.append((ok1, f"terse within noise: legal {t_legal:.0%} vs {bt_legal:.0%} "
                        f"(>= -5pp), completion {t_comp:.0%} vs {bt_comp:.0%} (>= -2 games)"))
    c_legal, bc_legal = _g(mc, "move_quality", "legal_rate"), _g(bc, "move_quality", "legal_rate")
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
                   wide: dict | None, cot_games: dict, ckpt_id: str) -> str:
    base = (_read_json(BASELINE_RESULTS) or {})
    base_arms = base.get("native_eval_arms", {})
    passed, lines_gate = _gate(arms, base_arms)
    mc = arms.get("mix_cot") or {}
    bc = base_arms.get("mix_cot") or {}
    rec = ("GATE PASSED -- self-distilled CoT slice kept/improved the mix "
           "baseline with zero frontier cost; this is the mix lineage's new recipe"
           if passed else
           "GATE FAILED -- self-distilled slice did not hold the mix baseline")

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
    base_fps = ((base_arms.get("mix_cot") or {}).get("completion") or {}).get(
        "forfeit_plies", [])
    new_fps = (mc.get("completion") or {}).get("forfeit_plies", [])
    lines = [
        "# Self-distilled mix SFT verdict (STaR-style: teach the model from its own best moves)",
        "",
        f"- Run: `{RUN_ID}` -> milestone `{ckpt_id}` (continued from `{RESUME_FROM}`)",
        f"- Corpus: {report['terse_rows']:,} terse + {report['cot_rows']:,} "
        f"self-distilled CoT ({report['cot_fraction']*100:.1f}% CoT), plies "
        f"{report.get('cot_ply_coverage')}",
        f"- Slice generation (zero OpenAI): source `{SOURCE_PTR}`, acceptance "
        f"{gen.get('acceptance_rate')} over {gen.get('positions', 0):,} on-policy "
        f"positions ({gen.get('samples_drawn', 0):,} candidates @ "
        f"T={os.environ['SD_TEMPERATURE']}, gate <= {MAX_CP_LOSS}cp); "
        f"slice grounded-claim rate {gen.get('grounded_claim_rate')}",
        "",
        "## Gate vs mix_sft baseline (pre-#212 numbers)",
        "",
        *[f"- {l}" for l in lines_gate],
        "",
        f"## Verdict: **{rec}**",
        "",
        "## Side-by-side (native_eval arms; this run vs mix_sft-35d76d5f)",
        "",
        "| metric | self-distill mix | baseline mix |",
        "|---|---:|---:|",
        _row("terse legal", lambda a: _g(a.get('mix_terse'), 'move_quality', 'legal_rate')),
        _row("terse completion", lambda a: _g(a.get('mix_terse'), 'completion', 'completion_rate')),
        _row("terse avg cp loss", lambda a: _g(a.get('mix_terse'), 'move_quality', 'avg_cp_loss'), "{:.0f}"),
        _row("CoT legal", lambda a: _g(a.get('mix_cot'), 'move_quality', 'legal_rate')),
        _row("CoT avg cp loss", lambda a: _g(a.get('mix_cot'), 'move_quality', 'avg_cp_loss'), "{:.0f}"),
        _row("CoT completion", lambda a: _g(a.get('mix_cot'), 'completion', 'completion_rate')),
        _row("CoT grounded-claim rate", lambda a: _g(a.get('mix_cot'), 'cost', 'grounded_claim_rate')),
        _row("CoT avg reasoning chars", lambda a: _g(a.get('mix_cot'), 'cost', 'avg_reason_chars'), "{:.0f}"),
        _row("CoT avg completion tokens", lambda a: _g(a.get('mix_cot'), 'cost', 'avg_completion_tokens'), "{:.1f}"),
        "",
        "## Secondary signal: CoT full-game completion + forfeit plies",
        "",
        f"- native_eval CoT forfeit plies: this run {new_fps} vs baseline {base_fps}",
        f"- CoT game bench ({cot_games.get('games')}+{cot_games.get('games')}): "
        f"greedy completion {_g(cot_games, 'greedy', 'completion_rate')*100:.0f}% "
        f"(forfeits {cot_games.get('greedy_forfeit_plies')}), sampled completion "
        f"{_g(cot_games, 'sampled', 'completion_rate')*100:.0f}% "
        f"(forfeits {cot_games.get('sampled_forfeit_plies')})",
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
        "## Trace quality (the model's own accepted traces)",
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
        "Training-slice self-distilled traces (deterministic sample):",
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
    print(f"SELF-DISTILL MIX SFT  terse={GEN_NEW:,} + selfdistill_cot={COT_ROWS:,} "
          f"(resume from {RESUME_FROM}, traces from {SOURCE_PTR})  "
          f"rank={cfg.lora_rank} batch={cfg.sft_batch_size} "
          f"lr={cfg.sft_learning_rate} gate<={MAX_CP_LOSS}cp")
    print("=" * 70)
    _update_campaign(state="in_progress")

    rs = RunStatus(RUN_ID, kind="sft", phase="seed_pointer",
                   bench_every=int(os.environ["SFT_BENCH_EVERY"]))
    try:
        state_path = _seed_resume_pointer()
        _resume_check(state_path, cfg, rs)

        rs.update(phase="selfdistill_slice", force=True)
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

        print("\n[bench] CoT-interface full games (secondary signal) ...")
        rs.update(phase="cot_games", force=True)
        cot_games = _run_cot_game_bench(sampler_path, cfg)

        label = (
            f"SFT mix w/ self-distilled CoT ({report['terse_rows']//1000}k terse + "
            f"{report['cot_rows']//1000}k own-rollout traces cp<={MAX_CP_LOSS}, "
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
            "selfdistill_source": SOURCE_PTR,
            "provider": "tinker",
            "lora_rank": cfg.lora_rank,
            "batch": cfg.sft_batch_size,
            "learning_rate": cfg.sft_learning_rate,
            "vs_stockfish_skill": 0,
            "games": BENCH_GAMES,
            "greedy": g,
            "sampled": s,
            "native_eval_arms": arms,
            "cot_games": cot_games,
        })

        print("\n[bench] Terse wide-bench gate ...")
        rs.update(phase="wide_bench", force=True)
        wide = _run_wide_bench(ckpt_id, sampler_path)

        rec = _write_verdict(report, g, s, arms, wide, cot_games, ckpt_id)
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
            "cot_games": cot_games,
            "wide_bench": wide,
            "verdict": rec,
            "verdict_path": VERDICT_PATH,
        })
        _update_campaign(state="done", checkpoint_id=ckpt_id, verdict=rec)
        rs.finish(checkpoint_id=ckpt_id, sampler_path=sampler_path)
        print(f"\nMIX_SELFDISTILL_COMPLETE  results -> {RESULTS_PATH}")
    except BaseException as e:
        rs.fail(error=f"{type(e).__name__}: {e}")
        raise


if __name__ == "__main__":
    main()
