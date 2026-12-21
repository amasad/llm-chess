"""
blunder_sft_run.py -- anti-blunder curriculum SFT (task: train the engine to
avoid major blunders with a targeted data mix)
===============================================================================

The engine's biggest remaining weakness is major blunders (>=100cp loss vs
Stockfish best; >=300cp severe). The proven lever in this project is SFT data
composition, so this run continues the strongest 30M-based lineage on a diet
that adds two targeted curriculum slices:

* **Sharp-position slice (~2M rows).** Mined from the same free Lichess evals
  DB the general cache streams, but *filtered for a large eval gap between the
  best and second-best engine line* (default >= 200cp, deepest multipv
  analysis). In these positions "almost any move" is a blunder, so supervised
  best-move pressure is concentrated exactly where blunders live.
* **Mistake-correction slice (upweighted).** The warm-start champion plays
  ~1000 fresh games vs Stockfish skill 0 under BOTH shipped policies; every
  model move with cp-loss >= 100 is harvested and labeled with the
  Stockfish-best move. The model literally retrains its own recorded blunders.

Design decisions:

* **Continuation, not fresh.** Resume from the ``mix_sft`` *state* checkpoint
  (never a sampler) into an isolated ``blun_`` pointer namespace. The registry
  default is never touched.
* **Curriculum ~15% of the diet.** sharp 2M + mistakes (x4 upweight) over a
  ~13.7M-row diet; the terse general-cache tail anchors the trained interface
  (the endgame-composition lesson: composition moves the needle at 10-20%).
* **One combined stream pass.** The sharp miner extends the append-only
  dedup-by-FEN general cache in the same pass: high-gap rows go to the sharp
  slice, everything else appends to the cache. Sharp and general-tail rows are
  disjoint by construction; both lineages are mirrored to object storage.
* **Judged on the blunder axis.** Baseline = the warm start's own 50+50 wide
  bench (blunder grading is on by default). Verdict = final 50+50 wide bench:
  blunder rate primary, completion/match must hold within noise.

Phases (each resumable; campaign doc mirrors scale30m_run/mixed_sft_run):

  0. Arm-file gate / in-flight campaign resume.
  1. Seed ``blun_sft`` from ``mix_sft`` + step-0 resume sanity bench.
  2. Baseline 50+50 wide bench of the warm start (greedy half cached).
  3. Harvest the mistake-correction slice (sealed 50-game chunks).
  4. Mine the sharp slice + top up the general cache (one stream pass).
  5. Blend + shuffle + shard; chained shard training (SFT_RESUME=1).
  6. Final 20+20 bench + 50+50 wide bench + milestone annotation + verdict.

Launch (arm-file guarded workflow "Blunder SFT Run")::

    touch chess-trainer/artifacts/.arm-blunder-sft
    # then restart the workflow

Env (all defaulted):
  CKPT_PREFIX            blun_            pointer namespace (set before import!)
  RESUME_FROM_POINTER    mix_sft          state pointer we warm-start from
  WARM_START_ID          mix_sft-35d76d5f registry id of the warm start
  LORA_RANK              128              must match the 30M lineage
  GENERAL_OFFSET_ROWS    24160000         cache rows consumed by 10M+30M+mixed
  GENERAL_NEW_ROWS       11600000         new terse tail rows
  SHARP_ROWS             2000000          sharp-position slice size
  SHARP_GAP_CP           200              min best-vs-2nd-best gap (mover's view)
  MISTAKE_GAMES          1000             harvest games (50/chunk, alternating policy)
  MISTAKE_MIN_CPLOSS     100              harvest threshold (= the blunder bar)
  MISTAKE_UPWEIGHT       4                duplication factor in the corpus
  PUBLIC_MIN_DEPTH       20               must match the cache key
  SHARD_ROWS             2100000
  SFT_BATCH_SIZE         128
  SFT_BENCH_EVERY        3000
  SFT_CHECKPOINT_EVERY   250
  BENCH_GAMES            20
  WIDE_GAMES             50
  RESUME_CHECK_GAMES     8
  RUN_ID                 blunder_sft
"""

from __future__ import annotations

import json
import math
import os
import random
import subprocess
import sys
import time
import uuid

_DEFAULTS = {
    "CKPT_PREFIX":          "blun_",
    "RESUME_FROM_POINTER":  "mix_sft",
    "WARM_START_ID":        "mix_sft-35d76d5f",
    "LORA_RANK":            "128",
    "GENERAL_OFFSET_ROWS":  "24160000",
    "GENERAL_NEW_ROWS":     "11600000",
    "SHARP_ROWS":           "2000000",
    "SHARP_GAP_CP":         "200",
    "MISTAKE_GAMES":        "1000",
    "MISTAKE_CHUNK_GAMES":  "50",
    "MISTAKE_MIN_CPLOSS":   "100",
    "MISTAKE_UPWEIGHT":     "4",
    "PUBLIC_MIN_DEPTH":     "20",
    "SHARD_ROWS":           "2100000",
    "SFT_BATCH_SIZE":       "128",
    "SFT_EPOCHS":           "1",
    "SFT_BENCH_EVERY":      "3000",
    "SFT_CHECKPOINT_EVERY": "250",
    "BENCH_GAMES":          "20",
    "WIDE_GAMES":           "50",
    "RESUME_CHECK_GAMES":   "8",
    "RUN_ID":               "blunder_sft",
}
for k, v in _DEFAULTS.items():
    os.environ.setdefault(k, v)

ART            = "chess-trainer/artifacts"
ARM_FILE       = f"{ART}/.arm-blunder-sft"
CORPUS_OUT     = f"{ART}/blunder_sft_dataset.jsonl"
SHARP_SLICE    = f"{ART}/cache/blunder_sharp_slice.jsonl"
MISTAKE_SLICE  = f"{ART}/blunder_mistake_slice.jsonl"
MISTAKE_DIR    = f"{ART}/cache/blunder_mistake_chunks"
BENCH_GAMES    = int(os.environ["BENCH_GAMES"])
WIDE_GAMES     = int(os.environ["WIDE_GAMES"])
RUN_ID         = os.environ["RUN_ID"]
BATCH          = int(os.environ["SFT_BATCH_SIZE"])
GEN_OFFSET     = int(os.environ["GENERAL_OFFSET_ROWS"])
GEN_NEW        = int(os.environ["GENERAL_NEW_ROWS"])
SHARP_ROWS     = int(os.environ["SHARP_ROWS"])
SHARP_GAP_CP   = int(os.environ["SHARP_GAP_CP"])
M_GAMES        = int(os.environ["MISTAKE_GAMES"])
M_CHUNK        = int(os.environ["MISTAKE_CHUNK_GAMES"])
M_MIN_LOSS     = int(os.environ["MISTAKE_MIN_CPLOSS"])
M_UPWEIGHT     = int(os.environ["MISTAKE_UPWEIGHT"])
MIN_DEPTH      = int(os.environ["PUBLIC_MIN_DEPTH"])
SHARD_ROWS     = int(os.environ["SHARD_ROWS"])
RESUME_FROM    = os.environ["RESUME_FROM_POINTER"]
WARM_ID        = os.environ["WARM_START_ID"]

CAMPAIGN_PATH  = f"{ART}/blunder_sft_campaign.json"
REPORT_PATH    = f"{ART}/blunder_sft_corpus_report.json"
MANIFEST_PATH  = f"{ART}/blunder_sft_shards.json"
RESULTS_PATH   = "chess-trainer/docs/research/blunder_curriculum_results.json"
VERDICT_PATH   = "chess-trainer/docs/research/BLUNDER_CURRICULUM_VERDICT.md"

# late imports after env is pinned (checkpoints reads CKPT_PREFIX at import)
import chess  # noqa: E402

from chess_trainer import consumption_ledger  # noqa: E402
from chess_trainer import checkpoints  # noqa: E402
from chess_trainer import chess_core  # noqa: E402
from chess_trainer import dataset_registry  # noqa: E402
from chess_trainer import public_data_pipeline as general  # noqa: E402
from chess_trainer import stockfish_engine as sf  # noqa: E402
from chess_trainer import verdict_tables  # noqa: E402
from chess_trainer import wide_bench  # noqa: E402
from chess_trainer.config import Config, CONFIG  # noqa: E402
from chess_trainer.data_pipeline import Example  # noqa: E402
from chess_trainer.run_status import RunStatus  # noqa: E402
from chess_trainer.tinker_io import ResilientSamplingClient, await_future, make_service_client  # noqa: E402
from chess_trainer.completion_benchmark import (  # noqa: E402
    BLUNDER_CP,
    SEVERE_BLUNDER_CP,
    BlunderScorer,
    play_completion_games_lockstep,
    print_report,
    run_both_policies,
)
from chess_trainer.evaluate import (  # noqa: E402
    greedy_batch_policy,
    sampled_batch_policy,
    stockfish_opponent,
)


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
# Phase 1: seed the blun_ state pointer from the mix_sft state + sanity bench
# --------------------------------------------------------------------------- #
def _seed_resume_pointer() -> str:
    existing = checkpoints.load_pointer(checkpoints.SFT)
    if existing:
        print(f"[1/6] Resume pointer already seeded: {checkpoints.SFT} -> {existing}")
        return existing
    src = checkpoints.load_pointer(RESUME_FROM)
    if not src:
        raise SystemExit(
            f"Resume source pointer {RESUME_FROM!r} not found in checkpoints.json; "
            "cannot warm-start the blunder continuation. Refusing to initialize "
            "fresh weights -- that would re-spend the 30M investment."
        )
    checkpoints.require_state_checkpoint(src, RESUME_FROM)
    checkpoints.save_pointer(checkpoints.SFT, src)
    print(f"[1/6] Seeded {checkpoints.SFT} from {RESUME_FROM}: {src}")
    return src


def _resume_check(state_path: str, cfg: Config, rs: RunStatus) -> None:
    campaign = _read_json(CAMPAIGN_PATH) or {}
    if campaign.get("resume_check", {}).get("ok"):
        print("[1/6] Resume check already passed; skipping.")
        return
    games = int(os.environ["RESUME_CHECK_GAMES"])
    print(f"[1/6] Resume check: loading state, saving a sampler, "
          f"benching {games}+{games} games ...")
    rs.update(phase="resume_check", force=True)
    sc = make_service_client()
    training_client = sc.create_training_client_from_state(
        checkpoints.require_state_checkpoint(state_path, "resume-check state_path"))
    sampler_result = await_future(
        training_client.save_weights_for_sampler(
            f"blunder-resume-check-{uuid.uuid4().hex[:8]}"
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
# Phase 2: baseline 50+50 wide bench of the warm start (the operative baseline)
# --------------------------------------------------------------------------- #
def _warm_start_sampler() -> str:
    entry = checkpoints.get_checkpoint(WARM_ID)
    if not entry or not entry.get("sampler_path"):
        raise SystemExit(
            f"Warm-start registry entry {WARM_ID!r} missing or has no "
            "sampler_path; cannot bench the baseline or harvest mistakes."
        )
    return entry["sampler_path"]


def _baseline_wide_bench(rs: RunStatus) -> dict:
    campaign = _read_json(CAMPAIGN_PATH) or {}
    if campaign.get("baseline_wide", {}).get("sampled"):
        print("[2/6] Baseline wide bench already recorded; skipping.")
        return campaign["baseline_wide"]
    sampler = _warm_start_sampler()
    print(f"[2/6] Baseline wide bench: {WIDE_GAMES}+{WIDE_GAMES} games of the "
          f"warm start {WARM_ID} ...")
    rs.update(phase="baseline_wide_bench", force=True)
    cache = f"{ART}/runs/blunder_baseline_{WARM_ID}.greedy.json"
    greedy, sampled = wide_bench.bench_pair(
        sampler, WIDE_GAMES, 0, rs, label_prefix="baseline ",
        greedy_cache=cache,
    )
    g, s = greedy.as_metrics(), sampled.as_metrics()
    wide_bench.annotate_wide_bench(WARM_ID, greedy, sampled, WIDE_GAMES, 0)
    baseline = {"checkpoint_id": WARM_ID, "greedy": g, "sampled": s,
                "games": WIDE_GAMES}
    _update_campaign(baseline_wide=baseline)
    print(f"  baseline: greedy {g.get('completion_rate',0)*100:.0f}% "
          f"bl {g.get('blunder_rate',0)*100:.1f}%/"
          f"{g.get('severe_blunder_rate',0)*100:.1f}%, "
          f"sampled {s.get('completion_rate',0)*100:.0f}% "
          f"bl {s.get('blunder_rate',0)*100:.1f}%/"
          f"{s.get('severe_blunder_rate',0)*100:.1f}%")
    return baseline


# --------------------------------------------------------------------------- #
# Phase 3: mistake-correction slice (the champion retrains its own blunders)
# --------------------------------------------------------------------------- #
class _Harvester(BlunderScorer):
    """BlunderScorer that also RECORDS each harvested mistake.

    For every model move with cp-loss >= ``min_loss`` it stores the position
    (FEN before the push), the move played, the Stockfish-best move (one extra
    analysis, only paid on mistakes) and the loss."""

    def __init__(self, engine, min_loss: int, depth: int | None = None) -> None:
        super().__init__(engine, depth)
        self.min_loss = min_loss
        self.records: list[dict] = []

    def __call__(self, board: chess.Board, move: chess.Move) -> None:
        loss = sf.move_cp_loss(self.engine, board, move, depth=self.depth)
        self.scored_moves += 1
        if loss >= BLUNDER_CP:
            self.blunders += 1
        if loss >= SEVERE_BLUNDER_CP:
            self.severe_blunders += 1
        if loss >= self.min_loss:
            best = sf.best_move(
                self.engine, board, depth=self.depth or CONFIG.teacher_depth
            )
            self.records.append({
                "fen": board.fen(),
                "played": move.uci(),
                "best": best.uci(),
                "cp_loss": int(loss),
            })


def _mistake_chunk_path(i: int) -> str:
    return os.path.join(MISTAKE_DIR, f"mistake_chunk_{i:03d}.jsonl")


def _harvest_mistakes(cfg: Config, rs: RunStatus) -> int:
    """Play M_GAMES vs Stockfish skill 0 with the warm-start champion and
    harvest every model move with cp-loss >= M_MIN_LOSS, labeled with the
    Stockfish-best move. Chunks of M_CHUNK games are sealed to disk (tmp ->
    rename), alternating greedy/sampled policy, so a reaped workflow loses at
    most one chunk. The merged slice is FEN-deduped and registered."""
    if os.path.exists(MISTAKE_SLICE):
        have = _count_rows(MISTAKE_SLICE)
        if have > 0:
            print(f"[3/6] Mistake slice already built ({have:,} rows); skipping.")
            return have

    n_chunks = math.ceil(M_GAMES / M_CHUNK)
    print(f"[3/6] Harvesting mistakes: {M_GAMES} games of {WARM_ID} vs SF "
          f"skill 0 ({n_chunks} chunks of {M_CHUNK}, alternating "
          f"greedy/sampled, cp-loss >= {M_MIN_LOSS}) ...")
    rs.update(phase="mistake_harvest", force=True)
    os.makedirs(MISTAKE_DIR, exist_ok=True)

    todo = [i for i in range(n_chunks) if not os.path.exists(_mistake_chunk_path(i))]
    if todo:
        sampler = _warm_start_sampler()
        sampling_client = ResilientSamplingClient(model_path=sampler)
        tokenizer = sampling_client.get_tokenizer()
        g_pol = greedy_batch_policy(sampling_client, tokenizer, cfg)
        s_pol = sampled_batch_policy(sampling_client, tokenizer, cfg)
        with sf.open_engine() as engine:
            opponent = stockfish_opponent(engine, 0)
            for i in todo:
                policy_name = "greedy" if i % 2 == 0 else "sampled"
                pol = g_pol if i % 2 == 0 else s_pol
                harv = _Harvester(engine, M_MIN_LOSS)
                t0 = time.time()
                play_completion_games_lockstep(
                    pol, opponent, M_CHUNK,
                    max_plies=cfg.completion_max_plies,
                    concurrency=cfg.completion_concurrency,
                    scorer=harv,
                )
                path = _mistake_chunk_path(i)
                tmp = f"{path}.tmp{os.getpid()}"
                with open(tmp, "w") as f:
                    for rec in harv.records:
                        rec["policy"] = policy_name
                        f.write(json.dumps(rec) + "\n")
                os.replace(tmp, path)
                print(f"  chunk {i + 1}/{n_chunks} ({policy_name}): "
                      f"{len(harv.records)} mistakes from {M_CHUNK} games "
                      f"({(time.time() - t0)/60:.1f} min)", flush=True)
                rs.update(phase=f"mistake_harvest_{i + 1}/{n_chunks}")

    # Merge: FEN-dedupe (keep the first sighting) and emit trainable rows.
    seen: set[str] = set()
    rows: list[str] = []
    losses: list[int] = []
    for i in range(n_chunks):
        with open(_mistake_chunk_path(i)) as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                rec = json.loads(line)
                fen = rec["fen"]
                if fen in seen:
                    continue
                seen.add(fen)
                board = chess.Board(fen)
                best = chess.Move.from_uci(rec["best"])
                if best not in board.legal_moves:
                    continue  # paranoia: never emit an unplayable label
                rows.append(Example(
                    prompt=chess_core.render_prompt(board),
                    completion=chess_core.render_completion(best),
                    best_move=best.uci(),
                    fen=fen,
                ).to_json())
                losses.append(rec["cp_loss"])

    tmp = MISTAKE_SLICE + ".tmp"
    with open(tmp, "w") as f:
        f.write("\n".join(rows) + "\n")
    os.replace(tmp, MISTAKE_SLICE)
    meta_path = MISTAKE_SLICE.replace(".jsonl", ".meta.json")
    meta = {
        "rows": len(rows),
        "games": M_GAMES,
        "min_cp_loss": M_MIN_LOSS,
        "source_checkpoint": WARM_ID,
        "median_cp_loss": sorted(losses)[len(losses) // 2] if losses else None,
    }
    with open(meta_path, "w") as f:
        json.dump(meta, f)
    key = f"mistake_{WARM_ID.replace('-', '_')}_cp{M_MIN_LOSS}_g{M_GAMES}"
    dataset_registry.push(key, MISTAKE_SLICE, meta_path, rows=len(rows),
                          exhausted=True,
                          params={"games": M_GAMES, "min_cp_loss": M_MIN_LOSS,
                                  "source_checkpoint": WARM_ID})
    print(f"  mistake slice ready: {len(rows):,} unique positions "
          f"(x{M_UPWEIGHT} upweight in the corpus) -> {MISTAKE_SLICE}")
    return len(rows)


# --------------------------------------------------------------------------- #
# Phase 4: sharp slice + general top-up (ONE combined stream pass)
# --------------------------------------------------------------------------- #
def _pv_cp(pv: dict) -> int | None:
    """White-POV centipawn value of one Lichess PV (mate folded to +/-huge)."""
    if "cp" in pv and pv["cp"] is not None:
        return int(pv["cp"])
    m = pv.get("mate")
    if m is None:
        return None
    return (100_000 - min(abs(int(m)), 999)) * (1 if int(m) > 0 else -1)


def _sharp_gap(evals: list[dict], board: chess.Board) -> int | None:
    """Mover's-view cp gap between the best and second-best engine line.

    Uses the deepest analysis; needs >= 2 PVs (single-PV rows -- including
    trivially forced only-moves -- can't be gap-assessed and stay general)."""
    deepest = max(evals, key=lambda e: e.get("depth", 0) or 0)
    pvs = deepest.get("pvs") or []
    if len(pvs) < 2:
        return None
    cp0, cp1 = _pv_cp(pvs[0]), _pv_cp(pvs[1])
    if cp0 is None or cp1 is None:
        return None
    sign = 1 if board.turn == chess.WHITE else -1
    return sign * (cp0 - cp1)


def _mine_sharp_and_topup(rs: RunStatus) -> dict:
    """Stream the Lichess evals DB once: high-gap rows fill the sharp slice,
    everything else appends to the append-only general cache, deduped by FEN
    against BOTH. Resume-safe: both files are append-only; a restart recounts
    and re-streams from the top with the dedupe set rebuilt (same semantics
    as the standard cache top-up)."""
    source = os.environ.get("PUBLIC_DATA_URL", general.DEFAULT_PUBLIC_URL)
    cache_path, meta_path = general._cache_paths(source, MIN_DEPTH)
    key = general._cache_key(source, MIN_DEPTH)
    dataset_registry.pull(key, cache_path, meta_path)
    if not os.path.exists(cache_path):
        raise SystemExit(
            f"General cache {cache_path} missing and not recoverable from "
            f"object storage (key {key}). Refusing to rebuild blind -- offsets "
            "would no longer identify previously-trained rows."
        )
    cache_rows = _count_rows(cache_path)
    if cache_rows < GEN_OFFSET:
        raise SystemExit(
            f"General cache has {cache_rows:,} rows < the offset "
            f"({GEN_OFFSET:,}); this is not the cache the prior runs trained "
            "from. Refusing."
        )
    sharp_rows = _count_rows(SHARP_SLICE) if os.path.exists(SHARP_SLICE) else 0
    need_cache = GEN_OFFSET + GEN_NEW
    if cache_rows >= need_cache and sharp_rows >= SHARP_ROWS:
        print(f"[4/6] Mining already done (cache {cache_rows:,}, "
              f"sharp {sharp_rows:,}); skipping stream.")
        # Interrupted-before-upload safety: verify the mirrors.
        # The 27GB general cache repeatedly fails to push (remote disk
        # quota); don't stall every resume on a doomed multi-GB upload.
        if os.environ.get("BLUN_SKIP_CACHE_PUSH", "1") != "1":
            dataset_registry.ensure_pushed(
                key, cache_path, meta_path,
                params={"source": source, "min_depth": MIN_DEPTH})
        else:
            print("  (skipping general-cache push verification; "
                  "BLUN_SKIP_CACHE_PUSH=1)")
        _register_sharp(sharp_rows, source)
        return {"cache_rows": cache_rows, "sharp_rows": sharp_rows}

    print(f"[4/6] Combined stream pass: cache {cache_rows:,} -> "
          f"{need_cache:,}, sharp {sharp_rows:,} -> {SHARP_ROWS:,} "
          f"(gap >= {SHARP_GAP_CP}cp) ...")
    rs.update(phase="sharp_mining", force=True)

    # Dedupe set: 64-bit FEN hashes over cache + sharp slice (RAM ~1-2GB).
    seen: set[int] = set()
    for path in (cache_path, SHARP_SLICE):
        if not os.path.exists(path):
            continue
        with open(path) as f:
            for line in f:
                line = line.strip()
                if line:
                    try:
                        seen.add(hash(json.loads(line)["fen"]))
                    except (json.JSONDecodeError, KeyError):
                        pass
    print(f"  dedupe set loaded: {len(seen):,} FENs")

    t0 = time.time()
    scanned = 0
    os.makedirs(os.path.dirname(SHARP_SLICE), exist_ok=True)
    with open(cache_path, "a") as cf, open(SHARP_SLICE, "a") as sfh:
        for raw in general._open_public_stream(source):
            raw = raw.strip()
            if not raw:
                continue
            scanned += 1
            try:
                row = json.loads(raw)
            except json.JSONDecodeError:
                continue
            fen = row.get("fen")
            evals = row.get("evals")
            if not fen or not evals:
                continue
            best_depth = max((e.get("depth", 0) or 0) for e in evals)
            if best_depth < MIN_DEPTH:
                continue
            board = general._board_from_lichess_fen(fen)
            if board is None:
                continue
            canonical = board.fen()
            if hash(canonical) in seen:
                continue
            move = general._best_move_from_evals(evals, board)
            if move is None:
                continue
            seen.add(hash(canonical))
            ex = Example(
                prompt=chess_core.render_prompt(board),
                completion=chess_core.render_completion(move),
                best_move=move.uci(),
                fen=canonical,
            )
            gap = _sharp_gap(evals, board)
            if (sharp_rows < SHARP_ROWS and gap is not None
                    and gap >= SHARP_GAP_CP):
                sfh.write(ex.to_json() + "\n")
                sharp_rows += 1
            else:
                cf.write(ex.to_json() + "\n")
                cache_rows += 1
            if (sharp_rows + cache_rows) % 100_000 == 0:
                rate = (sharp_rows + cache_rows) / max(1e-9, time.time() - t0)
                print(f"  ... cache {cache_rows:,}/{need_cache:,}  "
                      f"sharp {sharp_rows:,}/{SHARP_ROWS:,}  "
                      f"(scanned {scanned:,}, {rate:.0f} accepted/s)",
                      flush=True)
                rs.update(phase=f"sharp_mining c{cache_rows // 1000}k/"
                                f"s{sharp_rows // 1000}k")
            if cache_rows >= need_cache and sharp_rows >= SHARP_ROWS:
                break
        else:
            raise SystemExit(
                f"Public DB ran dry: cache {cache_rows:,}/{need_cache:,}, "
                f"sharp {sharp_rows:,}/{SHARP_ROWS:,}. Shrink the diet "
                "(GENERAL_NEW_ROWS / SHARP_ROWS) before re-arming."
            )

    with open(meta_path, "w") as mf:
        json.dump({"source": source, "min_depth": MIN_DEPTH,
                   "rows": cache_rows, "exhausted": False}, mf)
    dataset_registry.push(key, cache_path, meta_path, rows=cache_rows,
                          exhausted=False,
                          params={"source": source, "min_depth": MIN_DEPTH})
    _register_sharp(sharp_rows, source)
    print(f"  mining done in {(time.time() - t0)/3600:.1f} h: "
          f"cache {cache_rows:,} rows, sharp {sharp_rows:,} rows")
    return {"cache_rows": cache_rows, "sharp_rows": sharp_rows}


def _sharp_key() -> str:
    return f"sharp_gap{SHARP_GAP_CP}_d{MIN_DEPTH}_r{SHARP_ROWS}"


def _register_sharp(rows: int, source: str) -> None:
    meta_path = SHARP_SLICE.replace(".jsonl", ".meta.json")
    with open(meta_path, "w") as f:
        json.dump({"source": source, "min_depth": MIN_DEPTH,
                   "gap_cp": SHARP_GAP_CP, "rows": rows,
                   "exhausted": rows >= SHARP_ROWS}, f)
    dataset_registry.ensure_pushed(
        _sharp_key(), SHARP_SLICE, meta_path,
        params={"source": source, "min_depth": MIN_DEPTH,
                "gap_cp": SHARP_GAP_CP})


# --------------------------------------------------------------------------- #
# Phase 5: blend + shuffle + shard + chained shard training
# --------------------------------------------------------------------------- #
def _build_corpus(mistake_rows: int) -> dict:
    report = _read_json(REPORT_PATH)
    # The ledger, not this module's historical constant, decides where the
    # fresh terse tail starts: GENERAL_OFFSET_ROWS was correct the day it
    # was written and every later run moved the mark past it.
    global GEN_OFFSET
    GEN_OFFSET = consumption_ledger.campaign_offset(
        GEN_OFFSET, rows=GEN_NEW, label='blunder_sft_run',
        report=report, corpora=[CORPUS_OUT])

    if (
        report
        and os.path.exists(CORPUS_OUT)
        and _count_rows(CORPUS_OUT) == report.get("total_rows")
    ):
        print(f"[5/6] Corpus already built ({report['total_rows']:,} rows); skipping.")
        return report

    print(f"[5/6] Building blended corpus: {GEN_NEW:,} terse tail + "
          f"{SHARP_ROWS:,} sharp + {mistake_rows:,}x{M_UPWEIGHT} mistakes ...")
    t0 = time.time()
    source = os.environ.get("PUBLIC_DATA_URL", general.DEFAULT_PUBLIC_URL)
    cache_path, _ = general._cache_paths(source, MIN_DEPTH)
    resample = general._realistic_counters_enabled(None)

    # Stream every source straight to disk -- the naive load-all-and-shuffle
    # variant held ~14M example strings in memory and was OOM-killed. The
    # global shuffle here is unnecessary: _shard_corpus scatters rows to
    # shards with an RNG and then shuffles WITHIN each shard, which is the
    # mixing that training order actually sees.
    def _stream_examples(fh, path: str, start: int = 0,
                         limit: int | None = None, counters: bool = False,
                         repeat: int = 1) -> int:
        wrote = 0
        for _ in range(repeat):
            with open(path) as f:
                i = 0
                n = 0
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    if limit is not None and n >= limit:
                        break
                    if i >= start:
                        if counters and resample:
                            obj = json.loads(line)
                            ex = general.realistic_counter_example(Example(**obj))
                            fh.write(ex.to_json() + "\n")
                        else:
                            fh.write(line + "\n")
                        wrote += 1
                        n += 1
                    i += 1
        return wrote

    os.makedirs(os.path.dirname(CORPUS_OUT), exist_ok=True)
    tmp = CORPUS_OUT + ".tmp"
    with open(tmp, "w") as f:
        n_terse = _stream_examples(f, cache_path, start=GEN_OFFSET,
                                   limit=GEN_NEW, counters=True)
        if n_terse < GEN_NEW:
            raise SystemExit(
                f"Terse tail came up short: {n_terse:,} < {GEN_NEW:,}.")
        n_sharp = _stream_examples(f, SHARP_SLICE, limit=SHARP_ROWS,
                                   counters=True)
        wrote_mist = _stream_examples(f, MISTAKE_SLICE, repeat=M_UPWEIGHT)
    n_mist = wrote_mist // M_UPWEIGHT
    os.replace(tmp, CORPUS_OUT)
    total = n_terse + n_sharp + wrote_mist

    curriculum = n_sharp + n_mist * M_UPWEIGHT
    report = {
        "out_path": CORPUS_OUT,
        "general_offset": GEN_OFFSET,
        "terse_rows": n_terse,
        "sharp_rows": n_sharp,
        "mistake_rows": n_mist,
        "mistake_upweight": M_UPWEIGHT,
        "total_rows": total,
        "curriculum_fraction": round(curriculum / total, 4),
        "realistic_counters": resample,
        "steps": (total + BATCH - 1) // BATCH,
        "disjointness": {
            "terse": "cache tail rows [offset, offset+new) of the append-only "
                     "dedup-by-FEN general cache -- disjoint from all prior "
                     "runs' rows [0, offset) by construction",
            "sharp": "mined in the same stream pass, deduped against the "
                     "whole cache AND routed away from it -- disjoint from "
                     "the terse tail by construction",
            "mistakes": "fresh self-play FENs with real game counters, "
                        "FEN-deduped within the slice",
        },
        "build_minutes": round((time.time() - t0) / 60, 1),
    }
    _write_json(REPORT_PATH, report)
    print(f"  corpus ready: {total:,} rows "
          f"({report['curriculum_fraction']*100:.1f}% curriculum) in "
          f"{report['build_minutes']:.1f} min")
    return report


def _shard_corpus(total_rows: int) -> dict:
    manifest = _read_json(MANIFEST_PATH)
    if manifest and manifest.get("total_rows") == total_rows and all(
        os.path.exists(s["path"]) and _count_rows(s["path"]) == s["rows"]
        for s in manifest["shards"]
    ):
        print(f"[5/6] Shards already built ({len(manifest['shards'])}); skipping.")
        return manifest

    n_shards = max(1, math.ceil(total_rows / SHARD_ROWS))
    print(f"[5/6] Shuffling + sharding {total_rows:,} rows into {n_shards} shards ...")
    rng = random.Random(0)
    paths = [CORPUS_OUT + f".shard{i}" for i in range(n_shards)]
    files = [open(p + ".tmp", "w") for p in paths]
    try:
        with open(CORPUS_OUT) as f:
            for line in f:
                if line.strip():
                    files[rng.randrange(n_shards)].write(line)
    finally:
        for fh in files:
            fh.close()
    shards = []
    for i, p in enumerate(paths):
        with open(p + ".tmp") as f:
            lines = [l for l in f if l.strip()]  # noqa: E741
        rng2 = random.Random(1000 + i)
        rng2.shuffle(lines)
        with open(p, "w") as f:
            f.writelines(lines)
        os.remove(p + ".tmp")
        rows = len(lines)
        del lines
        shards.append({
            "index": i,
            "path": p,
            "rows": rows,
            "steps": (rows + BATCH - 1) // BATCH,
            "status_path": f"{ART}/blunder_sft_shard{i}_status.json",
        })
        print(f"  shard {i}: {rows:,} rows -> {p}")
    manifest = {
        "total_rows": total_rows,
        "shard_rows_max": SHARD_ROWS,
        "batch": BATCH,
        "total_steps": sum(s["steps"] for s in shards),
        "shards": shards,
    }
    _write_json(MANIFEST_PATH, manifest)
    return manifest


def _train_shards(manifest: dict, rs: RunStatus) -> dict:
    total_steps = manifest["total_steps"]
    offset = 0
    last_status: dict | None = None
    for shard in manifest["shards"]:
        i = shard["index"]
        status = _read_json(shard["status_path"])
        if status and status.get("done") and status.get("checkpoint_id"):
            print(f"[5/6] shard {i} already trained "
                  f"(ckpt {status['checkpoint_id']}); skipping.")
            offset += shard["steps"]
            last_status = status
            continue

        print(f"[5/6] Training shard {i} "
              f"({shard['rows']:,} rows, {shard['steps']:,} steps, "
              f"campaign offset {offset:,}/{total_steps:,}) ...")
        env = dict(os.environ)
        env.update({
            "SFT_DATASET_PATH": shard["path"],
            "SFT_STATUS_PATH":  shard["status_path"],
            "RUN_ID":           RUN_ID,
            "RUN_TOTAL_STEPS":  str(total_steps),
            "RUN_STEP_OFFSET":  str(offset),
            "RUN_FINISH":       "0",
            # Shard 0 ALSO resumes: the blun_sft pointer was seeded from the
            # mix_sft final state, so the whole run is a continuation.
            "SFT_RESUME":       "1",
        })
        env.pop("DATASET_PATH", None)
        rs.update(phase=f"train_shard_{i}", force=True)
        proc = subprocess.run(
            [sys.executable, "-u", "-m", "chess_trainer.sft_train"], env=env
        )
        if proc.returncode != 0:
            raise SystemExit(f"shard {i} trainer exited with {proc.returncode}")
        status = _read_json(shard["status_path"])
        if not (status and status.get("done") and status.get("checkpoint_id")
                and status.get("sampler_path")):
            raise SystemExit(
                f"shard {i} trainer returned 0 but its status file "
                f"({shard['status_path']}) is not marked done with a checkpoint; "
                "refusing to guess."
            )
        offset += shard["steps"]
        last_status = status
    assert last_status is not None
    return last_status


# --------------------------------------------------------------------------- #
# Phase 6: final benches + verdict
# --------------------------------------------------------------------------- #
def _final_wide_bench(ckpt_id: str, sampler_path: str, rs: RunStatus,
                      total_steps: int) -> tuple[dict, dict]:
    campaign = _read_json(CAMPAIGN_PATH) or {}
    if campaign.get("final_wide", {}).get("sampled"):
        fw = campaign["final_wide"]
        print("  final wide bench already recorded; skipping.")
        return fw["greedy"], fw["sampled"]
    print(f"\n[6/6] Final wide bench: {WIDE_GAMES}+{WIDE_GAMES} games of "
          f"{ckpt_id} ...")
    rs.update(phase="final_wide_bench", force=True)
    cache = f"{ART}/runs/blunder_final_{ckpt_id}.greedy.json"
    greedy, sampled = wide_bench.bench_pair(
        sampler_path, WIDE_GAMES, 0, rs, step_offset=total_steps,
        label_prefix="final ", greedy_cache=cache,
    )
    g, s = greedy.as_metrics(), sampled.as_metrics()
    wide_bench.annotate_wide_bench(ckpt_id, greedy, sampled, WIDE_GAMES, 0)
    _update_campaign(final_wide={"checkpoint_id": ckpt_id, "greedy": g,
                                 "sampled": s, "games": WIDE_GAMES})
    return g, s


# Verdict thresholds. Blunder rates are per-move over ~3000 scored moves per
# half (binomial noise well under 1pp), but games correlate moves, so demand a
# >= 2pp drop before calling it a win. Completion is per-game over 50 games
# (sd ~7pp); the guard allows ~1.7 sd of erosion before calling it broken.
BLUNDER_WIN_PP = 0.02
COMPLETION_GUARD_PP = 0.12


def _verdict(base: dict, fin_g: dict, fin_s: dict) -> tuple[str, dict]:
    bg, bs = base["greedy"], base["sampled"]

    def d(fin, b, key):  # signed delta, "-" is improvement for blunders
        if fin.get(key) is None or b.get(key) is None:
            return None
        return round(fin[key] - b[key], 4)

    deltas = {
        "greedy": {k: d(fin_g, bg, k) for k in
                   ("blunder_rate", "severe_blunder_rate", "completion_rate",
                    "match_score")},
        "sampled": {k: d(fin_s, bs, k) for k in
                    ("blunder_rate", "severe_blunder_rate", "completion_rate",
                     "match_score")},
    }
    s_bl = deltas["sampled"]["blunder_rate"]
    g_bl = deltas["greedy"]["blunder_rate"]
    blunders_down = (
        s_bl is not None and s_bl <= -BLUNDER_WIN_PP
        and (g_bl is None or g_bl <= BLUNDER_WIN_PP / 2)
    ) or (
        g_bl is not None and g_bl <= -BLUNDER_WIN_PP
        and (s_bl is None or s_bl <= BLUNDER_WIN_PP / 2)
    )
    completion_holds = (
        (deltas["sampled"]["completion_rate"] or 0) >= -COMPLETION_GUARD_PP
        and (deltas["greedy"]["completion_rate"] or 0) >= -COMPLETION_GUARD_PP
    )
    if blunders_down and completion_holds:
        rec = "STRONG -- blunders down, completion holds; run ONE finisher chunk"
    elif completion_holds:
        rec = "NEUTRAL -- completion holds but blunder rate did not move; no finisher"
    else:
        rec = "REGRESS -- completion eroded beyond the guard; no finisher"
    return rec, deltas


def _write_verdict(report: dict, base: dict, fin_g: dict, fin_s: dict,
                   ckpt_id: str, rec: str, deltas: dict) -> None:
    bg, bs = base["greedy"], base["sampled"]

    def row(name, b, f, dl, pct=True):
        fmt = (lambda v: f"{v*100:.1f}%" if v is not None else "--") if pct \
            else (lambda v: f"{v:.3f}" if v is not None else "--")
        sign = "" if dl is None or dl <= 0 else "+"
        return (f"| {name} | {fmt(b)} | {fmt(f)} | "
                f"{sign}{dl*100:.1f}pp |" if pct and dl is not None
                else f"| {name} | {fmt(b)} | {fmt(f)} | {dl} |")

    lines = [
        "# Anti-blunder curriculum verdict",
        "",
        f"- Run: `{RUN_ID}` -> milestone `{ckpt_id}` (continued from "
        f"`{RESUME_FROM}` / `{WARM_ID}`)",
        f"- Corpus: {report['terse_rows']:,} terse tail + "
        f"{report['sharp_rows']:,} sharp (gap >= {SHARP_GAP_CP}cp) + "
        f"{report['mistake_rows']:,} mistakes x{M_UPWEIGHT} "
        f"({report['curriculum_fraction']*100:.1f}% curriculum)",
        f"- Baseline: the warm start's own {base['games']}+{base['games']} "
        "wide bench (blunder grading on)",
        "",
        f"## Wide bench ({WIDE_GAMES}+{WIDE_GAMES} games vs SF skill 0)",
        "",
        "| metric | baseline | this run | delta |",
        "|---|---:|---:|---:|",
        row("greedy blunder rate", bg.get("blunder_rate"),
            fin_g.get("blunder_rate"), deltas["greedy"]["blunder_rate"]),
        row("greedy severe rate", bg.get("severe_blunder_rate"),
            fin_g.get("severe_blunder_rate"),
            deltas["greedy"]["severe_blunder_rate"]),
        row("greedy completion", bg.get("completion_rate"),
            fin_g.get("completion_rate"), deltas["greedy"]["completion_rate"]),
        row("sampled blunder rate", bs.get("blunder_rate"),
            fin_s.get("blunder_rate"), deltas["sampled"]["blunder_rate"]),
        row("sampled severe rate", bs.get("severe_blunder_rate"),
            fin_s.get("severe_blunder_rate"),
            deltas["sampled"]["severe_blunder_rate"]),
        row("sampled completion", bs.get("completion_rate"),
            fin_s.get("completion_rate"),
            deltas["sampled"]["completion_rate"]),
        "",
        f"## Verdict: **{rec}**",
        "",
        "Decision rule: blunder rate (primary) must drop >= "
        f"{BLUNDER_WIN_PP*100:.0f}pp on one policy without rising on the "
        "other; completion (guard) must hold within "
        f"{COMPLETION_GUARD_PP*100:.0f}pp on both. If STRONG, the standard "
        "finisher applies: exactly ONE 4-step outcome-reward chunk "
        "(vote_campaign ATTEMPT 13), wide-benched, then stop. No promotion "
        "of the serving default either way (separate decision).",
    ]
    text = "\n".join(lines) + "\n"
    verdict_tables.write(VERDICT_PATH, text)
    print(f"\n{text}")


# --------------------------------------------------------------------------- #
# main
# --------------------------------------------------------------------------- #
def main() -> None:
    if not _check_launch_allowed():
        sys.exit(0)

    cfg = Config()
    print("=" * 70)
    print(f"ANTI-BLUNDER CURRICULUM SFT  terse={GEN_NEW:,} sharp={SHARP_ROWS:,} "
          f"mistakes~{M_GAMES}g x{M_UPWEIGHT} (resume from {RESUME_FROM})  "
          f"rank={cfg.lora_rank} batch={cfg.sft_batch_size} "
          f"lr={cfg.sft_learning_rate}")
    print("=" * 70)
    _update_campaign(state="in_progress")

    rs = RunStatus(RUN_ID, kind="sft", phase="seed_pointer",
                   bench_every=int(os.environ["SFT_BENCH_EVERY"]))
    try:
        state_path = _seed_resume_pointer()
        _resume_check(state_path, cfg, rs)
        baseline = _baseline_wide_bench(rs)
        mistake_rows = _harvest_mistakes(cfg, rs)
        _mine_sharp_and_topup(rs)

        rs.update(phase="corpus", force=True)
        report = _build_corpus(mistake_rows)
        manifest = _shard_corpus(report["total_rows"])
        rs.update(total_steps=manifest["total_steps"], phase="train", force=True)

        final = _train_shards(manifest, rs)
        ckpt_id = final["checkpoint_id"]
        sampler_path = final["sampler_path"]

        print(f"\n[6/6] Final benchmark ({BENCH_GAMES}+{BENCH_GAMES} games) ...")
        rs.update(phase="benchmark", force=True)
        sampling_client = ResilientSamplingClient(model_path=sampler_path)
        tokenizer = sampling_client.get_tokenizer()
        with sf.open_engine() as engine:
            greedy, sampled = run_both_policies(
                sampling_client, tokenizer, engine, cfg, BENCH_GAMES,
                skill_level=0
            )
        print_report(greedy, 0, policy_label="greedy")
        n, t = cfg.eval_sampled_samples, cfg.eval_sampled_temperature
        print_report(sampled, 0,
                     policy_label=f"shipped: best-of-{n} legal vote @ T={t}")
        g20, s20 = greedy.as_metrics(), sampled.as_metrics()
        rs.record_bench(manifest["total_steps"], greedy=g20, sampled=s20,
                        source="final", sampler_path=sampler_path)

        fin_g, fin_s = _final_wide_bench(ckpt_id, sampler_path, rs,
                                         manifest["total_steps"])
        rec, deltas = _verdict(baseline, fin_g, fin_s)

        label = (
            f"SFT anti-blunder curriculum ({report['sharp_rows']//1000}k sharp "
            f"gap{SHARP_GAP_CP} + {report['mistake_rows']//1000}k mistakes "
            f"x{M_UPWEIGHT}, from {RESUME_FROM}, rank-{cfg.lora_rank}) "
            f"greedy={fin_g.get('completion_rate',0)*100:.0f}% "
            f"bl={fin_g.get('blunder_rate',0)*100:.1f}% "
            f"sampled={fin_s.get('completion_rate',0)*100:.0f}% "
            f"bl={fin_s.get('blunder_rate',0)*100:.1f}%"
        )
        entry = checkpoints.get_checkpoint(ckpt_id) or {}
        metrics = dict(entry.get("metrics") or {})
        metrics.update({
            "corpus": {k: report[k] for k in
                       ("terse_rows", "sharp_rows", "mistake_rows",
                        "mistake_upweight", "total_rows",
                        "curriculum_fraction", "general_offset")},
            "warm_start": RESUME_FROM,
            "warm_start_id": WARM_ID,
            "provider": "tinker",
            "lora_rank": cfg.lora_rank,
            "batch": cfg.sft_batch_size,
            "learning_rate": cfg.sft_learning_rate,
            "shards": len(manifest["shards"]),
            "bench_20": {"greedy": g20, "sampled": s20},
            "baseline_wide": baseline,
            "blunder_verdict": rec,
        })
        checkpoints.annotate_checkpoint(ckpt_id, label=label, metrics=metrics)
        pruned = []
        for shard in manifest["shards"]:
            st = _read_json(shard["status_path"]) or {}
            cid = st.get("checkpoint_id")
            if cid and cid != ckpt_id and checkpoints.get_checkpoint(cid):
                checkpoints.remove_checkpoint(cid)
                pruned.append(cid)
        print(f"  milestone: {ckpt_id}\n  label:     {label}\n  pruned:    {pruned}")

        _write_verdict(report, baseline, fin_g, fin_s, ckpt_id, rec, deltas)
        results = {
            "checkpoint_id": ckpt_id,
            "sampler_path": sampler_path,
            "corpus_report": report,
            "baseline_wide": baseline,
            "final_wide": {"greedy": fin_g, "sampled": fin_s},
            "bench_20": {"greedy": g20, "sampled": s20},
            "deltas": deltas,
            "verdict": rec,
            "pruned_shard_checkpoints": pruned,
            "verdict_path": VERDICT_PATH,
        }
        _write_json(RESULTS_PATH, results)
        _update_campaign(state="done", checkpoint_id=ckpt_id, verdict=rec)
        rs.finish(checkpoint_id=ckpt_id, sampler_path=sampler_path)
        print(f"\nBLUNDER_SFT_COMPLETE  verdict: {rec}\n  results -> {RESULTS_PATH}")
        if rec.startswith("STRONG"):
            print(
                "\nNext (one finisher chunk, per the standard recipe):\n"
                f"  VOTE_ATTEMPT=13 VOTE_INIT_STATE=<{RUN_ID} final training "
                f"state> VOTE_WARM_START_ID={ckpt_id} "
                f"VOTE_BASE_GREEDY={fin_g.get('completion_rate')} "
                f"VOTE_BASE_SAMPLED={fin_s.get('completion_rate')} "
                "python -u -m chess_trainer.vote_campaign"
            )
    except BaseException as e:
        rs.fail(error=f"{type(e).__name__}: {e}")
        raise


if __name__ == "__main__":
    main()
