"""
onpolicy_sft_run.py -- on-policy SFT: train where the engine actually lands
===========================================================================

Task #375. Our SFT corpus positions come from human games (the public Lichess
eval corpus), but the engine's own games visit a different distribution -- and
the RL lane proved training on the model's own positions closes the
train/eval gap (.agents/memory/rl-onpolicy-positions.md). This campaign runs
the never-tried SFT version: harvest positions from the engine's OWN games,
label every one with Stockfish's best move exactly like the main corpus, and
isolate the effect in a fixed-budget A/B.

This is distribution *re-weighting* toward where the model actually lands.
It is explicitly NOT the falsified blunder-curriculum lane (own-mistake
positions specifically -- docs/research/MISTAKE_SCALE_VERDICT.md); here every
position the engine visits is harvested regardless of move quality, and the
label is always Stockfish's best move (never our own played move).

Phases (each resumable; mirrors mistake_scale_run / prodmix_run):

  1. **Harvest.** ``OSP_GAMES`` self-play games of the SHIPPED policy
     (constrained argmax-legal scoring on every ply -- the exact
     ``constrained_greedy_move`` the webapp plays -- with the serving-side
     opening-variance softmax ON so games diverge), in sealed chunks. Plus
     ingestion of the engine's REAL games: the Lichess bot's finished games
     (fetched by id from the Lichess export API and cached; positions where
     WE were to move). Since task #391 the webapp also persists its finished
     games (``artifacts/runs/webapp_games.bench.jsonl``; UCI moves inline, so
     ingestion needs no export fetch — see docs/ops/webapp_game_records.md),
     giving future harvests a second real-game source.
  2. **Extract + dedup + disjointness proof.** Positions keyed by the first
     four FEN fields, deduped against each other AND against every general-
     cache row any prior lineage trained on (rows ``[0, OFFSET+TOTAL)``) and
     the CoT blend slice. Overlap counts are recorded in the slice meta.
  3. **Label + register.** Stockfish-best labels at ``CONFIG.teacher_depth``
     (the main corpus / RL teacher setting) with a fresh ``game`` sentinel
     per call (``ucinewgame`` -- reproducible, order-independent; see
     rl-training-speed.md), in sealed chunks over an engine pool. The slice
     is registered + mirrored to Object Storage with full provenance.
  4. **Fixed-budget A/B.** Two arms continue from the SAME shipped-lineage
     state pointer (default ``commscale5_sft``) with identical
     hyperparameters and the same shuffle seed; both get the standard ~8%
     CoT blend (cot-blend-standard):

     * **ctl (``opc_``):** ``terse[:TOTAL-cot] + cot``
     * **onp (``opo_``):** ``terse[:TOTAL-cot-slice*UPWEIGHT] +
       slice x UPWEIGHT + cot``

     The arms differ in exactly one way: a tail of ordinary terse cache rows
     is swapped for the on-policy slice.
  5. **Bench + verdict.** Standard 50+50 wide bench each (blunder grading
     on), verdict doc with the survival confound noted, and -- if the bench
     separates beyond noise -- the winner gets the full Elo ladder.

Launch (arm-file guarded workflow "Onpolicy SFT Run")::

    touch chess-trainer/artifacts/.arm-onpolicy-sft
    # then restart the workflow

Env (all defaulted):
  OSP_TOTAL_ROWS        400000    fixed per-arm row budget
  OSP_GAMES             1200      self-play harvest games
  OSP_CHUNK_GAMES       25        games per sealed self-play chunk
  OSP_CONCURRENCY       24        concurrent self-play games
  OSP_MAX_PLIES         200       self-play ply cap (= completion bench cap)
  OSP_MIN_SLICE_ROWS    25000     hard floor for the labeled slice
  OSP_MAX_SLICE_FRAC    0.25      cap: slice*upweight <= frac*TOTAL (trimmed)
  OSP_UPWEIGHT          1         duplication factor in the onp arm
  OSP_LABEL_CHUNK       2000      positions per sealed labeling chunk
  OSP_LABEL_WORKERS     cpu-2     parallel Stockfish labelers
  OSP_SKIP_LICHESS      0         1 = self-play only (offline)
  OSP_SKIP_ELO          0         1 = never arm the Elo ladder phase
  COT_KEY               commentary_cot_cp15_v5   (the lineage's blend slice)
  COT_FRACTION          0.08      the cot-blend standard
  GENERAL_OFFSET_ROWS   38920000  cache rows consumed by all prior lineages
                                  (commscale5 ended at 36.92M + 2M)
  RESUME_FROM_POINTER   commscale5_sft   parent state pointer for BOTH arms
  WARM_START_ID         commscale5_sft-3e25da17  harvest source (the shipped
                                  default engine checkpoint)
  LORA_RANK             128       must match the lineage
  PUBLIC_MIN_DEPTH      20        must match the cache key
  WIDE_BENCH_GAMES      50        per-arm final gate
  SFT_BATCH_SIZE        128
  SFT_BENCH_EVERY       500
  RUN_ID                onpolicy_sft
"""

from __future__ import annotations

import json
import math
import os
import random
import subprocess
import sys
import threading
import time
import urllib.request

_DEFAULTS = {
    "OSP_TOTAL_ROWS":       "400000",
    "OSP_GAMES":            "1200",
    "OSP_CHUNK_GAMES":      "25",
    "OSP_CONCURRENCY":      "24",
    "OSP_MAX_PLIES":        "200",
    "OSP_MIN_SLICE_ROWS":   "25000",
    "OSP_MAX_SLICE_FRAC":   "0.25",
    "OSP_UPWEIGHT":         "1",
    "OSP_LABEL_CHUNK":      "2000",
    "OSP_SKIP_LICHESS":     "0",
    "OSP_SKIP_ELO":         "0",
    "COT_KEY":              "commentary_cot_cp15_v5",
    "COT_FRACTION":         "0.08",
    "GENERAL_OFFSET_ROWS":  "38920000",
    "RESUME_FROM_POINTER":  "commscale5_sft",
    "WARM_START_ID":        "commscale5_sft-3e25da17",
    "LORA_RANK":            "128",
    "PUBLIC_MIN_DEPTH":     "20",
    "WIDE_BENCH_GAMES":     "50",
    "SFT_BATCH_SIZE":       "128",
    "SFT_EPOCHS":           "1",
    "SFT_BENCH_EVERY":      "500",
    "SFT_CHECKPOINT_EVERY": "250",
    "RUN_ID":               "onpolicy_sft",
}
for k, v in _DEFAULTS.items():
    os.environ.setdefault(k, v)
# The orchestrator itself must NOT run under a namespace: per-arm prefixes are
# passed explicitly to the trainer subprocesses.
os.environ.pop("CKPT_PREFIX", None)

ART           = "chess-trainer/artifacts"
ARM_FILE      = f"{ART}/.arm-onpolicy-sft"
TOTAL         = int(os.environ["OSP_TOTAL_ROWS"])
GAMES         = int(os.environ["OSP_GAMES"])
CHUNK_GAMES   = int(os.environ["OSP_CHUNK_GAMES"])
CONCURRENCY   = int(os.environ["OSP_CONCURRENCY"])
MAX_PLIES     = int(os.environ["OSP_MAX_PLIES"])
MIN_SLICE     = int(os.environ["OSP_MIN_SLICE_ROWS"])
MAX_SLICE_FRAC = float(os.environ["OSP_MAX_SLICE_FRAC"])
UPWEIGHT      = int(os.environ["OSP_UPWEIGHT"])
LABEL_CHUNK   = int(os.environ["OSP_LABEL_CHUNK"])
SKIP_LICHESS  = os.environ["OSP_SKIP_LICHESS"] == "1"
SKIP_ELO      = os.environ["OSP_SKIP_ELO"] == "1"
COT_KEY       = os.environ["COT_KEY"]
COT_FRACTION  = float(os.environ["COT_FRACTION"])
GEN_OFFSET    = int(os.environ["GENERAL_OFFSET_ROWS"])
MIN_DEPTH     = int(os.environ["PUBLIC_MIN_DEPTH"])
RESUME_FROM   = os.environ["RESUME_FROM_POINTER"]
WARM_ID       = os.environ["WARM_START_ID"]
BATCH         = int(os.environ["SFT_BATCH_SIZE"])
RUN_ID        = os.environ["RUN_ID"]

CAMPAIGN_PATH   = f"{ART}/onpolicy_campaign.json"
CHUNK_DIR       = f"{ART}/cache/onpolicy_chunks"
LICHESS_CACHE   = f"{ART}/cache/onpolicy_lichess_games.jsonl"
POSITIONS_PATH  = f"{ART}/onpolicy_positions.jsonl"
SLICE_PATH      = f"{ART}/onpolicy_slice.jsonl"
COT_SLICE_PATH  = f"{ART}/cot_slice_onpolicy_blend.jsonl"
RESULTS_PATH    = "chess-trainer/docs/research/onpolicy_sft_results.json"
VERDICT_PATH    = "chess-trainer/docs/research/ONPOLICY_SFT_VERDICT.md"
LICHESS_BENCH   = f"{ART}/runs/lichess_bot.bench.jsonl"

ARMS = [
    # (arm name, pointer prefix, corpus path)
    ("ctl", "opc_", f"{ART}/onpolicy_ctl_dataset.jsonl"),
    ("onp", "opo_", f"{ART}/onpolicy_onp_dataset.jsonl"),
]

# Beyond-noise bars for the verdict / Elo separation call. Match-score noise
# on a 50-game half was measured at ~+/-0.14 in the CoT A/B
# (docs/research/COT_AB_VERDICT.md); completion-rate sd on 50 games is ~7pp,
# so an arm delta is ~+/-10pp at 1sd -- 14pp is ~1.4sd on both axes.
NOISE_MATCH = 0.14
NOISE_COMPLETION = 0.14

# late imports after env is pinned
import chess  # noqa: E402

from chess_trainer import consumption_ledger  # noqa: E402
from chess_trainer import checkpoints  # noqa: E402
from chess_trainer import chess_core  # noqa: E402
from chess_trainer import cot_blend  # noqa: E402
from chess_trainer import dataset_registry  # noqa: E402
from chess_trainer import public_data_pipeline as general  # noqa: E402
from chess_trainer import stockfish_engine as sf  # noqa: E402
from chess_trainer import verdict_tables    # noqa: E402
from chess_trainer.config import Config, CONFIG  # noqa: E402
from chess_trainer.data_pipeline import Example  # noqa: E402
from chess_trainer.evaluate import constrained_greedy_move  # noqa: E402
from chess_trainer.run_status import RunStatus  # noqa: E402
from chess_trainer.tinker_io import ResilientSamplingClient  # noqa: E402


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


def fen_key(fen: str) -> str:
    """Dedup key: piece placement, side, castling, ep -- counters dropped.

    The public cache historically normalises move counters ("0 1") while live
    game FENs carry real ones; comparing the first four fields makes the
    dedup (and the disjointness proof) counter-blind."""
    return " ".join(fen.split()[:4])


# --------------------------------------------------------------------------- #
# Phase 1a: self-play harvest under the SHIPPED policy
# --------------------------------------------------------------------------- #
def _chunk_path(i: int) -> str:
    return os.path.join(CHUNK_DIR, f"selfplay_{i:03d}.jsonl")


def selfplay_game(policy, game_idx: int, max_plies: int = MAX_PLIES) -> list[dict]:
    """One shipped-policy self-play game; returns every position visited
    (FEN before each engine move -- both sides ARE the engine). ``policy`` is
    ``board -> chess.Move`` (already carrying opening variance + rng)."""
    board = chess.Board()
    records: list[dict] = []
    while not board.is_game_over(claim_draw=True) and len(board.move_stack) < max_plies:
        records.append({
            "fen": board.fen(),
            "ply": len(board.move_stack),
            "game": game_idx,
            "source": "selfplay",
        })
        board.push(policy(board))
    return records


def _make_policy(sampling_client, tokenizer, cfg: Config, seed: int):
    """The shipped webapp move rule: constrained argmax-legal scoring on every
    ply with the serving-side opening-variance softmax (default knobs)."""
    rng = random.Random(seed)

    def policy(board: chess.Board) -> chess.Move:
        return constrained_greedy_move(
            sampling_client, tokenizer, board, cfg,
            opening_variance=True, rng=rng,
        )

    return policy


def _harvest_selfplay(cfg: Config, rs: RunStatus) -> None:
    from concurrent.futures import ThreadPoolExecutor

    n_chunks = math.ceil(GAMES / CHUNK_GAMES)
    todo = [i for i in range(n_chunks) if not os.path.exists(_chunk_path(i))]
    if not todo:
        print(f"[1/5] Self-play harvest complete ({n_chunks} chunks); skipping.")
        return
    print(f"[1/5] Self-play harvest: {GAMES} games of {WARM_ID} vs itself "
          f"(shipped always-score + opening variance), {n_chunks} chunks of "
          f"{CHUNK_GAMES}, {len(todo)} to play ...")
    rs.update(phase="selfplay_harvest", force=True)
    os.makedirs(CHUNK_DIR, exist_ok=True)

    entry = checkpoints.get_checkpoint(WARM_ID)
    if not entry or not entry.get("sampler_path"):
        raise SystemExit(
            f"Warm-start registry entry {WARM_ID!r} missing or has no "
            "sampler_path; cannot self-play."
        )
    sampling_client = ResilientSamplingClient(model_path=entry["sampler_path"])
    tokenizer = sampling_client.get_tokenizer()

    for i in todo:
        t0 = time.time()
        game_ids = list(range(i * CHUNK_GAMES, min((i + 1) * CHUNK_GAMES, GAMES)))
        with ThreadPoolExecutor(max_workers=CONCURRENCY) as ex:
            futs = [
                ex.submit(selfplay_game,
                          _make_policy(sampling_client, tokenizer, cfg, seed=g), g)
                for g in game_ids
            ]
            results = [f.result() for f in futs]
        path = _chunk_path(i)
        tmp = f"{path}.tmp{os.getpid()}"
        n = 0
        with open(tmp, "w") as f:
            for recs in results:
                for rec in recs:
                    f.write(json.dumps(rec) + "\n")
                    n += 1
        os.replace(tmp, path)
        print(f"  chunk {i + 1}/{n_chunks}: {n} positions from "
              f"{len(game_ids)} games ({(time.time() - t0)/60:.1f} min)",
              flush=True)
        rs.update(phase=f"selfplay_harvest_{i + 1}/{n_chunks}")


# --------------------------------------------------------------------------- #
# Phase 1b: real games -- the Lichess bot's finished games
# --------------------------------------------------------------------------- #
def _lichess_game_rows() -> list[dict]:
    """Finished-game records from the bot's bench history (id + our color)."""
    if not os.path.exists(LICHESS_BENCH):
        return []
    rows, seen = [], set()
    with open(LICHESS_BENCH) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            if rec.get("event") != "game_finished":
                continue
            gid = rec.get("game_id")
            if not gid or gid in seen:
                continue
            seen.add(gid)
            rows.append({"game_id": gid, "our_color": rec.get("our_color")})
    return rows


def _fetch_lichess_moves(game_id: str) -> str | None:
    """SAN move string for one game from the Lichess export API (public)."""
    req = urllib.request.Request(
        f"https://lichess.org/game/export/{game_id}?moves=true&clocks=false"
        "&evals=false&opening=false",
        headers={"Accept": "application/json"},
    )
    token = os.environ.get("LICHESS_BOT_TOKEN", "").strip()
    if token:
        req.add_header("Authorization", f"Bearer {token}")
    try:
        with urllib.request.urlopen(req, timeout=30) as resp:
            doc = json.loads(resp.read().decode("utf-8", "replace"))
        return doc.get("moves") or None
    except Exception as exc:
        print(f"  [lichess] export {game_id} failed: {exc}", file=sys.stderr,
              flush=True)
        return None


def positions_from_san(moves_san: str, our_color: str) -> list[str]:
    """FENs of every position where WE were to move, replaying SAN moves."""
    board = chess.Board()
    want_white = our_color == "white"
    fens: list[str] = []
    for san in moves_san.split():
        if (board.turn == chess.WHITE) == want_white:
            fens.append(board.fen())
        try:
            board.push_san(san)
        except ValueError:
            break  # corrupt tail -- keep what replayed cleanly
    return fens


def _harvest_lichess(rs: RunStatus) -> None:
    """Fetch + cache positions from the bot's real games (restart-proof: the
    cache is append-only, keyed by game id)."""
    if SKIP_LICHESS:
        print("[1/5] Lichess ingestion skipped (OSP_SKIP_LICHESS=1).")
        return
    games = _lichess_game_rows()
    done: set[str] = set()
    if os.path.exists(LICHESS_CACHE):
        with open(LICHESS_CACHE) as f:
            for line in f:
                try:
                    done.add(json.loads(line)["game_id"])
                except (json.JSONDecodeError, KeyError):
                    continue
    todo = [g for g in games if g["game_id"] not in done]
    print(f"[1/5] Lichess ingestion: {len(games)} finished bot games, "
          f"{len(todo)} to fetch.")
    if not todo:
        return
    rs.update(phase="lichess_harvest", force=True)
    os.makedirs(os.path.dirname(LICHESS_CACHE), exist_ok=True)
    with open(LICHESS_CACHE, "a") as out:
        for g in todo:
            moves = _fetch_lichess_moves(g["game_id"])
            fens = positions_from_san(moves, g["our_color"] or "white") if moves else []
            out.write(json.dumps({
                "game_id": g["game_id"],
                "our_color": g["our_color"],
                "fens": fens,
            }) + "\n")
            out.flush()
            time.sleep(1.0)  # Lichess API etiquette


# --------------------------------------------------------------------------- #
# Phase 2: extract + dedup + disjointness proof
# --------------------------------------------------------------------------- #
def _iter_harvested() -> "tuple[list[dict], dict]":
    """All harvested positions in deterministic order (self-play chunks in
    index order, then Lichess games in cache order), plus source counts."""
    out: list[dict] = []
    counts = {"selfplay": 0, "lichess": 0}
    n_chunks = math.ceil(GAMES / CHUNK_GAMES)
    for i in range(n_chunks):
        with open(_chunk_path(i)) as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                rec = json.loads(line)
                out.append(rec)
                counts["selfplay"] += 1
    if os.path.exists(LICHESS_CACHE):
        with open(LICHESS_CACHE) as f:
            for line in f:
                try:
                    rec = json.loads(line)
                except json.JSONDecodeError:
                    continue
                for ply, fen in enumerate(rec.get("fens") or []):
                    out.append({"fen": fen, "ply": ply,
                                "game": rec["game_id"], "source": "lichess"})
                    counts["lichess"] += 1
    return out, counts


def _extract_fen_from_line(line: str) -> str | None:
    """Cheap FEN extraction from a corpus JSONL line (json fallback)."""
    i = line.find('"fen": "')
    if i >= 0:
        j = line.find('"', i + 8)
        if j > 0:
            return line[i + 8:j]
    try:
        return json.loads(line).get("fen")
    except (json.JSONDecodeError, AttributeError):
        return None


def _trained_row_overlap(cands: dict[str, dict], cache_path: str,
                         limit_rows: int) -> int:
    """Drop candidates whose position appears in the already-trained corpus:
    general-cache rows [0, limit_rows) plus the CoT blend slice. Returns the
    number of candidates removed (the disjointness proof)."""
    keys = set(cands.keys())
    dropped = 0

    def scan(path: str, limit: int | None) -> None:
        nonlocal dropped
        with open(path) as f:
            for i, line in enumerate(f):
                if limit is not None and i >= limit:
                    break
                line = line.strip()
                if not line:
                    continue
                fen = _extract_fen_from_line(line)
                if not fen:
                    continue
                k = fen_key(fen)
                if k in keys:
                    keys.discard(k)
                    del cands[k]
                    dropped += 1

    scan(cache_path, limit_rows)
    cot_rows = cot_blend.pull_cot_slice(COT_KEY, COT_SLICE_PATH)
    print(f"  scanning CoT slice {COT_KEY} ({cot_rows:,} rows) for overlap ...")
    scan(COT_SLICE_PATH, None)
    return dropped


def _extract_positions(rs: RunStatus) -> dict:
    """Build the deduped, disjoint position list -> POSITIONS_PATH."""
    meta_path = POSITIONS_PATH.replace(".jsonl", ".meta.json")
    meta = _read_json(meta_path)
    if meta and os.path.exists(POSITIONS_PATH) \
            and _count_rows(POSITIONS_PATH) == meta.get("unique_rows"):
        print(f"[2/5] Positions already extracted "
              f"({meta['unique_rows']:,} unique); skipping.")
        return meta
    rs.update(phase="extract_dedup", force=True)

    raw, counts = _iter_harvested()
    cands: dict[str, dict] = {}
    for rec in raw:
        k = fen_key(rec["fen"])
        if k not in cands:
            cands[k] = rec
    unique_before = len(cands)
    print(f"[2/5] Extract: {len(raw):,} raw positions "
          f"(selfplay {counts['selfplay']:,}, lichess {counts['lichess']:,}) "
          f"-> {unique_before:,} unique; scanning trained rows for overlap ...")

    cache_path = _general_cache_path(GEN_OFFSET + TOTAL)
    dropped = _trained_row_overlap(cands, cache_path, GEN_OFFSET + TOTAL)

    ordered = list(cands.values())
    tmp = POSITIONS_PATH + ".tmp"
    with open(tmp, "w") as f:
        for rec in ordered:
            f.write(json.dumps(rec) + "\n")
    os.replace(tmp, POSITIONS_PATH)
    meta = {
        "raw_positions": len(raw),
        "source_counts": counts,
        "unique_rows": len(ordered),
        "unique_before_disjoint": unique_before,
        "trained_overlap_dropped": dropped,
        "disjoint_scan": f"general cache rows [0, {GEN_OFFSET + TOTAL:,}) "
                         f"+ CoT slice {COT_KEY}",
    }
    _write_json(meta_path, meta)
    print(f"  {len(ordered):,} positions kept "
          f"({dropped:,} dropped as already-trained).")
    return meta


# --------------------------------------------------------------------------- #
# Phase 3: Stockfish labeling (main-corpus settings) + registration
# --------------------------------------------------------------------------- #
def _label_chunk_path(i: int) -> str:
    return os.path.join(CHUNK_DIR, f"labeled_{i:03d}.jsonl")


def _label_workers() -> int:
    env = os.environ.get("OSP_LABEL_WORKERS", "").strip()
    if env:
        return max(1, int(env))
    return max(2, (os.cpu_count() or 4) - 2)


def label_positions(fens: list[str], engine) -> list[str]:
    """Stockfish-best labels for a list of FENs on ONE engine. Every call
    passes a fresh ``game`` sentinel so the transposition table is cleared
    (ucinewgame): evals depend only on the position, making the pool
    order-independent and the labels reproducible -- the same discipline as
    the RL reward path (rl-training-speed.md)."""
    rows: list[str] = []
    for fen in fens:
        board = chess.Board(fen)
        if board.is_game_over(claim_draw=False) or not any(board.legal_moves):
            continue
        result = engine.play(
            board, chess.engine.Limit(depth=CONFIG.teacher_depth),
            game=object(),
        )
        best = result.move
        if best is None or best not in board.legal_moves:
            continue  # never emit an unplayable label
        rows.append(Example(
            prompt=chess_core.render_prompt(board),
            completion=chess_core.render_completion(best),
            best_move=best.uci(),
            fen=fen,
        ).to_json())
    return rows


def _slice_key() -> str:
    return (f"onpolicy_{WARM_ID.replace('-', '_')}"
            f"_d{CONFIG.teacher_depth}_g{GAMES}")


def _label_and_register(extract_meta: dict, rs: RunStatus) -> int:
    from concurrent.futures import ThreadPoolExecutor

    slice_meta_path = SLICE_PATH.replace(".jsonl", ".meta.json")
    if os.path.exists(SLICE_PATH):
        have = _count_rows(SLICE_PATH)
        if have >= MIN_SLICE:
            print(f"[3/5] Slice already labeled ({have:,} rows); skipping.")
            dataset_registry.ensure_pushed(
                _slice_key(), SLICE_PATH, slice_meta_path,
                params={"source_checkpoint": WARM_ID,
                        "teacher_depth": CONFIG.teacher_depth,
                        "selfplay_games": GAMES})
            return have
    if dataset_registry.pull(_slice_key(), SLICE_PATH, slice_meta_path):
        have = _count_rows(SLICE_PATH)
        if have >= MIN_SLICE:
            print(f"[3/5] Slice pulled from registry ({have:,} rows).")
            return have

    fens = [json.loads(ln)["fen"] for ln in open(POSITIONS_PATH) if ln.strip()]
    n_chunks = math.ceil(len(fens) / LABEL_CHUNK)
    todo = [i for i in range(n_chunks) if not os.path.exists(_label_chunk_path(i))]
    workers = _label_workers()
    print(f"[3/5] Labeling {len(fens):,} positions at teacher depth "
          f"{CONFIG.teacher_depth} ({n_chunks} chunks of {LABEL_CHUNK}, "
          f"{len(todo)} to label, {workers} engines) ...")
    rs.update(phase="labeling", force=True)

    if todo:
        # One engine per worker thread, owned explicitly (popen_uci directly;
        # a discarded context manager would let GC quit() the engine).
        local = threading.local()
        engines: list = []
        eng_lock = threading.Lock()

        def get_engine():
            if getattr(local, "engine", None) is None:
                eng = chess.engine.SimpleEngine.popen_uci(CONFIG.stockfish_path)
                with eng_lock:
                    engines.append(eng)
                local.engine = eng
            return local.engine

        def do_chunk(i: int) -> None:
            t0 = time.time()
            chunk = fens[i * LABEL_CHUNK:(i + 1) * LABEL_CHUNK]
            rows = label_positions(chunk, get_engine())
            path = _label_chunk_path(i)
            tmp = f"{path}.tmp{os.getpid()}"
            with open(tmp, "w") as f:
                for r in rows:
                    f.write(r + "\n")
            os.replace(tmp, path)
            print(f"  labeled chunk {i + 1}/{n_chunks}: {len(rows)} rows "
                  f"({(time.time() - t0)/60:.1f} min)", flush=True)

        try:
            with ThreadPoolExecutor(max_workers=workers) as ex:
                for _ in ex.map(do_chunk, todo):
                    pass
        finally:
            for eng in engines:
                try:
                    eng.quit()
                except Exception:
                    pass

    # Merge sealed chunks (FEN-key dedup paranoia; chunks are already unique).
    seen: set[str] = set()
    rows: list[str] = []
    for i in range(n_chunks):
        with open(_label_chunk_path(i)) as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                k = fen_key(json.loads(line)["fen"])
                if k in seen:
                    continue
                seen.add(k)
                rows.append(line)

    if len(rows) < MIN_SLICE:
        raise SystemExit(
            f"On-policy slice has only {len(rows):,} rows "
            f"(< the {MIN_SLICE:,} floor). Raise OSP_GAMES and re-arm; sealed "
            "self-play and label chunks are kept, so only the shortfall is "
            "replayed."
        )
    tmp = SLICE_PATH + ".tmp"
    with open(tmp, "w") as f:
        f.write("\n".join(rows) + "\n")
    os.replace(tmp, SLICE_PATH)
    meta = {
        "rows": len(rows),
        "source_checkpoint": WARM_ID,
        "policy": "shipped always-score argmax + opening variance (self-play)"
                  " + real Lichess bot games",
        "teacher_depth": CONFIG.teacher_depth,
        "fresh_game_reset": True,
        "selfplay_games": GAMES,
        "harvest": extract_meta,
    }
    _write_json(slice_meta_path, meta)
    dataset_registry.push(_slice_key(), SLICE_PATH, slice_meta_path,
                          rows=len(rows), exhausted=True,
                          params={"source_checkpoint": WARM_ID,
                                  "teacher_depth": CONFIG.teacher_depth,
                                  "selfplay_games": GAMES,
                                  "lichess_positions":
                                      extract_meta["source_counts"]["lichess"],
                                  "trained_overlap_dropped":
                                      extract_meta["trained_overlap_dropped"]})
    print(f"  slice ready: {len(rows):,} labeled positions -> {SLICE_PATH} "
          f"[{_slice_key()}]")
    return len(rows)


# --------------------------------------------------------------------------- #
# Phase 4: pointers + corpora + training
# --------------------------------------------------------------------------- #
def _seed_pointers() -> None:
    src = checkpoints.load_pointer(RESUME_FROM)
    if not src:
        raise SystemExit(f"Resume source pointer {RESUME_FROM!r} not found.")
    checkpoints.require_state_checkpoint(src, RESUME_FROM)
    for _, prefix, _ in ARMS:
        name = prefix + "sft"
        existing = checkpoints.load_pointer(name)
        if existing:
            print(f"[4/5] {name} already seeded -> {existing}")
            continue
        checkpoints.save_pointer(name, src)
        print(f"[4/5] Seeded {name} from {RESUME_FROM}: {src}")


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
            f"(offset {GEN_OFFSET:,} + {TOTAL:,}); refusing to mine here -- "
            "check GENERAL_OFFSET_ROWS against the cache prior runs built."
        )
    return cache_path


def build_arm_corpora(slice_lines: list[str], terse: list[str],
                      cot: list[str]) -> dict[str, list[str]]:
    """Fixed-budget corpora. Both arms share the SAME terse prefix ordering,
    the SAME CoT rows, and the same shuffle seed; the onp arm swaps the last
    terse rows for the (possibly upweighted) on-policy slice."""
    up = slice_lines * UPWEIGHT
    n_cot = len(cot)
    assert len(up) + n_cot <= TOTAL // 2, "slice+cot exceed half the budget"
    corpora = {
        "ctl": terse[: TOTAL - n_cot] + cot,
        "onp": terse[: TOTAL - n_cot - len(up)] + up + cot,
    }
    for arm, lines in corpora.items():
        assert len(lines) == TOTAL, (arm, len(lines))
        random.Random(0).shuffle(lines)  # same seed: same schedule geometry
    return corpora


def _build_corpora(slice_rows: int) -> dict:
    campaign = _read_json(CAMPAIGN_PATH) or {}
    report = campaign.get("corpus_report")
    # The ledger, not this module's historical constant, decides where the
    # fresh terse tail starts: GENERAL_OFFSET_ROWS was correct the day it
    # was written and every later run moved the mark past it.
    global GEN_OFFSET
    GEN_OFFSET = consumption_ledger.campaign_offset(
        GEN_OFFSET, rows=TOTAL, label='onpolicy_sft_run',
        report=report, corpora=[path for _, _, path in ARMS])

    if (
        report
        and report.get("slice_rows") == slice_rows
        and all(os.path.exists(p) and _count_rows(p) == TOTAL for _, _, p in ARMS)
    ):
        print(f"[4/5] Corpora already built ({TOTAL:,} rows each); skipping.")
        return report

    with open(SLICE_PATH) as f:
        slice_lines = [ln.strip() for ln in f if ln.strip()]
    assert len(slice_lines) == slice_rows, (len(slice_lines), slice_rows)
    cap = int(TOTAL * MAX_SLICE_FRAC) // UPWEIGHT
    trimmed = 0
    if len(slice_lines) > cap:
        trimmed = len(slice_lines) - cap
        slice_lines = slice_lines[:cap]
        print(f"  slice trimmed to the {MAX_SLICE_FRAC:.0%} budget cap: "
              f"{cap:,} rows ({trimmed:,} dropped, deterministic first-N).")

    n_cot = int(round(COT_FRACTION * TOTAL))
    cot_rows_avail = cot_blend.pull_cot_slice(COT_KEY, COT_SLICE_PATH)
    if cot_rows_avail < n_cot:
        raise SystemExit(
            f"CoT slice {COT_KEY} has {cot_rows_avail:,} rows < the "
            f"{n_cot:,} needed for the {COT_FRACTION:.0%} blend."
        )
    cot: list[str] = []
    with open(COT_SLICE_PATH) as f:
        for line in f:
            line = line.strip()
            if line:
                cot.append(line)
            if len(cot) >= n_cot:
                break

    up_rows = len(slice_lines) * UPWEIGHT
    print(f"[4/5] Building corpora: ctl = {TOTAL - n_cot:,} terse + {n_cot:,} "
          f"CoT; onp swaps the last {up_rows:,} terse rows "
          f"({up_rows / TOTAL * 100:.1f}%) for the on-policy slice "
          f"x{UPWEIGHT} ...")

    cache_path = _general_cache_path(GEN_OFFSET + TOTAL)
    resample = general._realistic_counters_enabled(None)
    terse: list[str] = []
    with open(cache_path) as f:
        i = 0
        for line in f:
            line = line.strip()
            if not line:
                continue
            if i >= GEN_OFFSET + TOTAL:
                break
            if i >= GEN_OFFSET:
                if resample:
                    obj = json.loads(line)
                    line = general.realistic_counter_example(
                        Example(**obj)).to_json()
                terse.append(line)
            i += 1
    if len(terse) < TOTAL:
        raise SystemExit(f"Terse tail came up short: {len(terse):,} < {TOTAL:,}.")

    corpora = build_arm_corpora(slice_lines, terse, cot)
    for arm, _, path in ARMS:
        lines = corpora[arm]
        tmp = path + ".tmp"
        with open(tmp, "w") as f:
            f.write("\n".join(lines) + "\n")
        os.replace(tmp, path)
        print(f"  arm {arm}: {len(lines):,} rows -> {path}")

    report = {
        "total_rows": TOTAL,
        "general_offset": GEN_OFFSET,
        "slice_key": _slice_key(),
        "slice_rows": slice_rows,
        "slice_rows_used": len(slice_lines),
        "slice_trimmed": trimmed,
        "upweight": UPWEIGHT,
        "onpolicy_fraction": round(up_rows / TOTAL, 4),
        "cot_key": COT_KEY,
        "cot_rows": n_cot,
        "cot_fraction": COT_FRACTION,
        "realistic_counters": resample,
        "steps_per_arm": (TOTAL + BATCH - 1) // BATCH,
        "disjointness": "terse = cache tail rows [offset, offset+total) of "
                        "the append-only dedup-by-FEN general cache, past "
                        "every prior lineage's rows; the on-policy slice was "
                        "FEN-key-deduped against cache rows [0, offset+total) "
                        "and the CoT slice (drop count in the slice meta); "
                        "the onp arm's terse+CoT rows are a prefix of ctl's",
    }
    _update_campaign(corpus_report=report)
    return report


def _train_arm(arm: str, prefix: str, corpus: str, steps: int,
               step_offset: int, total_steps: int, rs: RunStatus) -> dict:
    status_path = f"{ART}/onpolicy_{arm}_sft_status.json"
    status = _read_json(status_path)
    if status and status.get("done") and status.get("checkpoint_id"):
        print(f"[5/5] Arm {arm} already trained "
              f"(ckpt {status['checkpoint_id']}); skipping.")
        return status
    # Registry (git-tracked) is the durable record across workspace resets.
    for e in checkpoints.list_checkpoints():
        ms = (e.get("metrics") or {}).get("onpolicy_sft") or {}
        if ms.get("arm") == arm and e.get("sampler_path"):
            print(f"[5/5] Arm {arm} already trained per registry "
                  f"({e['id']}); skipping.")
            return {"done": True, "checkpoint_id": e["id"],
                    "sampler_path": e["sampler_path"]}
    print(f"[5/5] Training arm {arm} ({steps:,} steps, batch {BATCH}, "
          f"prefix {prefix}) ...")
    env = dict(os.environ)
    env.update({
        "CKPT_PREFIX":      prefix,
        "SFT_DATASET_PATH": corpus,
        "SFT_STATUS_PATH":  status_path,
        "SFT_MODES":        "terse,cot",
        "RUN_ID":           RUN_ID,
        "RUN_TOTAL_STEPS":  str(total_steps),
        "RUN_STEP_OFFSET":  str(step_offset),
        "RUN_FINISH":       "0",
        "SFT_RESUME":       "1",  # continue the seeded per-arm state pointer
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
    checkpoints.annotate_checkpoint(
        status["checkpoint_id"], metrics={"onpolicy_sft": {"arm": arm}})
    return status


# --------------------------------------------------------------------------- #
# Phase 5: wide bench + verdict (+ Elo ladder on a separated winner)
# --------------------------------------------------------------------------- #
def _run_wide_bench(ckpt_id: str, sampler_path: str, arm: str) -> dict | None:
    games = int(os.environ["WIDE_BENCH_GAMES"])
    entry = checkpoints.get_checkpoint(ckpt_id) or {}
    existing = (entry.get("metrics") or {}).get("wide_bench")
    if existing and existing.get("games", 0) >= games:
        print(f"  wide bench already annotated on {ckpt_id}; skipping.")
        return existing
    prior = ((_read_json(RESULTS_PATH) or {}).get("arms") or {}).get(arm) or {}
    if (
        prior.get("checkpoint_id") == ckpt_id
        and (prior.get("wide_bench") or {}).get("games", 0) >= games
    ):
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


def bench_deltas(ctl: dict, onp: dict) -> dict:
    def d(pol, key):
        f = (onp.get(pol) or {}).get(key)
        b = (ctl.get(pol) or {}).get(key)
        if f is None or b is None:
            return None
        return round(f - b, 4)

    return {
        pol: {k: d(pol, k) for k in
              ("completion_rate", "match_score", "blunder_rate",
               "severe_blunder_rate", "median_forfeit_ply")}
        for pol in ("greedy", "sampled")
    }


def verdict_from_deltas(deltas: dict, onpolicy_fraction: float
                        ) -> tuple[str, str, str | None]:
    """(verdict word, recommendation text, winner arm or None).

    Primary axis = game strength: match score (noise +/-{NOISE_MATCH}) and
    completion rate (noise +/-{NOISE_COMPLETION}) on both decoding policies.
    Blunder rates and forfeit ply are secondary/diagnostic."""
    wins, losses = [], []
    for pol in ("greedy", "sampled"):
        m = deltas[pol].get("match_score")
        c = deltas[pol].get("completion_rate")
        if m is not None:
            (wins if m >= NOISE_MATCH else losses if m <= -NOISE_MATCH
             else []).append(f"{pol} match {m:+.2f}")
        if c is not None:
            (wins if c >= NOISE_COMPLETION else losses if c <= -NOISE_COMPLETION
             else []).append(f"{pol} completion {c:+.2%}")
    frac_pct = onpolicy_fraction * 100
    if wins and not losses:
        return ("WIN",
                f"On-policy re-weighting moved game strength beyond noise "
                f"({'; '.join(wins)}) with no beyond-noise regression. "
                f"Recommended on-policy fraction: ~{frac_pct:.0f}% (as "
                f"tested); fold the slice into future production corpora.",
                "onp")
    if losses and not wins:
        return ("REGRESS",
                f"The on-policy slice hurt beyond noise ({'; '.join(losses)}). "
                f"Recommended on-policy fraction: 0% at this composition; do "
                f"not fold the slice in.",
                "ctl")
    if wins and losses:
        return ("MIXED",
                f"Beyond-noise movement in both directions (up: "
                f"{'; '.join(wins)}; down: {'; '.join(losses)}). No fraction "
                f"recommendation; a smaller slice fraction would need its own "
                f"A/B.",
                None)
    return ("NEUTRAL",
            f"No beyond-noise movement on match or completion under either "
            f"policy at a {frac_pct:.0f}% slice. Clean negative: on-policy "
            f"re-weighting does not move game strength at this fraction; "
            f"recommended on-policy fraction: 0% (not worth the harvest "
            f"cost).",
            None)


def _run_elo_ladder(ckpt_id: str) -> dict | None:
    """Full Elo ladder on the separated winner, inline (resumable: the
    ladder annotates the registry entry; an annotated entry short-circuits)."""
    entry = checkpoints.get_checkpoint(ckpt_id) or {}
    existing = (entry.get("metrics") or {}).get("elo_ladder")
    if existing:
        print(f"  Elo ladder already annotated on {ckpt_id}; skipping.")
        return existing
    env = dict(os.environ)
    env.pop("CKPT_PREFIX", None)
    env.update({
        "ELO_CHECKPOINT_ID": ckpt_id,
        "ELO_GAMES": "50",
        "RUN_ID": f"elo_{ckpt_id}",
    })
    proc = subprocess.run(
        [sys.executable, "-u", "-m", "chess_trainer.elo_ladder"], env=env
    )
    if proc.returncode != 0:
        # Non-fatal: the verdict stands on the wide bench; record and move on.
        print(f"  Elo ladder for {ckpt_id} exited with {proc.returncode}; "
              "re-run via the Elo Ladder workflow "
              f"(echo '{ckpt_id}' > {ART}/.arm-elo-ladder).", file=sys.stderr)
        return None
    entry = checkpoints.get_checkpoint(ckpt_id) or {}
    return (entry.get("metrics") or {}).get("elo_ladder")


def _write_verdict(report: dict, extract_meta: dict, arms_out: dict,
                   verdict: str, rec: str, deltas: dict,
                   elo: dict | None, winner: str | None) -> None:
    games = int(os.environ["WIDE_BENCH_GAMES"])
    wc, wo = arms_out["ctl"]["wide_bench"], arms_out["onp"]["wide_bench"]

    def _g(w, pol, key):
        return ((w or {}).get(pol) or {}).get(key)

    def row(name, pol, key, pct=True):
        b, f = _g(wc, pol, key), _g(wo, pol, key)
        dl = (deltas.get(pol) or {}).get(key)
        fmt = (lambda v: f"{v*100:.1f}%" if v is not None else "--") if pct \
            else (lambda v: f"{v:.3f}" if v is not None else "--")
        if dl is None:
            dcell = "--"
        elif pct:
            dcell = f"{'+' if dl > 0 else ''}{dl*100:.1f}pp"
        else:
            dcell = f"{'+' if dl > 0 else ''}{dl:.3f}"
        return f"| {name} | {fmt(b)} | {fmt(f)} | {dcell} |"

    counts = extract_meta["source_counts"]
    lines = [
        "# On-policy SFT A/B verdict (task #375)",
        "",
        "**Question:** does re-weighting the SFT distribution toward the "
        "positions the engine actually reaches (its own games) move game "
        "strength at a fixed data budget?",
        "",
        f"- Parent: `{RESUME_FROM}` (`{WARM_ID}`, the shipped default); "
        f"per-arm budget {report['total_rows']:,} rows, 1 epoch, rank "
        f"{os.environ['LORA_RANK']}, batch {BATCH}, same shuffle seed, "
        f"standard {report['cot_fraction']:.0%} CoT blend "
        f"(`{report['cot_key']}`) in BOTH arms.",
        f"- On-policy slice: `{report['slice_key']}` -- "
        f"{report['slice_rows_used']:,} unique positions from the engine's "
        f"own games ({counts['selfplay']:,} raw self-play positions under "
        f"the shipped always-score policy with opening variance, "
        f"{counts['lichess']:,} from real Lichess bot games), Stockfish-best "
        f"labels at teacher depth {CONFIG.teacher_depth} with fresh-game "
        f"engine resets; {extract_meta['trained_overlap_dropped']:,} "
        f"positions dropped as overlapping already-trained corpus rows "
        f"(disjointness proof).",
        f"- Arm ctl (`{arms_out['ctl']['checkpoint_id']}`): terse cache tail "
        f"[{report['general_offset']:,}, +{report['total_rows']:,}) + CoT.",
        f"- Arm onp (`{arms_out['onp']['checkpoint_id']}`): same rows with "
        f"the LAST {report['slice_rows_used'] * report['upweight']:,} terse "
        f"rows swapped for the slice x{report['upweight']} "
        f"({report['onpolicy_fraction']*100:.1f}% of the diet).",
        f"- Gate: {games}+{games}-game wide bench each, blunder grading on.",
        "",
        f"## Verdict: **{verdict}**",
        "",
        rec,
        "",
        "| metric | ctl | onp | delta |",
        "|---|---:|---:|---:|",
        row("greedy completion", "greedy", "completion_rate"),
        row("greedy match score", "greedy", "match_score", pct=False),
        row("greedy blunder rate", "greedy", "blunder_rate"),
        row("greedy severe rate", "greedy", "severe_blunder_rate"),
        row("greedy median forfeit ply", "greedy", "median_forfeit_ply",
            pct=False),
        row("sampled completion", "sampled", "completion_rate"),
        row("sampled match score", "sampled", "match_score", pct=False),
        row("sampled blunder rate", "sampled", "blunder_rate"),
        row("sampled severe rate", "sampled", "severe_blunder_rate"),
        row("sampled median forfeit ply", "sampled", "median_forfeit_ply",
            pct=False),
        "",
        f"Decision rule: game strength primary -- match score (noise "
        f"+/-{NOISE_MATCH}) and completion rate (noise "
        f"+/-{NOISE_COMPLETION*100:.0f}pp) on either policy; WIN needs a "
        "beyond-noise gain with no beyond-noise loss. Blunder rates and "
        "forfeit ply are diagnostic.",
        "",
        "**Survival confound note** (development-eval-confound): per-move "
        "rates (blunder rate, and any per-move tallies) are conditioned on "
        "how LONG each arm survives -- an arm that lives deeper into games "
        "faces harder positions, inflating its per-move rates. Completion "
        "rate + forfeit ply carry the cross-arm strength signal; per-move "
        "deltas are read only alongside them.",
        "",
        "Scope guard: labels are always Stockfish's best move (never our "
        "played move), and the slice is every-position re-weighting -- NOT "
        "the falsified mistake-targeted composition "
        "(MISTAKE_SCALE_VERDICT.md).",
    ]
    if elo:
        lines += ["", f"## Elo ladder ({winner} arm winner)", "",
                  f"```json\n{json.dumps(elo, indent=2)[:2000]}\n```"]
    elif winner:
        lines += ["", f"(Bench separated; Elo ladder for the {winner} arm "
                  "was skipped or failed -- see campaign doc.)"]
    else:
        lines += ["", "(Bench did not separate beyond noise; no Elo ladder "
                  "run -- both arms sit inside each other's error bars.)"]
    lines += ["", "(Auto-generated at campaign completion.)"]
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
    print(f"ON-POLICY SFT A/B  budget={TOTAL:,}/arm  games={GAMES}  "
          f"upweight=x{UPWEIGHT}  (parent {RESUME_FROM})  "
          f"rank={cfg.lora_rank} batch={cfg.sft_batch_size} "
          f"lr={cfg.sft_learning_rate}")
    print("=" * 70)
    _update_campaign(state="in_progress")

    steps_per_arm = (TOTAL + BATCH - 1) // BATCH
    total_steps = steps_per_arm * len(ARMS)
    rs = RunStatus(RUN_ID, kind="sft", phase="harvest",
                   total_steps=total_steps,
                   bench_every=int(os.environ["SFT_BENCH_EVERY"]))
    try:
        _harvest_selfplay(cfg, rs)
        _harvest_lichess(rs)
        extract_meta = _extract_positions(rs)
        slice_rows = _label_and_register(extract_meta, rs)
        _update_campaign(slice_rows=slice_rows, slice_key=_slice_key())
        _seed_pointers()
        rs.update(phase="corpora", force=True)
        report = _build_corpora(slice_rows)

        arms_out: dict[str, dict] = {}
        for idx, (arm, prefix, corpus) in enumerate(ARMS):
            status = _train_arm(arm, prefix, corpus, steps_per_arm,
                                idx * steps_per_arm, total_steps, rs)
            arms_out[arm] = {"checkpoint_id": status["checkpoint_id"],
                             "sampler_path": status["sampler_path"]}

        rs.update(phase="wide_bench", force=True)
        for arm in arms_out:
            print(f"[5/5] Wide bench arm {arm} "
                  f"({arms_out[arm]['checkpoint_id']}) ...")
            wb = _run_wide_bench(arms_out[arm]["checkpoint_id"],
                                 arms_out[arm]["sampler_path"], arm)
            if not wb:
                raise SystemExit(f"arm {arm} wide bench missing after run.")
            arms_out[arm]["wide_bench"] = wb

        deltas = bench_deltas(arms_out["ctl"]["wide_bench"],
                              arms_out["onp"]["wide_bench"])
        verdict, rec, winner = verdict_from_deltas(
            deltas, report["onpolicy_fraction"])

        elo = None
        if winner and not SKIP_ELO:
            rs.update(phase="elo_ladder", force=True)
            win_ckpt = arms_out[winner]["checkpoint_id"]
            print(f"[5/5] Bench separated -- Elo ladder on the {winner} arm "
                  f"({win_ckpt}) ...")
            elo = _run_elo_ladder(win_ckpt)

        _write_verdict(report, extract_meta, arms_out, verdict, rec,
                       deltas, elo, winner)

        for arm in arms_out:
            checkpoints.annotate_checkpoint(
                arms_out[arm]["checkpoint_id"],
                metrics={"onpolicy_sft": {
                    "arm": arm, "verdict": verdict,
                    "slice_key": report["slice_key"],
                    "slice_rows": report["slice_rows_used"],
                    "onpolicy_fraction": report["onpolicy_fraction"],
                    "total_rows": report["total_rows"],
                }})

        results = {
            "corpus_report": report,
            "harvest": extract_meta,
            "arms": arms_out,
            "deltas": deltas,
            "verdict": verdict,
            "recommendation": rec,
            "winner": winner,
            "elo_ladder": elo,
            "verdict_path": VERDICT_PATH,
        }
        _write_json(RESULTS_PATH, results)
        _update_campaign(state="done", verdict=verdict)
        rs.finish(note=f"{verdict}: {rec[:180]}")
        print(f"\nONPOLICY_SFT_COMPLETE  verdict: {verdict}\n"
              f"  results -> {RESULTS_PATH}")
    except BaseException as e:
        rs.fail(error=f"{type(e).__name__}: {e}")
        raise


if __name__ == "__main__":
    main()
