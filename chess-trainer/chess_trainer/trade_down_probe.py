"""
trade_down_probe -- does trading-while-behind actually cost strength?
=====================================================================

The shipped engine *looks* like it trades pieces eagerly even when it is down
material -- which objectively favors the side that is ahead. Per-move cp-loss
grading is nearly blind to this (an even trade costs only a few cp each), so no
existing bench or reward can see or discourage it. Before any training
intervention, this probe quantifies the bias (the anti-blunder curriculum lane
already proved that training against an unmeasured behavioral hunch fails).

Why fresh games instead of "replaying stored logs": no stored bench or
Elo-ladder artifact keeps per-move data -- ``*.bench.jsonl`` and the registry's
``elo_ladder`` blocks are aggregates only, and the bench game caches
(``campaign_resume``) store GameOutcome fields, not moves. So the probe plays
new games under the exact shipped policy (always-score argmax; the same
``constrained_terse_argmax`` the webapp and the Elo ladder play) and *logs every
ply* to ``artifacts/runs/trade_down_games.jsonl`` so the analysis -- and any
future re-analysis -- is a pure local Stockfish pass, never a resample.

Design:

* **Two opponent rungs**, weak (``sfmix-20``, the ladder's weakest calibrated
  rung) and calibrated 1500, so the "simplifying when down helps completion
  against weak opponents" counter-argument is answered with data, not vibes.
* **Per model ply** we record the FEN before the move and the move played.
  The analysis pass grades each model ply with Stockfish: material balance
  (mover's view), whether the played move initiates a capture, cp-loss vs the
  engine's best move, the win-prob delta of exactly that loss (lichess
  logistic), and whether Stockfish's own preferred move is a capture in the
  same position.
* **Aggregation** buckets plies by material state (behind >= 2 pawns / even /
  ahead) x capture/quiet, per rung and overall:
  - capture-initiation rate while behind vs Stockfish's preferred-capture rate
    in the *same* positions (is the eagerness real?),
  - mean/median cp-loss and win-prob loss of captures-while-behind vs quiet
    moves in the same state and vs captures when even/ahead (does it cost?).

Games phase is reboot-proof: each finished game is appended to the log; a
restart replays only the missing games. The analysis phase is cheap (local
Stockfish, ~2 analyses/ply) and reruns from the log every time.

Run (arm-file guarded workflow "Trade Down Probe")::

    echo '<checkpoint-id-or-blank-for-default>' > chess-trainer/artifacts/.arm-trade-down
    # then restart the workflow

Env:
  TRADE_CHECKPOINT_ID  registry id to probe (default: the pinned default)
  TRADE_GAMES          games per rung (default 16)
  TRADE_RUNGS          comma list: named weak rungs and/or UCI_Elo (default sfmix-20,1500)
  TRADE_DEPTH          Stockfish analysis depth for grading (default 14)
  TRADE_BEHIND_PAWNS   "materially behind" threshold in pawns (default 2)
  RUN_ID               run-status doc (default trade_down_<ckpt>)

Outputs:
  artifacts/runs/trade_down_games.jsonl        per-game move logs (append-only)
  docs/research/trade_down_results.json        aggregated metric
  docs/research/TRADE_DOWN_VERDICT.md          written by hand from the results
"""

from __future__ import annotations

import json
import math
import os
import random
import statistics
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field

import chess

from chess_trainer.config import CONFIG
from chess_trainer import checkpoints
from chess_trainer import stockfish_engine as sf
from chess_trainer.run_status import RunStatus

ART = os.path.join("chess-trainer", "artifacts")
GAMES_LOG = os.path.join(ART, "runs", "trade_down_games.jsonl")
RESULTS_PATH = os.path.join("chess-trainer", "docs", "research", "trade_down_results.json")

PIECE_PAWNS = {
    chess.PAWN: 1, chess.KNIGHT: 3, chess.BISHOP: 3,
    chess.ROOK: 5, chess.QUEEN: 9, chess.KING: 0,
}


# --------------------------------------------------------------------------- #
# Small helpers
# --------------------------------------------------------------------------- #
def material_balance(board: chess.Board) -> int:
    """Material balance in pawns from the *side-to-move's* view."""
    bal = 0
    for pt, val in PIECE_PAWNS.items():
        if not val:
            continue
        bal += val * (len(board.pieces(pt, board.turn))
                      - len(board.pieces(pt, not board.turn)))
    return bal


def win_prob(cp: int) -> float:
    """Lichess's logistic centipawn -> expected-score mapping (0..1)."""
    cp = max(-10_000, min(10_000, cp))
    return 0.5 + 0.5 * (2.0 / (1.0 + math.exp(-0.00368208 * cp)) - 1.0)


def _read_jsonl(path: str) -> list[dict]:
    out: list[dict] = []
    if not os.path.exists(path):
        return out
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                out.append(json.loads(line))
            except json.JSONDecodeError:
                # torn tail line from a reboot mid-append -- ignore it; the
                # replay logic will just replay that game.
                pass
    return out


def _append_jsonl(path: str, obj: dict) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "a") as f:
        f.write(json.dumps(obj) + "\n")
        f.flush()
        os.fsync(f.fileno())


# --------------------------------------------------------------------------- #
# Phase 1: play games under the shipped policy, logging every ply
# --------------------------------------------------------------------------- #
def _resolve() -> tuple[str, str]:
    """Resolve (sampler_path, checkpoint_id). Default: the pinned registry default."""
    ckpt_id = os.environ.get("TRADE_CHECKPOINT_ID", "").strip()
    if ckpt_id:
        entry = checkpoints.get_checkpoint(ckpt_id)
        if not entry:
            raise SystemExit(f"checkpoint id not found in registry: {ckpt_id}")
    else:
        entry = checkpoints.get_default_checkpoint()
        if not entry:
            raise SystemExit("registry has no pinned default checkpoint")
        ckpt_id = entry["id"]
    path = entry.get("sampler_path")
    if not path:
        raise SystemExit(f"registry entry {ckpt_id} has no sampler_path")
    return path, ckpt_id


def _make_opponent(engine: chess.engine.SimpleEngine, rung: str):
    """Opponent callable for a named weak rung or a UCI_Elo number."""
    from chess_trainer import elo_ladder

    if rung in elo_ladder.WEAK_RUNGS:
        return lambda board: elo_ladder.weak_move(engine, board, rung)
    return elo_ladder.elo_opponent(engine, int(rung))


def _game_key(ckpt: str, rung: str, index: int) -> str:
    return f"{ckpt}|{rung}|{index}"


def play_and_log_games(sampler_path: str, ckpt_id: str, rungs: list[str],
                       games_per_rung: int, rs: RunStatus) -> list[dict]:
    """Play any missing games under the shipped always-score policy; return
    all logged game records for (ckpt, rungs)."""
    from chess_trainer.evaluate import constrained_terse_argmax, ALWAYS_SCORE_POLICY_LABEL
    from chess_trainer.provider_io import make_service_client

    existing = {g["key"]: g for g in _read_jsonl(GAMES_LOG)
                if g.get("policy") == ALWAYS_SCORE_POLICY_LABEL}
    todo: list[tuple[str, int]] = []
    for rung in rungs:
        for i in range(games_per_rung):
            if _game_key(ckpt_id, rung, i) not in existing:
                todo.append((rung, i))
    print(f"[1/2] games: {len(existing)} logged, {len(todo)} to play "
          f"({games_per_rung}/rung x {rungs})")

    if todo:
        sc = make_service_client()
        client = sc.create_sampling_client(model_path=sampler_path)
        tokenizer = client.get_tokenizer()
        max_plies = CONFIG.completion_max_plies
        done = 0

        def play_one(rung: str, index: int) -> dict:
            model_is_white = index % 2 == 0
            board = chess.Board()
            plies: list[dict] = []
            with sf.open_engine() as opp_engine:
                opponent = _make_opponent(opp_engine, rung)
                while not board.is_game_over() and board.ply() < max_plies:
                    mover_is_model = (board.turn == chess.WHITE) == model_is_white
                    if mover_is_model:
                        move = constrained_terse_argmax(client, board, tokenizer=tokenizer)
                    else:
                        move = opponent(board)
                    plies.append({"fen": board.fen(), "uci": move.uci(),
                                  "model": mover_is_model})
                    board.push(move)
            outcome = board.outcome()
            model_color = chess.WHITE if model_is_white else chess.BLACK
            if outcome is None or outcome.winner is None:
                result = "draw"
            else:
                result = "win" if outcome.winner == model_color else "loss"
            return {
                "key": _game_key(ckpt_id, rung, index),
                "ckpt": ckpt_id, "rung": rung, "index": index,
                "policy": ALWAYS_SCORE_POLICY_LABEL,
                "model_is_white": model_is_white,
                "result": result, "plies": plies,
                "ts": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            }

        # Concurrency over games; each game's per-ply echo-scoring already
        # fans out inside constrained_terse_argmax.
        with ThreadPoolExecutor(max_workers=4) as ex:
            for rec in ex.map(lambda ri: play_one(*ri), todo):
                _append_jsonl(GAMES_LOG, rec)
                existing[rec["key"]] = rec
                done += 1
                rs.update(step=len(existing), metrics={"games_logged": len(existing)},
                          force=True)
                print(f"  game {rec['key']}: {rec['result']} "
                      f"({len(rec['plies'])} plies)", flush=True)

    return [existing[_game_key(ckpt_id, rung, i)]
            for rung in rungs for i in range(games_per_rung)
            if _game_key(ckpt_id, rung, i) in existing]


# --------------------------------------------------------------------------- #
# Phase 2: Stockfish-grade every logged model ply
# --------------------------------------------------------------------------- #
@dataclass
class Bucket:
    """One (material-state x move-kind) cell of the metric."""

    n: int = 0
    cp_losses: list[int] = field(default_factory=list)
    wp_losses: list[float] = field(default_factory=list)
    sf_prefers_capture: int = 0  # plies where SF's best move is itself a capture

    def add(self, cp_loss: int, wp_loss: float, best_is_capture: bool) -> None:
        self.n += 1
        self.cp_losses.append(cp_loss)
        self.wp_losses.append(wp_loss)
        if best_is_capture:
            self.sf_prefers_capture += 1

    def as_metrics(self) -> dict:
        if not self.n:
            return {"n": 0}
        return {
            "n": self.n,
            "mean_cp_loss": round(statistics.mean(self.cp_losses), 1),
            "median_cp_loss": statistics.median(self.cp_losses),
            "mean_winprob_loss": round(statistics.mean(self.wp_losses), 4),
            "sf_best_is_capture_rate": round(self.sf_prefers_capture / self.n, 4),
        }


def analyze_games(games: list[dict], depth: int, behind_pawns: int) -> dict:
    """Grade every model ply; aggregate per rung and overall."""

    def new_cells() -> dict:
        return {f"{state}_{kind}": Bucket()
                for state in ("behind", "even", "ahead")
                for kind in ("capture", "quiet")}

    per_rung: dict[str, dict] = {}
    overall = new_cells()
    total_plies = sum(sum(1 for p in g["plies"] if p["model"]) for g in games)
    graded = 0
    t0 = time.time()

    with sf.open_engine() as engine:
        for g in games:
            cells = per_rung.setdefault(g["rung"], new_cells())
            for p in g["plies"]:
                if not p["model"]:
                    continue
                board = chess.Board(p["fen"])
                move = chess.Move.from_uci(p["uci"])
                bal = material_balance(board)
                state = ("behind" if bal <= -behind_pawns
                         else "ahead" if bal >= behind_pawns else "even")
                kind = "capture" if board.is_capture(move) else "quiet"

                top = sf.top_moves_with_pv(engine, board, k=1, depth=depth)
                if not top:
                    continue
                best = top[0]
                best_is_capture = board.is_capture(best.move)
                after = board.copy(stack=False)
                after.push(move)
                played_cp = -sf.evaluate_cp(engine, after, depth=depth)
                cp_loss = max(0, best.cp - played_cp)
                wp_loss = max(0.0, win_prob(best.cp) - win_prob(played_cp))

                for c in (cells, overall):
                    c[f"{state}_{kind}"].add(cp_loss, wp_loss, best_is_capture)
                graded += 1
                if graded % 200 == 0:
                    rate = graded / (time.time() - t0)
                    print(f"  graded {graded}/{total_plies} plies "
                          f"({rate:.1f}/s)", flush=True)

    def summarize(cells: dict, games_subset: list[dict]) -> dict:
        behind_cap = cells["behind_capture"]
        behind_qt = cells["behind_quiet"]
        behind_n = behind_cap.n + behind_qt.n
        return {
            "games": len(games_subset),
            "results": {r: sum(1 for g in games_subset if g["result"] == r)
                        for r in ("win", "draw", "loss")},
            "behind_plies": behind_n,
            "capture_rate_while_behind": (
                round(behind_cap.n / behind_n, 4) if behind_n else None),
            "sf_capture_rate_same_positions": (
                round((behind_cap.sf_prefers_capture + behind_qt.sf_prefers_capture)
                      / behind_n, 4) if behind_n else None),
            "cells": {k: v.as_metrics() for k, v in cells.items()},
        }

    return {
        "depth": depth,
        "behind_threshold_pawns": behind_pawns,
        "total_model_plies_graded": graded,
        "overall": summarize(overall, games),
        "per_rung": {
            rung: summarize(cells, [g for g in games if g["rung"] == rung])
            for rung, cells in per_rung.items()
        },
    }


# --------------------------------------------------------------------------- #
def main() -> None:
    sampler_path, ckpt_id = _resolve()
    rungs = [r.strip() for r in
             os.environ.get("TRADE_RUNGS", "sfmix-20,1500").split(",") if r.strip()]
    games_per_rung = int(os.environ.get("TRADE_GAMES", "16"))
    depth = int(os.environ.get("TRADE_DEPTH", "14"))
    behind_pawns = int(os.environ.get("TRADE_BEHIND_PAWNS", "2"))
    run_id = os.environ.get("RUN_ID") or f"trade_down_{ckpt_id}"

    print(f"Trade-down probe: {ckpt_id} ({sampler_path})")
    print(f"  rungs={rungs} games/rung={games_per_rung} depth={depth} "
          f"behind>={behind_pawns}p")

    rs = RunStatus(run_id, kind="bench",
                   total_steps=len(rungs) * games_per_rung)
    try:
        games = play_and_log_games(sampler_path, ckpt_id, rungs,
                                   games_per_rung, rs)
        rs.update(phase="analysis", force=True)
        print(f"[2/2] Stockfish-grading {len(games)} games at depth {depth} ...")
        results = analyze_games(games, depth, behind_pawns)
        results["checkpoint_id"] = ckpt_id
        results["sampler_path"] = sampler_path
        results["games_per_rung"] = games_per_rung
        results["generated"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())

        os.makedirs(os.path.dirname(RESULTS_PATH), exist_ok=True)
        tmp = RESULTS_PATH + ".tmp"
        with open(tmp, "w") as f:
            json.dump(results, f, indent=2, allow_nan=False)
        os.replace(tmp, RESULTS_PATH)
        print(f"results written: {RESULTS_PATH}")
        print(json.dumps(results["overall"], indent=2))
        rs.finish(note=f"trade-down probe done: {results['total_model_plies_graded']} plies graded")
    except BaseException as e:
        rs.fail(str(e))
        raise


if __name__ == "__main__":
    main()
