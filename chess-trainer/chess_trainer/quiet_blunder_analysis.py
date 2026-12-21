"""
quiet_blunder_analysis -- characterize the behind+quiet blunders the
trade-down probe exposed (task: quiet-move collapses in losing positions).

The trade-down probe (docs/research/TRADE_DOWN_VERDICT.md) cleared
trading-while-behind but showed the real leak while >=2 pawns down vs 1500:
QUIET moves (n=312, median 25cp, mean 568cp -- mate-score blowups). This is a
pure local Stockfish re-analysis of the already-logged games in
``artifacts/runs/trade_down_games.jsonl`` -- no resampling.

For every model quiet move played while behind whose cp-loss is >= the blunder
threshold (default 300cp, same bar as the bench blunder metric), classify:

* ``allowed_mate``     -- after the played move the opponent has a forced mate,
                          while Stockfish's best move did not lose to a forced
                          mate. Sub-flag ``mate_threat_preexisting``: the mate
                          threat was already on the board (a null move also
                          loses to forced mate), i.e. a *missed defense*,
                          rather than a self-created mate net.
* ``hung_piece``       -- no mate, but Stockfish's best reply to the played
                          move is a capture of a minor piece or better (the
                          move left material en prise / undefended).
* ``wing_shuffle``     -- no mate/hang, and the played move is a quiet wing
                          pawn push (a/b/g/h files) -- the known passive
                          collapse signature.
* ``other``            -- everything else (mis-evaluations, wrong plans).

Context recorded per blunder: whether the position was already lost even with
best play (best cp <= -500), the ply number, and the game key -- so "the model
blundered in a dead position" is separable from "the model threw a savable one".

Run (from workspace root)::

    PYTHONPATH=chess-trainer python -m chess_trainer.quiet_blunder_analysis

Env:
  QB_DEPTH          Stockfish depth (default 14, matching the probe)
  QB_BEHIND_PAWNS   behind threshold in pawns (default 2)
  QB_BLUNDER_CP     blunder threshold in cp (default 300)
  QB_RUNGS          comma list of rungs to include (default: 1500)

Output: docs/research/quiet_blunder_breakdown.json
        (verdict doc QUIET_BLUNDER_VERDICT.md is written by hand from it)
"""

from __future__ import annotations

import json
import os
import statistics
import time

import chess

from chess_trainer import stockfish_engine as sf
from chess_trainer.trade_down_probe import (
    GAMES_LOG, PIECE_PAWNS, _read_jsonl, material_balance,
)

OUT_PATH = os.path.join(
    "chess-trainer", "docs", "research", "quiet_blunder_breakdown.json")

MATE_ISH = 9_000  # cp above this magnitude means a forced mate line


def _classify(engine, board: chess.Board, move: chess.Move,
              best, depth: int) -> dict:
    """Classify one behind+quiet blunder. ``best`` is the pre-move top line."""
    after = board.copy(stack=False)
    after.push(move)

    reply = None
    if not after.is_game_over():
        top = sf.top_moves_with_pv(engine, after, k=1, depth=depth)
        reply = top[0] if top else None

    # Opponent (side to move in `after`) has a forced mate after our move?
    played_allows_mate = (
        after.is_checkmate()
        or (reply is not None and reply.mate is not None and reply.mate > 0))
    # Best move did NOT lose to forced mate (its eval isn't -mate for us).
    best_avoided_mate = best.cp > -MATE_ISH

    detail: dict = {}
    if played_allows_mate and best_avoided_mate:
        pattern = "allowed_mate"
        if reply is not None and reply.mate is not None:
            detail["mate_in"] = reply.mate
        # Was the mate threat already on the board (missed defense) or did
        # the move itself walk into a new mate net? Probe with a null move.
        pre = board.copy(stack=False)
        if not pre.is_check():
            pre.push(chess.Move.null())
            null_top = sf.top_moves_with_pv(engine, pre, k=1, depth=depth)
            detail["mate_threat_preexisting"] = bool(
                null_top and null_top[0].mate is not None
                and null_top[0].mate > 0)
        else:
            detail["mate_threat_preexisting"] = None  # in check; null illegal
    elif (reply is not None and after.is_capture(reply.move)
          and not after.is_en_passant(reply.move)
          and PIECE_PAWNS.get(
              after.piece_type_at(reply.move.to_square) or 0, 0) >= 3):
        pattern = "hung_piece"
        detail["hung_piece_value"] = PIECE_PAWNS[
            after.piece_type_at(reply.move.to_square)]
    else:
        piece = board.piece_type_at(move.from_square)
        wing = chess.square_file(move.from_square) in (0, 1, 6, 7)
        if piece == chess.PAWN and wing:
            pattern = "wing_shuffle"
        else:
            pattern = "other"
            detail["piece"] = chess.piece_name(piece) if piece else None
    return {"pattern": pattern, **detail}


def main() -> None:
    depth = int(os.environ.get("QB_DEPTH", "14"))
    behind_pawns = int(os.environ.get("QB_BEHIND_PAWNS", "2"))
    blunder_cp = int(os.environ.get("QB_BLUNDER_CP", "300"))
    rungs = {r.strip() for r in
             os.environ.get("QB_RUNGS", "1500").split(",") if r.strip()}

    games = [g for g in _read_jsonl(GAMES_LOG) if g.get("rung") in rungs]
    if not games:
        raise SystemExit(f"no games for rungs {sorted(rungs)} in {GAMES_LOG}")
    print(f"{len(games)} games, rungs={sorted(rungs)}, depth={depth}, "
          f"behind>={behind_pawns}p, blunder>={blunder_cp}cp")

    blunders: list[dict] = []
    quiet_behind = 0
    t0 = time.time()
    with sf.open_engine() as engine:
        for g in games:
            for ply_i, p in enumerate(g["plies"]):
                if not p["model"]:
                    continue
                board = chess.Board(p["fen"])
                move = chess.Move.from_uci(p["uci"])
                if material_balance(board) > -behind_pawns:
                    continue
                if board.is_capture(move):
                    continue
                quiet_behind += 1
                top = sf.top_moves_with_pv(engine, board, k=1, depth=depth)
                if not top:
                    continue
                best = top[0]
                after = board.copy(stack=False)
                after.push(move)
                played_cp = -sf.evaluate_cp(engine, after, depth=depth)
                cp_loss = max(0, best.cp - played_cp)
                if cp_loss < blunder_cp:
                    continue
                rec = {
                    "game": g["key"], "ply": ply_i, "fen": p["fen"],
                    "uci": p["uci"], "cp_loss": cp_loss,
                    "best_uci": best.move.uci(), "best_cp": best.cp,
                    "already_lost": best.cp <= -500,
                    **_classify(engine, board, move, best, depth),
                }
                blunders.append(rec)
                print(f"  blunder {rec['pattern']:14s} loss={cp_loss:>5} "
                      f"{g['key']} ply {ply_i} {p['uci']} "
                      f"(best {rec['best_uci']}, best_cp {best.cp})",
                      flush=True)

    by_pattern: dict[str, list[dict]] = {}
    for b in blunders:
        by_pattern.setdefault(b["pattern"], []).append(b)

    def _summ(rows: list[dict]) -> dict:
        return {
            "n": len(rows),
            "median_cp_loss": statistics.median(
                [r["cp_loss"] for r in rows]) if rows else None,
            "already_lost": sum(r["already_lost"] for r in rows),
            "savable": sum(not r["already_lost"] for r in rows),
        }

    results = {
        "generated": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "depth": depth, "behind_pawns": behind_pawns,
        "blunder_cp": blunder_cp, "rungs": sorted(rungs),
        "games": len(games),
        "quiet_behind_plies": quiet_behind,
        "blunders": len(blunders),
        "by_pattern": {k: _summ(v) for k, v in sorted(by_pattern.items())},
        "mate_threat_preexisting": sum(
            1 for b in blunders if b.get("mate_threat_preexisting")),
        "details": blunders,
    }
    os.makedirs(os.path.dirname(OUT_PATH), exist_ok=True)
    tmp = OUT_PATH + ".tmp"
    with open(tmp, "w") as f:
        json.dump(results, f, indent=2, allow_nan=False)
    os.replace(tmp, OUT_PATH)
    print(f"\n{len(blunders)} blunders / {quiet_behind} behind+quiet plies "
          f"in {time.time() - t0:.0f}s -> {OUT_PATH}")
    print(json.dumps({k: v for k, v in results.items() if k != "details"},
                     indent=2))


if __name__ == "__main__":
    main()
