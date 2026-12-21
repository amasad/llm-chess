"""Would the draw guard have fired in the audited repetition draws? (task #542)

The Lichess audit (:mod:`chess_trainer.lichess_audit`) showed conversion from
+300cp is only ~47%, and its drawn games include repetition draws from
positions Stockfish scored clearly winning -- at roughly *level material*.
The draw guard's winning test was material-based (+4 pawns) plus a confine
term, so it never fired in any of them.

This command replays the audited drawn games (moves come from the audit's
per-game analysis cache; the Lichess export supplies which side we were) and
asks, at every ply where **our** move handed the opponent a claimable draw:

* what did Stockfish (the audit's cached depth-12 eval) say about the
  position, and
* would the winning test have fired **before** (pre-#542 flags) and **after**
  (current defaults)?

The headline table is the addressable set -- the plies where the eval still
said >= +300cp for us when we played the drawing move. Those are the wins the
guard could have kept; draws played from lost positions *saved* half points
and must stay untouched.

Run (writes ``docs/research/DRAW_GUARD_REPLAY.json``)::

    PYTHONPATH=chess-trainer python -m chess_trainer.draw_guard_replay

Read-only against Lichess (one export GET), no engine calls: every eval is
the audit cache's. It never plays and never changes how moves are chosen.
"""

from __future__ import annotations

import os
import sys

import chess

from chess_trainer import lichess_audit as la
from chess_trainer.evaluate import (
    GUARD_ARMS,
    _move_gives_draw,
    material_balance,
    winning_for_side_to_move,
)
from chess_trainer.pointer_file import read_json_lenient, write_json_atomic

SCHEMA = "draw-guard-replay/1"
# The audit's "winning" bar: the conversion metric and this replay must agree
# on what counts as a thrown-away win.
WINNING_CP = la.WINNING_CP

REPORT_PATH = os.environ.get(
    "DRAW_GUARD_REPLAY_REPORT",
    os.path.normpath(os.path.join(
        os.path.dirname(os.path.abspath(__file__)),
        "..", "docs", "research", "DRAW_GUARD_REPLAY.json")),
)


def _winning_under(arm: str, board: chess.Board) -> tuple[bool, str]:
    """The winning test under a named guard arm's pinned flags, restoring the
    caller's environment afterwards (this is a measurement, not a policy
    change)."""
    env = GUARD_ARMS[arm]
    saved = {k: os.environ.get(k) for k in env}
    os.environ.update(env)
    try:
        return winning_for_side_to_move(board)
    finally:
        for k, v in saved.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


def replay(report: dict | None = None, *, quiet: bool = False) -> dict:
    """Replay every audited drawn game; return the before/after record."""
    report = report or read_json_lenient(la._default_report_path())
    if not report or not report.get("draws"):
        raise SystemExit(
            "no audited draws found -- run `python -m chess_trainer.lichess_audit` first")
    username = report["username"]
    depth = report.get("depth", la.DEFAULT_DEPTH)

    games = la.fetch_games(username, max_games=la.DEFAULT_MAX_GAMES)
    parsed = {}
    for raw in games:
        g = la.parse_game(raw, username)
        if g:
            parsed[g["game_id"]] = g

    rows: list[dict] = []
    skipped: list[str] = []
    for d in report["draws"]:
        gid = d["game_id"]
        g = parsed.get(gid)
        cache = (la.load_analysis(gid, depth, len(g["moves"]))
                 if g else None)
        if g is None or cache is None:
            skipped.append(gid)  # rotated out of the export / cache mismatch
            continue
        our = chess.WHITE if g["our_color"] == "white" else chess.BLACK
        board = chess.Board()
        for i, uci in enumerate(g["moves"]):
            move = chess.Move.from_uci(uci)
            if board.turn == our and _move_gives_draw(board, move):
                before = _winning_under("guards", board)
                after = winning_for_side_to_move(board)  # current defaults
                rows.append({
                    "game_id": gid,
                    "url": d.get("url"),
                    "draw": d.get("draw"),
                    "ply": i,
                    "cp": cache[i].get("cp"),
                    "material": material_balance(board),
                    "fires_before": before[0],
                    "fires_after": after[0],
                    "reason_after": after[1],
                    "fen": board.fen(),
                })
            board.push(move)

    winning_rows = [r for r in rows
                    if r["cp"] is not None and r["cp"] >= WINNING_CP]
    losing_rows = [r for r in rows
                   if r["cp"] is not None and r["cp"] <= -WINNING_CP]
    out = {
        "schema": SCHEMA,
        "task": 542,
        "source_report": os.path.relpath(la._default_report_path()),
        "winning_cp": WINNING_CP,
        "drawing_plies": rows,
        "skipped_games": skipped,
        "summary": {
            # The target set: we were still >= +300cp when we played the
            # move that handed over a claimable draw.
            "winning_draw_plies": len(winning_rows),
            "winning_fired_before": sum(r["fires_before"] for r in winning_rows),
            "winning_fired_after": sum(r["fires_after"] for r in winning_rows),
            # The must-not-touch set: the draw rescued a lost position.
            "lost_draw_plies": len(losing_rows),
            "lost_fired_before": sum(r["fires_before"] for r in losing_rows),
            "lost_fired_after": sum(r["fires_after"] for r in losing_rows),
        },
    }
    if not quiet:
        s = out["summary"]
        print(f"[replay] {len(rows)} drawing plies across "
              f"{len({r['game_id'] for r in rows})} audited drawn games"
              + (f" ({len(skipped)} skipped: {', '.join(skipped)})" if skipped else ""))
        print(f"[replay] >= +{WINNING_CP}cp repetition draws: "
              f"guard fired {s['winning_fired_before']}/{s['winning_draw_plies']} before, "
              f"{s['winning_fired_after']}/{s['winning_draw_plies']} after")
        print(f"[replay] <= -{WINNING_CP}cp (draw saved us): "
              f"guard fired {s['lost_fired_before']}/{s['lost_draw_plies']} before, "
              f"{s['lost_fired_after']}/{s['lost_draw_plies']} after "
              "(must stay 0)")
        for r in rows:
            mark = ("WIN " if r in winning_rows
                    else "LOST" if r in losing_rows else "    ")
            print(f"  {mark} {r['game_id']} ply {r['ply']:3d} "
                  f"cp={r['cp']!s:>6} mat={r['material']:+.0f} "
                  f"before={'F' if r['fires_before'] else '.'} "
                  f"after={'F' if r['fires_after'] else '.'} "
                  f"{r['reason_after']}")
    return out


def main() -> None:
    out = replay()
    write_json_atomic(REPORT_PATH, out)
    print(f"[replay] wrote {os.path.relpath(REPORT_PATH)}")


if __name__ == "__main__":
    main()
