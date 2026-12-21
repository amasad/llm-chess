"""
draw_audit -- did the adjudication fix stop thrown wins in live games?
======================================================================

Task #530 replaced ``board.outcome(claim_draw=True)`` with
:func:`chess_core.settled_outcome` in the webapp server and arena, because the
lookahead claim test was drawing games the engine was winning: the moment one
of the engine's legal moves *could* reach a third repetition, the game was
declared drawn -- before the draw-avoidance guard (which excludes exactly that
move) ever ran. Unit tests and replays proved the fix offline; this module is
the production check (task #543): replay every recorded live draw and classify
it, so "zero thrown wins by lookahead claim since the deploy" is a one-command
verification instead of a by-hand forensic session.

Usage::

    python -m chess_trainer.draw_audit [--run webapp_games] [--since ISO_TS]
                                       [--pull] [--json]

Classification of each draw record (replayed move by move from the start):

* ``lookahead_claim`` -- the recorded termination is a claimable draw
  (threefold / fifty-move) but the final position is NOT settled by
  :func:`chess_core.settled_outcome`. Only the old, buggy adjudication can end
  a game there. Sub-classified by whether the side to move was winning
  (``thrown_win_by_lookahead_claim`` -- the bug the fix targets) or not.
* ``settled_draw`` -- the draw actually happened on the board (3rd occurrence
  reached / clock at 100). Sub-classified by the position *before* the final
  move: if the mover was clearly winning (:func:`winning_for_side_to_move`)
  and :func:`draw_guard_keep` had non-drawing candidates to offer, the guard
  had a way out and the record needs a mechanism follow-up; if the mover was
  winning but the guard saw nothing to keep, every move drew (no thrown win);
  if the mover was not clearly winning, the one-ply winning test simply never
  fired -- the known material-test hole, not a fix regression.
* ``other_draw`` -- stalemate / insufficient material: not a repetition or
  clock claim, out of scope for the adjudication fix.

The verdict line at the end is the task #543 gate: FAIL iff any record at or
after ``--since`` is a ``thrown_win_by_lookahead_claim``.
"""

from __future__ import annotations

import argparse
import json
import sys

import chess

from chess_trainer import chess_core, run_status
from chess_trainer.evaluate import draw_guard_keep, winning_for_side_to_move

CLAIMABLE = {"threefold_repetition", "fifty_moves"}
DRAW_TERMINATIONS = CLAIMABLE | {"stalemate", "insufficient_material"}

# The class that must never appear in post-fix records.
THROWN = "thrown_win_by_lookahead_claim"


def classify_draw(row: dict) -> dict:
    """Replay one finished-game record and classify its draw (see module doc).

    Returns a dict with ``classification`` plus the evidence a reviewer needs:
    the mover (engine or human), the winning test's verdict and reason at the
    decisive position, and how many non-drawing alternatives the guard had.
    Raises ``ValueError`` on corrupt move lists -- a record we cannot replay
    must fail loud, not pass silently as "no thrown win".
    """
    termination = str(row.get("termination") or "")
    board = chess_core.board_from_uci_moves([str(m) for m in row.get("moves") or []])
    info: dict = {
        "ts": row.get("ts"),
        "checkpoint": row.get("checkpoint"),
        "termination": termination,
        "plies": len(board.move_stack),
        "our_color": row.get("our_color"),
    }

    if termination not in CLAIMABLE:
        info["classification"] = "other_draw"
        return info

    our_color = chess.WHITE if row.get("our_color") == "white" else chess.BLACK

    if chess_core.settled_outcome(board) is None:
        # Only the pre-fix lookahead claim can end a game here. The side to
        # move is the one the claim was made "for": the fix lets it keep
        # playing, so ask whether it was winning and had a way out.
        winning, reason = winning_for_side_to_move(board)
        legals = [m.uci() for m in board.legal_moves]
        kept = draw_guard_keep(board, legals)
        info.update(
            mover_is_engine=(board.turn == our_color),
            winning=winning,
            winning_reason=reason,
            non_drawing_moves=(len(kept) if kept is not None else 0),
            classification=(
                THROWN if winning and kept else "lookahead_claim_not_winning"
            ),
        )
        return info

    # The draw actually settled on the board: look at the position before the
    # final move -- the mover is the one who walked into the 3rd occurrence
    # (or ticked the clock to 100).
    last = board.pop()
    winning, reason = winning_for_side_to_move(board)
    legals = [m.uci() for m in board.legal_moves]
    kept = draw_guard_keep(board, legals)
    guard_excluded_it = kept is not None and last.uci() not in [
        legals[i] for i in kept
    ]
    info.update(
        mover_is_engine=(board.turn == our_color),
        final_move=last.uci(),
        winning=winning,
        winning_reason=reason,
        non_drawing_moves=(len(kept) if kept is not None else 0),
    )
    if not winning:
        # The one-ply winning test never fired -- the known material-test
        # hole (or a genuinely level position), not an adjudication bug.
        info["classification"] = "settled_draw_not_winning"
    elif kept is None:
        info["classification"] = "settled_draw_no_escape"
    elif guard_excluded_it:
        # The guard had this exact move excluded and it was played anyway --
        # a new mechanism worth its own investigation.
        info["classification"] = "settled_draw_guard_bypassed"
    else:
        info["classification"] = "settled_draw_guard_kept_it"
    return info


def audit(run: str = "webapp_games", since: str | None = None) -> dict:
    """Classify every draw record of ``run``; the task #543 verdict.

    ``since`` (ISO timestamp string, lexicographic compare -- the records all
    carry Z-suffixed UTC stamps) restricts the *gate* to records at or after
    the deploy; everything is still classified and reported so pre-fix rows
    serve as the positive control.
    """
    path = run_status.bench_log_path(run)
    rows = []
    with open(path) as fh:
        for line in fh:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    draws = [r for r in rows if str(r.get("result")) == "draw"]
    results = [classify_draw(r) for r in draws]
    gated = [
        r for r in results if since is None or str(r.get("ts") or "") >= since
    ]
    thrown = [r for r in gated if r["classification"] == THROWN]
    return {
        "run": run,
        "since": since,
        "games": len(rows),
        "draws": len(results),
        "records": results,
        "gated_draws": len(gated),
        "thrown_wins_by_lookahead_claim": len(thrown),
        "verdict": "FAIL" if thrown else "PASS",
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    ap.add_argument("--run", default="webapp_games")
    ap.add_argument("--since", default=None,
                    help="gate only records at/after this ISO timestamp")
    ap.add_argument("--pull", action="store_true",
                    help="merge mirrored production records first")
    ap.add_argument("--json", action="store_true", dest="as_json")
    args = ap.parse_args(argv)

    if args.pull:
        from chess_trainer import game_records

        summary = game_records.pull(args.run)
        print(f"pull: {summary['merged']} new row(s) from "
              f"{summary['objects']} mirrored object(s)")

    report = audit(args.run, since=args.since)
    if args.as_json:
        print(json.dumps(report, indent=2))
    else:
        for r in report["records"]:
            gated = args.since is None or str(r.get("ts") or "") >= args.since
            mover = ("engine" if r.get("mover_is_engine")
                     else "human" if "mover_is_engine" in r else "-")
            print(f"{r['ts']}  {r['termination']:<22} mover={mover:<6} "
                  f"winning={str(r.get('winning', '-')):<5} "
                  f"({r.get('winning_reason', '')}) "
                  f"escape_moves={r.get('non_drawing_moves', '-')} "
                  f"-> {r['classification']}{'' if gated else '  [pre-cutoff]'}")
        print(f"\n{report['games']} game(s), {report['draws']} draw(s), "
              f"{report['gated_draws']} in the gate window"
              f"{f' (since {args.since})' if args.since else ''}: "
              f"{report['thrown_wins_by_lookahead_claim']} thrown win(s) by "
              f"lookahead claim -> {report['verdict']}")
    return 0 if report["verdict"] == "PASS" else 1


if __name__ == "__main__":
    sys.exit(main())
