"""Serving game-over adjudication (task #530): a winning engine must not be
drawn by a *hypothetical* claim.

The webapp used ``board.outcome(claim_draw=True)`` as its game-over test.
python-chess's claim test looks one move ahead: it reports a draw whenever
the side to move *could* reach a third repetition with some legal move.
Production game 2026-08-07 (recorded in webapp_games.bench.jsonl) was
declared drawn with the engine to move at **+14 material** even though the
position had only occurred twice and 41 of 42 legal moves did not repeat --
the draw-avoidance guard, which excludes exactly the repeating move, never
got to run.

``chess_core.settled_outcome`` adjudicates like Lichess instead: forced ends,
plus draws that have actually happened (3rd occurrence on the board, fifty
move clock actually reached).
"""

from __future__ import annotations

import chess

from chess_trainer import chess_core
from chess_trainer.evaluate import draw_guard_keep, winning_for_side_to_move

# Full UCI history of the production webapp game drawn on 2026-08-07T01:47:55Z
# (threefold_repetition at ply 31, engine=black at +14 material).
_PROD_GAME = (
    "b1c3 d7d5 c3d5 d8d5 c2c3 e7e5 d2d3 c7c5 c1g5 b8c6 g5d8 e8d8 a1c1 g8f6 "
    "d1a4 c8d7 a4h4 d5a2 h4f6 g7f6 h2h4 a2b2 c1d1 b2c3 d1d2 c3a1 d2d1 a1c3 "
    "d1d2 c3a1 d2d1"
).split()


def _prod_board() -> chess.Board:
    return chess_core.board_from_uci_moves(_PROD_GAME)


def test_lookahead_claim_is_not_game_over():
    """The exact production position: claim_draw=True says draw, we don't."""
    board = _prod_board()
    assert board.outcome(claim_draw=True) is not None  # the old, buggy test
    assert not board.is_repetition(3)                  # ...only occurred twice
    assert chess_core.settled_outcome(board) is None   # game continues


def test_guard_gets_to_steer_once_game_continues():
    """With the game alive, the draw guard excludes the one repeating move."""
    board = _prod_board()
    winning, reason = winning_for_side_to_move(board)
    assert winning and "material" in reason
    legals = [m.uci() for m in board.legal_moves]
    kept = draw_guard_keep(board, legals)
    assert kept is not None and len(kept) == len(legals) - 1
    assert "a1c3" not in [legals[i] for i in kept]  # the 3rd-repetition move


def test_actual_third_occurrence_is_a_draw():
    board = _prod_board()
    board.push_uci("a1c3")  # engine repeats: 3rd occurrence on the board
    out = chess_core.settled_outcome(board)
    assert out is not None
    assert out.termination == chess.Termination.THREEFOLD_REPETITION
    assert out.winner is None


def test_fifty_moves_actually_reached():
    board = chess.Board("8/8/4k3/8/8/4K3/4R3/8 w - - 99 80")
    assert chess_core.settled_outcome(board) is None  # clock at 99: not yet
    board.push_uci("e3d3")  # a quiet move takes the clock to 100
    out = chess_core.settled_outcome(board)
    assert out is not None
    assert out.termination == chess.Termination.FIFTY_MOVES


def test_forced_ends_still_reported():
    mate = chess.Board(
        "rnb1kbnr/pppp1ppp/8/4p3/6Pq/5P2/PPPPP2P/RNBQKBNR w KQkq - 1 3"
    )
    out = chess_core.settled_outcome(mate)
    assert out is not None and out.termination == chess.Termination.CHECKMATE
    assert out.winner == chess.BLACK

    stale = chess.Board("7k/5Q2/6K1/8/8/8/8/8 b - - 0 1")
    out = chess_core.settled_outcome(stale)
    assert out is not None and out.termination == chess.Termination.STALEMATE
