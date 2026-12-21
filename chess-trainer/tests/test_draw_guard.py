"""Draw-avoidance guard (task #373): a deterministic winning engine must not
shuffle into a claimable draw.

Motivating example: Lichess game BggTxPFz -- our bot, up Q+R+N, drew by
threefold repetition on a Qf5+/Qc8+ shuffle. The guard re-ranks the
already-scored legal moves in the always-score picker: clearly-winning
positions exclude draw-claimable moves when a safe alternative exists.
"""

from __future__ import annotations

import chess
import pytest

from chess_trainer.evaluate import (
    _move_allows_mate,
    _move_gives_draw,
    draw_guard_enabled,
    draw_guard_keep,
    draw_guard_threshold,
    material_balance,
)

# The full UCI history of the drawn Lichess game, up to but not including the
# final repetition-claiming move 36.Qf5+ (c8f5).
_BGGTXPFZ_MOVES = (
    "d2d4 d7d5 c2c4 g8f6 c4d5 e7e6 d5e6 f8b4 b1c3 c8e6 e2e3 e8g8 g1f3 f6e4 "
    "c1d2 f7f5 f1e2 e4f2 e1f2 b4d6 f2g1 c7c6 h2h3 b8d7 e2c4 e6c4 e3e4 f5e4 "
    "c3e4 d8e7 e4d6 e7d6 d1c2 d6c5 d4c5 c4b5 a2a4 b5a6 c2c3 a8e8 a1e1 e8e1 "
    "d2e1 a6e2 g1h2 f8f4 h1f1 f4a4 f1f2 d7b8 f2e2 a4f4 e2e8 g8f7 c3e5 f7g6 "
    "e5f4 h7h5 e8e7 b8a6 f3h4 g6h7 f4f5 h7g8 f5c8 g8h7 c8f5 h7g8 f5c8 g8h7"
).split()


def _drawn_game_board() -> chess.Board:
    board = chess.Board()
    for uci in _BGGTXPFZ_MOVES:
        board.push_uci(uci)
    return board  # white to move; 36.Qf5+ (c8f5) claims threefold


def test_guard_excludes_the_actual_lichess_repetition_move():
    board = _drawn_game_board()
    assert material_balance(board) >= draw_guard_threshold()
    candidates = [m.uci() for m in board.legal_moves]
    assert _move_gives_draw(board, chess.Move.from_uci("c8f5"))
    keep = draw_guard_keep(board, candidates)
    assert keep is not None
    kept = [candidates[i] for i in keep]
    assert "c8f5" not in kept
    assert kept, "non-repeating alternatives must remain"


def test_guard_noop_when_every_move_draws():
    # 50-move clock at 99: every legal white move is a non-capture, so every
    # move lets black claim. The guard must step aside, not forfeit choice.
    board = chess.Board("7k/8/8/8/8/8/Q7/1K6 w - - 99 80")
    candidates = [m.uci() for m in board.legal_moves]
    assert all(_move_gives_draw(board, chess.Move.from_uci(u)) for u in candidates)
    assert draw_guard_keep(board, candidates) is None


def test_guard_keeps_draw_when_every_alternative_allows_mate():
    # Clock at 99 (quiet moves let black claim the 50-move draw). Among the
    # scored candidates, the only clock-resetting move (Qxb7) allows Rd1#.
    # The guard must prefer the claimable draw over a loss and step aside.
    board = chess.Board("3r3k/1p6/8/8/8/8/1Q3PPP/6K1 w - - 99 80")
    assert material_balance(board) >= draw_guard_threshold()
    qxb7 = chess.Move.from_uci("b2b7")
    assert not _move_gives_draw(board, qxb7)
    assert _move_allows_mate(board, qxb7)
    assert _move_gives_draw(board, chess.Move.from_uci("b2g7"))
    assert draw_guard_keep(board, ["b2g7", "b2b7"]) is None


def test_guard_keeps_only_safe_nondrawing_move():
    # Same position: g3 resets the clock (pawn move), gives the king luft,
    # and allows no mate -- the one safe non-drawing candidate among these.
    board = chess.Board("3r3k/1p6/8/8/8/8/1Q3PPP/6K1 w - - 99 80")
    candidates = ["b2g7", "b2b7", "g2g3"]
    assert not _move_allows_mate(board, chess.Move.from_uci("g2g3"))
    keep = draw_guard_keep(board, candidates)
    assert keep is not None
    assert [candidates[i] for i in keep] == ["g2g3"]


def test_guard_inactive_when_not_clearly_winning():
    # Equal material: never trade a legitimate draw resource away.
    board = chess.Board("3r3k/8/8/8/8/8/3R4/6K1 w - - 99 80")
    assert material_balance(board) < draw_guard_threshold()
    candidates = [m.uci() for m in board.legal_moves]
    assert draw_guard_keep(board, candidates) is None


def test_guard_env_toggle(monkeypatch):
    board = _drawn_game_board()
    candidates = [m.uci() for m in board.legal_moves]
    monkeypatch.setenv("ENGINE_DRAW_GUARD", "0")
    assert not draw_guard_enabled()
    assert draw_guard_keep(board, candidates) is None
    monkeypatch.delenv("ENGINE_DRAW_GUARD")
    assert draw_guard_enabled()
    assert draw_guard_keep(board, candidates) is not None


def test_material_balance_is_side_to_move_relative():
    board = chess.Board("3r3k/1p6/8/8/8/8/1Q3PPP/6K1 w - - 0 1")
    white_view = material_balance(board)
    board.turn = chess.BLACK
    assert material_balance(board) == pytest.approx(-white_view)
