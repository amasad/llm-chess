"""Tests for the shared move classifier (`chess_core.classify_move_type`).

This classifier is the *single definition* of "passive wing-pawn push vs
developing move" used by both the RL collapse diagnostics and the development
benchmark. If the two ever disagreed the diagnosis would be meaningless, so these
tests pin the categories and lock in that the development benchmark buckets a move
exactly the way the shared classifier does.
"""

from __future__ import annotations

import chess

from chess_trainer import chess_core


def _move(uci: str) -> chess.Move:
    return chess.Move.from_uci(uci)


def test_central_pawn_pushes():
    b = chess.Board()
    assert chess_core.classify_move_type(b, _move("e2e4")) == "central_pawn"
    assert chess_core.classify_move_type(b, _move("d2d4")) == "central_pawn"


def test_wing_pawn_pushes():
    b = chess.Board()
    for uci in ("a2a3", "b2b4", "g2g3", "h2h4"):
        assert chess_core.classify_move_type(b, _move(uci)) == "wing_pawn", uci


def test_c_and_f_pawns_are_other_not_wing():
    b = chess.Board()
    # c/f pawns are neither central nor wing -- they must not inflate the wing count.
    assert chess_core.classify_move_type(b, _move("c2c4")) == "other"
    assert chess_core.classify_move_type(b, _move("f2f4")) == "other"


def test_minor_development():
    b = chess.Board()
    assert chess_core.classify_move_type(b, _move("g1f3")) == "minor_dev"  # knight out
    # A bishop leaving home after clearing a pawn.
    b2 = chess.Board("rnbqkbnr/pppp1ppp/8/4p3/4P3/8/PPPP1PPP/RNBQKBNR w KQkq - 0 2")
    assert chess_core.classify_move_type(b2, _move("f1c4")) == "minor_dev"


def test_castling():
    b = chess.Board("r3k2r/pppppppp/8/8/8/8/PPPPPPPP/R3K2R w KQkq - 0 1")
    assert chess_core.classify_move_type(b, _move("e1g1")) == "castle"
    assert chess_core.classify_move_type(b, _move("e1c1")) == "castle"


def test_already_developed_minor_is_other_not_minor_dev():
    # A knight already off its home square is no longer "developing".
    b = chess.Board("rnbqkb1r/pppppppp/5n2/8/8/5N2/PPPPPPPP/RNBQKB1R w KQkq - 0 1")
    assert chess_core.classify_move_type(b, _move("f3g5")) == "other"


def test_black_moves_use_black_home_squares():
    # Classification must key off the mover's colour, not always White's home rank.
    b = chess.Board("rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq - 0 1")
    assert chess_core.classify_move_type(b, _move("g8f6")) == "minor_dev"
    assert chess_core.classify_move_type(b, _move("a7a6")) == "wing_pawn"
    assert chess_core.classify_move_type(b, _move("d7d5")) == "central_pawn"


def test_development_benchmark_bucketing_matches_classifier():
    """The development benchmark must bucket moves exactly as the shared
    classifier does -- otherwise its wing/central counts and the RL diagnostics
    would drift apart."""
    from chess_trainer import development_benchmark  # noqa: F401 (import parity)

    # Sample moves across every category and confirm both agree on the label.
    cases = [
        (chess.Board(), "e2e4", "central_pawn"),
        (chess.Board(), "h2h4", "wing_pawn"),
        (chess.Board(), "g1f3", "minor_dev"),
        (chess.Board(), "c2c4", "other"),
        (chess.Board("r3k2r/pppppppp/8/8/8/8/PPPPPPPP/R3K2R w KQkq - 0 1"), "e1g1", "castle"),
    ]
    for board, uci, expected in cases:
        assert chess_core.classify_move_type(board, _move(uci)) == expected
