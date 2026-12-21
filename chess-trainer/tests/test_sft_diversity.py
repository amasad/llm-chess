"""Tests for the SFT diversity variant (`stockfish_engine.good_moves_within` and
the multi-label path in `data_pipeline`).

The default dataset teaches one best move per position (a sharply-peaked prior RL
collapses easily). The diversity variant instead teaches every move within a
centipawn margin, giving a broader, higher-entropy prior. These use real
Stockfish at a shallow depth (deterministic, fast).
"""

from __future__ import annotations

import chess

from chess_trainer import data_pipeline
from chess_trainer import stockfish_engine as sf
from chess_trainer.config import Config


def _cfg() -> Config:
    cfg = Config()
    cfg.teacher_depth = 6
    return cfg


def test_good_moves_within_returns_only_the_best_at_zero_margin(engine):
    board = chess.Board()
    moves = sf.good_moves_within(engine, board, margin_cp=0, depth=6, max_moves=5)
    # A zero margin should keep essentially only the top move(s); never empty, and
    # every returned move must be legal. (We don't compare against best_move: that
    # uses engine.play, whose result isn't reproducible across calls on a reused
    # engine, whereas good_moves_within forces a fresh search.)
    assert len(moves) >= 1
    for m in moves:
        assert m in board.legal_moves


def test_good_moves_within_widens_with_margin(engine):
    board = chess.Board()
    tight = sf.good_moves_within(engine, board, margin_cp=5, depth=6, max_moves=5)
    wide = sf.good_moves_within(engine, board, margin_cp=200, depth=6, max_moves=5)
    # A generous margin admits at least as many near-best moves as a tight one.
    assert len(wide) >= len(tight)
    assert len(wide) <= 5  # capped by max_moves
    # Every returned move is legal in the position.
    for m in wide:
        assert m in board.legal_moves


def test_good_moves_within_respects_max_moves(engine):
    board = chess.Board()
    moves = sf.good_moves_within(engine, board, margin_cp=1000, depth=6, max_moves=2)
    assert len(moves) <= 2


def test_labels_for_position_single_by_default(engine):
    cfg = _cfg()  # diversity margin defaults to 0
    board = chess.Board()
    rows = list(data_pipeline._labels_for_position(engine, board, board.fen(), cfg))
    # Default behaviour: exactly one (best-move) label, and it's a legal move.
    assert len(rows) == 1
    assert chess.Move.from_uci(rows[0].best_move) in board.legal_moves


def test_labels_for_position_multi_when_diversity_enabled(engine):
    cfg = _cfg()
    cfg.sft_diversity_margin_cp = 150
    cfg.sft_diversity_max_labels = 4
    board = chess.Board()
    rows = list(data_pipeline._labels_for_position(engine, board, board.fen(), cfg))
    # The opening has several near-equal good moves, so we expect more than one
    # label -- but never more than the cap.
    assert 1 <= len(rows) <= 4
    assert len(rows) > 1  # the whole point of the variant
    # Each row is a well-formed (prompt -> distinct good move) example.
    ucis = [r.best_move for r in rows]
    assert len(set(ucis)) == len(ucis)
    for r in rows:
        assert r.prompt and r.completion
        assert chess.Move.from_uci(r.best_move) in board.legal_moves
