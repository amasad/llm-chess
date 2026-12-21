"""Tests for the distilled-reasoning CoT SFT dataset (``cot_data_pipeline``).

The whole point of this dataset is to fix the base model's two failure modes:
**board-misreads** and **never emitting a move**. So these tests pin the two
properties that make a synthesized trace trustworthy:

* **Grounded** -- every square/piece/eval a trace names is read from the real
  board or Stockfish's real analysis, and the move it concludes with is exactly
  Stockfish's best move for that position.
* **Terminating & parseable** -- the completion always ends in a ``<move>uci</move>``
  tag that the SFT format and ``parse_cot_move`` round-trip cleanly.

Stockfish runs for real (local, shallow depth); Tinker is never called.
"""

from __future__ import annotations

import chess

from chess_trainer import chess_core, cot_data_pipeline as cdp
from chess_trainer import stockfish_engine as sf
from chess_trainer.config import Config


def _cfg() -> Config:
    cfg = Config()
    cfg.teacher_depth = 6
    return cfg


# --- completion format -------------------------------------------------------
def test_render_cot_completion_round_trips_through_parser():
    board = chess.Board()
    completion = chess_core.render_cot_completion("Some grounded reasoning here.", chess.Move.from_uci("e2e4"))
    assert completion.endswith("<move>e2e4</move>")
    parsed = chess_core.parse_cot_move(completion, board)
    assert parsed.legal and parsed.move == chess.Move.from_uci("e2e4")
    assert parsed.format_ok is True


def test_render_cot_completion_collapses_whitespace():
    # A trace that wandered onto multiple lines still trains as one clean block.
    completion = chess_core.render_cot_completion("line one\n\n   line two", chess.Move.from_uci("d2d4"))
    body = completion.split("\n<move>")[0]
    assert "\n" not in body and "  " not in body


# --- grounded descriptions ---------------------------------------------------
def test_describe_move_reads_real_piece_and_squares():
    board = chess.Board()
    phrase = cdp._describe_move(board, chess.Move.from_uci("g1f3"))
    assert "knight" in phrase and "g1" in phrase and "f3" in phrase


def test_describe_move_names_the_captured_piece():
    # 1.e4 d5 2.exd5 -- the capture must name the pawn it takes on d5.
    board = chess.Board()
    board.push_uci("e2e4")
    board.push_uci("d7d5")
    phrase = cdp._describe_move(board, chess.Move.from_uci("e4d5"))
    assert "taking the pawn on d5" in phrase


def test_describe_eval_signs_from_side_to_move():
    white_edge = sf.ScoredMove(move=chess.Move.from_uci("e2e4"), cp=120, pv=[], mate=None)
    assert "White" in cdp._describe_eval(white_edge, chess.WHITE)
    # Same +120 cp but Black to move => it is Black who is better.
    assert "Black" in cdp._describe_eval(white_edge, chess.BLACK)
    mate = sf.ScoredMove(move=chess.Move.from_uci("e2e4"), cp=10000, pv=[], mate=3)
    assert "mate in 3" in cdp._describe_eval(mate, chess.WHITE)


def test_describe_pv_renders_legal_san_line():
    board = chess.Board()
    pv = [chess.Move.from_uci(u) for u in ("e2e4", "e7e5", "g1f3")]
    line = cdp._describe_pv(board, pv)
    assert line.split() == ["e4", "e5", "Nf3"]


# --- synthesis conclusion ----------------------------------------------------
def test_synthesize_concludes_with_stockfish_best_move(engine):
    board = chess.Board()
    scored = sf.top_moves_with_pv(engine, board, k=3, depth=6)
    import random

    reasoning, move = cdp.synthesize_reasoning(board, scored, random.Random(0))
    assert move == scored[0].move  # concludes with the engine's top move
    assert len(reasoning) > 20  # it actually reasoned, not an empty string


# --- end-to-end: a real generated example is grounded and parseable ----------
def test_generated_example_is_legal_grounded_and_terminating(engine):
    cfg = _cfg()
    scored = sf.top_moves_with_pv(engine, chess.Board(), k=3, depth=6)
    import random

    reasoning, move = cdp.synthesize_reasoning(chess.Board(), scored, random.Random(1))
    completion = chess_core.render_cot_completion(reasoning, move)
    # The concluded move is legal in the start position and recoverable via the tag.
    parsed = chess_core.parse_cot_move(completion, chess.Board())
    assert parsed.legal and parsed.format_ok and parsed.move == scored[0].move


def test_top_moves_with_pv_is_sorted_best_first(engine):
    board = chess.Board()
    scored = sf.top_moves_with_pv(engine, board, k=3, depth=8)
    assert len(scored) >= 2
    # MultiPV returns lines best-first; from the side-to-move view cp is non-increasing.
    assert scored[0].cp >= scored[1].cp
    assert all(sm.pv and sm.pv[0] == sm.move for sm in scored)
