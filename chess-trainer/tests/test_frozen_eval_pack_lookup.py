"""Pack label lookup must survive every spelling of a legal move.

The CoT-interface probe grades a move by looking its UCI up in the pack's
Stockfish-labelled move dict. The pack keys moves the way ``board.legal_moves``
renders them, but a model can legally write castling as king-takes-rook
("e1a1"), which python-chess accepts and echoes back verbatim -- that mismatch
used to abort a whole campaign's probe with a KeyError.
"""

from __future__ import annotations

import math

import chess

from chess_trainer import cot_guard, frozen_eval

CASTLE_FEN = "r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1"


def _pack_row(moves: dict[str, int]) -> dict:
    return {"fen": CASTLE_FEN, "stratum": "test", "moves": moves,
            "mate_moves": []}


def _sample_fn(move_text: str):
    def sample(prompts, n, temperature):
        return [[f"The rook is on a1. <move>{move_text}</move>"] * n
                for _ in prompts]
    return sample


def test_king_takes_rook_castling_is_scored_not_crashed():
    pack = [_pack_row({"e1c1": 50, "e1g1": 10, "h1h8": -20})]

    metrics = frozen_eval.evaluate_pack(_sample_fn("e1a1"), pack, sampled_n=1)

    assert metrics["greedy_legal_rate"] == 1.0
    # e1a1 canonicalises to e1c1, which is the pack's best move -> zero regret.
    assert metrics["per_position"][0]["regret_cp"] == 0
    assert metrics["best_move_rate"] == 1.0
    assert metrics["mean_regret_cp"] == 0


def test_legal_but_unlabelled_move_is_recorded_without_a_regret():
    # h1g1 is legal on the board but absent from this (partial) label set.
    pack = [_pack_row({"e1c1": 50, "e1g1": 10})]

    metrics = frozen_eval.evaluate_pack(_sample_fn("h1g1"), pack, sampled_n=1)

    assert metrics["greedy_legal_rate"] == 1.0
    row = metrics["per_position"][0]
    assert row["legal"] is True and row["regret_cp"] is None
    assert math.isnan(metrics["mean_regret_cp"])


def test_paired_quality_skips_positions_without_a_regret():
    base = {"per_position": [
        {"legal": True, "regret_cp": None, "grounded_ok": 0, "grounded_total": 0},
        {"legal": True, "regret_cp": 40, "grounded_ok": 0, "grounded_total": 0},
    ]}
    child = {"per_position": [
        {"legal": True, "regret_cp": 10, "grounded_ok": 0, "grounded_total": 0},
        {"legal": True, "regret_cp": 60, "grounded_ok": 0, "grounded_total": 0},
    ]}

    paired = cot_guard._paired_quality(base, child)

    assert paired["n"] == 1
    assert paired["regret_worse"] == 20.0


def test_board_uci_matches_pack_key_spelling():
    board = chess.Board(CASTLE_FEN)
    assert board.uci(chess.Move.from_uci("e1a1")) == "e1c1"
    assert "e1c1" in [m.uci() for m in board.legal_moves]
