"""Contract tests for the ceiling instrument; no native model inference."""

import json

import chess
import numpy as np
import pytest

from chess_trainer import chess_native_ceiling_policy as ceiling


def test_frozen_fixture_resolution_and_history_coverage():
    fixtures = ceiling.load_fixtures()
    assert len(fixtures) == 64
    assert fixtures[0]["opening_reference"] == "openings:c01"
    assert fixtures[39]["opening_reference"] == "openings:k20"
    assert "opening_reference" not in fixtures[40]
    assert ceiling._fen(ceiling.replay_board(
        fixtures[42]["root_fen"], fixtures[42]["history_uci"],
        fixtures[42]["final_fen"],
    )) == fixtures[42]["final_fen"]
    assert ceiling.replay_board(
        fixtures[53]["root_fen"], fixtures[53]["history_uci"],
        fixtures[53]["final_fen"],
    ).can_claim_threefold_repetition()


def test_replay_rejects_illegal_and_wrong_final_fen():
    with pytest.raises(ValueError, match="illegal history"):
        ceiling.replay_board(chess.STARTING_FEN, ["e2e5"])
    with pytest.raises(ValueError, match="exact final FEN"):
        ceiling.replay_board(chess.STARTING_FEN, ["e2e4"], chess.STARTING_FEN)


def test_request_supports_standard_legacy_and_explicit_nonstandard_root():
    standard = chess.Board()
    standard.push_uci("e2e4")
    rebuilt = ceiling.reconstruct_request({
        "fen": standard.fen(en_passant="fen"), "uci_history": ["e2e4"],
    })
    assert rebuilt.root().fen() == chess.STARTING_FEN

    root = "4k3/3p4/8/4P3/8/8/8/4K3 b - - 0 1"
    board = chess.Board(root)
    board.push_uci("d7d5")
    rebuilt = ceiling.reconstruct_request({
        "root_fen": root, "uci_history": ["d7d5"],
        "fen": board.fen(en_passant="fen"),
    })
    assert rebuilt.has_legal_en_passant()
    with pytest.raises(ValueError, match="does not exactly match"):
        ceiling.reconstruct_request({
            "root_fen": root, "uci_history": ["d7d5"], "fen": root,
        })


def test_record_preserves_upstream_order_and_all_arrays():
    board = chess.Board()
    moves, _ = ceiling.reference.action_sequences(board)
    scores = ceiling.reference.ActionScores(
        moves=moves,
        log_probs=np.zeros((len(moves), 128)),
        values=np.arange(len(moves), dtype=float),
        selection_values=np.arange(len(moves), dtype=float),
        elapsed_seconds=0.25,
    )
    fixture = {
        "id": "x", "root_fen": chess.STARTING_FEN, "history_uci": [],
        "final_fen": chess.STARTING_FEN, "tags": [],
    }
    record = ceiling._record(fixture, scores)
    assert record["legal_moves_uci"] == [move.uci() for move in moves]
    assert record["upstream_action_ids"] == sorted(record["upstream_action_ids"])
    assert record["chosen_move"] == moves[-1].uci()
    assert len(record["log_probs"]) == len(moves)
    assert record["native_elapsed_seconds"] == .25


def test_atomic_json_round_trip(tmp_path):
    path = tmp_path / "nested" / "result.json"
    ceiling._atomic_json(path, {"ok": True, "rows": [1, 2]})
    assert json.loads(path.read_text()) == {"ok": True, "rows": [1, 2]}


def test_cli_requires_mode_specific_evidence():
    common = ["--source", "/missing/source", "--checkpoint", "/missing/checkpoint"]
    with pytest.raises(SystemExit):
        ceiling.main(["--mode", "gate", *common])
    with pytest.raises(SystemExit):
        ceiling.main(["--mode", "serve", *common])