"""Zero-inference checks for the disarmed native ceiling protocol."""
import hashlib
import json
from pathlib import Path

import chess


ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / "docs/research/chess_native_reference"
CEILING = DOCS / "ceiling"


def read(name):
    return json.loads((CEILING / name).read_text())


def replay(root, history, fen):
    board = chess.Board(root)
    assert board.is_valid()
    for uci in history:
        move = chess.Move.from_uci(uci)
        assert move in board.legal_moves
        board.push(move)
        assert board.is_valid()
    assert board.fen() == fen
    assert not board.is_game_over(claim_draw=False)
    return board


def test_frozen_pins_and_disarmed_authority():
    for entry in read("pins.json")["files"]:
        assert hashlib.sha256((ROOT / entry["path"]).read_bytes()).hexdigest() == entry["sha256"]
    plan = read("plan.frozen.json")
    assert plan["runnable"] is False
    assert plan["authorization"]["current_all_in_paid_cap_usd"] == 0
    for key, value in plan["authorization"].items():
        if key.endswith("_authorized"):
            assert value is False
    for path, digest in plan["frozen_input_sha256"].items():
        assert hashlib.sha256((CEILING / path).read_bytes()).hexdigest() == digest
    assert plan["candidate"]["max_games"] == 32 * 2 * 8
    assert plan["calibration"]["total_games"] == (7 + 4) * 32 * 2


def test_opening_history_freshness_and_parity_fixture_coverage():
    inputs = read("openings.json")
    old = json.loads((DOCS / "suite_inputs.json").read_text())["screen_openings"]
    histories, fens = set(), set()
    for row in old:
        board = chess.Board()
        for uci in row["moves"]:
            board.push_uci(uci)
        histories.add(tuple(row["moves"]))
        fens.add(board.fen())
    rows = {}
    for partition in ("candidate", "calibration"):
        assert len(inputs[partition]) == 32
        for identifier, _, _, history, fen in inputs[partition]:
            replay(inputs["root_fen"], history, fen)
            assert tuple(history) not in histories and fen not in fens
            histories.add(tuple(history))
            fens.add(fen)
            rows[identifier] = (inputs["root_fen"], history, fen)
    fixtures = read("parity_fixtures.json")["fixtures"]
    assert len(fixtures) == 64
    turns = set()
    for fixture in fixtures:
        if len(fixture) == 2:
            board = replay(*rows[fixture[1].split(":")[1]])
            tags = []
        else:
            _, root, history, fen, tags = fixture
            board = replay(root, history, fen)
        turns.add(board.turn)
        moves = list(board.legal_moves)
        if "castling_available" in tags:
            assert any(board.is_castling(m) for m in moves)
        if "en_passant_available" in tags:
            assert any(board.is_en_passant(m) for m in moves)
        if any("promotion" in tag for tag in tags):
            assert any(m.promotion == chess.QUEEN for m in moves)
            assert any(m.promotion == chess.KNIGHT for m in moves)
        if "in_check" in tags:
            assert board.is_check()
        if "double_check" in tags:
            assert len(board.checkers()) >= 2
        if "checking_move_available" in tags:
            assert any(board.gives_check(m) for m in moves)
        if "claimable_threefold" in tags:
            assert board.can_claim_threefold_repetition()
        if "claimable_fifty_move" in tags:
            assert board.can_claim_fifty_moves()
    assert turns == {chess.WHITE, chess.BLACK}