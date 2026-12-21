"""Task #501, end to end: force a fallback in a test game on both recording
surfaces and confirm the *persisted* rows carry the provenance markers; then
confirm a normal game records explicit zero fires.

Webapp surface: real HTTP requests through ``/engine/move`` into the real
bench jsonl (isolated per test by conftest). The forced-fallback game runs the
genuine no-checkpoint fallback branch of ``_engine_move`` -- not a stubbed
flag -- so the whole chain (fallback fires -> response flag -> provenance
chain -> recorded row) is exercised as one path.

Lichess surface: the bridge's own note/record path (``_note_move_provenance``
-> ``_record_result``), including the restart-mid-game "unknown" contract and
the routing of finished games through ``game_records.record``.
"""

from __future__ import annotations

import chess
import pytest
from fastapi.testclient import TestClient

from chess_trainer import game_records
from chess_trainer import lichess_bot
from chess_trainer import run_status
from chess_trainer.webapp import server


@pytest.fixture(autouse=True)
def _clean_server_state(monkeypatch):
    server._RECORDED_GAMES.clear()
    server._FALLBACK_CHAINS.clear()
    monkeypatch.setattr(server, "ENGINE_RECORD_GAMES", True)
    yield
    server._RECORDED_GAMES.clear()
    server._FALLBACK_CHAINS.clear()


def _webapp_rows():
    return [
        r
        for r in run_status.load_bench(server.WEBAPP_GAMES_RUN_ID)
        if r.get("event") == "game_finished"
    ]


# --------------------------------------------------------------------------- #
# Webapp surface
# --------------------------------------------------------------------------- #
def test_webapp_forced_fallback_marks_persisted_row(monkeypatch):
    """No checkpoint loaded -> every engine reply is the real random-legal
    fallback; the persisted row must say so, ply by ply."""
    monkeypatch.setattr(server, "_get_engine_client", lambda cid=None: None)
    replies = iter(["e7e5", "d8h4"])
    monkeypatch.setattr(
        server.random, "choice", lambda seq: chess.Move.from_uci(next(replies))
    )

    client = TestClient(server.app)
    r1 = client.post(
        "/engine/move",
        json={"history": [], "from": "f2", "to": "f3",
              "humanColor": "white", "sessionId": "e2e-fallback"},
    )
    assert r1.status_code == 200
    assert r1.json()["engineFallback"] is True  # player-visible signal

    r2 = client.post(
        "/engine/move",
        json={"history": ["f2f3", "e7e5"], "from": "g2", "to": "g4",
              "humanColor": "white", "sessionId": "e2e-fallback"},
    )
    assert r2.status_code == 200
    body = r2.json()
    assert body["status"] == "checkmate"
    assert body["engineFallback"] is True

    rows = _webapp_rows()
    assert len(rows) == 1
    row = rows[0]
    # ...and now the *record* carries what only the browser used to see.
    assert row["fallback_fired"] is True
    assert row["fallback_count"] == 2
    assert row["fallback_plies"] == [1, 3]
    assert row["session_id"] == "e2e-fallback"
    assert game_records.fallback_info(row) == {
        "fired": True, "count": 2, "plies": [1, 3],
    }


def test_webapp_clean_game_records_zero_fires(monkeypatch):
    """A normal (model-decided) game persists explicit zeros, not absence."""
    replies = iter(["e7e6", "d8h4"])

    def scripted_engine_move(board, checkpoint_id=None):
        return chess.Move.from_uci(next(replies)), True, "test-ckpt", None, False

    monkeypatch.setattr(server, "_engine_move", scripted_engine_move)

    client = TestClient(server.app)
    r1 = client.post(
        "/engine/move",
        json={"history": [], "from": "f2", "to": "f4",
              "humanColor": "white", "sessionId": "e2e-clean"},
    )
    assert r1.status_code == 200
    assert r1.json()["engineFallback"] is False

    r2 = client.post(
        "/engine/move",
        json={"history": ["f2f4", "e7e6"], "from": "g2", "to": "g4",
              "humanColor": "white", "sessionId": "e2e-clean"},
    )
    assert r2.status_code == 200
    assert r2.json()["status"] == "checkmate"

    rows = _webapp_rows()
    assert len(rows) == 1
    row = rows[0]
    assert row["fallback_fired"] is False
    assert row["fallback_count"] == 0
    assert row["fallback_plies"] == []
    assert row["checkpoint"] == "test-ckpt"
    assert game_records.fallback_info(row) == {
        "fired": False, "count": 0, "plies": [],
    }


# --------------------------------------------------------------------------- #
# Lichess surface
# --------------------------------------------------------------------------- #
def _mated_board() -> chess.Board:
    board = chess.Board()
    for u in ("f2f3", "e7e5", "g2g4", "d8h4"):
        board.push_uci(u)
    return board


def test_bot_records_fallback_provenance(monkeypatch):
    """A tracked game routes through game_records.record with the full move
    list, the surface tag, and per-ply fallback provenance."""
    bot = lichess_bot.LichessBot()
    captured: dict = {}
    monkeypatch.setattr(
        lichess_bot.game_records,
        "record",
        lambda run, row: captured.update(run=run, row=dict(row)) or dict(row),
    )

    board = chess.Board()
    board.push_uci("f2f3")  # opponent
    bot._note_move_provenance("g1", 1, False, board, chess.BLACK)  # our e7e5: fallback
    board.push_uci("e7e5")
    board.push_uci("g2g4")  # opponent
    bot._note_move_provenance("g1", 3, True, board, chess.BLACK)   # our d8h4: model
    board.push_uci("d8h4")

    bot._record_result(
        "g1", {"status": "mate", "winner": "black"}, chess.BLACK,
        "opp", True, "blitz", board, [], False,
    )

    assert captured["run"] == lichess_bot.RUN_ID
    row = captured["row"]
    assert row["source"] == "lichess"
    assert row["outcome"] == "win"
    assert row["moves"] == ["f2f3", "e7e5", "g2g4", "d8h4"]
    assert row["fallback_fired"] is True
    assert row["fallback_count"] == 1
    assert row["fallback_plies"] == [1]
    assert game_records.fallback_info(row) == {
        "fired": True, "count": 1, "plies": [1],
    }
    # consumed: a later game reusing the id starts a fresh chain
    assert "g1" not in bot.fallbacks


def test_bot_restart_midgame_records_unknown(monkeypatch):
    """First tracked move arrives with OUR earlier moves already on the board
    (bridge restarted mid-game): the finished row must omit the fields."""
    bot = lichess_bot.LichessBot()
    captured: dict = {}
    monkeypatch.setattr(
        lichess_bot.game_records,
        "record",
        lambda run, row: captured.update(row=dict(row)) or dict(row),
    )

    board = chess.Board()
    for u in ("f2f3", "e7e5", "g2g4"):  # e7e5 was ours, played pre-restart
        board.push_uci(u)
    bot._note_move_provenance("g2", 3, True, board, chess.BLACK)
    board.push_uci("d8h4")

    bot._record_result(
        "g2", {"status": "mate", "winner": "black"}, chess.BLACK,
        "opp", False, "blitz", board, [], False,
    )
    row = captured["row"]
    assert "fallback_fired" not in row
    assert "fallback_count" not in row
    assert "fallback_plies" not in row
    assert game_records.fallback_info(row) is None


def test_bot_restart_just_before_end_records_unknown(monkeypatch):
    """No chain entry at all, but we did move in the game: unknown, not clean."""
    bot = lichess_bot.LichessBot()
    captured: dict = {}
    monkeypatch.setattr(
        lichess_bot.game_records,
        "record",
        lambda run, row: captured.update(row=dict(row)) or dict(row),
    )
    bot._record_result(
        "g3", {"status": "mate", "winner": "black"}, chess.BLACK,
        "opp", False, "blitz", _mated_board(), [], False,
    )
    assert game_records.fallback_info(captured["row"]) is None


def test_bot_never_moved_abort_is_known_clean_and_bench_appended():
    """A game we never moved in is trivially fallback-free (explicit zeros),
    and the unpatched path still lands in the bench jsonl every existing
    reader consumes -- record() only *adds* the mirror."""
    bot = lichess_bot.LichessBot()
    bot._record_result(
        "g4", {"status": "aborted", "winner": None}, chess.WHITE,
        "opp", False, "blitz", chess.Board(), [], False,
    )

    rows = [
        r
        for r in run_status.load_bench(lichess_bot.RUN_ID)
        if r.get("event") == "game_finished"
    ]
    assert len(rows) == 1
    row = rows[0]
    assert row["outcome"] == "abort"
    assert row["moves"] == []
    assert row["fallback_fired"] is False
    assert row["fallback_count"] == 0
    assert row["fallback_plies"] == []
    assert game_records.fallback_info(row) == {
        "fired": False, "count": 0, "plies": [],
    }
