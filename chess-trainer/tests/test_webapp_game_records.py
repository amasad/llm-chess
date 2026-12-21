"""Task #391: finished webapp games are persisted for future experiments.

Guarantees:
1. Rendering a finished game appends one ``game_finished`` row (UCI moves,
   result, engine color/outcome, checkpoint id, anonymous session id) via
   run_status.append_bench — the same append-only pattern as the Lichess bot.
2. The same finished game is never recorded twice (stateless server; the
   final position may be re-rendered).
3. Mid-game renders record nothing; recording failures never break the
   response; ENGINE_RECORD_GAMES=0 disables recording.
4. Session ids are sanitized to a short, token-shaped string (no PII smuggling).
"""

from __future__ import annotations

import chess
import pytest

from chess_trainer.webapp import server


def _fools_mate() -> chess.Board:
    board = chess.Board()
    for uci in ("f2f3", "e7e5", "g2g4", "d8h4"):
        board.push_uci(uci)
    return board


@pytest.fixture(autouse=True)
def _clean_state(monkeypatch):
    server._RECORDED_GAMES.clear()
    server._FALLBACK_CHAINS.clear()
    monkeypatch.setattr(server, "ENGINE_RECORD_GAMES", True)
    # The server re-resolves the default per use via checkpoints.get_default_id
    # -- ENGINE no longer caches a "default_id" to patch.
    monkeypatch.setattr(server.checkpoints, "get_default_id", lambda: "default-ckpt")
    yield
    server._RECORDED_GAMES.clear()
    server._FALLBACK_CHAINS.clear()


@pytest.fixture()
def recorded(monkeypatch):
    rows: list[tuple[str, dict]] = []

    def _fake_append(run, row, dir=None):
        rows.append((run, dict(row)))
        return row

    from chess_trainer import run_status

    monkeypatch.setattr(run_status, "append_bench", _fake_append)
    return rows


def test_finished_game_is_recorded(recorded):
    board = _fools_mate()
    server._render(
        board, "black", human_move="d8h4",
        record_checkpoint=None, record_session="abc-123",
    )
    assert len(recorded) == 1
    run, row = recorded[0]
    assert run == server.WEBAPP_GAMES_RUN_ID
    assert row["event"] == "game_finished"
    assert row["source"] == "webapp"
    assert row["moves"] == ["f2f3", "e7e5", "g2g4", "d8h4"]
    assert row["plies"] == 4
    assert row["result"] == "black"
    assert row["termination"] == "checkmate"
    # Human played black and won, so the engine was white and lost.
    assert row["our_color"] == "white"
    assert row["outcome"] == "loss"
    assert row["checkpoint"] == "default-ckpt"  # no explicit id -> pinned default
    assert row["session_id"] == "abc-123"


def test_explicit_checkpoint_and_engine_checkpoint_win_over_default(recorded):
    board = _fools_mate()
    server._render(board, "black", record_checkpoint="requested-ckpt")
    assert recorded[0][1]["checkpoint"] == "requested-ckpt"
    server._RECORDED_GAMES.clear()
    server._render(
        board, "black", engine_checkpoint="played-ckpt",
        record_checkpoint="requested-ckpt",
    )
    assert recorded[1][1]["checkpoint"] == "played-ckpt"


def test_same_game_recorded_once(recorded):
    board = _fools_mate()
    server._render(board, "black")
    server._render(board, "black")
    assert len(recorded) == 1


def test_midgame_render_records_nothing(recorded):
    board = chess.Board()
    board.push_uci("e2e4")
    server._render(board, "white", human_move="e2e4")
    assert recorded == []


def test_disabled_by_env(recorded, monkeypatch):
    monkeypatch.setattr(server, "ENGINE_RECORD_GAMES", False)
    server._render(_fools_mate(), "black")
    assert recorded == []


def test_recording_failure_never_breaks_render(monkeypatch):
    from chess_trainer import run_status

    def _boom(run, row, dir=None):
        raise RuntimeError("disk full")

    monkeypatch.setattr(run_status, "append_bench", _boom)
    state = server._render(_fools_mate(), "black")
    assert state["status"] == "checkmate"


def test_session_id_sanitized():
    assert server._clean_session_id(None) is None
    assert server._clean_session_id("  ") is None
    assert server._clean_session_id("ab c!<script>") == "abcscript"
    assert len(server._clean_session_id("x" * 200)) == 64


# --------------------------------------------------------------------------- #
# Fallback provenance (task #501)
# --------------------------------------------------------------------------- #
def test_fallback_plies_recorded_when_engine_ends_game(recorded):
    """Engine (black) replies twice; the mating reply was a fallback. The row
    carries fired/count/plies (0-based indices into ``moves``)."""
    board = chess.Board()
    board.push_uci("f2f3")
    board.push_uci("e7e5")
    server._render(
        board, "white", human_move="f2f3", engine_move="e7e5", engine_fallback=False
    )
    board.push_uci("g2g4")
    board.push_uci("d8h4")
    server._render(
        board, "white", human_move="g2g4", engine_move="d8h4", engine_fallback=True
    )

    assert len(recorded) == 1
    row = recorded[0][1]
    assert row["fallback_fired"] is True
    assert row["fallback_count"] == 1
    assert row["fallback_plies"] == [3]


def test_clean_game_records_explicit_zero_fires(recorded):
    """A game with no fallbacks still writes the fields (explicit zeros), so a
    clean row is distinguishable from an unknown one. The game here ends on
    the *human's* move (the chain entry sits one ply back)."""
    board = chess.Board()
    board.push_uci("f2f3")
    server._render(board, "black", engine_move="f2f3", engine_fallback=False)
    board.push_uci("e7e5")
    board.push_uci("g2g4")
    server._render(
        board, "black", human_move="e7e5", engine_move="g2g4", engine_fallback=False
    )
    board.push_uci("d8h4")
    server._render(board, "black", human_move="d8h4")  # human mates: game over

    assert len(recorded) == 1
    row = recorded[0][1]
    assert row["fallback_fired"] is False
    assert row["fallback_count"] == 0
    assert row["fallback_plies"] == []


def test_interrupted_chain_records_unknown(recorded):
    """A server restart mid-game loses the chain; the finished row must omit
    the fields (provenance unknown), never claim fallback-free."""
    from chess_trainer import game_records

    board = _fools_mate()
    # Only the final engine move is rendered on this process -- its two
    # predecessors were served before the "restart".
    server._render(
        board, "white", human_move="g2g4", engine_move="d8h4", engine_fallback=False
    )

    assert len(recorded) == 1
    row = recorded[0][1]
    assert "fallback_fired" not in row
    assert "fallback_count" not in row
    assert "fallback_plies" not in row
    assert game_records.fallback_info(row) is None


def test_pre_task_rows_read_as_unknown(recorded):
    """Rows recorded before provenance existed (no engine renders at all on
    this process) stay field-free -> ``fallback_info`` says unknown."""
    from chess_trainer import game_records

    server._render(_fools_mate(), "black", human_move="d8h4")
    row = recorded[0][1]
    assert game_records.fallback_info(row) is None
