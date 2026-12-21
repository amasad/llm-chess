"""The new web opponent must not change Qwen defaults or silently fall back."""
import asyncio
import hashlib
import json

import chess
import pytest

from chess_trainer.webapp import action_value


def test_move_preserves_history_and_input_board():
    board = chess.Board()
    board.push_uci("e2e4")
    seen = []
    client = action_value.ActionValueClient()

    def player(copy):
        seen.append([m.uci() for m in copy.move_stack])
        copy.push_uci("e7e5")
        return copy.pop()

    client._player = player
    assert client.move(board).uci() == "e7e5"
    assert seen == [["e2e4"]]
    assert len(board.move_stack) == 1


def test_illegal_move_fails():
    client = action_value.ActionValueClient()
    client._player = lambda board: chess.Move.from_uci("e7e5")
    with pytest.raises(RuntimeError, match="illegal"):
        client.move(chess.Board())


def test_checkpoint_restore_verifies_hash(tmp_path, monkeypatch):
    from chess_trainer import object_store
    payload = b"test checkpoint bytes"
    path = tmp_path / "model.npz"
    monkeypatch.setattr(action_value, "CHECKPOINT", path)
    monkeypatch.setattr(action_value, "SHA256", hashlib.sha256(payload).hexdigest())

    def download(key, target):
        from pathlib import Path
        Path(target).write_bytes(payload)
        return True

    monkeypatch.setattr(object_store, "download_file", download)
    assert action_value.ensure_checkpoint().read_bytes() == payload
    monkeypatch.setattr(action_value, "SHA256", "bad hash")
    with pytest.raises(RuntimeError, match="integrity"):
        action_value.ensure_checkpoint()
    assert not path.with_suffix(".download").exists()


def test_web_catalog_does_not_promote(monkeypatch):
    from chess_trainer.webapp import server
    monkeypatch.setattr(server, "_current_default_id", lambda: "qwen-parent")
    monkeypatch.setattr(server.checkpoints, "list_checkpoints", lambda **kw: [])
    result = server.list_checkpoints()
    assert result["default"] == "qwen-parent"
    entry = result["checkpoints"][0]
    assert entry["id"] == "av_main"
    assert entry["served"]
    assert not entry["isDefault"]
    assert not entry["explainCapable"]


def test_explicit_av_uses_only_local_model(monkeypatch):
    from chess_trainer.webapp import server
    monkeypatch.setattr(action_value.CLIENT, "move", lambda b: chess.Move.from_uci("e2e4"))
    monkeypatch.setattr(server, "_get_engine_client", lambda *a: pytest.fail("remote client used"))
    result = server._engine_move(chess.Board(), "av_main")
    assert result[:3] == (chess.Move.from_uci("e2e4"), True, "av_main")


def test_stream_attributes_model_and_surfaces_failure(monkeypatch):
    from chess_trainer.webapp import server
    monkeypatch.setattr(action_value.CLIENT, "move", lambda b: chess.Move.from_uci("e2e4"))

    async def run():
        return [event async for event in server._stream_engine_move(chess.Board(), "black", "av_main")]

    events = asyncio.run(run())
    result = json.loads(next(e for e in events if '"done"' in e).removeprefix("data: "))
    assert result["state"]["engineCheckpoint"] == "av_main"
    assert not result["state"]["engineFallback"]

    def fail(board):
        raise RuntimeError("checkpoint unavailable")

    monkeypatch.setattr(action_value.CLIENT, "move", fail)
    events = asyncio.run(run())
    assert any('"error"' in e for e in events)
    assert not any('"done"' in e for e in events)
