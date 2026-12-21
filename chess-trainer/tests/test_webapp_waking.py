"""Regression: the engine waking/timeout path must return the structured
``engine_waking`` 503, not crash with a NameError.

A prior commit deleted the ``_WAKING_MESSAGE`` constant while its five uses
stayed behind, so every timeout/waking handler raised ``NameError`` exactly in
the degraded scenario it exists to soften.
"""

from __future__ import annotations

import time

import chess
import pytest
from fastapi import HTTPException

from chess_trainer.webapp import server


def test_waking_message_defined():
    assert isinstance(server._WAKING_MESSAGE, str)
    assert "waking" in server._WAKING_MESSAGE.lower()


def test_move_timeout_raises_engine_waking_503(monkeypatch):
    monkeypatch.setattr(server, "ENGINE_MOVE_TIMEOUT", 0.05)
    monkeypatch.setattr(
        server, "_engine_move", lambda *a, **k: time.sleep(5)
    )
    with pytest.raises(HTTPException) as exc_info:
        server._engine_move_bounded(chess.Board())
    exc = exc_info.value
    assert exc.status_code == 503
    assert exc.detail["code"] == "engine_waking"
    assert exc.detail["message"] == server._WAKING_MESSAGE
