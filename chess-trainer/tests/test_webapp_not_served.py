"""Task: the app must not offer opponents whose serving backend is gone.

Fireworks serving was retired (deployments deleted), so registry entries with
fireworks:// sampler paths cannot answer. Guarantees:

1. /engine/checkpoints marks such entries ``served: false`` (the UI hides
   them from the opponent picker).
2. Explicitly requesting one fails fast with a clear
   ``checkpoint_not_served`` 503 — not the long "engine waking" timeout.
3. The explain auto-pick skips unserved mix checkpoints.
"""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from chess_trainer import checkpoints
from chess_trainer.webapp import server


FW_ENTRY = {
    "id": "fw_dead-00000001",
    "label": "Retired Fireworks checkpoint",
    "stage": "mixf_fw",
    "sampler_path": "fireworks://accounts/acct/models/ft-dead#accounts/acct/deployments/gone",
    "created": "2026-07-01T00:00:00+00:00",
    "metrics": {},
}
TK_ENTRY = {
    "id": "tk_live-00000001",
    "label": "Live Tinker checkpoint",
    "stage": "sft",
    "sampler_path": "tinker://abc:train:0/sampler_weights/x",
    "created": "2026-07-02T00:00:00+00:00",
    "metrics": {},
}


@pytest.fixture()
def registry(monkeypatch):
    entries = [FW_ENTRY, TK_ENTRY]
    monkeypatch.setattr(
        checkpoints, "list_checkpoints", lambda include_archived=False: entries
    )
    monkeypatch.setattr(
        checkpoints,
        "get_checkpoint",
        lambda cid: next((e for e in entries if e["id"] == cid), None),
    )
    # The server re-resolves the default per use via checkpoints.get_default_id
    # -- ENGINE no longer caches a "default_id" to patch.
    monkeypatch.setattr(checkpoints, "get_default_id", lambda: TK_ENTRY["id"])
    monkeypatch.setitem(server.ENGINE, "clients", {})
    return entries


def test_checkpoint_list_marks_unserved(registry):
    client = TestClient(server.app)
    resp = client.get("/engine/checkpoints")
    assert resp.status_code == 200
    by_id = {c["id"]: c for c in resp.json()["checkpoints"]}
    assert by_id[FW_ENTRY["id"]]["served"] is False
    assert by_id[TK_ENTRY["id"]]["served"] is True


def test_explicit_unserved_checkpoint_fails_fast(registry):
    with pytest.raises(server.CheckpointNotServedError):
        server._get_engine_client(FW_ENTRY["id"])


def test_move_endpoint_returns_not_served_503(registry):
    client = TestClient(server.app)
    resp = client.post(
        "/engine/new", json={"humanColor": "black", "checkpointId": FW_ENTRY["id"]}
    )
    assert resp.status_code == 503
    detail = resp.json()["detail"]
    assert detail["code"] == "checkpoint_not_served"
    assert "not currently served" in detail["message"]


def test_unserved_default_degrades_to_none(registry, monkeypatch):
    monkeypatch.setattr(checkpoints, "get_default_id", lambda: FW_ENTRY["id"])
    assert server._get_engine_client(None) is None
    assert "not currently served" in server.ENGINE.get("error", "")


def test_explain_autopick_skips_unserved_mix(registry, monkeypatch):
    monkeypatch.setattr(server, "EXPLAIN_CHECKPOINT_ID", "")
    # FW_ENTRY is the only mix*-stage entry, but it's unserved -> no pick.
    assert server._explain_checkpoint_id() is None


def test_fireworks_serving_override(registry, monkeypatch):
    monkeypatch.setattr(server, "FIREWORKS_SERVING", True)
    assert server._entry_served(FW_ENTRY) is True
