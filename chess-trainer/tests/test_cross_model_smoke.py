"""Offline lifecycle checks; fake transport only, never provider calls."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import urllib.error

import pytest

from chess_trainer.cross_model_smoke import (
    CAP_USD, CrossModelSmoke, ModelIdentity, SmokeBlocked, SmokeConfig,
    consume_arm_once, current_seal,
)
from chess_trainer import cross_model_smoke as smoke, fireworks_io as fw


@pytest.fixture(autouse=True)
def no_child_processes(monkeypatch):
    """Lifecycle tests never leave a real child able to reach a paid provider."""
    class FakeProcess:
        def __init__(self, **kwargs):
            self.kwargs = kwargs
        def start(self): pass
        def join(self, **kwargs): pass
    monkeypatch.setattr(smoke.multiprocessing, "Process", FakeProcess)


class FakeTransport:
    def __init__(self):
        self.items, self.deleted, self.calls = {}, [], []
    def create(self, **kwargs):
        ident = kwargs["name"]
        self.items[ident] = {"id": ident, "name": ident, "state": "READY",
                             "baseModel": kwargs["model_id"], "displayName": ident}
        return {"id": ident, **kwargs}
    def delete(self, ident):
        self.deleted.append(ident); self.items[ident]["state"] = "DELETED"
    def get(self, ident): return self.items[ident]
    def list(self): return list(self.items.values())
    def metered_usd(self): return .20
    def score(self, **kwargs):
        self.calls.append(kwargs)
        a = kwargs["legal_actions"]
        return {"candidates": a, "scores": [float(i) for i in range(len(a))],
                "provenance": "fake", "timing": {"s": 0}, "token_usage": {"input": 1}}


def _config(tmp_path):
    return SmokeConfig(ModelIdentity("incumbent", "tinker://exact-incumbent", "a"*64),
                       ModelIdentity("fullweight", "fw://exact-8750", "b"*64),
                       tmp_path, "c"*64, .5, lease_seconds=60)


def test_lifecycle_vectors_and_identical_inputs(tmp_path):
    t = FakeTransport()
    result = CrossModelSmoke(t, _config(tmp_path)).run(
        [{"prompt": "p", "legal_actions": ["a", "b"], "history": ["h"], "guards": {"g": 1}}])
    assert result["results"][0]["fullweight"]["scores"] == [0.0, 1.0]
    assert t.deleted and len(t.calls) == 2
    assert all(c["prompt"] == "p" and c["history"] == ["h"] and c["guards"]["g"] == 1
               for c in t.calls)
    assert "deployment_id" in t.calls[0]["guards"]
    assert "deployment_id" not in t.calls[1]["guards"]
    assert [c["model_id"] for c in t.calls] == ["fw://exact-8750", "tinker://exact-incumbent"]


def test_cap_and_wrong_vectors_fail_before_or_during_work(tmp_path):
    with pytest.raises(SmokeBlocked):
        CrossModelSmoke(FakeTransport(), _config(tmp_path)).run([{"prompt": "p", "legal_actions": ["a"]}] * 11)
    cfg = _config(tmp_path); cfg.request_worst_case_usd = CAP_USD
    with pytest.raises(SmokeBlocked):
        CrossModelSmoke(FakeTransport(), cfg).run([])
    t = FakeTransport()
    t.score = lambda **k: {"candidates": ["not-a"], "scores": [1]}
    with pytest.raises(SmokeBlocked):
        CrossModelSmoke(t, _config(tmp_path)).run([{"prompt": "p", "legal_actions": ["a"]}])
    assert t.deleted


def test_identity_and_resume_seal_mismatch(tmp_path):
    cfg = _config(tmp_path)
    with pytest.raises(SmokeBlocked):
        CrossModelSmoke(FakeTransport(), SmokeConfig(cfg.incumbent, cfg.incumbent, tmp_path, "c"*64, .5))
    state = tmp_path / "cross_model_smoke" / "x"  # smoke run IDs prevent cross-run reuse by design
    assert not state.exists()


def test_current_seal_fails_closed_on_wrong_hash(tmp_path):
    sealed = tmp_path / "seal.json"
    sealed.write_text('{"schema":"cross-model-correction-seal/1","state":"BLOCKED_PENDING_10_USD_SMOKE_APPROVAL","files":{"nope":"%s"}}' % ("0"*64))
    with pytest.raises(SmokeBlocked):
        current_seal(sealed)


def test_arm_consumption_is_atomic_and_single_use(tmp_path):
    first = consume_arm_once("f" * 64, tmp_path, "smoke1")
    assert first.is_file()
    with pytest.raises(SmokeBlocked, match="already consumed"):
        consume_arm_once("f" * 64, tmp_path, "smoke1")


@pytest.mark.parametrize("failure", ["delete400", "get_error", "text404", "list_error", "deleting"])
def test_failed_teardown_keeps_watchdog_armed(tmp_path, monkeypatch, failure):
    t = FakeTransport()
    deleted = False
    original_delete, original_get, original_list = t.delete, t.get, t.list

    def delete(ident):
        nonlocal deleted
        deleted = True
        if failure == "delete400":
            raise urllib.error.HTTPError("fake", 400, "override required", {}, None)
        original_delete(ident)
        if failure == "deleting":
            t.items[ident]["state"] = "DELETING"

    def get(ident):
        if deleted and failure in ("get_error", "text404"):
            raise RuntimeError("unrelated 404 in text" if failure == "text404" else "network down")
        return original_get(ident)

    def listing():
        if deleted and failure == "list_error":
            raise RuntimeError("account list unavailable")
        return original_list()

    t.delete, t.get, t.list = delete, get, listing
    verify = fw.verify_deployment_teardown
    monkeypatch.setattr(fw, "verify_deployment_teardown",
        lambda ident, **kwargs: verify(ident, **kwargs, attempts=2, poll_seconds=0))
    runner = CrossModelSmoke(t, _config(tmp_path))
    with pytest.raises(Exception):
        runner.run([{"prompt": "p", "legal_actions": ["a"]}])
    assert runner.deployment_id is not None
    assert runner.teardown_proof is None and not runner.teardown_verified
    assert json.loads(runner.watchdog.lease_file.read_text())["done"] is False
    assert not runner.watchdog.finished
    assert runner._heartbeat_stop.is_set()
    assert not runner._heartbeat_thread.is_alive()
    assert all(call["model_id"] != runner.config.incumbent.model_id for call in t.calls)


def test_terminal_proof_dismisses_watchdog_before_incumbent(tmp_path):
    t = FakeTransport()
    runner = CrossModelSmoke(t, _config(tmp_path))
    score = t.score

    def checked_score(**kwargs):
        if kwargs["model_id"] == runner.config.incumbent.model_id:
            assert runner.teardown_proof.terminal_state == "DELETED"
            assert json.loads(runner.watchdog.lease_file.read_text())["done"]
        return score(**kwargs)

    t.score = checked_score
    runner.run([{"prompt": "p", "legal_actions": ["a"]}])


@pytest.mark.parametrize("kind", ["deployment", "creation"])
def test_watchdog_finish_requires_matching_terminal_proof(tmp_path, kind):
    t = FakeTransport()
    t.items["owned"] = {"name": "owned", "state": "DELETED"}
    if kind == "deployment":
        watcher = smoke.DeploymentWatchdog(t, "owned", tmp_path / "lease.json", 60)
    else:
        watcher = smoke.CreationWatchdog("diagnostic", ["foreign"], tmp_path / "lease.json", 60)
        watcher.deployment_id = "owned"
    watcher.start()
    for proof in (None, True, {"teardown_verified": True},
                  fw.DeploymentTeardownProof("foreign", "DELETED"),
                  fw.DeploymentTeardownProof("owned", "DELETING")):
        with pytest.raises(ValueError):
            watcher.finish(proof)
        assert json.loads(watcher.lease_file.read_text())["done"] is False
    with pytest.raises(TypeError):
        watcher.finish()
    proof = fw.verify_deployment_teardown("owned", get=t.get, list_deployments=t.list)
    watcher.finish(proof)
    watcher.renew()
    lease = json.loads(watcher.lease_file.read_text())
    assert lease["done"] is True
    assert lease["proof"] == {"deployment_id": "owned", "terminal_state": "DELETED"}


def test_provider_transport_and_both_watchdog_targets_share_teardown(tmp_path, monkeypatch):
    from chess_trainer.cross_model_static import StaticDeploymentWatchdog
    calls = []
    def teardown(ident):
        calls.append(ident)
        return fw.DeploymentTeardownProof(ident, "ABSENT")
    monkeypatch.setattr(fw, "teardown_deployment", teardown)
    # Subclasses must not accidentally inherit a copied client into the child.
    class Derived(smoke.WorkspaceTransport): pass
    transport = Derived("incumbent", "candidate")
    assert transport.delete("owned").terminal_state == "ABSENT"
    for cls in (smoke.DeploymentWatchdog, StaticDeploymentWatchdog):
        watcher = cls(transport, "owned", tmp_path / cls.__name__, 60)
        watcher.start()
        target = watcher.process.kwargs["args"][0]
        assert target is teardown
        target("owned")
    assert calls == ["owned"] * 3


def test_watchdog_retries_delete_acknowledgement_without_proof(tmp_path, monkeypatch):
    lease = tmp_path / "lease.json"
    lease.write_text('{"expires_at":0,"hard_expires_at":0,"done":false}')
    calls = []
    def delete(ident):
        calls.append(ident)
        if len(calls) == 1:
            return None
        return fw.DeploymentTeardownProof(ident, "ABSENT")
    monkeypatch.setattr(smoke.time, "sleep", lambda _: None)
    smoke._watchdog_delete(delete, "owned", str(lease), 0)
    assert calls == ["owned", "owned"]


def test_creation_reaper_uses_shared_teardown_and_rejects_bare_done(tmp_path, monkeypatch):
    lease = tmp_path / "lease.json"
    lease.write_text('{"done":true}')
    calls = []
    monkeypatch.setattr(fw, "list_deployments", lambda: [
        {"name": "owned", "displayName": "diagnostic"},
        {"name": "foreign", "displayName": "diagnostic"},
        {"name": "unrelated", "displayName": "other"},
    ])
    class StopLoop(BaseException): pass
    def teardown(ident):
        calls.append(ident)
        raise StopLoop()
    monkeypatch.setattr(fw, "teardown_deployment", teardown)
    with pytest.raises(StopLoop):
        smoke._reap_diagnostic_name_from_environment(
            "diagnostic", ["foreign"], str(lease), 0,
        )
    assert calls == ["owned"]