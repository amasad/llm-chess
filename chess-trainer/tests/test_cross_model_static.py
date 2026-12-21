"""Offline checks for the separately armed static runner."""
from __future__ import annotations

import hashlib
import json

import pytest

from chess_trainer import cross_model_static as static_runner
from chess_trainer import fireworks_io
from chess_trainer.cross_model_static import (
    CAP_USD, CrossModelStatic, ModelIdentity, REPRESENTATIVE_COUNT, CHALLENGE_COUNT,
    SmokeBlocked, StaticConfig,
)


class FakeTransport:
    def __init__(self):
        self.items, self.calls, self.deleted = {}, [], []
    def list(self): return list(self.items.values())
    def create(self, **kw):
        ident = kw["name"]; self.items[ident] = {
            "id": ident, "name": ident, "state": "READY",
            "baseModel": kw["model_id"], "displayName": ident,
        }
        return {"id": ident, **kw}
    def get(self, ident): return self.items[ident]
    def delete(self, ident): self.deleted.append(ident); self.items[ident]["state"] = "DELETED"
    def metered_usd(self): return 0
    def score(self, **kw):
        self.calls.append(kw); return {"candidates": kw["legal_actions"],
          "scores": list(range(len(kw["legal_actions"]))), "timing": {}, "token_usage": {}}


def _positions():
    # Unit lifecycle tests do not need chess boards because fake scoring owns no board.
    return [{"sample_id": str(i), "population": "representative" if i < REPRESENTATIVE_COUNT else "challenge",
             "split": "discovery", "source": "x", "fen": "f", "history": [], "board": None,
             "prompt": f"p{i}", "legal_actions": ["a", "b"],
             "guards": {"perception": False}} for i in range(REPRESENTATIVE_COUNT + CHALLENGE_COUNT)]


def _config(tmp_path):
    return StaticConfig(ModelIdentity("incumbent", "tinker://exact", "a"*64),
      ModelIdentity("fullweight", "fw://exact", "b"*64), tmp_path, "c"*64, 1)


class NoopProcess:
    """Exercise parent lifecycle state without starting independent children."""
    instances = []

    def __init__(self, target, args, daemon):
        self.target, self.args, self.daemon = target, args, daemon
        self.started = False
        self.joined = False
        self.__class__.instances.append(self)

    def start(self):
        self.started = True

    def join(self, timeout=None):
        self.joined = True


@pytest.fixture(autouse=True)
def offline_watchdogs(monkeypatch):
    NoopProcess.instances = []
    monkeypatch.setattr(static_runner.multiprocessing, "Process", NoopProcess)
    verifier = fireworks_io.verify_deployment_teardown

    def fast_verifier(deployment_id, **kwargs):
        return verifier(deployment_id, attempts=2, poll_seconds=0, **kwargs)

    monkeypatch.setattr(fireworks_io, "verify_deployment_teardown", fast_verifier)
    return NoopProcess.instances


class TeardownFailureTransport(FakeTransport):
    def __init__(self, failure):
        super().__init__()
        self.failure = failure
        self.delete_acknowledged = False

    def delete(self, ident):
        self.deleted.append(ident)
        if self.failure == "delete":
            raise RuntimeError("DELETE unavailable")
        self.delete_acknowledged = True
        self.items[ident]["state"] = "DELETED"

    def get(self, ident):
        if self.delete_acknowledged and self.failure == "get":
            raise RuntimeError("GET unavailable")
        if self.delete_acknowledged and self.failure == "text404":
            raise RuntimeError("provider response text says 404")
        return super().get(ident)

    def list(self):
        if self.delete_acknowledged and self.failure == "list":
            raise RuntimeError("LIST unavailable")
        return super().list()


def _assert_reapers_armed_and_heartbeat_stopped(runner):
    assert runner.watchdog is not None and runner.watchdog.finished is False
    assert runner.creation_watchdog is not None
    assert runner.creation_watchdog.finished is False
    assert json.loads(runner.watchdog.lease_file.read_text())["done"] is False
    assert json.loads(runner.creation_watchdog.lease_file.read_text())["done"] is False
    assert runner.stop.is_set()
    assert runner.heartbeat_thread is not None
    assert not runner.heartbeat_thread.is_alive()


@pytest.mark.parametrize("failure", ["delete", "get", "text404", "list"])
def test_unproved_teardown_leaves_both_reapers_armed_and_stops_heartbeat(
    tmp_path, offline_watchdogs, failure,
):
    transport = TeardownFailureTransport(failure)
    runner = CrossModelStatic(transport, _config(tmp_path))

    with pytest.raises(RuntimeError):
        runner.run(_positions())

    _assert_reapers_armed_and_heartbeat_stopped(runner)
    assert all(process.started and not process.joined for process in offline_watchdogs)


def test_delete_acknowledgement_without_terminal_get_is_not_proof(
    tmp_path, offline_watchdogs,
):
    class AckOnlyTransport(FakeTransport):
        def delete(self, ident):
            self.deleted.append(ident)
            self.items[ident]["state"] = "DELETING"

        def list(self):
            if self.deleted:
                return []
            return super().list()

    transport = AckOnlyTransport()
    runner = CrossModelStatic(transport, _config(tmp_path))

    with pytest.raises(RuntimeError, match="teardown not verified"):
        runner.run(_positions())

    assert len(transport.deleted) == 2
    _assert_reapers_armed_and_heartbeat_stopped(runner)


def test_terminal_proof_dismisses_both_reapers_before_incumbent_work(
    tmp_path, offline_watchdogs,
):
    class OrderedTransport(FakeTransport):
        runner = None
        saw_handoff = False
        saw_armed_delete = False
        saw_dismissed_before_incumbent = False

        def score(self, **kw):
            if kw["model_id"] == "fw://exact" and not self.saw_handoff:
                self.saw_handoff = True
                assert self.runner.watchdog is not None
                assert self.runner.watchdog.finished is False
                assert self.runner.creation_watchdog.finished is False
            if kw["model_id"] == "tinker://exact":
                self.saw_dismissed_before_incumbent = True
                assert self.runner.stop.is_set()
                assert self.runner.watchdog.finished is True
                assert self.runner.creation_watchdog.finished is True
            return super().score(**kw)

        def delete(self, ident):
            self.saw_armed_delete = True
            assert self.runner.watchdog.finished is False
            assert self.runner.creation_watchdog.finished is False
            return super().delete(ident)

    transport = OrderedTransport()
    runner = CrossModelStatic(transport, _config(tmp_path))
    transport.runner = runner

    runner.run(_positions())

    assert transport.saw_handoff
    assert transport.saw_armed_delete
    assert transport.saw_dismissed_before_incumbent
    assert runner.watchdog.finished and runner.creation_watchdog.finished
    assert all(process.started and process.joined for process in offline_watchdogs)


def test_candidate_first_delete_before_incumbent_and_terse_inputs(tmp_path):
    t = FakeTransport(); output = CrossModelStatic(t, _config(tmp_path)).run(_positions())
    assert len(output["results"]) == 798 and len(t.calls) == 1596
    assert [c["model_id"] for c in t.calls[:798]] == ["fw://exact"] * 798
    assert [c["model_id"] for c in t.calls[798:]] == ["tinker://exact"] * 798
    assert t.deleted
    assert all(c["guards"]["perception"] is False and c["legal_actions"] == ["a", "b"] for c in t.calls)


def test_exact_count_and_tinker_cap_fail_closed(tmp_path):
    with pytest.raises(SmokeBlocked):
        CrossModelStatic(FakeTransport(), _config(tmp_path)).run(_positions()[:-1])
    cfg = _config(tmp_path); cfg.tinker_projected_usd = 4.01
    with pytest.raises(SmokeBlocked):
        CrossModelStatic(FakeTransport(), cfg)


def test_incompatible_smoke_vector_is_not_reused(tmp_path):
    p = _positions()
    smoke = tmp_path / "cross_model_smoke/x/states/fullweight/0.json"
    smoke.parent.mkdir(parents=True)
    smoke.write_text('{"sample_id":"different","seal_sha256":"c"}')
    t = FakeTransport()
    CrossModelStatic(t, _config(tmp_path)).run(p)
    assert len(t.calls) == 1596


def test_existing_owned_vector_mismatch_blocks_and_tears_down(tmp_path):
    p = _positions(); bad = tmp_path / "cross_model_static/x/vectors/fullweight/0.json"
    bad.parent.mkdir(parents=True); bad.write_text("{}")
    cfg = _config(tmp_path); cfg.resume_run_id = "x"; t = FakeTransport()
    with pytest.raises(SmokeBlocked):
        CrossModelStatic(t, cfg).run(p)
    assert t.deleted