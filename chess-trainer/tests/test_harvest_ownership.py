"""Commentary harvest under the standard ownership machinery (task #504).

The harvest is the one workflow spending real money on external calls, and it
used to run entirely outside the run-status lease: a container reboot could
start a second harvester while a surviving prior process still ran, and
removing the arm file did nothing until the next restart. These tests pin the
new contract:

* the run acquires the single-writer lease BEFORE any side effect -- a live
  foreign owner means refusal (exit ``EXIT_LEASE_HELD``) with zero phases run;
* a dead owner is taken over so restart-resume keeps working;
* removing the arm file stops the run at the next phase boundary (or inside a
  phase, at its chunk boundary) with exit ``EXIT_ARM_STOP`` and a ``stopped``
  status doc -- completed phase markers survive for the resume;
* a crashing phase marks the doc ``failed`` and re-raises for the supervisor.
"""

from __future__ import annotations

import json
import os
import subprocess
import time

import pytest

from chess_trainer import commentary_harvest_run as H
from chess_trainer import harvest_stop
from chess_trainer import run_status as rst

RUN = "harvest-test"


@pytest.fixture
def runs_dir(tmp_path, monkeypatch):
    d = str(tmp_path / "runs")
    monkeypatch.setenv("RUN_STATUS_DIR", d)
    return d


@pytest.fixture
def live_stranger():
    """A live process that is NOT in this process's ancestry."""
    proc = subprocess.Popen(["sleep", "60"])
    try:
        deadline = time.time() + 10
        while time.time() < deadline:
            try:
                with open(f"/proc/{proc.pid}/cmdline", "rb") as f:
                    if b"sleep" in f.read():
                        break
            except OSError:
                pass
            time.sleep(0.01)
        else:
            pytest.fail("sleep child never exec'd")
        yield proc
    finally:
        proc.kill()
        proc.wait()


def _dead_pid() -> int:
    proc = subprocess.Popen(["true"])
    proc.wait()
    return proc.pid


@pytest.fixture
def harvest(tmp_path, monkeypatch, runs_dir):
    """Stubbed three-phase harvest writing markers into a tmp dir."""
    monkeypatch.setattr(H, "DIR", str(tmp_path / "harvest"))
    monkeypatch.setattr(H, "RUN_ID", RUN)
    monkeypatch.delenv("HARVEST_ARM_FILE", raising=False)
    monkeypatch.delenv("HARVEST_FORCE", raising=False)
    calls: list[str] = []

    def _mk(name):
        def _fn():
            calls.append(name)
            H._finish(name)  # what real phases do at their end
        return _fn

    monkeypatch.setattr(
        H, "PHASES", {n: _mk(n) for n in ("p1", "p2", "p3")})
    monkeypatch.setenv("HARVEST_PHASES", "p1,p2,p3")
    return calls


def _doc() -> dict:
    with open(rst.doc_path(RUN)) as f:
        return json.load(f)


# ---------------------------------------------------------------------------
# lease: refusal before any side effect; dead-owner takeover
# ---------------------------------------------------------------------------
def test_live_owner_refused_before_any_side_effect(harvest, live_stranger):
    rst.write_lane_pid(RUN, live_stranger.pid, "sleep")
    rc = H.main()
    assert rc == H.EXIT_LEASE_HELD
    assert harvest == [], "refusal must happen before any phase side effect"
    assert not os.path.isdir(H.DIR), "no marker dir may appear on refusal"


def test_dead_owner_taken_over_and_run_completes(harvest):
    rst.write_lane_pid(RUN, _dead_pid(), "long gone")
    rc = H.main()
    assert rc == 0
    assert harvest == ["p1", "p2", "p3"]
    doc = _doc()
    assert doc["state"] == "done"
    # The takeover left the lease with THIS process.
    assert rst.lease_info(RUN)["pid"] == os.getpid()


def test_second_session_attaches_and_skips_done_phases(harvest):
    assert H.main() == 0
    harvest.clear()
    assert H.main() == 0
    assert harvest == [], "completed phases must be skipped on resume"
    assert _doc()["sessions"] == 2


# ---------------------------------------------------------------------------
# arm-file abort: between phases and inside a phase
# ---------------------------------------------------------------------------
def test_arm_removal_stops_at_next_phase_boundary(harvest, tmp_path, monkeypatch):
    arm = tmp_path / "arm"
    arm.write_text("all\n")
    monkeypatch.setenv("HARVEST_ARM_FILE", str(arm))
    real_p2 = H.PHASES["p2"]

    def _p2_then_disarm():
        real_p2()
        arm.unlink()

    H.PHASES["p2"] = _p2_then_disarm
    rc = H.main()
    assert rc == H.EXIT_ARM_STOP
    assert harvest == ["p1", "p2"], "p3 must not start after the arm vanished"
    assert H._done("p1") and H._done("p2") and not H._done("p3")
    doc = _doc()
    assert doc["state"] == "stopped"
    assert doc["phase"].startswith("stopped:")


def test_arm_removal_inside_a_phase_stops_cleanly(harvest, tmp_path, monkeypatch):
    arm = tmp_path / "arm"
    arm.write_text("all\n")
    monkeypatch.setenv("HARVEST_ARM_FILE", str(arm))

    def _p2_inner_stop():
        arm.unlink()
        harvest_stop.check("p2 chunk boundary")  # what long loops do

    H.PHASES["p2"] = _p2_inner_stop
    rc = H.main()
    assert rc == H.EXIT_ARM_STOP
    assert H._done("p1") and not H._done("p2"), \
        "an interrupted phase must not write its completion marker"
    assert _doc()["state"] == "stopped"


def test_arm_present_means_no_stop(harvest, tmp_path, monkeypatch):
    arm = tmp_path / "arm"
    arm.write_text("all\n")
    monkeypatch.setenv("HARVEST_ARM_FILE", str(arm))
    assert H.main() == 0
    assert harvest == ["p1", "p2", "p3"]


# ---------------------------------------------------------------------------
# failure path: doc marked failed, exception propagates to the supervisor
# ---------------------------------------------------------------------------
def test_crashing_phase_marks_doc_failed_and_reraises(harvest):
    def _boom():
        raise ValueError("phase exploded")

    H.PHASES["p2"] = _boom
    with pytest.raises(ValueError):
        H.main()
    doc = _doc()
    assert doc["state"] == "failed"
    assert "phase exploded" in doc["error"]
    assert H._done("p1") and not H._done("p2")


# ---------------------------------------------------------------------------
# harvest_stop unit behavior
# ---------------------------------------------------------------------------
def test_stop_helpers_noop_without_env(monkeypatch):
    monkeypatch.delenv("HARVEST_ARM_FILE", raising=False)
    assert harvest_stop.stop_requested() is False
    harvest_stop.check("anywhere")  # must not raise


def test_stop_helpers_noop_with_blank_env(monkeypatch):
    monkeypatch.setenv("HARVEST_ARM_FILE", "  ")
    assert harvest_stop.stop_requested() is False
    harvest_stop.check("anywhere")


def test_stop_helpers_fire_only_when_arm_missing(tmp_path, monkeypatch):
    arm = tmp_path / "arm"
    arm.write_text("all\n")
    monkeypatch.setenv("HARVEST_ARM_FILE", str(arm))
    assert harvest_stop.stop_requested() is False
    harvest_stop.check("still armed")
    arm.unlink()
    assert harvest_stop.stop_requested() is True
    with pytest.raises(harvest_stop.HarvestStopped) as ei:
        harvest_stop.check("chunk 7")
    assert ei.value.where == "chunk 7"
