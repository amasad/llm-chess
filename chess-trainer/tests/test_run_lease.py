"""Tests for the single-writer run lease (task #477).

During the bigger-base pilot two complete campaign process trees ran at once
and interleaved writes to the same run docs, per-game caches and rung log.
The lease makes ownership explicit: a second process that finds a LIVE owner
refuses loudly; a dead owner is taken over so restart-resume keeps working.
"""

import os
import subprocess
import sys
import time

import pytest

from chess_trainer import campaign_resume as cr
from chess_trainer import run_status as rst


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
        # Wait until the child has exec'd: pre-exec its /proc cmdline still
        # shows the parent's, and the liveness check would call it a recycled
        # pid (flaked under full-suite load).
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


# ---------------------------------------------------------------------------
# acquire_lease
# ---------------------------------------------------------------------------
def test_acquire_writes_pid_host_and_surfaces_in_lease_info(runs_dir):
    rst.acquire_lease("r1")
    info = rst.lease_info("r1")
    assert info["pid"] == os.getpid()
    assert info["alive"] is True
    assert info["host"]
    assert info["acquired_at"]
    assert isinstance(info["age_secs"], float)


def test_refusal_while_live_foreign_writer_holds_the_lease(runs_dir, live_stranger):
    rst.write_lane_pid("r1", live_stranger.pid, "sleep")
    with pytest.raises(rst.LeaseHeldError) as ei:
        rst.acquire_lease("r1")
    msg = str(ei.value)
    assert str(live_stranger.pid) in msg and "LIVE writer" in msg
    # The refused process must not have stolen the lease.
    assert (rst.lease_info("r1") or {}).get("pid") == live_stranger.pid


def test_takeover_after_dead_writer_and_resume_still_works(runs_dir, capsys):
    rst.write_lane_pid("r1", _dead_pid(), "true")
    # First session writes the doc, then "dies" (lease left behind is ours,
    # simulate a dead one again for the resume).
    rs = rst.RunStatus("r1", kind="sft", total_steps=10)
    rs.update(step=3, force=True)
    rst.write_lane_pid("r1", _dead_pid(), "true")

    capsys.readouterr()
    rst.acquire_lease("r1")  # takeover must not raise
    assert "taking over a stale lease" in capsys.readouterr().out
    assert rst.lease_info("r1")["pid"] == os.getpid()

    # Attach-resume through RunStatus keeps working (sessions increments).
    rs2 = rst.RunStatus("r1", kind="sft")
    rs2.update(step=4, force=True)
    doc = rst.load_run("r1")
    assert doc["sessions"] == 2 and doc["step"] == 4


def test_runstatus_refuses_second_live_writer(runs_dir, live_stranger):
    rst.write_lane_pid("r1", live_stranger.pid, "sleep")
    with pytest.raises(rst.LeaseHeldError):
        rst.RunStatus("r1", kind="sft")


def test_ancestor_owned_lease_is_kept_not_stolen(runs_dir):
    ppid = os.getppid()
    if ppid <= 1 or not os.path.isdir(f"/proc/{ppid}"):
        pytest.skip("no live parent process to test against")
    rst.write_lane_pid("r1", ppid, "")
    rst.acquire_lease("r1")  # the tree is one writer: no raise ...
    assert rst.lease_info("r1")["pid"] == ppid  # ... and the root keeps it
    rst.RunStatus("r1", kind="sft")  # same through the writer class


def test_simultaneous_claimants_exactly_one_wins(runs_dir, tmp_path):
    """The core race: N processes launched at once against a free lease.

    Acquisition is atomic (flock around check-and-claim), so exactly one
    claimant may succeed; every other must get LeaseHeldError. A barrier file
    releases all claimants together to maximize contention.
    """
    n = 6
    barrier = tmp_path / "go"
    script = (
        "import os, sys, time\n"
        "from chess_trainer import run_status as rst\n"
        f"while not os.path.exists({str(barrier)!r}):\n"
        "    time.sleep(0.005)\n"
        "try:\n"
        "    rst.acquire_lease('race1', cmd_hint='python')\n"
        "except rst.LeaseHeldError:\n"
        "    print('HELD'); sys.stdout.flush()\n"
        "else:\n"
        "    print('WON'); sys.stdout.flush()\n"
        "    time.sleep(3)\n"  # stay alive so later claimants see a LIVE owner
    )
    env = dict(os.environ, RUN_STATUS_DIR=runs_dir,
               PYTHONPATH="chess-trainer")
    procs = [
        subprocess.Popen([sys.executable, "-c", script], env=env,
                         stdout=subprocess.PIPE, text=True,
                         cwd=os.getcwd())
        for _ in range(n)
    ]
    time.sleep(1.0)  # let everyone reach the barrier
    barrier.write_text("go")
    results = []
    try:
        for p in procs:
            out, _ = p.communicate(timeout=30)
            results.append(out.strip())
    finally:
        for p in procs:
            p.kill()
    assert sorted(results) == ["HELD"] * (n - 1) + ["WON"], results
    # And the surviving lease names the winner's pid, not a loser's.
    info = rst.lease_info("race1")
    assert info and info["pid"] in [p.pid for p in procs]


def test_no_lease_record_acquires_fresh(runs_dir):
    rst.acquire_lease("brand-new")
    assert rst.lease_info("brand-new")["alive"] is True


# ---------------------------------------------------------------------------
# Append-only artifacts reject non-owner writes
# ---------------------------------------------------------------------------
def test_append_bench_game_rejects_non_owner(runs_dir, tmp_path, live_stranger):
    path = str(tmp_path / "games.jsonl")
    rst.write_lane_pid("bench1", live_stranger.pid, "sleep")
    with pytest.raises(rst.LeaseHeldError) as ei:
        cr.append_bench_game(path, "ckpt-a", {"result": "win"},
                             owner_run="bench1")
    assert "REFUSING append-only write" in str(ei.value)
    assert not os.path.exists(path)  # nothing interleaved


def test_append_bench_game_allowed_for_owner_and_after_death(runs_dir, tmp_path):
    path = str(tmp_path / "games.jsonl")
    rst.acquire_lease("bench1")
    cr.append_bench_game(path, "ckpt-a", {"result": "win"}, owner_run="bench1")
    # A dead owner must not block a resumed writer (restart-resume).
    rst.write_lane_pid("bench1", _dead_pid(), "true")
    cr.append_bench_game(path, "ckpt-a", {"result": "loss"}, owner_run="bench1")
    assert len(cr.load_bench_games(path, "ckpt-a")) == 2


def test_append_bench_game_without_owner_run_unchanged(tmp_path):
    path = str(tmp_path / "games.jsonl")
    cr.append_bench_game(path, "ckpt-a", {"result": "draw"})
    assert len(cr.load_bench_games(path, "ckpt-a")) == 1


def test_record_bench_rejected_after_foreign_takeover(runs_dir, live_stranger):
    """The owner's own bench appends are lease-checked: a tree that lost the
    lease must fail loudly instead of interleaving rows in <run>.bench.jsonl."""
    rs = rst.RunStatus("r1", kind="sft", total_steps=10)
    rs.record_bench(1, greedy={"completion_rate": 0.5})  # owner: fine
    rst.write_lane_pid("r1", live_stranger.pid, "sleep")  # lease stolen
    with pytest.raises(rst.LeaseHeldError):
        rs.record_bench(2, greedy={"completion_rate": 0.6})
    assert len(rst.load_bench("r1")) == 1  # nothing interleaved


def test_handoff_lease_refuses_live_foreign_owner(runs_dir, live_stranger):
    """A lane launcher must not overwrite a live foreign owner's lease with
    its child's pid."""
    rst.write_lane_pid("r1", live_stranger.pid, "sleep")
    with pytest.raises(rst.LeaseHeldError):
        rst.handoff_lease("r1", os.getpid(), "whatever")
    assert rst.lease_info("r1")["pid"] == live_stranger.pid  # untouched


def test_handoff_lease_takes_over_dead_owner(runs_dir):
    rst.write_lane_pid("r1", _dead_pid(), "true")
    child = subprocess.Popen(["sleep", "30"])
    try:
        rst.handoff_lease("r1", child.pid, "sleep")
        assert rst.lease_info("r1")["pid"] == child.pid
        # Re-handing to the same child (scheduler restart path) is idempotent.
        rst.handoff_lease("r1", child.pid, "sleep")
    finally:
        child.kill()
        child.wait()


# ---------------------------------------------------------------------------
# Status CLI surfaces the owner
# ---------------------------------------------------------------------------
def test_status_shows_live_writer(runs_dir):
    from chess_trainer import status

    rs = rst.RunStatus("r1", kind="sft", total_steps=10)
    rs.update(step=1, force=True)
    doc = rst.load_run("r1")
    text = "\n".join(status.format_run(doc))
    assert f"pid {os.getpid()}" in text and "LIVE" in text


def test_status_flags_dead_writer_on_running_doc(runs_dir):
    from chess_trainer import status

    rs = rst.RunStatus("r1", kind="sft", total_steps=10)
    rs.update(step=1, force=True)
    rst.write_lane_pid("r1", _dead_pid(), "true")
    doc = rst.load_run("r1")
    text = "\n".join(status.format_run(doc))
    assert "DEAD" in text and "stale" in text
