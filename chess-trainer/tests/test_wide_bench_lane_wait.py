"""Task #426: when an out-of-band bench lane is already running a bench, a
campaign must WAIT for it rather than launch a duplicate.

The duplicate would not merely waste GPU time: both processes share one
reboot-proof resume cache (``widebench<suffix>_<ckpt>.greedy.json`` plus its
``.games.jsonl`` per-game records, keyed by checkpoint + suffix and NOT by run
id), so they would interleave records into the same file.
"""

import json
import os
import time

from chess_trainer import run_status, wide_bench


def _write_doc(tmp_path, run, *, state="running", age_s=5, step=7):
    """A status doc as run_status itself writes them -- load_run drops any
    document without the current schema, and derives age from updated_ts."""
    doc = {
        "schema": run_status.SCHEMA,
        "run": run,
        "kind": "bench",
        "state": state,
        "step": step,
        "total_steps": 100,
        "updated_ts": time.time() - age_s,
    }
    with open(os.path.join(str(tmp_path), f"{run}.json"), "w") as f:
        json.dump(doc, f)


def test_lane_run_id_matches_the_standalone_launcher_naming():
    # The campaign's own subprocess uses RUN_ID=wide_bench[_argmax]_<id>, so
    # only the launcher's widebench<suffix>_<id> can mean "another lane".
    assert wide_bench.lane_run_id("cd08_sft-1") == "widebench_cd08_sft-1"
    assert (wide_bench.lane_run_id("cd08_sft-1", "wide_bench_argmax")
            == "widebench_argmax_cd08_sft-1")


def test_no_lane_means_no_wait(monkeypatch, tmp_path):
    monkeypatch.setenv("RUN_STATUS_DIR", str(tmp_path))
    assert wide_bench.wait_for_inflight_lane(
        "cd08_sft-1", poll=1, max_wait=3) is False


def test_a_finished_lane_is_not_waited_for(monkeypatch, tmp_path):
    monkeypatch.setenv("RUN_STATUS_DIR", str(tmp_path))
    _write_doc(tmp_path, "widebench_cd08_sft-1", state="done")
    assert wide_bench.wait_for_inflight_lane(
        "cd08_sft-1", poll=1, max_wait=3) is False


def test_stale_lane_never_wedges_the_campaign(monkeypatch, tmp_path):
    """A reaped workflow leaves its doc RUNNING forever; ignore it."""
    monkeypatch.setenv("RUN_STATUS_DIR", str(tmp_path))
    _write_doc(tmp_path, "widebench_cd08_sft-1", age_s=3 * 3600)
    slept: list = []
    monkeypatch.setattr(wide_bench.time, "sleep", lambda s: slept.append(s))
    assert wide_bench.wait_for_inflight_lane(
        "cd08_sft-1", poll=60, max_wait=600) is False
    assert slept == []


def test_live_lane_is_waited_for_until_it_finishes(monkeypatch, tmp_path):
    monkeypatch.setenv("RUN_STATUS_DIR", str(tmp_path))
    run = "widebench_argmax_cd08_sft-1"
    _write_doc(tmp_path, run)
    slept: list = []

    def _finish_during_sleep(seconds):
        slept.append(seconds)
        _write_doc(tmp_path, run, state="done")

    monkeypatch.setattr(wide_bench.time, "sleep", _finish_during_sleep)
    assert wide_bench.wait_for_inflight_lane(
        "cd08_sft-1", "wide_bench_argmax", poll=30, max_wait=600) is True
    assert slept == [30], "should poll once, then see the lane finish"


def test_wait_gives_up_after_max_wait(monkeypatch, tmp_path):
    """A lane that keeps reporting fresh progress must not block forever."""
    monkeypatch.setenv("RUN_STATUS_DIR", str(tmp_path))
    run = "widebench_cd08_sft-1"
    _write_doc(tmp_path, run)
    slept: list = []

    def _keep_running(seconds):
        slept.append(seconds)
        _write_doc(tmp_path, run)  # still running, still fresh

    monkeypatch.setattr(wide_bench.time, "sleep", _keep_running)
    assert wide_bench.wait_for_inflight_lane(
        "cd08_sft-1", poll=30, max_wait=90) is True
    assert slept == [30, 30, 30]
