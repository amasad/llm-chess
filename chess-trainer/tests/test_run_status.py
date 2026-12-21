"""run_status + status CLI -- the standard run-reporting contract.

These tests pin the contract every trainer relies on: doc schema and derived
fields, throttled writes, attach semantics for campaign chunks, the bench
history join, trend labels, and the CLI rendering. Pure filesystem -- no
Tinker, no network.
"""

from __future__ import annotations

import json
import os

import pytest

from chess_trainer import run_status as rsm
from chess_trainer import status as cli
from chess_trainer.run_status import RunStatus


def _read(path):
    with open(path) as f:
        return json.load(f)


def test_fresh_run_creates_standard_doc(tmp_path):
    d = str(tmp_path)
    rs = RunStatus(run="myrun", kind="sft", total_steps=100, bench_every=10, dir=d)
    doc = _read(rsm.doc_path("myrun", d))
    assert doc["schema"] == rsm.SCHEMA
    assert doc["run"] == "myrun" and doc["kind"] == "sft"
    assert doc["state"] == "running" and doc["done"] is False
    assert doc["total_steps"] == 100 and doc["bench_every"] == 10
    assert doc["sessions"] == 1 and doc["started_at"]

    rs.update(step=25, metrics={"loss": 1.234567}, force=True)
    doc = _read(rsm.doc_path("myrun", d))
    assert doc["step"] == 25 and doc["pct"] == 25.0
    assert doc["metrics"]["loss"] == 1.2346


def test_throttle_skips_but_pending_accumulates(tmp_path):
    d = str(tmp_path)
    rs = RunStatus(run="r", kind="rl", total_steps=10, dir=d, min_write_secs=3600)
    rs.update(step=1)  # throttled (within min interval): not on disk yet
    assert _read(rsm.doc_path("r", d)).get("step") is None
    rs.update(step=2, metrics={"legal_rate": 0.9})  # still throttled
    rs.update(step=3, force=True)  # force flushes everything pending
    doc = _read(rsm.doc_path("r", d))
    assert doc["step"] == 3 and doc["metrics"]["legal_rate"] == 0.9


def test_attach_preserves_identity_and_counts_sessions(tmp_path):
    d = str(tmp_path)
    RunStatus(run="camp", kind="vote", total_steps=32, bench_every=8, dir=d).update(
        step=8, force=True
    )
    child = RunStatus(run="camp", kind="rl", total_steps=32, dir=d)  # chunk attaches
    doc = _read(rsm.doc_path("camp", d))
    assert doc["kind"] == "vote"  # attach never rebrands the run
    assert doc["bench_every"] == 8
    assert doc["sessions"] == 2
    assert doc["state"] == "running"
    child.update(step=12, force=True)
    assert _read(rsm.doc_path("camp", d))["step"] == 12


def test_interleaved_writers_read_merge_write(tmp_path):
    d = str(tmp_path)
    parent = RunStatus(run="c2", kind="vote", total_steps=32, bench_every=8, dir=d)
    child = RunStatus(run="c2", kind="rl", dir=d)
    child.update(step=5, force=True)
    parent.update(phase="bench", force=True)  # must NOT clobber the child's step
    doc = _read(rsm.doc_path("c2", d))
    assert doc["step"] == 5 and doc["phase"] == "bench"


def test_finish_fail_and_done_mirror(tmp_path):
    d = str(tmp_path)
    rs = RunStatus(run="f", kind="sft", total_steps=4, dir=d)
    rs.update(step=4, force=True)
    rs.finish(sampler_path="tinker://x")
    doc = _read(rsm.doc_path("f", d))
    assert doc["state"] == "done" and doc["done"] is True
    assert doc["sampler_path"] == "tinker://x" and doc["finished_at"]

    rs2 = RunStatus(run="g", kind="sft", dir=d)
    rs2.fail(error="Boom: exploded")
    doc2 = _read(rsm.doc_path("g", d))
    assert doc2["state"] == "failed" and "Boom" in doc2["error"]
    assert doc2["done"] is False


def test_reattach_after_failure_resumes_running(tmp_path):
    d = str(tmp_path)
    RunStatus(run="z", kind="sft", total_steps=10, dir=d).fail(error="reaped")
    doc = _read(rsm.doc_path("z", d))
    assert doc["state"] == "failed"
    RunStatus(run="z", kind="sft", dir=d)  # durable resume
    doc = _read(rsm.doc_path("z", d))
    assert doc["state"] == "running" and doc["error"] is None and doc["sessions"] == 2


def test_bench_roundtrip_trend_and_next_step(tmp_path):
    d = str(tmp_path)
    rs = RunStatus(run="b", kind="sft", total_steps=100, bench_every=10, dir=d)
    rs.update(step=35, force=True)
    for step, rate in ((10, 0.5), (20, 0.7), (30, 0.6)):
        rs.record_bench(
            step=step,
            greedy={"completion_rate": rate, "games": 8},
            sampled={"completion_rate": rate + 0.1, "games": 4},
        )
    doc = rsm.load_run("b", d)
    assert [r["step"] for r in doc["bench"]] == [10, 20, 30]
    assert doc["trend"] == "dipping"  # one decline: could be noise
    assert doc["next_bench_step"] == 40

    rs.record_bench(step=40, sampled={"completion_rate": 0.55})
    doc = rsm.load_run("b", d)
    assert doc["trend"] == "degrading"  # two consecutive declines: act on it
    assert doc["next_bench_step"] == 50
    assert doc["last_bench"]["step"] == 40


def test_next_bench_none_when_off_done_or_past_total(tmp_path):
    d = str(tmp_path)
    rs = RunStatus(run="n", kind="rl", total_steps=16, dir=d)  # bench_every=0
    rs.update(step=4, force=True)
    assert rsm.load_run("n", d)["next_bench_step"] is None
    rs.finish()
    assert rsm.load_run("n", d)["next_bench_step"] is None

    rs2 = RunStatus(run="n2", kind="sft", total_steps=100, bench_every=40, dir=d)
    rs2.update(step=90, force=True)
    rs2.record_bench(step=80, greedy={"completion_rate": 0.2})
    # next would be 120 > total 100: the end-of-run bench covers it
    assert rsm.load_run("n2", d)["next_bench_step"] is None


def test_never_benched_run_is_due_now(tmp_path):
    d = str(tmp_path)
    rs = RunStatus(run="d", kind="sft", total_steps=100, bench_every=25, dir=d)
    rs.update(step=60, force=True)
    assert rsm.load_run("d", d)["next_bench_step"] == 60


def test_bench_overdue_flags_advancing_run_with_stalled_benches(tmp_path):
    d = str(tmp_path)
    rs = RunStatus(run="ov", kind="sft", total_steps=1000, bench_every=10, dir=d)
    rs.record_bench(step=10, greedy={"completion_rate": 0.3})
    # next bench due @20; step 41 is 21 past it (> 2 x bench_every=10)
    rs.update(step=41, force=True)
    doc = rsm.load_run("ov", d)
    assert doc["next_bench_step"] == 20
    assert doc["bench_overdue"] is not None
    assert "watcher" in doc["bench_overdue"]
    # visible in the CLI rendering, loudly
    from chess_trainer import status as status_cli

    text = "\n".join(status_cli.format_run(doc))
    assert "benches overdue" in text and "is the watcher running?" in text


def test_bench_overdue_not_flagged_when_on_schedule_or_not_running(tmp_path):
    d = str(tmp_path)
    rs = RunStatus(run="ok", kind="sft", total_steps=1000, bench_every=10, dir=d)
    rs.record_bench(step=10, greedy={"completion_rate": 0.3})
    rs.update(step=40, force=True)  # exactly 2 strides past due @20: not yet
    assert rsm.load_run("ok", d)["bench_overdue"] is None
    rs.update(step=45, force=True)
    assert rsm.load_run("ok", d)["bench_overdue"] is not None
    rs.finish()  # finished runs are never overdue
    assert rsm.load_run("ok", d)["bench_overdue"] is None

    # bench_every=0 (inline-bench runs) never flags
    rs2 = RunStatus(run="ok2", kind="rl", total_steps=100, dir=d)
    rs2.update(step=90, force=True)
    assert rsm.load_run("ok2", d)["bench_overdue"] is None


def test_never_benched_run_flags_overdue_once_well_past_first_stride(tmp_path):
    """A watcher that dies before the FIRST bench point must still trip the
    loud overdue warning: next_bench_step is 'due now' for never-benched runs,
    so the plain behind-schedule check can never fire."""
    d = str(tmp_path)
    rs = RunStatus(run="nb", kind="sft", total_steps=1000, bench_every=10, dir=d)
    rs.update(step=31, force=True)  # > (STRIDES+1) x bench_every = 30
    doc = rsm.load_run("nb", d)
    assert doc["bench"] == []
    assert doc["bench_overdue"] is not None
    assert "NO bench has ever landed" in doc["bench_overdue"]
    assert "is the watcher running?" in doc["bench_overdue"]
    # rendered loudly by the CLI, same as the regular overdue warning
    from chess_trainer import status as status_cli

    text = "\n".join(status_cli.format_run(doc))
    assert "benches overdue" in text and "is the watcher running?" in text


def test_never_benched_fresh_run_stays_quiet(tmp_path):
    """'First bench is due now' must not alarm right after launch."""
    d = str(tmp_path)
    rs = RunStatus(run="nbq", kind="sft", total_steps=1000, bench_every=10, dir=d)
    rs.update(step=30, force=True)  # exactly at the threshold: not yet
    doc = rsm.load_run("nbq", d)
    assert doc["next_bench_step"] == 30  # due-now semantics unchanged
    assert doc["bench_overdue"] is None
    # once the first point lands, the regular schedule check takes over
    rs.record_bench(step=30, greedy={"completion_rate": 0.3})
    rs.update(step=45, force=True)
    assert rsm.load_run("nbq", d)["bench_overdue"] is None


def test_nan_metrics_are_dropped_and_json_is_strict(tmp_path):
    d = str(tmp_path)
    rs = RunStatus(run="x", kind="rl", total_steps=2, dir=d)
    rs.update(step=1, metrics={"mean_reward": float("nan"), "legal_rate": 0.9}, force=True)
    doc = _read(rsm.doc_path("x", d))
    assert "mean_reward" not in doc["metrics"]
    assert doc["metrics"]["legal_rate"] == 0.9
    with open(rsm.doc_path("x", d)) as f:
        json.loads(f.read(), parse_constant=lambda c: pytest.fail(f"non-strict JSON: {c}"))


def test_watcher_style_external_bench_append(tmp_path):
    d = str(tmp_path)
    RunStatus(run="w", kind="sft", total_steps=50, bench_every=10, dir=d).update(
        step=12, force=True
    )
    rsm.append_bench(
        "w", {"step": 10, "greedy": {"completion_rate": 0.25}, "source": "watcher"}, d
    )
    doc = rsm.load_run("w", d)
    assert doc["bench"][-1]["source"] == "watcher"
    assert doc["next_bench_step"] == 20


def test_torn_bench_line_is_ignored(tmp_path):
    d = str(tmp_path)
    RunStatus(run="t", kind="sft", total_steps=10, bench_every=5, dir=d)
    rsm.append_bench("t", {"step": 5, "greedy": {"completion_rate": 0.5}}, d)
    with open(rsm.bench_log_path("t", d), "a") as f:
        f.write('{"step": 10, "greedy"')  # torn tail (crash mid-append)
    assert [r["step"] for r in rsm.load_bench("t", d)] == [5]


def test_status_cli_renders_table_detail_and_json(tmp_path, capsys):
    d = str(tmp_path)
    rs = RunStatus(run="cli", kind="sft", total_steps=200, bench_every=100, dir=d)
    rs.update(step=150, metrics={"loss": 0.5}, force=True)
    rs.record_bench(
        step=100,
        greedy={"completion_rate": 0.25, "match_score": 0.1, "games": 8},
        sampled={"completion_rate": 0.7, "match_score": 0.4, "games": 4},
    )

    assert cli.main(["--dir", d]) == 0
    out = capsys.readouterr().out.replace(",", "")
    assert "cli" in out and "step 150/200" in out and "(75.0%)" in out
    assert "greedy 25%" in out and "sampled 70%" in out
    assert "trend" in out and "next @200 (due)" not in out and "next @200" in out

    assert cli.main(["--dir", d, "--run", "cli"]) == 0
    assert "bench history" in capsys.readouterr().out

    assert cli.main(["--dir", d, "--json"]) == 0
    parsed = json.loads(capsys.readouterr().out)
    assert parsed[0]["run"] == "cli" and parsed[0]["trend"] == "n/a"

    assert cli.main(["--dir", d, "--run", "nope"]) == 0
    assert "No run named" in capsys.readouterr().out


def test_slug_keeps_filenames_safe(tmp_path):
    d = str(tmp_path)
    rs = RunStatus(run="weird run/name!", kind="sft", dir=d)
    assert rs.run == "weird-run-name"
    assert rsm.load_run("weird-run-name", d) is not None


def test_env_int_names_the_variable_on_bad_input(monkeypatch):
    """Launch-time env parsing must be attributable: unset/empty -> default,
    a malformed value raises a ValueError that names the variable (trainers
    record it on the run doc before re-raising)."""
    monkeypatch.delenv("SOME_STEPS", raising=False)
    assert rsm.env_int("SOME_STEPS", 7) == 7
    monkeypatch.setenv("SOME_STEPS", "")
    assert rsm.env_int("SOME_STEPS", 7) == 7
    monkeypatch.setenv("SOME_STEPS", "42")
    assert rsm.env_int("SOME_STEPS", 7) == 42
    monkeypatch.setenv("SOME_STEPS", "4o")
    with pytest.raises(ValueError, match=r"SOME_STEPS='4o'"):
        rsm.env_int("SOME_STEPS", 7)


# ---------------------------------------------------------------------------
# Stale-"failed" recovery (crash -> resume -> state flips back to running)
# ---------------------------------------------------------------------------
def test_progress_heartbeat_recovers_stale_failed_state(tmp_path):
    """A crashed shard writes state='failed'; when progress resumes on the
    shared doc, the next heartbeat must reclaim it as 'running' -- otherwise
    the bench watcher ignores a run that is actually advancing."""
    d = str(tmp_path)
    orch = RunStatus(run="camp10m", kind="sft", total_steps=100, bench_every=10, dir=d)
    orch.update(step=40, force=True)

    # A chunk process crashes and stamps the shared doc as failed.
    chunk = RunStatus(run="camp10m", kind="sft", dir=d)
    chunk.fail(error="shard exited")
    doc = _read(rsm.doc_path("camp10m", d))
    assert doc["state"] == "failed" and doc["error"] == "shard exited"

    # Training resumes: the orchestrator's heartbeat reports progress.
    orch.update(step=41, force=True)
    doc = _read(rsm.doc_path("camp10m", d))
    assert doc["state"] == "running"
    assert doc["error"] is None
    assert "finished_at" not in doc
    assert doc["done"] is False


def test_heartbeat_without_progress_does_not_unfail(tmp_path):
    """A write that carries no progress fields must not clear a real failure."""
    d = str(tmp_path)
    rs = RunStatus(run="deadrun", kind="sft", dir=d)
    rs.fail(error="boom")
    rs.update(note="just a field", force=True)  # no step/phase/metrics
    doc = _read(rsm.doc_path("deadrun", d))
    assert doc["state"] == "failed" and doc["error"] == "boom"


def test_finish_and_fail_still_win_over_recovery(tmp_path):
    """Explicit state writes (finish/fail) are never overridden by recovery."""
    d = str(tmp_path)
    rs = RunStatus(run="fin", kind="sft", dir=d)
    rs.update(step=5, force=True)
    rs.finish(note="ok")
    doc = _read(rsm.doc_path("fin", d))
    assert doc["state"] == "done" and doc["done"] is True


def test_watcher_discovers_fresh_failed_doc_and_skips_dead_one(tmp_path, monkeypatch, capsys):
    """bench_watcher trusts progress freshness over a possibly stale 'failed'
    state: a recently-updated failed doc is watched; a dead one is skipped
    loudly (once)."""
    d = str(tmp_path)
    monkeypatch.setenv("RUN_STATUS_DIR", d)
    from chess_trainer import bench_watcher as bw

    # Fresh "failed" doc (just written -> age ~0): should be discovered.
    fresh = RunStatus(run="freshfail", kind="sft", total_steps=10, bench_every=5, dir=d)
    fresh.fail(error="old shard exit")

    # Dead "failed" doc: force an old updated_ts on disk.
    dead = RunStatus(run="deadfail", kind="sft", total_steps=10, bench_every=5, dir=d)
    dead.fail(error="really dead")
    p = rsm.doc_path("deadfail", d)
    doc = _read(p)
    doc["updated_ts"] = doc["updated_ts"] - (rsm.STALE_SECS + 100)
    with open(p, "w") as f:
        json.dump(doc, f)

    bw._skip_warned.clear()
    known = {}
    bw._discover_lanes(known)
    out = capsys.readouterr().out
    assert "freshfail" in known
    assert "deadfail" not in known
    assert "treating the state as stale" in out
    assert "skipping run deadfail" in out

    # The dead-doc warning fires once, not every poll.
    bw._discover_lanes(known)
    out2 = capsys.readouterr().out
    assert "skipping run deadfail" not in out2

def test_torn_doc_with_garbage_tail_is_recovered(tmp_path, capsys):
    """A valid-prefix-plus-garbage doc (the old non-atomic failure) is
    recovered with a loud warning instead of being treated as absent."""
    rs = RunStatus("torn", "sft", total_steps=10, dir=str(tmp_path))
    rs.update(step=4, force=True)
    p = rsm.doc_path("torn", str(tmp_path))
    with open(p, "a") as f:
        f.write('}\n  "leftover": tail garbage')
    doc = rsm.load_run("torn", str(tmp_path))
    assert doc is not None and doc["step"] == 4
    assert "trailing garbage" in capsys.readouterr().err
    # attaching writer also recovers (read-merge-write does not lose fields)
    rs2 = RunStatus("torn", "sft", dir=str(tmp_path))
    doc = rsm.load_run("torn", str(tmp_path))
    assert doc["sessions"] == 2 and doc["step"] == 4


def test_suspect_bench_marked_in_cli_and_skipped_by_trend(tmp_path, capsys):
    d = str(tmp_path)
    rs = RunStatus(run="sus", kind="sft", total_steps=100, bench_every=10, dir=d)
    rs.update(step=35, force=True)
    # Healthy improving trend, then a corrupted (suspect) eval that would
    # otherwise read as a decline.
    rs.record_bench(step=10, greedy={"completion_rate": 0.4, "legal_rate": 0.9})
    rs.record_bench(step=20, greedy={"completion_rate": 0.6, "legal_rate": 0.9})
    rs.record_bench(step=30, greedy={"completion_rate": 0.05, "legal_rate": 0.10})

    doc = rsm.load_run("sus", d)
    assert doc["bench"][-1]["suspect"] is True
    assert "plausibility floor" in doc["bench"][-1]["suspect_reason"]
    # Trend ignores the suspect point instead of reporting a fake decline.
    assert doc["trend"] == "improving"

    assert cli.main(["--dir", d, "--run", "sus"]) == 0
    out = capsys.readouterr().out
    assert "!! SUSPECT" in out
    assert "plausibility floor" in out
    assert "trend improving" in out


def test_trend_all_suspect_is_na():
    hist = [
        {"step": 10, "greedy": {"completion_rate": 0.5}, "suspect": True},
        {"step": 20, "greedy": {"completion_rate": 0.3}, "suspect": True},
    ]
    assert rsm.bench_trend(hist) == "n/a"

def test_unparseable_doc_warns_and_is_absent(tmp_path, capsys):
    p = rsm.doc_path("junk", str(tmp_path))
    os.makedirs(str(tmp_path), exist_ok=True)
    with open(p, "w") as f:
        f.write("{{{ not json at all")
    assert rsm.load_run("junk", str(tmp_path)) is None
    assert "unparseable" in capsys.readouterr().err

def test_doc_write_leaves_no_tmp_and_is_strict_json(tmp_path):
    rs = RunStatus("clean", "sft", dir=str(tmp_path))
    rs.update(step=1, force=True)
    leftovers = [n for n in os.listdir(tmp_path) if ".tmp" in n]
    assert leftovers == []
    with open(rsm.doc_path("clean", str(tmp_path))) as f:
        json.loads(f.read())  # strict parse
