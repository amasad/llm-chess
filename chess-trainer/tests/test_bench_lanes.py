"""The shared bench-lane fan-out (task #446).

A multi-arm campaign's scoring tail used to be strictly serial; bench_lanes
runs up to BENCH_LANES frozen-checkpoint benches at once and adopts whatever
an out-of-band lane already finished. The scheduler is exercised here with
injected fakes (no subprocesses, no Tinker): adoption-first, the lane cap,
parking on live external lanes, taking back dead ones, crash-then-resume
relaunches, and the loud failures (missing annotation, duplicate jobs).
"""

from __future__ import annotations

import pytest

from chess_trainer import bench_lanes
from chess_trainer.bench_lanes import BenchJob


def _job(ckpt: str, key: str = "wide_bench", games: int = 50) -> BenchJob:
    return BenchJob(checkpoint_id=ckpt, sampler_path=f"tinker://{ckpt}",
                    key=key, games=games, label=f"{ckpt}:{key}")


class FakeProc:
    """A Popen stand-in whose exit is scheduled in poll() calls."""

    def __init__(self, rc: int = 0, polls_until_done: int = 1):
        self.rc = rc
        self.left = polls_until_done
        self.pid = 12345

    def poll(self):
        if self.left > 0:
            self.left -= 1
            return None
        return self.rc


class Harness:
    """Fake registry + launcher: a launched job's result 'lands' when the
    fake process exits 0 (unless told otherwise)."""

    def __init__(self):
        self.registry: dict[tuple[str, str], dict] = {}
        self.live_external: set[tuple[str, str]] = set()
        self.launches: list[BenchJob] = []
        self.concurrent_high = 0
        self._procs: dict[BenchJob, FakeProc] = {}
        self.plan: dict[tuple[str, str], list[FakeProc]] = {}  # per-job script
        self.annotate_on_exit: dict[tuple[str, str], bool] = {}

    def adopt(self, job: BenchJob):
        got = self.registry.get((job.checkpoint_id, job.key))
        if got and got.get("games", 0) >= job.games:
            return got
        return None

    def live(self, job: BenchJob):
        return (job.checkpoint_id, job.key) in self.live_external

    def launch(self, job: BenchJob):
        self.launches.append(job)
        k = (job.checkpoint_id, job.key)
        proc = (self.plan[k].pop(0) if self.plan.get(k)
                else FakeProc(rc=0, polls_until_done=1))
        self._procs[job] = proc
        return proc

    def sleep(self, _secs):
        # One 'tick': count concurrency and land results for exiting procs.
        running = [j for j, p in self._procs.items() if p.left > 0 or p.poll() is None]
        self.concurrent_high = max(self.concurrent_high,
                                   len([p for p in self._procs.values() if p.left > 0]))
        for job, p in self._procs.items():
            if p.left == 1 and p.rc == 0:
                k = (job.checkpoint_id, job.key)
                if self.annotate_on_exit.get(k, True):
                    self.registry[k] = {"games": job.games, "greedy": {}}

    def run(self, jobs, lanes=2, **kw):
        return bench_lanes.run_benches(
            jobs, lanes=lanes, poll=0,
            launch=self.launch, adopt_fn=self.adopt, live_fn=self.live,
            sleep=self.sleep, **kw)


def test_already_annotated_jobs_are_adopted_without_launching():
    h = Harness()
    jobs = [_job("a"), _job("b")]
    h.registry[("a", "wide_bench")] = {"games": 50, "greedy": {}}
    h.registry[("b", "wide_bench")] = {"games": 60, "greedy": {}}
    res = h.run(jobs)
    assert not h.launches
    assert set(res) == {("a", "wide_bench"), ("b", "wide_bench")}


def test_a_smaller_smoke_annotation_does_not_satisfy_a_bigger_request():
    h = Harness()
    h.registry[("a", "wide_bench")] = {"games": 20, "greedy": {}}
    res = h.run([_job("a", games=50)])
    assert len(h.launches) == 1
    assert res[("a", "wide_bench")]["games"] == 50


def test_lane_cap_is_respected_and_every_job_lands():
    h = Harness()
    jobs = [_job(c) for c in "abcd"]
    res = h.run(jobs, lanes=2)
    assert len(h.launches) == 4
    assert h.concurrent_high <= 2
    assert set(res) == {(c, "wide_bench") for c in "abcd"}


def test_lanes_1_is_the_serial_fallback():
    h = Harness()
    res = h.run([_job("a"), _job("b"), _job("c")], lanes=1)
    assert h.concurrent_high <= 1
    assert [j.checkpoint_id for j in h.launches] == ["a", "b", "c"]
    assert len(res) == 3


def test_live_external_lane_is_parked_not_duplicated_then_adopted():
    h = Harness()
    k = ("a", "wide_bench")
    h.live_external.add(k)
    ticks = {"n": 0}
    real_sleep = h.sleep

    def sleep(secs):
        real_sleep(secs)
        ticks["n"] += 1
        if ticks["n"] == 2:      # the out-of-band lane finishes
            h.registry[k] = {"games": 50, "greedy": {}}
    res = bench_lanes.run_benches(
        [_job("a")], lanes=2, poll=0, launch=h.launch,
        adopt_fn=h.adopt, live_fn=h.live, sleep=sleep)
    assert not h.launches, "must never duplicate a live lane"
    assert res[k]["games"] == 50


def test_surviving_campaign_lane_is_parked_and_adopted(
    monkeypatch,
):
    job = _job("a", key="wide_bench_argmax")
    result = {}
    launches = []
    slept = {"done": False}

    def load_run(run_id):
        if run_id == job.run_id and not slept["done"]:
            return {"state": "running", "age_secs": 0}
        return {"state": "done"}

    monkeypatch.setattr(bench_lanes.run_status, "load_run", load_run)
    monkeypatch.setattr(
        bench_lanes.run_status,
        "lane_pid_alive",
        lambda run_id: run_id == job.run_id and not slept["done"],
    )

    def adopt(candidate):
        return result.get((candidate.checkpoint_id, candidate.key))

    def sleep(_seconds):
        slept["done"] = True
        result[(job.checkpoint_id, job.key)] = {
            "games": job.games,
            "greedy": {},
        }

    landed = bench_lanes.run_benches(
        [job],
        lanes=1,
        poll=0,
        launch=lambda candidate: launches.append(candidate),
        adopt_fn=adopt,
        sleep=sleep,
    )
    assert launches == []
    assert landed[(job.checkpoint_id, job.key)]["games"] == job.games


def test_dead_external_lane_is_taken_back_and_run_locally():
    h = Harness()
    k = ("a", "wide_bench")
    h.live_external.add(k)
    real_sleep = h.sleep

    def sleep(secs):
        real_sleep(secs)
        h.live_external.discard(k)   # the lane's workflow gets reaped
    res = bench_lanes.run_benches(
        [_job("a")], lanes=2, poll=0, launch=h.launch,
        adopt_fn=h.adopt, live_fn=h.live, sleep=sleep)
    assert len(h.launches) == 1
    assert res[k]["games"] == 50


def test_crashed_lane_is_relaunched_and_resumes():
    h = Harness()
    k = ("a", "wide_bench")
    h.plan[k] = [FakeProc(rc=1, polls_until_done=1),   # dies once
                 FakeProc(rc=0, polls_until_done=1)]   # resume succeeds
    res = h.run([_job("a")])
    assert len(h.launches) == 2, "a dead lane is relaunched (game-cache resume)"
    assert res[k]["games"] == 50


def test_persistent_failure_is_fatal_after_max_attempts():
    h = Harness()
    k = ("a", "wide_bench")
    h.plan[k] = [FakeProc(rc=1) for _ in range(3)]
    with pytest.raises(SystemExit, match="failed 3 times"):
        h.run([_job("a")], max_attempts=3)


def test_crash_after_annotating_still_counts_as_done():
    h = Harness()
    k = ("a", "wide_bench")
    proc = FakeProc(rc=137, polls_until_done=1)
    h.plan[k] = [proc]
    real_sleep = h.sleep

    def sleep(secs):
        real_sleep(secs)
        if proc.left == 0:
            h.registry[k] = {"games": 50, "greedy": {}}  # landed before the kill
    res = bench_lanes.run_benches(
        [_job("a")], lanes=2, poll=0, launch=h.launch,
        adopt_fn=h.adopt, live_fn=h.live, sleep=sleep)
    assert len(h.launches) == 1
    assert res[k]["games"] == 50


def test_clean_exit_without_annotation_is_loudly_fatal():
    h = Harness()
    h.annotate_on_exit[("a", "wide_bench")] = False   # key/env mismatch
    with pytest.raises(SystemExit, match="left no metrics.wide_bench"):
        h.run([_job("a")])


def test_duplicate_checkpoint_key_jobs_are_refused():
    h = Harness()
    with pytest.raises(SystemExit, match="duplicate"):
        h.run([_job("a"), _job("a")])


def test_lane_count_env_and_floor(monkeypatch):
    monkeypatch.delenv("BENCH_LANES", raising=False)
    assert bench_lanes.lane_count() == bench_lanes.DEFAULT_LANES
    monkeypatch.setenv("BENCH_LANES", "4")
    assert bench_lanes.lane_count() == 4
    monkeypatch.setenv("BENCH_LANES", "0")
    assert bench_lanes.lane_count() == 1
    assert bench_lanes.lane_count(3) == 3


def test_campaign_run_id_never_matches_the_standalone_lane_id():
    from chess_trainer import wide_bench
    job = _job("ckpt-1", key="wide_bench_argmax")
    assert job.run_id == "wide_bench_argmax_ckpt-1"
    assert job.run_id != wide_bench.lane_run_id("ckpt-1", "wide_bench_argmax")


def test_cotdose_fans_out_two_jobs_per_arm():
    from chess_trainer import cotdose_run as c
    arms_out = {a: {"checkpoint_id": f"ck_{a}", "sampler_path": f"t://{a}"}
                for a, _, _, _ in c.ARMS}
    jobs = c._bench_jobs(arms_out)
    assert len(jobs) == 2 * len(c.ARMS)
    keys = {(j.checkpoint_id, j.key) for j in jobs}
    assert len(keys) == len(jobs), "jobs must be unique per (checkpoint, key)"
    argmax = [j for j in jobs if j.key == "wide_bench_argmax"]
    assert all(("WIDE_BENCH_ARGMAX", "1") in j.env for j in argmax)
    assert all(j.key == "wide_bench" and not j.env
               for j in jobs if j not in argmax)
