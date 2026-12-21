"""The shared arm-training fan-out (task #465).

Campaign runners trained their A/B arms in a strictly serial subprocess loop,
so an N-arm sweep cost the SUM of its arms in wall-clock. ``train_lanes`` runs
up to TRAIN_LANES of them at once. The scheduler is exercised here with
injected fakes (no subprocesses, no provider): adoption-first (which is what
makes a reboot resume EVERY incomplete arm at once), the lane cap, parking on
a live out-of-band trainer, taking a dead one back, crash-then-resume
relaunches, and the loud failures (no checkpoint on a clean exit, arms sharing
a checkpoint namespace).
"""

from __future__ import annotations

import pytest

from chess_trainer import train_lanes
from chess_trainer.train_lanes import TrainJob


def _job(arm: str, steps: int = 100) -> TrainJob:
    return TrainJob(arm=arm, prefix=f"{arm}_", steps=steps,
                    dataset_path=f"/tmp/{arm}.jsonl",
                    status_path=f"/tmp/{arm}_status.json",
                    run_id=f"camp_{arm}", campaign="camp", label=f"camp:{arm}")


class FakeProc:
    """A Popen stand-in whose exit is scheduled in poll() calls."""

    def __init__(self, rc: int = 0, polls_until_done: int = 1):
        self.rc = rc
        self.left = polls_until_done
        self.pid = 4242

    def poll(self):
        if self.left > 0:
            self.left -= 1
            return None
        return self.rc


class Harness:
    """Fake status docs + launcher: an arm's checkpoint 'lands' when its fake
    process exits 0 (unless told otherwise)."""

    def __init__(self):
        self.trained: dict[str, dict] = {}
        self.live_external: set[str] = set()
        self.launches: list[TrainJob] = []
        self.concurrent_high = 0
        self.preflight_calls: list[str] = []
        self._procs: dict[TrainJob, FakeProc] = {}
        self.plan: dict[str, list[FakeProc]] = {}
        self.finalize_on_exit: dict[str, bool] = {}

    def adopt(self, job: TrainJob):
        return self.trained.get(job.arm)

    def live(self, job: TrainJob):
        return job.arm in self.live_external

    def launch(self, job: TrainJob):
        self.launches.append(job)
        proc = (self.plan[job.arm].pop(0) if self.plan.get(job.arm)
                else FakeProc(rc=0, polls_until_done=1))
        self._procs[job] = proc
        return proc

    def preflight(self, job: TrainJob) -> bool:
        self.preflight_calls.append(job.arm)
        return True

    def sleep(self, _secs):
        self.concurrent_high = max(
            self.concurrent_high,
            len([p for p in self._procs.values() if p.left > 0]))
        for job, p in self._procs.items():
            if p.left == 1 and p.rc == 0 and self.finalize_on_exit.get(job.arm, True):
                self.trained[job.arm] = {"done": True,
                                         "checkpoint_id": f"ck_{job.arm}",
                                         "sampler_path": f"t://{job.arm}"}

    def run(self, jobs, lanes=2, **kw):
        return train_lanes.run_trainings(
            jobs, lanes=lanes, poll=0, launch=self.launch, adopt_fn=self.adopt,
            live_fn=self.live, sleep=self.sleep, **kw)


def test_already_trained_arms_are_adopted_without_launching():
    h = Harness()
    for arm in ("a", "b"):
        h.trained[arm] = {"done": True, "checkpoint_id": f"ck_{arm}",
                          "sampler_path": f"t://{arm}"}
    res = h.run([_job("a"), _job("b")])
    assert not h.launches
    assert set(res) == {"a", "b"}


def test_reboot_resume_relaunches_every_incomplete_arm_not_just_the_first():
    """The whole point of the change: after a restart, arm 2 and arm 3 do not
    wait for each other just because arm 1 happened to finish first."""
    h = Harness()
    h.trained["a"] = {"done": True, "checkpoint_id": "ck_a",
                      "sampler_path": "t://a"}
    res = h.run([_job("a"), _job("b"), _job("c")], lanes=2)
    assert [j.arm for j in h.launches] == ["b", "c"]
    assert h.concurrent_high == 2, "both incomplete arms train at the same time"
    assert set(res) == {"a", "b", "c"}


def test_lane_cap_is_respected_and_every_arm_lands():
    h = Harness()
    res = h.run([_job(a) for a in "abcd"], lanes=2)
    assert len(h.launches) == 4
    assert h.concurrent_high <= 2
    assert set(res) == set("abcd")


def test_lanes_1_is_the_serial_fallback():
    h = Harness()
    res = h.run([_job(a) for a in "abc"], lanes=1)
    assert h.concurrent_high <= 1
    assert [j.arm for j in h.launches] == ["a", "b", "c"]
    assert len(res) == 3


def test_live_external_trainer_is_parked_not_duplicated():
    h = Harness()
    h.live_external.add("a")
    ticks = {"n": 0}
    real_sleep = h.sleep

    def sleep(secs):
        real_sleep(secs)
        ticks["n"] += 1
        if ticks["n"] == 2:
            h.trained["a"] = {"done": True, "checkpoint_id": "ck_a",
                              "sampler_path": "t://a"}
    res = train_lanes.run_trainings(
        [_job("a")], lanes=2, poll=0, launch=h.launch, adopt_fn=h.adopt,
        live_fn=h.live, sleep=sleep)
    assert not h.launches, "two trainers on one prefix would fight over state"
    assert res["a"]["checkpoint_id"] == "ck_a"


def test_dead_external_trainer_is_taken_back():
    h = Harness()
    h.live_external.add("a")
    real_sleep = h.sleep

    def sleep(secs):
        real_sleep(secs)
        h.live_external.discard("a")     # its workflow got reaped
    res = train_lanes.run_trainings(
        [_job("a")], lanes=2, poll=0, launch=h.launch, adopt_fn=h.adopt,
        live_fn=h.live, sleep=sleep)
    assert len(h.launches) == 1
    assert res["a"]["checkpoint_id"] == "ck_a"


def test_crashed_lane_is_relaunched_and_resumes():
    h = Harness()
    h.plan["a"] = [FakeProc(rc=1, polls_until_done=1),
                   FakeProc(rc=0, polls_until_done=1)]
    res = h.run([_job("a")])
    assert len(h.launches) == 2, "a dead lane resumes from its state checkpoint"
    assert res["a"]["checkpoint_id"] == "ck_a"


def test_persistent_failure_is_fatal_after_max_attempts():
    h = Harness()
    h.plan["a"] = [FakeProc(rc=1) for _ in range(4)]
    with pytest.raises(SystemExit, match="failed 3 times"):
        h.run([_job("a")], max_attempts=3)


def test_crash_after_finalizing_still_counts_as_done():
    h = Harness()
    proc = FakeProc(rc=137, polls_until_done=1)
    h.plan["a"] = [proc]
    real_sleep = h.sleep

    def sleep(secs):
        real_sleep(secs)
        if proc.left == 0:
            h.trained["a"] = {"done": True, "checkpoint_id": "ck_a",
                              "sampler_path": "t://a"}
    res = train_lanes.run_trainings(
        [_job("a")], lanes=2, poll=0, launch=h.launch, adopt_fn=h.adopt,
        live_fn=h.live, sleep=sleep)
    assert len(h.launches) == 1
    assert res["a"]["checkpoint_id"] == "ck_a"


def test_clean_exit_without_a_checkpoint_is_loudly_fatal():
    h = Harness()
    h.finalize_on_exit["a"] = False
    with pytest.raises(SystemExit, match="not marked done with a checkpoint"):
        h.run([_job("a")])


def test_preflight_gates_every_launch_and_can_abort():
    h = Harness()
    res = h.run([_job("a"), _job("b")], preflight=h.preflight)
    assert sorted(h.preflight_calls) == ["a", "b"]
    assert len(res) == 2

    h2 = Harness()
    with pytest.raises(SystemExit, match="preflight refused"):
        h2.run([_job("a")], preflight=lambda job: False)
    assert not h2.launches


@pytest.mark.parametrize("field,jobs", [
    ("arm", [_job("a"), _job("a")]),
    ("prefix", [_job("a"), TrainJob(arm="b", prefix="a_", steps=1,
                                    dataset_path="/tmp/b.jsonl",
                                    status_path="/tmp/b.json", run_id="camp_b")]),
    ("status_path", [_job("a"), TrainJob(arm="b", prefix="b_", steps=1,
                                         dataset_path="/tmp/b.jsonl",
                                         status_path="/tmp/a_status.json",
                                         run_id="camp_b")]),
    ("run_id", [_job("a"), TrainJob(arm="b", prefix="b_", steps=1,
                                    dataset_path="/tmp/b.jsonl",
                                    status_path="/tmp/b.json",
                                    run_id="camp_a")]),
])
def test_arms_may_never_share_a_namespace(field, jobs):
    h = Harness()
    with pytest.raises(SystemExit, match=field):
        h.run(jobs)


def test_lane_count_env_and_floor(monkeypatch):
    monkeypatch.delenv("TRAIN_LANES", raising=False)
    assert train_lanes.lane_count() == train_lanes.DEFAULT_LANES
    monkeypatch.setenv("TRAIN_LANES", "3")
    assert train_lanes.lane_count() == 3
    monkeypatch.setenv("TRAIN_LANES", "0")
    assert train_lanes.lane_count() == 1
    assert train_lanes.lane_count(2) == 2


def test_cotdose_arms_are_independent_lanes():
    from chess_trainer import cotdose_run as c
    jobs = c._train_jobs(1000)
    assert len(jobs) == len(c.ARMS)
    for field in ("arm", "prefix", "status_path", "run_id", "dataset_path"):
        seen = [getattr(j, field) for j in jobs]
        assert len(set(seen)) == len(seen), f"arms share a {field}"
    assert all(j.campaign == c.RUN_ID for j in jobs)
    # The serial framing (arm k starts at step k*N of one shared doc) is gone.
    assert all(j.run_id != c.RUN_ID for j in jobs)


def test_status_doc_adoption_requires_a_finished_checkpoint(tmp_path):
    import json
    p = tmp_path / "s.json"
    job = TrainJob(arm="a", prefix="a_", steps=1, dataset_path="d",
                   status_path=str(p), run_id="r")
    assert train_lanes.adopt(job) is None            # no file
    p.write_text(json.dumps({"done": True, "step": 10}))
    assert train_lanes.adopt(job) is None            # done but no checkpoint
    p.write_text(json.dumps({"done": False, "checkpoint_id": "c",
                             "sampler_path": "t://c"}))
    assert train_lanes.adopt(job) is None            # mid-run checkpoint
    p.write_text(json.dumps({"done": True, "checkpoint_id": "c",
                             "sampler_path": "t://c"}))
    assert train_lanes.adopt(job)["checkpoint_id"] == "c"
