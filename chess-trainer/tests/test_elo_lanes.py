"""Parallel Elo ladders under one machine budget (task #465).

A ladder takes ~40-60 minutes per checkpoint and every driver ran them one at
a time, so an A/B cost two ladders of wall-clock for two independent sets of
games. ``elo_lanes`` fans them out -- but unlike benches, ladders each spawn
their own Stockfish, so the lane count is capped by the machine's cores, not
just by the request. Covered here with injected fakes: the core budget, the
adoption match (policy + rungs + games), never annotating the registry by
accident, disjoint rung caches, and the A/B comparison verdicts.
"""

from __future__ import annotations

import pytest

from chess_trainer import elo_lanes
from chess_trainer.elo_lanes import EloJob


def _job(name: str, levels: str = "1320,1500", games: int = 10) -> EloJob:
    return EloJob(sampler_path=f"tinker://{name}", run_id=f"elo_ab_t_{name}",
                  levels=levels, games=games, policy="vote1", label=name)


class FakeProc:
    def __init__(self, rc: int = 0, polls_until_done: int = 1):
        self.rc, self.left, self.pid = rc, polls_until_done, 777

    def poll(self):
        if self.left > 0:
            self.left -= 1
            return None
        return self.rc


class Harness:
    def __init__(self):
        self.rated: dict[str, dict] = {}
        self.live_external: set[str] = set()
        self.launches: list[EloJob] = []
        self.concurrent_high = 0
        self._procs: dict[EloJob, FakeProc] = {}
        self.plan: dict[str, list[FakeProc]] = {}
        self.record_on_exit: dict[str, bool] = {}

    def adopt(self, job: EloJob):
        return self.rated.get(job.run_id)

    def live(self, job: EloJob):
        return job.run_id in self.live_external

    def launch(self, job: EloJob):
        self.launches.append(job)
        proc = (self.plan[job.run_id].pop(0) if self.plan.get(job.run_id)
                else FakeProc(rc=0, polls_until_done=1))
        self._procs[job] = proc
        return proc

    def sleep(self, _secs):
        self.concurrent_high = max(
            self.concurrent_high,
            len([p for p in self._procs.values() if p.left > 0]))
        for job, p in self._procs.items():
            if p.left == 1 and p.rc == 0 and self.record_on_exit.get(job.run_id, True):
                self.rated[job.run_id] = {"elo": {"elo": 1400,
                                                  "display": "~1400"}}

    def run(self, jobs, lanes=2, **kw):
        return elo_lanes.run_ladders(
            jobs, lanes=lanes, poll=0, launch=self.launch, adopt_fn=self.adopt,
            live_fn=self.live, sleep=self.sleep, **kw)


# --------------------------------------------------------------------------- #
# Machine budget
# --------------------------------------------------------------------------- #
def test_lane_count_is_capped_by_the_machine_not_just_the_request(monkeypatch):
    monkeypatch.setenv("ELO_CORES_PER_LANE", "2")
    assert elo_lanes.lane_count(4, cores=8) == 4
    assert elo_lanes.lane_count(4, cores=4) == 2
    assert elo_lanes.lane_count(4, cores=2) == 1
    assert elo_lanes.lane_count(4, cores=1) == 1, "never below one lane"


def test_lane_count_env_and_floor(monkeypatch):
    monkeypatch.delenv("ELO_LANES", raising=False)
    monkeypatch.setenv("ELO_CORES_PER_LANE", "1")
    assert elo_lanes.lane_count(cores=64) == elo_lanes.DEFAULT_LANES
    monkeypatch.setenv("ELO_LANES", "3")
    assert elo_lanes.lane_count(cores=64) == 3
    monkeypatch.setenv("ELO_LANES", "0")
    assert elo_lanes.lane_count(cores=64) == 1


def test_stockfish_threads_default_to_one_so_the_budget_is_real(monkeypatch):
    monkeypatch.delenv("ELO_SF_THREADS", raising=False)
    assert elo_lanes.sf_threads() == 1
    monkeypatch.setenv("ELO_SF_THREADS", "2")
    assert elo_lanes.sf_threads() == 2


def test_usable_cores_is_at_least_one():
    assert elo_lanes.usable_cores() >= 1


# --------------------------------------------------------------------------- #
# Scheduling
# --------------------------------------------------------------------------- #
def test_both_arms_of_an_ab_are_rated_at_once():
    h = Harness()
    res = h.run([_job("a"), _job("b")], lanes=2)
    assert h.concurrent_high == 2
    assert set(res) == {"elo_ab_t_a", "elo_ab_t_b"}


def test_finished_ladders_are_adopted_not_replayed():
    h = Harness()
    h.rated["elo_ab_t_a"] = {"elo": {"elo": 1300, "display": "~1300"}}
    res = h.run([_job("a"), _job("b")])
    assert [j.label for j in h.launches] == ["b"]
    assert res["elo_ab_t_a"]["elo"]["elo"] == 1300


def test_live_ladder_is_parked_not_duplicated():
    h = Harness()
    h.live_external.add("elo_ab_t_a")
    ticks = {"n": 0}
    real_sleep = h.sleep

    def sleep(secs):
        real_sleep(secs)
        ticks["n"] += 1
        if ticks["n"] == 2:
            h.rated["elo_ab_t_a"] = {"elo": {"elo": 1350, "display": "~1350"}}
    res = elo_lanes.run_ladders([_job("a")], lanes=2, poll=0, launch=h.launch,
                                adopt_fn=h.adopt, live_fn=h.live, sleep=sleep)
    assert not h.launches
    assert res["elo_ab_t_a"]["elo"]["elo"] == 1350


def test_crashed_ladder_is_relaunched_and_resumes_from_its_rung_cache():
    h = Harness()
    h.plan["elo_ab_t_a"] = [FakeProc(rc=1), FakeProc(rc=0)]
    res = h.run([_job("a")])
    assert len(h.launches) == 2
    assert res["elo_ab_t_a"]["elo"]["elo"] == 1400


def test_persistent_failure_is_fatal():
    h = Harness()
    h.plan["elo_ab_t_a"] = [FakeProc(rc=1) for _ in range(4)]
    with pytest.raises(SystemExit, match="failed 3 times"):
        h.run([_job("a")], max_attempts=3)


def test_clean_exit_without_a_rating_is_loudly_fatal():
    h = Harness()
    h.record_on_exit["elo_ab_t_a"] = False
    with pytest.raises(SystemExit, match="recorded no ladder"):
        h.run([_job("a")])


def test_two_ladders_may_never_share_a_run_id():
    """Rung cache, bench log and status doc are all keyed by run id."""
    h = Harness()
    dup = EloJob(sampler_path="t://b", run_id="elo_ab_t_a", levels="1320",
                 games=10, label="b")
    with pytest.raises(SystemExit, match="duplicate run ids"):
        h.run([_job("a"), dup])


# --------------------------------------------------------------------------- #
# Adoption matching + the annotation guard
# --------------------------------------------------------------------------- #
def test_landed_matches_on_policy_rungs_and_games(monkeypatch):
    rows = [{"source": "elo_ladder",
             "elo_ladder": {"policy": "vote1",
                            "levels": [{"opponent": "1320", "games": 10},
                                       {"opponent": "1500", "games": 10}],
                            "elo": {"elo": 1400}}}]
    monkeypatch.setattr(elo_lanes.run_status, "load_bench", lambda r: rows)
    assert elo_lanes.landed("r", "vote1", ["1320", "1500"], 10)
    assert elo_lanes.landed("r", "vote11", ["1320", "1500"], 10) is None
    assert elo_lanes.landed("r", "vote1", ["1320", "1700"], 10) is None
    assert elo_lanes.landed("r", "vote1", ["1320", "1500"], 50) is None
    assert elo_lanes.landed("r", None, ["1320", "1500"], 10), "policy optional"


def test_a_lane_never_annotates_the_registry_unless_asked(monkeypatch):
    """A short A/B ladder annotated onto a production entry REPLACES its
    full-length rating, so annotation is opt-in only."""
    captured: dict[str, str] = {}

    class P:
        pid = 1

        def poll(self):
            return 0

    def fake_popen(cmd, env=None, **kw):
        captured.update(env or {})
        return P()

    monkeypatch.setattr(elo_lanes.subprocess, "Popen", fake_popen)
    monkeypatch.setenv("ELO_CHECKPOINT_ID", "prod-ckpt")
    elo_lanes._launch(_job("a"))
    assert "ELO_CHECKPOINT_ID" not in captured
    assert captured["ELO_SAMPLER"] == "tinker://a"
    assert captured["ELO_SF_THREADS"] == "1"
    assert captured["RUN_LANE"] == "rate:a"

    captured.clear()
    job = EloJob(sampler_path="t://b", run_id="r2", levels="1320", games=10,
                 checkpoint_id="fresh-ckpt", label="b")
    elo_lanes._launch(job)
    assert captured["ELO_CHECKPOINT_ID"] == "fresh-ckpt"


# --------------------------------------------------------------------------- #
# A/B comparison
# --------------------------------------------------------------------------- #
def _arm(elo, lo, hi, calls=1.0):
    return {"elo": {"elo": elo, "ci_low": lo, "ci_high": hi,
                    "display": f"~{elo}"},
            "move_cost": {"calls_per_move": calls, "tokens_per_move": 100 * calls,
                          "seconds_per_move": calls}}


def test_overlapping_cis_are_a_match_not_a_win():
    rep = elo_lanes.compare_arms({"ctl": _arm(1400, 1300, 1500),
                                  "arm": _arm(1450, 1350, 1550)})
    c = rep["comparison"]["arm"]
    assert c["delta_elo"] == 50
    assert c["ci_overlap"] is True
    assert c["verdict"].startswith("MATCH")


def test_separated_cis_are_a_verdict_with_a_price():
    rep = elo_lanes.compare_arms({"ctl": _arm(1400, 1350, 1450),
                                  "arm": _arm(1600, 1550, 1650, calls=6.0)})
    c = rep["comparison"]["arm"]
    assert c["delta_elo"] == 200 and c["ci_overlap"] is False
    assert c["verdict"] == "WIN"
    assert c["cost_multiple_calls"] == 6.0
    assert c["cost_multiple_tokens"] == 6.0


def test_three_arms_all_compare_against_the_control():
    rep = elo_lanes.compare_arms({"ctl": _arm(1400, 1350, 1450),
                                  "x": _arm(1300, 1250, 1340),
                                  "y": _arm(1500, 1460, 1550)})
    assert rep["control"] == "ctl"
    assert set(rep["comparison"]) == {"x", "y"}
    assert rep["comparison"]["x"]["verdict"] == "LOSS"
    assert rep["comparison"]["y"]["verdict"] == "WIN"


def test_search_ab_arms_are_lane_jobs_with_distinct_rung_caches():
    from chess_trainer import search_ab
    jobs = [search_ab.arm_job(a, sampler_path="t://ck", levels="1320,1500",
                              games=40, run_id=f"elo_ab_{a}_ck")
            for a in ("oneply", "search")]
    assert len({j.run_id for j in jobs}) == 2
    assert all(j.checkpoint_id is None for j in jobs), "no registry annotation"
    envs = [dict(j.env) for j in jobs]
    assert envs[0]["ENGINE_SEARCH"] == "0" and envs[1]["ENGINE_SEARCH"] == "1"
