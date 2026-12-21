"""Reboot-resume tests for vote_campaign's _campaign loop.

Everything is stubbed (no Tinker, no Stockfish): rl_train.main, the gate
bench, and the final wide bench are fakes. What's under test is the campaign
sidecar contract: a rebooted campaign skips already-benched chunks, resumes
mid-chunk at the first un-checkpointed step, and never trains past a
recorded early stop.
"""

import importlib
import os
import sys

import pytest

from chess_trainer import campaign_resume as cr


@pytest.fixture(autouse=True)
def _isolate_environ():
    snapshot = dict(os.environ)
    yield
    os.environ.clear()
    os.environ.update(snapshot)
    sys.modules.pop("chess_trainer.vote_campaign", None)


class _FakeReport:
    def __init__(self, completion_rate, score=0.0):
        self.completion_rate = completion_rate
        self.score = score

    def as_metrics(self):
        return {"completion_rate": self.completion_rate, "match_score": self.score}


class _FakeRunStatus:
    run = "vote_test"

    def update(self, *a, **k):
        pass

    def record_bench(self, *a, **k):
        pass

    def finish(self, *a, **k):
        pass


def _load_vc(monkeypatch, tmp_path, **env):
    for k in ("CKPT_PREFIX", "RL_REHEARSAL_WEIGHT", "RL_REHEARSAL_BATCH",
              "RL_BOUNDARY_GATE", "RL_VOTE_REWARD", "RL_OUTCOME_WEIGHT",
              "RL_OUTCOME_ROLLOUT_PLIES", "VOTE_CHUNK_STEPS", "VOTE_CHUNKS",
              "RL_STEPS", "RL_RESUME", "RL_INIT_FROM", cr.STATE_FILE_ENV):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv("VOTE_ATTEMPT", "1")
    monkeypatch.setenv("VOTE_STATE_FILE", str(tmp_path / "vote.state.json"))
    monkeypatch.setenv("VOTE_LOG", str(tmp_path / "log.jsonl"))
    monkeypatch.setenv("VOTE_NOTES", str(tmp_path / "notes.md"))
    monkeypatch.setenv("VOTE_WIDE_BENCH_GAMES", "0")  # defer the final wide bench
    for k, v in env.items():
        monkeypatch.setenv(k, v)
    sys.modules.pop("chess_trainer.vote_campaign", None)
    vc = importlib.import_module("chess_trainer.vote_campaign")
    # Campaign geometry normally parsed inside main(); set it directly here.
    vc.CHUNKS = 2
    vc.CHUNK_STEPS = 4
    vc.TOTAL_STEPS = 8
    vc.SAMPLED_FLOOR = 0.60
    return vc


def _stub(vc, monkeypatch, tmp_path, trained, benched, bench_result=(0.15, 0.70)):
    """Stub trainer/bench/registry; record invocations in the given lists."""

    def fake_rl_main(config):
        # Mimic the real contract: checkpoint every step here, bump sidecar.
        steps = int(os.environ["RL_STEPS"])
        offset = int(os.environ["RUN_STEP_OFFSET"])
        trained.append((offset, steps))
        cr.record_steps_done(offset + steps)

    def fake_bench(sampler_path, config, greedy_cache=None, owner_run=None):
        benched.append(sampler_path)
        return _FakeReport(bench_result[0]), _FakeReport(bench_result[1])

    monkeypatch.setattr(vc.rl_train, "main", fake_rl_main)
    monkeypatch.setattr(vc, "_bench", fake_bench)
    monkeypatch.setattr(vc.checkpoints, "load_pointer",
                        lambda key: "tinker://sess/weights/x" if trained else None)
    monkeypatch.setattr(vc.checkpoints, "register_checkpoint",
                        lambda *a, **k: "vote_rl-test0000")


def test_fresh_campaign_trains_all_chunks(monkeypatch, tmp_path):
    vc = _load_vc(monkeypatch, tmp_path)
    trained, benched = [], []
    _stub(vc, monkeypatch, tmp_path, trained, benched)
    vc._campaign(_FakeRunStatus())
    assert trained == [(0, 4), (4, 4)]
    assert len(benched) == 2
    state = cr.load_state(str(tmp_path / "vote.state.json"))
    assert state["steps_done"] == 8 and len(state["results"]) == 2
    assert state["finished"] is True


def test_reboot_mid_chunk_resumes_at_missing_steps(monkeypatch, tmp_path):
    vc = _load_vc(monkeypatch, tmp_path)
    # Simulate the pre-reboot session: chunk 1 benched, chunk 2 has 2 of 4
    # steps checkpointed (the trainer bumped steps_done to 6, then died).
    state_path = str(tmp_path / "vote.state.json")
    cr.save_state(state_path, {
        "attempt": 1, "steps_done": 6,
        "results": [{"chunk": 1, "steps_total": 4, "sampler_path": "s1",
                     "greedy": {"completion_rate": 0.15, "match_score": 0.0},
                     "sampled": {"completion_rate": 0.70, "match_score": 0.0}}],
        "primary_history": [0.70, 0.70],
        "prev_greedy": 0.15, "prev_sampled": 0.70,
    })
    trained, benched = [], []
    _stub(vc, monkeypatch, tmp_path, trained, benched)
    monkeypatch.setattr(vc.checkpoints, "load_pointer",
                        lambda key: "tinker://sess/weights/x")  # frontier exists
    vc._campaign(_FakeRunStatus())
    # Only the 2 missing steps of chunk 2 were trained; chunk 1 never redone.
    assert trained == [(6, 2)]
    assert len(benched) == 1
    state = cr.load_state(state_path)
    assert state["steps_done"] == 8 and len(state["results"]) == 2


def test_reboot_after_training_before_bench_only_benches(monkeypatch, tmp_path):
    vc = _load_vc(monkeypatch, tmp_path)
    state_path = str(tmp_path / "vote.state.json")
    cr.save_state(state_path, {"attempt": 1, "steps_done": 4, "results": []})
    trained, benched = [], []
    _stub(vc, monkeypatch, tmp_path, trained, benched)
    monkeypatch.setattr(vc.checkpoints, "load_pointer",
                        lambda key: "tinker://sess/weights/x")
    vc._campaign(_FakeRunStatus())
    # Chunk 1: zero training (all 4 steps checkpointed), straight to bench.
    assert trained == [(4, 4)]  # only chunk 2 trained
    assert len(benched) == 2


def test_recorded_early_stop_survives_reboot(monkeypatch, tmp_path):
    vc = _load_vc(monkeypatch, tmp_path)
    state_path = str(tmp_path / "vote.state.json")
    cr.save_state(state_path, {
        "attempt": 1, "steps_done": 4, "stopped": "fell below the floor",
        "results": [{"chunk": 1, "steps_total": 4, "sampler_path": "s1",
                     "greedy": {"completion_rate": 0.15, "match_score": 0.0},
                     "sampled": {"completion_rate": 0.50, "match_score": 0.0}}],
        "primary_history": [0.70, 0.50],
    })
    trained, benched = [], []
    _stub(vc, monkeypatch, tmp_path, trained, benched)
    vc._campaign(_FakeRunStatus())
    assert trained == [] and benched == []  # never trains past a stop


def test_stale_sidecar_from_other_attempt_is_ignored(monkeypatch, tmp_path):
    vc = _load_vc(monkeypatch, tmp_path)
    state_path = str(tmp_path / "vote.state.json")
    cr.save_state(state_path, {"attempt": 99, "steps_done": 8,
                               "results": [{"chunk": 1}], "finished": True})
    trained, benched = [], []
    _stub(vc, monkeypatch, tmp_path, trained, benched)
    vc._campaign(_FakeRunStatus())
    assert trained == [(0, 4), (4, 4)]  # fresh campaign, nothing inherited
