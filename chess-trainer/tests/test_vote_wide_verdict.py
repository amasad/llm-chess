"""The campaign's final verdict must come from the 50+50 wide bench, not the
20+20 gate (task: stop trusting 20-game verdicts).

Pure logic -- Tinker, Stockfish, the registry, and both benches are stubbed.
The module reads env at import, so each test imports it fresh (same pattern as
test_vote_iterated / test_greedy_lane).
"""

import importlib
import os
import sys

import pytest


@pytest.fixture(autouse=True)
def _isolate_environ():
    snapshot = dict(os.environ)
    yield
    os.environ.clear()
    os.environ.update(snapshot)
    sys.modules.pop("chess_trainer.vote_campaign", None)


class _Report:
    def __init__(self, completion_rate, score=0.0):
        self.completion_rate = completion_rate
        self.score = score

    def as_metrics(self):
        return {"completion_rate": self.completion_rate, "score": self.score}


class _FakeRS:
    def __init__(self):
        self.run = "vote_test"
        self.benches = []
        self.finished = None

    def update(self, **kw):
        pass

    def record_bench(self, step=None, **kw):
        self.benches.append(kw)

    def finish(self, **kw):
        self.finished = kw


def _fresh(monkeypatch, tmp_path, attempt="9", **env):
    for k in (
        "CKPT_PREFIX", "RL_REHEARSAL_WEIGHT", "RL_REHEARSAL_BATCH",
        "RL_BOUNDARY_GATE", "RL_VOTE_REWARD", "RL_OUTCOME_REWARD",
        "RL_OUTCOME_WEIGHT", "RL_OUTCOME_ROLLOUT_PLIES",
        "RL_REHEARSAL_SAMPLER", "RL_REHEARSAL_SOURCE",
        "VOTE_CHUNK_STEPS", "VOTE_CHUNKS", "VOTE_ITERATED",
        "VOTE_WIDE_BENCH_GAMES", "VOTE_BASE_GREEDY", "VOTE_BASE_SAMPLED",
    ):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv("VOTE_ATTEMPT", attempt)
    monkeypatch.setenv("VOTE_NOTES", str(tmp_path / "notes.md"))
    monkeypatch.setenv("VOTE_LOG", str(tmp_path / "log.jsonl"))
    monkeypatch.setenv("VOTE_STATE_FILE", str(tmp_path / "vote.state.json"))
    for k, v in env.items():
        monkeypatch.setenv(k, v)
    sys.modules.pop("chess_trainer.vote_campaign", None)
    return importlib.import_module("chess_trainer.vote_campaign")


def _stub_campaign(vc, monkeypatch, gate, wide, registry):
    """Stub every side effect around _campaign: one chunk, one gate pair,
    one wide-bench pair. `registry` collects register/annotate calls."""
    gate_g, gate_s = gate

    monkeypatch.setattr(vc.rehearsal, "ensure_corpus", lambda cfg: "corpus.jsonl")
    monkeypatch.setattr(vc.rl_train, "main", lambda cfg: None)
    monkeypatch.setattr(vc.checkpoints, "load_pointer", lambda kind: "tinker://sampler")
    monkeypatch.setattr(
        vc, "_bench",
        lambda sampler, cfg, greedy_cache=None, owner_run=None: (
            _Report(gate_g), _Report(gate_s))
    )

    def register(stage, sampler_path, label=None, metrics=None, **kwargs):
        registry["register"] = {"label": label, "metrics": metrics}
        return "vote_test-deadbeef"

    # The campaign registers via the idempotent register_checkpoint_once --
    # stub both so no code path can write through to a real registry file.
    monkeypatch.setattr(vc.checkpoints, "register_checkpoint", register)
    monkeypatch.setattr(vc.checkpoints, "register_checkpoint_once", register)

    if wide is not None:
        wide_g, wide_s = wide
        monkeypatch.setattr(
            vc.wide_bench, "bench_pair",
            lambda sampler, games, skill, rs, step_offset=0, label_prefix="",
                greedy_cache=None: (_Report(wide_g), _Report(wide_s)),
        )
    else:
        def boom(*a, **k):
            raise AssertionError("wide bench must not run")
        monkeypatch.setattr(vc.wide_bench, "bench_pair", boom)

    def annotate(ckpt_id, greedy, sampled, games, skill, label=None):
        registry["annotate"] = {
            "id": ckpt_id, "label": label, "games": games,
            "greedy": greedy.completion_rate, "sampled": sampled.completion_rate,
        }

    monkeypatch.setattr(vc.wide_bench, "annotate_wide_bench", annotate)


def test_verdict_comes_from_wide_bench_not_gate(monkeypatch, tmp_path):
    vc = _fresh(
        monkeypatch, tmp_path,
        VOTE_BASE_GREEDY="0.40", VOTE_BASE_SAMPLED="0.76",
    )
    registry: dict = {}
    # Gate says "held" (40%/75%); the wide bench says greedy regressed (24%/82%)
    # -- the exact vote9 shape. The label must carry 24%/82%, never 40%/75%.
    _stub_campaign(vc, monkeypatch, gate=(0.40, 0.75), wide=(0.24, 0.82), registry=registry)
    rs = _FakeRS()
    vc.SAMPLED_FLOOR = 0.60
    vc.CHUNKS = 1
    vc.CHUNK_STEPS = 4
    vc.TOTAL_STEPS = 4
    vc._campaign(rs)

    # Registered with a pending label -- no gate numbers.
    assert "wide bench pending" in registry["register"]["label"]
    assert "40%" not in registry["register"]["label"]
    # Final label = wide-bench numbers, negative verdict vs the 40%/76% base.
    final = registry["annotate"]["label"]
    assert "greedy=24%" in final and "sampled=82%" in final
    assert "wide bench" in final and "negative result" in final
    assert rs.finished["note"] == final
    # The wide-bench point landed in the bench history.
    assert any(b.get("source") == "wide_bench" for b in rs.benches)


def test_wide_bench_success_verdict(monkeypatch, tmp_path):
    vc = _fresh(
        monkeypatch, tmp_path,
        VOTE_BASE_GREEDY="0.30", VOTE_BASE_SAMPLED="0.66",
    )
    registry: dict = {}
    # The vote8 shape: gate undersold sampled; wide bench moved both axes up.
    _stub_campaign(vc, monkeypatch, gate=(0.40, 0.65), wide=(0.40, 0.76), registry=registry)
    rs = _FakeRS()
    vc.CHUNKS = 1
    vc.CHUNK_STEPS = 4
    vc.TOTAL_STEPS = 4
    vc.SAMPLED_FLOOR = 0.60
    vc._campaign(rs)
    final = registry["annotate"]["label"]
    assert "greedy=40%" in final and "sampled=76%" in final
    assert "negative result" not in final


def test_wide_bench_can_be_deferred(monkeypatch, tmp_path):
    vc = _fresh(
        monkeypatch, tmp_path,
        VOTE_BASE_GREEDY="0.40", VOTE_BASE_SAMPLED="0.76",
        VOTE_WIDE_BENCH_GAMES="0",
    )
    registry: dict = {}
    _stub_campaign(vc, monkeypatch, gate=(0.40, 0.75), wide=None, registry=registry)
    rs = _FakeRS()
    vc.CHUNKS = 1
    vc.CHUNK_STEPS = 4
    vc.TOTAL_STEPS = 4
    vc.SAMPLED_FLOOR = 0.60
    vc._campaign(rs)
    # Registered pending; no annotate happened; the run note says so.
    assert "wide bench pending" in registry["register"]["label"]
    assert "annotate" not in registry
    assert "wide bench pending" in rs.finished["note"]
