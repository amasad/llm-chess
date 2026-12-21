"""Tests for the greedy-lane (attempt >= 4) campaign logic in vote_campaign.

Everything here is pure logic -- no Tinker, no Stockfish. The module reads env
at import, so each test imports it fresh in a subprocess-like way via
importlib with a controlled environment.
"""

import importlib
import json
import os
import sys

import pytest


@pytest.fixture(autouse=True)
def _isolate_environ():
    """Importing vote_campaign writes recipe defaults into os.environ (outside
    monkeypatch's bookkeeping); snapshot and restore so nothing leaks into
    other tests (e.g. Config-default assertions)."""
    snapshot = dict(os.environ)
    yield
    os.environ.clear()
    os.environ.update(snapshot)
    sys.modules.pop("chess_trainer.vote_campaign", None)


def _fresh_vote_campaign(monkeypatch, attempt: str, **env):
    """Import vote_campaign fresh under VOTE_ATTEMPT=attempt with clean knobs."""
    # The module's _setdefaults writes into os.environ; scrub the knobs it sets
    # so a previous import can't leak into this one.
    for k in (
        "CKPT_PREFIX", "RL_REHEARSAL_WEIGHT", "RL_REHEARSAL_BATCH",
        "RL_BOUNDARY_GATE", "RL_VOTE_REWARD", "RL_OUTCOME_WEIGHT",
        "RL_OUTCOME_ROLLOUT_PLIES", "RL_ENTROPY_COEF", "RL_EXPLORE_TEMPERATURE",
        "RL_LR", "RL_ONPOLICY", "RL_PREFIX_MIN_PLIES", "RL_PREFIX_MAX_PLIES",
        "RL_BATCH_SIZE", "RL_GROUP_SIZE", "RL_POSITIONS_PER_GAME",
        "RL_CHECKPOINT_EVERY", "COMPLETION_GAMES", "VOTE_INIT_STATE",
        "VOTE_CHUNK_STEPS", "VOTE_CHUNKS",
    ):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv("VOTE_ATTEMPT", attempt)
    for k, v in env.items():
        monkeypatch.setenv(k, v)
    sys.modules.pop("chess_trainer.vote_campaign", None)
    return importlib.import_module("chess_trainer.vote_campaign")


def test_attempt4_is_greedy_lane_with_anchor_defaults(monkeypatch):
    vc = _fresh_vote_campaign(monkeypatch, "4")
    assert vc.GREEDY_LANE is True
    assert os.environ["CKPT_PREFIX"] == "vote4_"
    # Collapse insurance stays on.
    assert os.environ["RL_REHEARSAL_WEIGHT"] == "0.2"
    assert os.environ["RL_BOUNDARY_GATE"] == "1"
    # No vote/outcome reward in the greedy lane.
    assert "RL_VOTE_REWARD" not in os.environ
    # Baseline is attempt 3's stopping point, warm start is the vote3 frontier.
    assert vc.BASE_GREEDY == pytest.approx(0.20)
    assert vc.BASE_SAMPLED == pytest.approx(0.45)
    assert "chess-rl-final" in vc.WARM_START_STATE


def test_attempt3_is_not_greedy_lane(monkeypatch):
    vc = _fresh_vote_campaign(monkeypatch, "3")
    assert vc.GREEDY_LANE is False
    assert vc.BASE_GREEDY == pytest.approx(0.10)
    assert vc.BASE_SAMPLED == pytest.approx(0.70)
    assert "chess-sft-final" in vc.WARM_START_STATE


def test_attempt5_is_heavy_blend_vote_lane(monkeypatch):
    vc = _fresh_vote_campaign(monkeypatch, "5")
    # Back on the vote-preserving lane: sampled is primary, scale2m warm start.
    assert vc.GREEDY_LANE is False
    assert vc.BASE_GREEDY == pytest.approx(0.10)
    assert vc.BASE_SAMPLED == pytest.approx(0.70)
    assert "chess-sft-final" in vc.WARM_START_STATE
    assert os.environ["CKPT_PREFIX"] == "vote5_"
    # The heavy blend: ~50/50 SFT-RL mix.
    assert os.environ["RL_REHEARSAL_WEIGHT"] == "1.0"
    assert os.environ["RL_REHEARSAL_BATCH"] == "112"
    assert os.environ["RL_BOUNDARY_GATE"] == "1"
    # Bench every 4 steps (sub-chunk gates), same 16-step ceiling.
    assert os.environ["VOTE_CHUNK_STEPS"] == "4"
    assert os.environ["VOTE_CHUNKS"] == "4"
    # No vote/outcome reward.
    assert "RL_VOTE_REWARD" not in os.environ
    header = vc._notes_header()
    assert "heavy blend" in header
    assert "50/50" in header


def test_degrading_trend_rule(monkeypatch):
    vc = _fresh_vote_campaign(monkeypatch, "4")
    assert not vc._degrading([0.2])
    assert not vc._degrading([0.2, 0.15])          # one decline = dipping
    assert vc._degrading([0.2, 0.15, 0.10])        # two consecutive = stop
    assert not vc._degrading([0.2, 0.15, 0.15])    # flat breaks the streak
    assert not vc._degrading([0.15, 0.2, 0.15])    # single recent decline
    assert vc._degrading([0.3, 0.25, 0.2, 0.15])   # only the tail matters


def test_last_step_diagnostics_reads_run_doc(monkeypatch, tmp_path):
    vc = _fresh_vote_campaign(monkeypatch, "4")
    monkeypatch.setenv("RUN_STATUS_DIR", str(tmp_path))
    (tmp_path / "myrun.json").write_text(
        json.dumps({"metrics": {"wing_frac": 0.62, "collapse_rate": 0.1}})
    )
    diag = vc._last_step_diagnostics("myrun")
    assert diag["wing_frac"] == pytest.approx(0.62)
    # Missing doc -> {} (kill switch silently disarmed, never a crash).
    assert vc._last_step_diagnostics("no-such-run") == {}


def test_greedy_lane_notes_header_has_wing_column(monkeypatch):
    vc = _fresh_vote_campaign(monkeypatch, "4")
    header = vc._notes_header()
    assert "greedy lane" in header
    assert "wing frac" in header
    assert "attempt-3 frontier" in header
