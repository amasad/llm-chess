"""Tests for the iterated re-anchoring mode (attempt >= 6) in vote_campaign.

Pure logic only -- no Tinker, no Stockfish. The module reads env at import, so
each test imports it fresh with a controlled environment (same pattern as
test_greedy_lane).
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


def _fresh_vote_campaign(monkeypatch, attempt: str, **env):
    for k in (
        "CKPT_PREFIX", "RL_REHEARSAL_WEIGHT", "RL_REHEARSAL_BATCH",
        "RL_BOUNDARY_GATE", "RL_VOTE_REWARD", "RL_OUTCOME_WEIGHT",
        "RL_OUTCOME_ROLLOUT_PLIES", "RL_ENTROPY_COEF", "RL_EXPLORE_TEMPERATURE",
        "RL_LR", "RL_ONPOLICY", "RL_PREFIX_MIN_PLIES", "RL_PREFIX_MAX_PLIES",
        "RL_BATCH_SIZE", "RL_GROUP_SIZE", "RL_POSITIONS_PER_GAME",
        "RL_CHECKPOINT_EVERY", "COMPLETION_GAMES", "VOTE_INIT_STATE",
        "VOTE_CHUNK_STEPS", "VOTE_CHUNKS", "VOTE_ITERATED", "RL_REHEARSAL_PATH",
    ):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv("VOTE_ATTEMPT", attempt)
    for k, v in env.items():
        monkeypatch.setenv(k, v)
    sys.modules.pop("chess_trainer.vote_campaign", None)
    return importlib.import_module("chess_trainer.vote_campaign")


def test_attempt6_defaults_freeze_attempt5_recipe(monkeypatch):
    vc = _fresh_vote_campaign(monkeypatch, "6")
    assert vc.ITERATED is True
    assert vc.GREEDY_LANE is False
    assert os.environ["CKPT_PREFIX"] == "vote6_"
    # The heavy-blend recipe is frozen at attempt 5's proven config.
    assert os.environ["RL_REHEARSAL_WEIGHT"] == "1.0"
    assert os.environ["RL_REHEARSAL_BATCH"] == "112"
    assert os.environ["RL_BOUNDARY_GATE"] == "1"
    assert os.environ["VOTE_CHUNK_STEPS"] == "4"
    assert os.environ["VOTE_CHUNKS"] == "4"
    # Vote-preserving lane baselines (scale2m base), not the greedy lane's.
    assert vc.BASE_GREEDY == pytest.approx(0.10)
    assert vc.BASE_SAMPLED == pytest.approx(0.70)
    # No rollout-proxy rewards.
    assert "RL_VOTE_REWARD" not in os.environ


def test_iterated_can_be_disabled(monkeypatch):
    vc = _fresh_vote_campaign(monkeypatch, "6", VOTE_ITERATED="0")
    assert vc.ITERATED is False


def test_attempt5_is_not_iterated(monkeypatch):
    vc = _fresh_vote_campaign(monkeypatch, "5")
    assert vc.ITERATED is False


def test_gate_pass_both_axes(monkeypatch):
    vc = _fresh_vote_campaign(monkeypatch, "6")
    tol = 0.05
    # Improvement on both axes passes.
    assert vc.gate_pass(0.10, 0.70, 0.20, 0.75, tol)
    # Holding exactly within noise on both axes passes.
    assert vc.gate_pass(0.10, 0.70, 0.05, 0.65, tol)
    # Sampled gives back more than the tolerance -> fail, even if greedy jumps.
    assert not vc.gate_pass(0.10, 0.70, 0.30, 0.60, tol)
    # Greedy gives back more than the tolerance -> fail, even if sampled jumps.
    assert not vc.gate_pass(0.20, 0.70, 0.10, 0.80, tol)
    # Both regress -> fail.
    assert not vc.gate_pass(0.20, 0.70, 0.05, 0.55, tol)


def test_gate_is_relative_to_previous_checkpoint_not_base(monkeypatch):
    vc = _fresh_vote_campaign(monkeypatch, "6")
    # After a chunk at 20%/75%, a return to the base numbers must FAIL the gate
    # (the ratchet compares against the previous checkpoint, not the warm start).
    assert not vc.gate_pass(0.20, 0.75, 0.10, 0.70, 0.05)


def test_rebuild_corpus_reuses_existing_file(tmp_path, monkeypatch):
    """Crash-safe resume: an existing re-anchored corpus is reused, not resampled."""
    from chess_trainer import rehearsal

    out = tmp_path / "rehearsal_iter_chunk2.jsonl"
    out.write_text('{"prompt": "p", "completion": "c"}\n')
    # Must not touch Tinker at all when the file exists.
    path = rehearsal.rebuild_corpus_from_sampler("tinker://nope", str(out))
    assert path == str(out)
