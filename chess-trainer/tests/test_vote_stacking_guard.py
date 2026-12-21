"""Tests for the anti-stacking guard in vote_campaign.

Vote9 and vote10 proved a second outcome-RL chunk warm-started from an RL
result regresses greedy completion (40% -> 24% and 40% -> 30% on 50+50 wide
benches), so the campaign must refuse to launch when the configured warm
start resolves to an RL-stage registry entry -- unless VOTE_ALLOW_STACKING=1
explicitly overrides. Pure logic: no Tinker, no Stockfish.
"""

import importlib
import os
import sys

import pytest


@pytest.fixture(autouse=True)
def _isolate_environ():
    """vote_campaign writes recipe defaults into os.environ at import;
    snapshot/restore so nothing leaks into other tests."""
    snapshot = dict(os.environ)
    yield
    os.environ.clear()
    os.environ.update(snapshot)
    sys.modules.pop("chess_trainer.vote_campaign", None)


def _fresh_vote_campaign(monkeypatch, attempt: str, **env):
    for k in (
        "CKPT_PREFIX", "RL_REHEARSAL_WEIGHT", "RL_REHEARSAL_BATCH",
        "RL_BOUNDARY_GATE", "RL_VOTE_REWARD", "RL_OUTCOME_REWARD",
        "RL_OUTCOME_WEIGHT", "RL_OUTCOME_ROLLOUT_PLIES", "RL_ENTROPY_COEF",
        "RL_EXPLORE_TEMPERATURE", "RL_LR", "RL_ONPOLICY",
        "RL_PREFIX_MIN_PLIES", "RL_PREFIX_MAX_PLIES", "RL_BATCH_SIZE",
        "RL_GROUP_SIZE", "RL_POSITIONS_PER_GAME", "RL_CHECKPOINT_EVERY",
        "COMPLETION_GAMES", "VOTE_INIT_STATE", "VOTE_WARM_START_ID",
        "VOTE_CHUNK_STEPS", "VOTE_CHUNKS", "VOTE_ALLOW_STACKING",
        "RL_REHEARSAL_SAMPLER", "RL_REHEARSAL_SOURCE",
    ):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv("VOTE_ATTEMPT", attempt)
    for k, v in env.items():
        monkeypatch.setenv(k, v)
    sys.modules.pop("chess_trainer.vote_campaign", None)
    return importlib.import_module("chess_trainer.vote_campaign")


def _registry_with(monkeypatch, vc, entries: dict):
    """Point the guard's registry lookup at a fake in-memory registry."""
    monkeypatch.setattr(
        vc.checkpoints, "get_checkpoint", lambda cid: entries.get(cid)
    )


# --------------------------------------------------------------------------- #
# The guard itself
# --------------------------------------------------------------------------- #
def test_rl_stage_registry_entry_refuses(monkeypatch):
    vc = _fresh_vote_campaign(monkeypatch, "9")
    _registry_with(monkeypatch, vc, {
        "vote8_rl-c2055fdf": {"id": "vote8_rl-c2055fdf", "stage": "vote8_rl"},
    })
    with pytest.raises(SystemExit) as e:
        vc.check_warm_start_stacking("vote8_rl-c2055fdf", allow=False)
    msg = str(e.value)
    # The error must cite the recorded evidence.
    assert "vote9" in msg
    assert "vote10" in msg
    assert "40% -> 24%" in msg
    assert "40% -> 30%" in msg
    assert "VOTE_ALLOW_STACKING" in msg


def test_plain_rl_stage_refuses(monkeypatch):
    vc = _fresh_vote_campaign(monkeypatch, "9")
    _registry_with(monkeypatch, vc, {
        "rl-79e3104f": {"id": "rl-79e3104f", "stage": "rl"},
    })
    with pytest.raises(SystemExit):
        vc.check_warm_start_stacking("rl-79e3104f", allow=False)


def test_sft_stage_launches(monkeypatch):
    vc = _fresh_vote_campaign(monkeypatch, "8")
    _registry_with(monkeypatch, vc, {
        "scale10m_sft-2e7157aa": {
            "id": "scale10m_sft-2e7157aa", "stage": "scale10m_sft",
        },
    })
    # No exception: SFT warm starts are the supported recipe.
    vc.check_warm_start_stacking("scale10m_sft-2e7157aa", allow=False)


def test_id_naming_fallback_when_not_in_registry(monkeypatch):
    """The guard still fires from the stage-hash id convention when the id is
    missing from this machine's registry copy."""
    vc = _fresh_vote_campaign(monkeypatch, "9")
    _registry_with(monkeypatch, vc, {})
    with pytest.raises(SystemExit):
        vc.check_warm_start_stacking("vote9_rl-f39c7cdd", allow=False)
    # ...and stays quiet for an SFT-shaped id.
    vc.check_warm_start_stacking("scale2m_sft-addce69c", allow=False)


# --------------------------------------------------------------------------- #
# The override
# --------------------------------------------------------------------------- #
def test_explicit_override_allows_launch(monkeypatch, capsys):
    vc = _fresh_vote_campaign(monkeypatch, "9")
    _registry_with(monkeypatch, vc, {
        "vote8_rl-c2055fdf": {"id": "vote8_rl-c2055fdf", "stage": "vote8_rl"},
    })
    vc.check_warm_start_stacking("vote8_rl-c2055fdf", allow=True)
    out = capsys.readouterr().out
    assert "WARNING" in out
    assert "vote9" in out  # evidence still printed


def test_override_read_from_env(monkeypatch):
    vc = _fresh_vote_campaign(monkeypatch, "9", VOTE_ALLOW_STACKING="1")
    _registry_with(monkeypatch, vc, {})
    # Default args: warm start comes from the module (vote8 RL state for
    # attempt 9), allow comes from env -- no exception.
    vc.check_warm_start_stacking()


def test_defaults_refuse_for_attempt9(monkeypatch):
    """Attempt 9's built-in warm start IS an RL result: with no override the
    module-level defaults must refuse."""
    vc = _fresh_vote_campaign(monkeypatch, "9")
    _registry_with(monkeypatch, vc, {})
    assert vc.WARM_START_ID == "vote8_rl-c2055fdf"
    with pytest.raises(SystemExit):
        vc.check_warm_start_stacking()


# --------------------------------------------------------------------------- #
# The id <-> training-state cross-check
# --------------------------------------------------------------------------- #
_SCALE10M = {
    "id": "scale10m_sft-2e7157aa",
    "stage": "scale10m_sft",
    "sampler_path": "tinker://sample-ddd9faed32b9:train:0/sampler_weights/chess-sft-sampler-f43620ff",
}
_MATCHING_STATE = "tinker://sample-ddd9faed32b9:train:0/weights/chess-sft-final"
_FOREIGN_STATE = "tinker://sample-956ec8834ae8:train:0/weights/chess-rl-final"


def test_matching_pair_launches(monkeypatch):
    vc = _fresh_vote_campaign(monkeypatch, "8")
    _registry_with(monkeypatch, vc, {_SCALE10M["id"]: _SCALE10M})
    vc.check_warm_start_state_match(_SCALE10M["id"], _MATCHING_STATE, allow=False)


def test_state_from_other_run_refuses(monkeypatch):
    """An SFT-looking id with an RL-run state URI is exactly the silent
    provenance lie the check exists for."""
    vc = _fresh_vote_campaign(monkeypatch, "8")
    _registry_with(monkeypatch, vc, {_SCALE10M["id"]: _SCALE10M})
    with pytest.raises(SystemExit) as e:
        vc.check_warm_start_state_match(_SCALE10M["id"], _FOREIGN_STATE, allow=False)
    msg = str(e.value)
    assert "sample-ddd9faed32b9" in msg
    assert "sample-956ec8834ae8" in msg
    assert "VOTE_ALLOW_STATE_MISMATCH" in msg


def test_override_env_only_init_state_caught_at_defaults(monkeypatch):
    """Overriding VOTE_INIT_STATE without VOTE_WARM_START_ID: the module
    defaults pair the attempt-8 id with the foreign state and must refuse."""
    vc = _fresh_vote_campaign(monkeypatch, "8", VOTE_INIT_STATE=_FOREIGN_STATE)
    _registry_with(monkeypatch, vc, {_SCALE10M["id"]: _SCALE10M})
    assert vc.WARM_START_ID == _SCALE10M["id"]
    with pytest.raises(SystemExit):
        vc.check_warm_start_state_match()


def test_override_env_only_id_caught_at_defaults(monkeypatch):
    """Overriding VOTE_WARM_START_ID without VOTE_INIT_STATE: the default
    attempt-8 state doesn't belong to the overridden id -> refuse."""
    vc = _fresh_vote_campaign(monkeypatch, "8", VOTE_WARM_START_ID="vote8_rl-c2055fdf")
    _registry_with(monkeypatch, vc, {
        "vote8_rl-c2055fdf": {
            "id": "vote8_rl-c2055fdf",
            "stage": "vote8_rl",
            "sampler_path": _FOREIGN_STATE.replace("/weights/", "/sampler_weights/"),
        },
    })
    with pytest.raises(SystemExit):
        vc.check_warm_start_state_match()


def test_unknown_id_has_no_lineage_to_check(monkeypatch):
    """No registry entry -> no verifiable lineage -> the check stays quiet
    (the stacking guard's naming fallback still covers the stage question)."""
    vc = _fresh_vote_campaign(monkeypatch, "8")
    _registry_with(monkeypatch, vc, {})
    vc.check_warm_start_state_match("scale10m_sft-2e7157aa", _FOREIGN_STATE, allow=False)


def test_non_tinker_state_uri_skipped(monkeypatch):
    vc = _fresh_vote_campaign(monkeypatch, "8")
    _registry_with(monkeypatch, vc, {_SCALE10M["id"]: _SCALE10M})
    vc.check_warm_start_state_match(_SCALE10M["id"], "fireworks://something", allow=False)


def test_mismatch_override_warns_and_launches(monkeypatch, capsys):
    vc = _fresh_vote_campaign(monkeypatch, "8", VOTE_ALLOW_STATE_MISMATCH="1")
    _registry_with(monkeypatch, vc, {_SCALE10M["id"]: _SCALE10M})
    vc.check_warm_start_state_match(_SCALE10M["id"], _FOREIGN_STATE)
    out = capsys.readouterr().out
    assert "WARNING" in out
    assert "mismatch" in out


def test_all_builtin_attempt_defaults_are_consistent(monkeypatch):
    """Every attempt's built-in (id, state) default pair must pass the check
    against the real registry file -- a regression tripwire for future
    attempts editing one default but not the other."""
    for attempt in ("2", "3", "4", "5", "6", "7", "8", "9", "10"):
        vc = _fresh_vote_campaign(monkeypatch, attempt)
        # Real registry (no monkeypatching): the shipped defaults must agree.
        vc.check_warm_start_state_match(allow=False)
