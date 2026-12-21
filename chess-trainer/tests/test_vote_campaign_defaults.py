"""Regression pins for each vote_campaign ATTEMPT's recipe defaults.

vote_campaign's per-attempt recipe is an env-default elif ladder plus
warm-start ternary chains. A future edit (e.g. adding attempt 13) can
silently reorder or shadow an earlier attempt's defaults -- and the mistake
only shows up hours into a paid training run. These tests import the module
in a REAL subprocess (a pristine interpreter, no env leakage from other
tests or a previously-imported copy) with only VOTE_ATTEMPT set, and pin
each attempt's key defaults: warm-start state/id, rehearsal sampler/source,
sampled floor, chunk count/steps, and outcome-reward settings.

No Tinker calls: importing vote_campaign only writes env defaults and reads
module constants; nothing here launches a run.
"""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent  # -> chess-trainer/

# Knobs whose post-import values we snapshot from the subprocess.
_ENV_KEYS = [
    "CKPT_PREFIX",
    "RL_REHEARSAL_WEIGHT",
    "RL_REHEARSAL_BATCH",
    "RL_REHEARSAL_SAMPLER",
    "RL_REHEARSAL_SOURCE",
    "RL_BOUNDARY_GATE",
    "RL_VOTE_REWARD",
    "RL_OUTCOME_REWARD",
    "RL_OUTCOME_WEIGHT",
    "RL_OUTCOME_ROLLOUT_PLIES",
    "RL_PREFIX_MIN_PLIES",
    "RL_PREFIX_MAX_PLIES",
    "RL_ENTROPY_COEF",
    "RL_LR",
    "RL_ONPOLICY",
    "VOTE_CHUNK_STEPS",
    "VOTE_CHUNKS",
    "VOTE_SAMPLED_FLOOR",
    "VOTE_ALLOW_STATE_MISMATCH",
    "COMPLETION_GAMES",
]

_PROBE = """
import json, os
import chess_trainer.vote_campaign as vc
keys = json.loads(os.environ["_PROBE_ENV_KEYS"])
out = {
    "env": {k: os.environ.get(k) for k in keys},
    "ATTEMPT": vc.ATTEMPT,
    "GREEDY_LANE": vc.GREEDY_LANE,
    "WARM_START_STATE": vc.WARM_START_STATE,
    "WARM_START_ID": vc.WARM_START_ID,
    "BASE_GREEDY": vc.BASE_GREEDY,
    "BASE_SAMPLED": vc.BASE_SAMPLED,
    "baseline_error": None,
}
try:
    vc.check_explicit_baselines()
except SystemExit as e:
    out["baseline_error"] = str(e)
print("PROBE_JSON:" + json.dumps(out))
"""


def _import_in_subprocess(attempt: str, **extra_env) -> dict:
    """Import vote_campaign fresh in a subprocess and return its snapshot.

    The subprocess env is the parent env scrubbed of every knob under test,
    so only the module's own defaults (plus explicit extra_env) are visible.
    """
    env = {
        k: v
        for k, v in os.environ.items()
        if k not in _ENV_KEYS
        and not k.startswith("VOTE_")
        and not k.startswith("RL_")
    }
    env["VOTE_ATTEMPT"] = attempt
    env["PYTHONPATH"] = str(ROOT)
    env["_PROBE_ENV_KEYS"] = json.dumps(_ENV_KEYS)
    env.update(extra_env)
    proc = subprocess.run(
        [sys.executable, "-c", _PROBE],
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert proc.returncode == 0, (
        f"import failed for VOTE_ATTEMPT={attempt}:\n{proc.stderr}"
    )
    for line in proc.stdout.splitlines():
        if line.startswith("PROBE_JSON:"):
            return json.loads(line[len("PROBE_JSON:"):])
    raise AssertionError(f"no probe output for VOTE_ATTEMPT={attempt}:\n{proc.stdout}")


# The shared heavy-blend outcome-reward rig (vote8's proven recipe) that
# attempts 8-12 all pin byte-for-byte: one 4-step chunk, ~50/50 rehearsal
# mix, boundary gating, outcome reward w=0.5.
_HEAVY_BLEND_ONE_CHUNK = {
    "RL_REHEARSAL_WEIGHT": "1.0",
    "RL_REHEARSAL_BATCH": "112",
    "RL_BOUNDARY_GATE": "1",
    "VOTE_CHUNK_STEPS": "4",
    "VOTE_CHUNKS": "1",
}
_OUTCOME_REWARD = {
    "RL_OUTCOME_REWARD": "1",
    "RL_OUTCOME_WEIGHT": "0.5",
    "RL_OUTCOME_ROLLOUT_PLIES": "8",
}
# Design constraints applied to every attempt.
_SHARED = {
    "RL_ENTROPY_COEF": "0.03",
    "RL_LR": "2e-5",
    "RL_ONPOLICY": "1",
    "RL_PREFIX_MIN_PLIES": "0",
    "COMPLETION_GAMES": "20",
}


def _assert_env(snap: dict, expected: dict) -> None:
    for k, v in expected.items():
        assert snap["env"][k] == v, f"{k}: {snap['env'][k]!r} != {v!r}"


def test_attempt8_defaults():
    snap = _import_in_subprocess("8")
    assert snap["GREEDY_LANE"] is False
    _assert_env(snap, {"CKPT_PREFIX": "vote8_"})
    _assert_env(snap, _HEAVY_BLEND_ONE_CHUNK)
    _assert_env(snap, _OUTCOME_REWARD)
    _assert_env(snap, _SHARED)
    # Anchor = the 10M warm-start policy; vote reward stays OFF.
    _assert_env(snap, {
        "RL_REHEARSAL_SAMPLER": "scale10m_sft_sampler",
        "RL_REHEARSAL_SOURCE": "scale10m",
        "RL_VOTE_REWARD": None,
        "RL_PREFIX_MAX_PLIES": "60",
        "VOTE_SAMPLED_FLOOR": None,  # pre-11 attempts use the parsed default
    })
    # Warm start: the scale10m final SFT training state.
    assert snap["WARM_START_STATE"] == (
        "tinker://sample-ddd9faed32b9:train:0/weights/chess-sft-final"
    )
    assert snap["WARM_START_ID"] == "scale10m_sft-2e7157aa"
    # Pre-11 attempts have baked-in wide-bench baselines (no sentinel).
    assert snap["BASE_GREEDY"] == pytest.approx(0.30)
    assert snap["BASE_SAMPLED"] == pytest.approx(0.66)
    assert snap["baseline_error"] is None


def test_attempt11_defaults():
    snap = _import_in_subprocess("11")
    assert snap["GREEDY_LANE"] is False
    _assert_env(snap, {"CKPT_PREFIX": "vote11_"})
    _assert_env(snap, _HEAVY_BLEND_ONE_CHUNK)
    _assert_env(snap, _OUTCOME_REWARD)
    _assert_env(snap, _SHARED)
    # Anchor = the 30M warm-start policy (NOT the trajectory-winner sampler);
    # floor scaled to the 30M base's 56% sampled baseline; the 57-session
    # state/run-id mismatch override defaults on.
    _assert_env(snap, {
        "RL_REHEARSAL_SAMPLER": "scale30m_sft_sampler",
        "RL_REHEARSAL_SOURCE": "scale30m",
        "VOTE_SAMPLED_FLOOR": "0.50",
        "VOTE_ALLOW_STATE_MISMATCH": "1",
        "RL_VOTE_REWARD": None,
        "RL_PREFIX_MAX_PLIES": "60",
    })
    # Warm start: the scale30m final-epoch SFT training state (the ONLY
    # trainable 30M state).
    assert snap["WARM_START_STATE"] == (
        "tinker://sample-d716f89050d6:train:0/weights/chess-sft-final"
    )
    assert snap["WARM_START_ID"] == "scale30m_sft-1a6511f0"


def test_attempt12_defaults():
    snap = _import_in_subprocess("12")
    assert snap["GREEDY_LANE"] is False
    _assert_env(snap, {"CKPT_PREFIX": "vote12_"})
    _assert_env(snap, _HEAVY_BLEND_ONE_CHUNK)
    _assert_env(snap, _OUTCOME_REWARD)
    _assert_env(snap, _SHARED)
    # Chunk 2 of the vote11 ladder: anchor REBUILT from the vote11 sampler;
    # floor scaled to vote11's 78% sampled wide bench.
    _assert_env(snap, {
        "RL_REHEARSAL_SAMPLER": "vote11_rl_sampler",
        "RL_REHEARSAL_SOURCE": "vote11",
        "VOTE_SAMPLED_FLOOR": "0.72",
        "RL_VOTE_REWARD": None,
        "RL_PREFIX_MAX_PLIES": "60",
        # The state-mismatch override is attempt 11's quirk, not 12's.
        "VOTE_ALLOW_STATE_MISMATCH": None,
    })
    # Warm start: the vote11 result's final RL training state.
    assert snap["WARM_START_STATE"] == (
        "tinker://sample-09b4e618b3fc:train:0/weights/chess-rl-final"
    )
    assert snap["WARM_START_ID"] == "vote11_rl-da33bc09"


@pytest.mark.parametrize("attempt", ["11", "12"])
def test_attempt11plus_sentinel_forces_explicit_baselines(attempt):
    """Without VOTE_BASE_GREEDY/SAMPLED, the -1.0 sentinel must make
    check_explicit_baselines() refuse to launch."""
    snap = _import_in_subprocess(attempt)
    assert snap["BASE_GREEDY"] == pytest.approx(-1.0)
    assert snap["BASE_SAMPLED"] == pytest.approx(-1.0)
    assert snap["baseline_error"] is not None
    assert "REFUSING TO LAUNCH" in snap["baseline_error"]


@pytest.mark.parametrize("attempt", ["11", "12"])
def test_attempt11plus_accepts_explicit_baselines(attempt):
    snap = _import_in_subprocess(
        attempt, VOTE_BASE_GREEDY="0.48", VOTE_BASE_SAMPLED="0.78"
    )
    assert snap["BASE_GREEDY"] == pytest.approx(0.48)
    assert snap["BASE_SAMPLED"] == pytest.approx(0.78)
    assert snap["baseline_error"] is None
