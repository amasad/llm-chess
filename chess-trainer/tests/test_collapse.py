"""Tests for the RL anti-collapse machinery (`rl_train`).

These are pure, offline tests (no Tinker, no Stockfish): they exercise the GRPO
advantage math, the entropy-bonus rescue of zero-variance groups, and the
collapse/passivity diagnostics that turn "the model is shuffling wing pawns" from
a hunch into a number.
"""

from __future__ import annotations

import chess

from chess_trainer import rl_env, rl_train


class _Sample:
    """Minimal stand-in for a Tinker sample: only logprobs matter for surprisal."""

    def __init__(self, logprobs):
        self.token_ids = list(range(len(logprobs)))
        self.logprobs = list(logprobs)


def _mr(reward: float, uci: str, legal: bool = True) -> rl_env.MoveReward:
    return rl_env.MoveReward(reward=reward, well_formed=True, legal=legal, move_uci=uci)


# --- group_advantages -------------------------------------------------------

def test_advantages_center_to_zero_mean():
    rewards = [0.1, 0.5, 0.9]
    adv, std = rl_train.group_advantages(rewards, [0, 0, 0], entropy_coef=0.0, collapse_threshold=1e-6)
    assert adv is not None
    assert abs(sum(adv)) < 1e-9          # centered
    assert adv[0] < adv[1] < adv[2]      # order preserved
    assert std > 0


def test_zero_variance_group_collapses_without_entropy():
    # Eight identical rewards (the wing-pawn-shuffle group) -> no gradient.
    adv, std = rl_train.group_advantages(
        [0.5] * 8, [1.0] * 8, entropy_coef=0.0, collapse_threshold=1e-6
    )
    assert adv is None
    assert std == 0.0


def test_entropy_bonus_rescues_a_task_zero_variance_group():
    # Same task reward everywhere, but the candidates differ in how surprising they
    # were. The entropy bonus injects variance, so the group carries a gradient
    # again -- and rewards the rarer (higher-surprisal) samples.
    rewards = [0.5] * 4
    surprisals = [0.2, 0.5, 1.0, 3.0]
    adv, std = rl_train.group_advantages(
        rewards, surprisals, entropy_coef=0.05, collapse_threshold=1e-6
    )
    assert adv is not None
    assert std > 0
    # Higher surprisal -> higher advantage.
    assert adv[0] < adv[1] < adv[2] < adv[3]


def test_entropy_bonus_does_not_rescue_truly_identical_candidates():
    # If every candidate is the *same* move, tokens and logprobs are identical, so
    # even the entropy bonus adds no spread -- the group is genuinely unlearnable.
    adv, _ = rl_train.group_advantages(
        [0.5] * 6, [1.3] * 6, entropy_coef=0.05, collapse_threshold=1e-6
    )
    assert adv is None


def test_logged_task_reward_is_unaffected_by_entropy_bonus():
    # The bonus only reshapes advantages; the raw rewards list (what gets logged as
    # mean_reward) is never mutated.
    rewards = [0.3, 0.4]
    surprisals = [2.0, 0.1]
    rl_train.group_advantages(rewards, surprisals, entropy_coef=0.1, collapse_threshold=1e-6)
    assert rewards == [0.3, 0.4]


# --- surprisal --------------------------------------------------------------

def test_surprisal_is_negative_sum_of_logprobs():
    s = _Sample([-0.5, -1.5, -2.0])
    assert rl_train._surprisal(s) == 4.0


# --- candidate classification & passivity ----------------------------------

def test_classify_candidates_labels_illegal_and_buckets():
    board = chess.Board()
    group = [_mr(0.5, "e2e4"), _mr(0.4, "h2h4"), _mr(-1.0, "z9z9", legal=False)]
    cats = rl_train._classify_candidates(board, group)
    assert cats == ["central_pawn", "wing_pawn", "illegal"]


def test_passive_dominated_detects_wing_collapse():
    # Majority of legal candidates are wing pawns -> collapsed onto the passive mode.
    assert rl_train._is_passive_dominated(["wing_pawn", "wing_pawn", "wing_pawn", "central_pawn"])
    # A developing-heavy group is not passive-dominated.
    assert not rl_train._is_passive_dominated(["minor_dev", "central_pawn", "wing_pawn"])
    # Illegal moves don't count toward the passivity ratio.
    assert rl_train._is_passive_dominated(["wing_pawn", "illegal", "illegal"])
    # No legal candidates at all -> not passive (nothing to judge).
    assert not rl_train._is_passive_dominated(["illegal", "illegal"])


def test_raw_std_floor_skips_reward_flat_groups():
    # Attempt-3 guard: groups whose *task* reward is flat must not be rescued
    # into trace-rarity training by entropy variance (GRPO's 1/std would
    # amplify that noise into full-scale updates).
    rewards = [0.80, 0.81, 0.80, 0.82]
    surprisals = [1.0, 5.0, 2.0, 9.0]
    adv, std = rl_train.group_advantages(
        rewards, surprisals, entropy_coef=0.03, collapse_threshold=1e-6,
        raw_std_floor=0.05,
    )
    assert adv is None
    assert std < 0.05  # the reported std is the raw task-reward std
    legacy, _ = rl_train.group_advantages(
        rewards, surprisals, entropy_coef=0.03, collapse_threshold=1e-6,
    )
    assert legacy is not None  # default floor 0 keeps the old rescue behavior


def test_raw_std_floor_passes_groups_with_real_signal():
    rewards = [0.9, -1.0, 0.8, 0.7]
    adv, _ = rl_train.group_advantages(
        rewards, [0.0, 0.0, 0.0, 0.0], entropy_coef=0.0, collapse_threshold=1e-6,
        raw_std_floor=0.05,
    )
    assert adv is not None
