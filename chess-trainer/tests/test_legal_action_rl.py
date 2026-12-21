"""Deterministic tests for the pure legal-action RL core.

Every claim the module makes about correctness -- normalization, honest
sampling, exact re-centering, the CE-equals-surrogate identity and its hard
failures -- is checked here with fixed seeds and closed-form expectations, so
the suite is fully deterministic and needs neither torch/numpy nor a provider.
"""

import math
import random

import pytest

from chess_trainer.legal_action_rl import (
    ActionDistribution,
    LegalAction,
    SampledAction,
    empirical_unique_actions,
    grpo_advantages,
    group_diagnostics,
    kl_divergence,
    legal_action_distribution,
    policy_ess,
    rank_correlation,
    regret_reward,
    reward_spread,
    sample_actions,
    top_agreement,
    validate_alignment,
    verify_objective_identity,
)


def _acts(scores):
    """A small helper: build LegalActions with distinct UCIs from raw scores."""
    ucis = ["e2e4", "d2d4", "g1f3", "c2c4", "b1c3", "f2f4", "a2a3"]
    return [
        LegalAction(uci=ucis[i], completion=f" {ucis[i]}", sequence_logprob=float(s))
        for i, s in enumerate(scores)
    ]


# --------------------------- 1. distribution ------------------------------- #


def test_distribution_normalizes_positive_and_matches_softmax():
    dist = legal_action_distribution(_acts([-1.0, -1.2, -3.0]))
    assert math.isclose(math.fsum(dist.probabilities), 1.0, abs_tol=1e-12)
    assert all(p > 0 for p in dist.probabilities)
    # Higher score -> higher probability; strict softmax ordering.
    assert dist.probabilities[0] > dist.probabilities[1] > dist.probabilities[2]
    # Closed form for two-action ratio: p0/p1 == exp(s0 - s1).
    assert math.isclose(
        dist.probabilities[0] / dist.probabilities[1], math.exp(-1.0 - -1.2), rel_tol=1e-12
    )


def test_distribution_rejects_duplicates_empty_and_nonfinite():
    with pytest.raises(ValueError, match="at least one action"):
        legal_action_distribution([])
    dup = [
        LegalAction("e2e4", " e2e4", -1.0),
        LegalAction("e2e4", " e2e4", -2.0),
    ]
    with pytest.raises(ValueError, match="duplicate"):
        legal_action_distribution(dup)
    bad = [LegalAction("e2e4", " e2e4", float("nan"))]
    with pytest.raises(ValueError, match="non-finite"):
        legal_action_distribution(bad)


def test_distribution_index_of():
    dist = legal_action_distribution(_acts([0.0, 1.0, 2.0]))
    assert dist.index_of("g1f3") == 2
    with pytest.raises(KeyError):
        dist.index_of("h2h4")


# --------------------------- 2. sampling ----------------------------------- #


def test_sampling_frequencies_match_probabilities():
    dist = legal_action_distribution(_acts([2.0, 1.0, 0.0]))
    rng = random.Random(1234)
    draws = 20_000
    samples = sample_actions(dist, draws, rng)
    counts = [0, 0, 0]
    for s in samples:
        counts[s.action_index] += 1
    empirical = [c / draws for c in counts]
    for emp, p in zip(empirical, dist.probabilities):
        assert abs(emp - p) < 0.01, (empirical, dist.probabilities)


def test_sampling_is_deterministic_for_a_seed_and_carries_provenance():
    dist = legal_action_distribution(_acts([2.0, 1.0, 0.0]))
    a = sample_actions(dist, 50, random.Random(7))
    b = sample_actions(dist, 50, random.Random(7))
    assert a == b
    for s in a:
        entry = dist.actions[s.action_index]
        assert s.uci == entry.uci
        assert s.completion == entry.completion
        assert s.sequence_logprob == entry.sequence_logprob
        assert s.behavior_probability == dist.probabilities[s.action_index]


def test_sampling_requires_injected_random_and_positive_n():
    dist = legal_action_distribution(_acts([1.0, 0.0]))
    with pytest.raises(TypeError):
        sample_actions(dist, 5, object())  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        sample_actions(dist, 0, random.Random(0))


# --------------------------- 3. regret reward ------------------------------ #


def test_regret_reward_exposes_cp_regret_and_is_monotone_bounded():
    rewards = regret_reward([30.0, 30.0, -70.0, -530.0])
    # best value is +30, so best actions have zero regret and reward +1.
    assert rewards[0].cp_regret == 0.0
    assert math.isclose(rewards[0].reward, 1.0, abs_tol=1e-12)
    assert rewards[1].cp_regret == 0.0
    assert rewards[2].cp_regret == 100.0
    assert rewards[3].cp_regret == 560.0
    # Monotone decreasing in regret, bounded in (-1, 1].
    vals = [r.reward for r in rewards]
    assert vals[0] >= vals[2] > vals[3]
    assert all(-1.0 < v <= 1.0 for v in vals)


def test_regret_reward_rejects_nonfinite():
    with pytest.raises(ValueError):
        regret_reward([1.0, float("inf")])
    with pytest.raises(ValueError):
        regret_reward([])


# --------------------------- 4. GRPO advantages ---------------------------- #


def test_grpo_advantages_are_exactly_centered():
    adv = grpo_advantages([1.0, -1.0, 0.5, -0.5, 2.0])
    assert not adv.skipped
    assert abs(math.fsum(adv.advantages)) <= 1e-9
    # standardized (no clipping needed at clip=4): std-normalized deviations.
    assert adv.clip_fraction == 0.0


def test_grpo_advantages_centered_even_after_clipping():
    # One huge outlier forces clipping; re-centering must still zero the sum.
    adv = grpo_advantages([0.0, 0.0, 0.0, 0.0, 100.0], clip=1.0)
    assert not adv.skipped
    assert adv.clip_fraction > 0.0
    assert abs(math.fsum(adv.advantages)) <= 1e-9


def test_grpo_skips_zero_spread_group():
    adv = grpo_advantages([0.3, 0.3, 0.3, 0.3])
    assert adv.skipped
    assert all(a == 0.0 for a in adv.advantages)
    assert "zero-spread" in adv.reason
    # A singleton group is also degenerate.
    solo = grpo_advantages([5.0])
    assert solo.skipped


def test_grpo_rejects_nonfinite_rewards():
    with pytest.raises(ValueError):
        grpo_advantages([1.0, float("nan")])


# ------------------- 5. objective identity / cancellation ------------------ #


def test_objective_identity_holds_and_cancels_logsumexp():
    legal_scores = [0.3, -1.1, 2.2, -0.4, -4.7]
    sampled = [2, 0, 2, 3]
    # Any exactly-centered weights: standardized GRPO advantages.
    adv = grpo_advantages([1.0, -2.0, 3.0, -1.0]).advantages
    proof = verify_objective_identity(legal_scores, sampled, adv)
    assert math.isclose(proof.surrogate_loss, proof.signed_ce_loss, abs_tol=1e-9)
    assert abs(proof.difference) <= 1e-9
    # The logsumexp term is genuinely nonzero -- the point is it *cancels*.
    assert proof.logsumexp != 0.0


def test_objective_hard_fails_when_advantages_not_centered():
    scores = [0.3, -1.1, 2.2, -0.4]
    with pytest.raises(AssertionError, match="not exactly centered"):
        verify_objective_identity(scores, [0, 1, 2, 3], [1.0, 0.0, 0.0, 0.0])


def test_objective_hard_fails_off_policy_or_incomplete_or_wrong_loss():
    scores = [0.3, -1.1, 2.2, -0.4]
    centered = [0.5, -0.5, 0.25, -0.25]
    with pytest.raises(ValueError, match="ON-POLICY"):
        verify_objective_identity(scores, [0, 1, 2, 3], centered, on_policy=False)
    with pytest.raises(ValueError, match="COMPLETE legal set"):
        verify_objective_identity(
            scores, [0, 1, 2, 3], centered, complete_legal_set=False
        )
    with pytest.raises(ValueError, match="cross_entropy"):
        verify_objective_identity(
            scores, [0, 1, 2, 3], centered, loss_is_cross_entropy=False
        )


def test_objective_rejects_misaligned_lengths():
    with pytest.raises(ValueError, match="misaligned"):
        verify_objective_identity([0.0, 1.0], [0, 1], [0.0, 0.0, 0.0])


def test_objective_uses_complete_legal_normalizer_not_sampled_subset():
    scores = [2.0, 0.0, -8.0]
    sampled = [0, 0, 1, 0]
    adv = grpo_advantages([1.0, 0.5, -1.0, 0.2]).advantages
    proof = verify_objective_identity(scores, sampled, adv)
    expected_lse = 2.0 + math.log(1.0 + math.exp(-2.0) + math.exp(-10.0))
    assert math.isclose(proof.logsumexp, expected_lse, abs_tol=1e-12)
    assert abs(proof.difference) <= 1e-9


def test_objective_rejects_sample_outside_complete_legal_set():
    with pytest.raises(ValueError, match="outside complete legal set"):
        verify_objective_identity([0.0, 1.0], [0, 2], [0.5, -0.5])


# --------------------------- 6. diagnostics -------------------------------- #


def test_policy_ess_between_one_and_n():
    uniform = [0.25, 0.25, 0.25, 0.25]
    assert math.isclose(policy_ess(uniform), 4.0, abs_tol=1e-12)
    peaked = [0.97, 0.01, 0.01, 0.01]
    assert 1.0 <= policy_ess(peaked) < 1.1


def test_kl_is_zero_for_identical_and_positive_otherwise():
    p = [0.5, 0.3, 0.2]
    assert math.isclose(kl_divergence(p, p), 0.0, abs_tol=1e-12)
    assert kl_divergence([0.9, 0.05, 0.05], p) > 0.0


def test_rank_correlation_and_top_agreement():
    assert math.isclose(rank_correlation([1, 2, 3, 4], [10, 20, 30, 40]), 1.0, abs_tol=1e-12)
    assert math.isclose(rank_correlation([1, 2, 3, 4], [40, 30, 20, 10]), -1.0, abs_tol=1e-12)
    assert math.isnan(rank_correlation([1, 1, 1], [1, 2, 3]))
    assert top_agreement([0.1, 0.7, 0.2], [5, 9, 1]) == 1.0
    assert top_agreement([0.7, 0.1, 0.2], [5, 9, 1]) == 0.0


def test_reward_spread_and_unique_actions():
    assert reward_spread([1.0, -1.0, 0.5]) == 2.0
    samples = [
        SampledAction(0, "e2e4", " e2e4", -1.0, 0.5),
        SampledAction(0, "e2e4", " e2e4", -1.0, 0.5),
        SampledAction(1, "d2d4", " d2d4", -1.2, 0.3),
    ]
    assert empirical_unique_actions(samples) == 2


def test_group_diagnostics_rollup():
    dist = legal_action_distribution(_acts([2.0, 1.0, 0.0]))
    samples = sample_actions(dist, 200, random.Random(3))
    rewards = [0.9, -0.2, -0.7]
    diag = group_diagnostics(
        samples,
        rewards,
        current_probabilities=dist.probabilities,
        parent_probabilities=dist.probabilities,
        parent_values_cp=[30.0, -70.0, -530.0],
        clip_fraction=0.0,
    )
    assert 1 <= diag.empirical_unique_actions <= 3
    assert math.isclose(diag.kl_current_vs_parent, 0.0, abs_tol=1e-12)
    assert math.isclose(diag.reward_spread, 1.6, abs_tol=1e-12)
    # current policy and Stockfish agree on the best move here.
    assert diag.top_agreement == 1.0
    assert math.isclose(diag.rank_correlation, 1.0, abs_tol=1e-12)
    assert math.isclose(diag.parent_rank_correlation, 1.0, abs_tol=1e-12)
    assert math.isclose(diag.ranking_drift, 0.0, abs_tol=1e-12)


# --------------------------- 7. alignment ---------------------------------- #


def test_alignment_validator_passes_clean_samples():
    dist = legal_action_distribution(_acts([2.0, 1.0, 0.0]))
    samples = sample_actions(dist, 30, random.Random(11))
    validate_alignment(dist, samples)  # must not raise


def test_alignment_validator_catches_uci_mismatch():
    dist = legal_action_distribution(_acts([2.0, 1.0, 0.0]))
    bad = [SampledAction(0, "WRONG", " e2e4", 2.0, dist.probabilities[0])]
    with pytest.raises(ValueError, match="uci"):
        validate_alignment(dist, bad)


def test_alignment_validator_catches_completion_and_prob_mismatch():
    dist = legal_action_distribution(_acts([2.0, 1.0, 0.0]))
    entry = dist.actions[0]
    wrong_completion = [
        SampledAction(0, entry.uci, "DIFFERENT", entry.sequence_logprob, dist.probabilities[0])
    ]
    with pytest.raises(ValueError, match="completion"):
        validate_alignment(dist, wrong_completion)
    wrong_prob = [
        SampledAction(0, entry.uci, entry.completion, entry.sequence_logprob, 0.999)
    ]
    with pytest.raises(ValueError, match="behavior_probability"):
        validate_alignment(dist, wrong_prob)


def test_alignment_validator_catches_out_of_range_index():
    dist = legal_action_distribution(_acts([2.0, 1.0, 0.0]))
    bad = [SampledAction(9, "e2e4", " e2e4", 2.0, 0.5)]
    with pytest.raises(ValueError, match="out of range"):
        validate_alignment(dist, bad)
