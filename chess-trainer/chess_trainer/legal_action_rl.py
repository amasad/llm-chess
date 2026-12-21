"""
legal_action_rl -- pure math for on-policy RL over a *complete* legal action set
================================================================================

This module is the offline, torch-free heart of a GRPO-style reinforcement
learning step for the shipped chess policy.  The served engine does not decode
one token at a time: it teacher-forces every legal UCI completion and plays the
sequence-logprob argmax (see :mod:`chess_trainer.legal_policy`).  RL over that
engine is therefore RL over a *finite, fully enumerated categorical* -- one
action per legal move -- which is a much friendlier object than open-ended text
generation.  Everything a learner most wants to be able to trust about such a
step can be checked *exactly*, on the CPU, without a GPU or a provider call:

* the behaviour policy is a genuine normalized distribution over the complete
  legal set (:func:`legal_action_distribution`);
* sampling really draws from that distribution and nothing else -- no argmax
  substitution, no "if the sample is illegal, fall back to best" (:func:`sample_actions`);
* the reward is a transparent function of Stockfish centipawn *regret*, and the
  raw ``cp_regret`` is always exposed alongside it (:func:`regret_reward`);
* GRPO advantages are clipped, standardized, and **exactly** re-centered so the
  group mean is zero to floating-point tolerance (:func:`grpo_advantages`); and
* the training loss the harness actually uses (``cross_entropy`` with signed
  per-token weights over the *whole* completion) is proven, numerically, to
  equal the policy-gradient surrogate ``-sum_a A(a) * logpi(a)`` for one
  on-policy step (:func:`verify_objective_identity`).

None of this replaces the trainer; it is the specification the trainer must not
violate, encoded as functions that hard-fail when an assumption is broken.

Why "hard-fail" rather than "clamp and continue"?  Because every assumption
here is load-bearing for the *correctness* of the gradient, not merely its
numerical niceness.  A group whose advantages do not sum to zero silently
injects a baseline the algebra below does not account for; an "off-policy"
weight set makes the CE-equals-surrogate identity false; an incomplete legal
set means ``logpi`` is not a real log-probability.  Each of those turns a
theorem into a plausible-looking bug, so we refuse rather than continue.

Provider calls, Stockfish processes, and checkpointing live elsewhere.  This
file imports only the standard library and
:func:`chess_trainer.legal_policy.stable_softmax`, so its claims are cheap to
test to the last bit.
"""

from __future__ import annotations

import math
import random
import statistics
from dataclasses import dataclass
from typing import Sequence

from chess_trainer.legal_policy import stable_softmax


# --------------------------------------------------------------------------- #
# 1. The behaviour policy: a normalized distribution over the legal action set #
# --------------------------------------------------------------------------- #


@dataclass(frozen=True)
class LegalAction:
    """One fully specified legal action of the teacher-forced categorical.

    ``uci`` is the move in Universal Chess Interface notation (e.g. ``e2e4``);
    it is the identity of the action.  ``completion`` is the exact string the
    model was scored on to produce ``sequence_logprob`` -- keeping both means we
    can validate later that the string we train on is the string we scored
    (a mismatch there is the single most common way a legal-action RL loop goes
    quietly wrong).  ``sequence_logprob`` is the teacher-forced log-probability
    the *behaviour* (parent) policy assigned to the whole completion.
    """

    uci: str
    completion: str
    sequence_logprob: float


@dataclass(frozen=True)
class ActionDistribution:
    """A complete, normalized categorical over the legal action set.

    ``probabilities[i]`` is the behaviour probability of ``actions[i]``.  The
    invariant this type guarantees (enforced in :func:`legal_action_distribution`)
    is that the actions are a one-to-one unique legal set, every score is
    finite, and the probabilities are strictly positive and sum to one.
    """

    actions: tuple[LegalAction, ...]
    probabilities: tuple[float, ...]
    temperature: float

    def index_of(self, uci: str) -> int:
        for i, a in enumerate(self.actions):
            if a.uci == uci:
                return i
        raise KeyError(f"no legal action {uci!r} in distribution")


def legal_action_distribution(
    actions: Sequence[LegalAction], *, temperature: float = 1.0
) -> ActionDistribution:
    """Build the normalized behaviour distribution from sequence log scores.

    The mapping from teacher-forced sequence log-probabilities to a categorical
    is a temperature-softmax (delegated to
    :func:`chess_trainer.legal_policy.stable_softmax`, the same normalizer the
    shipped policy uses, so behaviour here and in production cannot diverge).

    Strictness is the point.  We reject:

    * an empty action set (there is no distribution over nothing);
    * duplicate UCI moves (the categorical would double-count an outcome and
      the sampling frequencies below would be meaningless);
    * non-finite scores (``stable_softmax`` also guards this, but we want the
      error message to name the offending move); and
    * -- after normalization -- any non-finite or non-positive probability, so
      callers may rely on ``logpi`` being defined everywhere.
    """

    actions = tuple(actions)
    if not actions:
        raise ValueError("a legal action distribution needs at least one action")

    seen: set[str] = set()
    for a in actions:
        if not isinstance(a.uci, str) or not a.uci:
            raise ValueError(f"action has a non-string/empty UCI: {a.uci!r}")
        if a.uci in seen:
            raise ValueError(f"duplicate legal action {a.uci!r}: the set must be one-to-one")
        seen.add(a.uci)
        if not math.isfinite(a.sequence_logprob):
            raise ValueError(
                f"action {a.uci!r} has non-finite sequence_logprob {a.sequence_logprob!r}"
            )

    probs = stable_softmax([a.sequence_logprob for a in actions], temperature=temperature)
    if any((not math.isfinite(p)) or p <= 0.0 for p in probs):
        raise AssertionError("behaviour probabilities must be finite and strictly positive")
    total = math.fsum(probs)
    if not math.isclose(total, 1.0, rel_tol=0.0, abs_tol=1e-12):
        raise AssertionError(f"behaviour probabilities did not normalize (sum={total!r})")

    return ActionDistribution(
        actions=actions, probabilities=tuple(probs), temperature=float(temperature)
    )


# --------------------------------------------------------------------------- #
# 2. Sampling: draw from the categorical, carrying full provenance            #
# --------------------------------------------------------------------------- #


@dataclass(frozen=True)
class SampledAction:
    """A single categorical draw, carrying everything the trainer needs.

    Every field is *exactly* what was scored/sampled -- there is no argmax
    substitution and no illegal-move fallback anywhere in this module.  If the
    categorical draws a bad move, the bad move is what is returned; the reward
    function is responsible for teaching the policy away from it.
    """

    action_index: int
    uci: str
    completion: str
    sequence_logprob: float
    behavior_probability: float


def sample_actions(
    dist: ActionDistribution, n: int, rng: random.Random
) -> list[SampledAction]:
    """Draw ``n`` actions with replacement from ``dist`` using ``rng``.

    Sampling is *with replacement* because a GRPO group is a set of independent
    Monte-Carlo rollouts from the same behaviour policy -- the same move may
    (and for a peaked policy usually will) come up more than once, and its
    repeated appearance is exactly the empirical frequency GRPO standardizes.

    The randomness source is injected (a :class:`random.Random`) rather than
    read from the global module state, so a test can pin a seed and assert on
    exact frequencies, and so two parallel groups cannot accidentally share a
    stream.  We use inverse-CDF sampling on the module's own probabilities
    rather than :meth:`random.Random.choices` so the mapping from a uniform
    draw to an action is explicit and auditable.
    """

    if not isinstance(rng, random.Random):
        raise TypeError("rng must be a random.Random instance for reproducibility")
    if n <= 0:
        raise ValueError("must draw a positive number of actions")

    # Cumulative distribution, ending exactly at the normalized total.
    cumulative: list[float] = []
    running = 0.0
    for p in dist.probabilities:
        running += p
        cumulative.append(running)

    out: list[SampledAction] = []
    for _ in range(n):
        u = rng.random() * running  # scale into [0, sum) to absorb fsum drift
        idx = _bisect_index(cumulative, u)
        a = dist.actions[idx]
        out.append(
            SampledAction(
                action_index=idx,
                uci=a.uci,
                completion=a.completion,
                sequence_logprob=a.sequence_logprob,
                behavior_probability=dist.probabilities[idx],
            )
        )
    return out


def _bisect_index(cumulative: Sequence[float], u: float) -> int:
    """Smallest ``i`` with ``u < cumulative[i]`` (last index if ``u`` is at the top)."""

    lo, hi = 0, len(cumulative) - 1
    while lo < hi:
        mid = (lo + hi) // 2
        if u < cumulative[mid]:
            hi = mid
        else:
            lo = mid + 1
    return lo


# --------------------------------------------------------------------------- #
# 3. Reward from Stockfish centipawn regret                                   #
# --------------------------------------------------------------------------- #


@dataclass(frozen=True)
class RegretReward:
    """A reward derived from centipawn regret, always exposing the raw regret.

    ``cp_regret`` is ``best_value - action_value`` in centipawns (>= 0, zero for
    a best move).  ``reward`` is a monotone-decreasing, bounded transform of it
    -- callers that want the raw signal (for diagnostics, or a different shaping)
    read ``cp_regret`` directly; the two never disagree because they are the same
    number under a fixed transform.
    """

    action_index: int
    cp_regret: float
    reward: float


def regret_reward(
    values_cp: Sequence[float],
    *,
    scale_cp: float = 120.0,
) -> list[RegretReward]:
    """Turn per-legal-action Stockfish values into regret-based rewards.

    The regret of action ``a`` is ``max_b V(b) - V(a)`` -- how much worse than
    the best legal move it is, in centipawns.  The best move has zero regret; a
    hanging queen has a large one.  Regret (rather than raw value) is the right
    RL signal because it is invariant to the position's static evaluation: a
    winning and a losing position both reward "play the best available move".

    The reward is a bounded monotone map of regret,

    ``r(a) = 2 * exp(-cp_regret / scale_cp) - 1  in (-1, 1]``,

    so a best move earns ``+1``, a small slip earns a little less, and an
    arbitrarily bad move saturates toward ``-1`` instead of dominating the group
    with an unbounded penalty.  ``scale_cp`` sets how many centipawns of regret
    cost roughly ``1 - 1/e`` of the reward span.  Whatever shaping a caller
    prefers, ``cp_regret`` is preserved verbatim on every record.
    """

    if not values_cp:
        raise ValueError("regret reward needs at least one action value")
    vals = [float(v) for v in values_cp]
    if any(not math.isfinite(v) for v in vals):
        raise ValueError("Stockfish values must all be finite")
    if not (math.isfinite(scale_cp) and scale_cp > 0):
        raise ValueError("scale_cp must be finite and > 0")

    best = max(vals)
    out: list[RegretReward] = []
    for i, v in enumerate(vals):
        regret = best - v
        reward = 2.0 * math.exp(-regret / scale_cp) - 1.0
        out.append(RegretReward(action_index=i, cp_regret=regret, reward=reward))
    return out


# --------------------------------------------------------------------------- #
# 4. GRPO advantages: clipped, standardized, exactly re-centered              #
# --------------------------------------------------------------------------- #


@dataclass(frozen=True)
class GRPOAdvantages:
    """Standardized group-relative advantages plus why they look the way they do.

    ``advantages`` sum to zero to ``1e-9`` by construction (the re-centering
    step below).  ``skipped`` is ``True`` for a degenerate group whose rewards
    have no spread -- there is nothing relative to learn, so the caller should
    drop the group rather than divide by zero.  ``reason`` is a human-readable
    explanation of the decision, for logs and teaching.
    """

    advantages: tuple[float, ...]
    skipped: bool
    reason: str
    mean_reward: float
    std_reward: float
    clip_fraction: float


def grpo_advantages(
    rewards: Sequence[float],
    *,
    clip: float = 4.0,
    min_std: float = 1e-8,
) -> GRPOAdvantages:
    """Compute GRPO advantages: standardize within the group, clip, re-center.

    GRPO ("Group Relative Policy Optimization") replaces a learned value
    baseline with the *group mean*: the advantage of a rollout is how much
    better its reward is than the average reward of the group sampled from the
    same state.  Concretely:

    1.  ``A_raw = (r - mean(r)) / std(r)`` -- centre on the group and scale by
        the group spread, so the units are "standard deviations above typical".
    2.  Clip to ``[-clip, clip]`` -- one catastrophic rollout should not own the
        whole gradient.
    3.  **Re-centre exactly**: subtract the mean of the *clipped* advantages, so
        the group mean is zero to ``1e-9`` even though clipping generically
        breaks the zero-mean that step 1 produced.

    Step 3 is not cosmetic.  The policy-gradient identity in
    :func:`verify_objective_identity` requires ``sum_a A(a) = 0`` exactly; a
    group whose advantages do not sum to zero injects an unaccounted baseline
    into the gradient.  We therefore assert the sum is within ``1e-9`` and raise
    if some pathological input defeats the re-centering.

    A group whose rewards have (near) zero spread is *skipped*: with no spread
    there is no relative signal, and ``A_raw`` would be ``0/0``.  We return
    all-zero advantages, ``skipped=True``, and a reason, so the caller can drop
    the group cleanly.
    """

    if not rewards:
        raise ValueError("GRPO needs at least one reward")
    rs = [float(r) for r in rewards]
    if any(not math.isfinite(r) for r in rs):
        raise ValueError("rewards must all be finite")
    if clip <= 0:
        raise ValueError("clip must be positive")

    n = len(rs)
    mean = statistics.fmean(rs)
    # Population std (ddof=0): the group *is* the population of rollouts.
    var = statistics.fmean((r - mean) ** 2 for r in rs)
    std = math.sqrt(var)

    if n == 1 or std <= min_std:
        return GRPOAdvantages(
            advantages=tuple(0.0 for _ in rs),
            skipped=True,
            reason=(
                f"zero-spread group (n={n}, std={std:.3e} <= {min_std:.0e}): "
                "no relative signal to learn from"
            ),
            mean_reward=mean,
            std_reward=std,
            clip_fraction=0.0,
        )

    standardized = [(r - mean) / std for r in rs]
    clipped = [max(-clip, min(clip, a)) for a in standardized]
    n_clipped = sum(1 for a in standardized if a < -clip or a > clip)

    # Exact re-centering: subtract the mean of the clipped values.
    recenter = statistics.fmean(clipped)
    advantages = [a - recenter for a in clipped]

    s = math.fsum(advantages)
    if abs(s) > 1e-9:
        raise AssertionError(
            f"advantages failed to re-center: sum={s!r} exceeds 1e-9 tolerance"
        )

    return GRPOAdvantages(
        advantages=tuple(advantages),
        skipped=False,
        reason=f"standardized over n={n}, clipped {n_clipped}/{n} to +/-{clip}",
        mean_reward=mean,
        std_reward=std,
        clip_fraction=n_clipped / n,
    )


# --------------------------------------------------------------------------- #
# 5. Objective compatibility: CE with signed weights == the PG surrogate       #
# --------------------------------------------------------------------------- #


@dataclass(frozen=True)
class ObjectiveIdentity:
    """The numeric proof that the CE loss equals the policy-gradient surrogate."""

    surrogate_loss: float          # -sum_a A(a) * logpi(a)
    signed_ce_loss: float          # -sum_a A(a) * s(a)  (signed completion CE)
    difference: float              # surrogate - signed_ce  (== 0 up to tol)
    logsumexp: float
    explanation: str


def verify_objective_identity(
    legal_action_scores: Sequence[float],
    sampled_action_indices: Sequence[int],
    advantages: Sequence[float],
    *,
    on_policy: bool = True,
    complete_legal_set: bool = True,
    loss_is_cross_entropy: bool = True,
    tol: float = 1e-9,
) -> ObjectiveIdentity:
    r"""Prove, numerically, that signed-weight CE equals the PG surrogate.

    Setup.  For the *current* policy we have one real-valued score ``s(a)`` per
    legal action (the teacher-forced sequence log-score).  The current
    log-probability of action ``a`` over the complete legal set is

        ``logpi(a) = s(a) - logsumexp(s)``.

    The one-step policy-gradient surrogate whose gradient is the REINFORCE /
    GRPO update is

        ``L_surrogate = - sum_i A_i * logpi(a_i)``.

    The subscript ``i`` matters: a stochastic group samples *with replacement*,
    so the same legal action may occur more than once.  ``sampled_action_indices``
    binds each advantage to the full legal-set entry that was actually drawn.

    The harness, however, trains with token-level ``cross_entropy`` and a
    *signed* per-completion weight ``A(a)`` (see
    :func:`chess_trainer.tinker_io.build_sft_datum` for how a weight scales the
    completion NLL).  Cross-entropy on the completion of action ``a`` with
    weight ``A(a)`` contributes ``- A(a) * s(a)`` (the completion log-score is
    exactly ``s(a)``), so the harness minimizes the *signed completion CE*

        ``L_ce = - sum_i A_i * s(a_i)``.

    Claim.  When the advantages are **exactly centered** (``sum_a A(a) = 0``),

        ``L_surrogate = - sum_i A_i * (s(a_i) - logsumexp(s_legal))``
                     ``= - sum_i A_i * s(a_i) + logsumexp(s_legal) * sum_i A_i``
                     ``= - sum_i A_i * s(a_i)``
                     ``= L_ce``.

    The ``logsumexp`` term -- the only difference between a raw completion score
    and a genuine log-probability -- **cancels** precisely because the centered
    advantages sum to zero.  That is why the harness can train a normalized
    policy gradient with an *un-normalized* completion cross-entropy: the
    normalizer is a constant across the group and a zero-sum weighting is blind
    to constants.

    Validity is narrow, so we hard-fail unless *every* precondition holds:

    * **one on-policy step** -- the identity is for ``pi == pi_behaviour``; once
      the weights are importance-ratios of a stale policy the cancellation no
      longer applies (``on_policy`` must be ``True``);
    * **exactly centered** -- ``sum_a A(a)`` must be within ``tol`` of zero, or
      the ``logsumexp`` term survives (this is *why* :func:`grpo_advantages`
      re-centers so aggressively);
    * **complete legal set scoring** -- ``logpi`` is a log-probability only if
      ``s`` covers every legal action, so ``logsumexp(s)`` is the true log
      normalizer (``complete_legal_set`` must be ``True``); and
    * **cross_entropy signed weights** -- the loss must literally be CE with
      signed per-completion weights for ``- A(a) * s(a)`` to be its
      contribution (``loss_is_cross_entropy`` must be ``True``).

    On success we return both losses and their (tiny) difference; on any broken
    precondition we raise, because a silently-false identity is worse than a
    crash.
    """

    scores = [float(s) for s in legal_action_scores]
    indices = [int(i) for i in sampled_action_indices]
    advs = [float(a) for a in advantages]
    if len(indices) != len(advs):
        raise ValueError(
            f"misaligned: {len(indices)} sampled indices vs {len(advs)} advantages"
        )
    if not scores:
        raise ValueError("objective identity needs at least one legal action")
    if not indices:
        raise ValueError("objective identity needs at least one sampled action")
    if any(not math.isfinite(x) for x in scores):
        raise ValueError("action scores must be finite")
    if any(not math.isfinite(x) for x in advs):
        raise ValueError("advantages must be finite")
    if any(i < 0 or i >= len(scores) for i in indices):
        raise ValueError(
            f"sampled action index outside complete legal set of size {len(scores)}"
        )

    if not on_policy:
        raise ValueError(
            "objective identity holds for exactly one ON-POLICY step; with "
            "importance-weighted (off-policy) advantages the logsumexp term no "
            "longer cancels"
        )
    if not complete_legal_set:
        raise ValueError(
            "logpi = s - logsumexp(s) is a log-probability only when s scores "
            "the COMPLETE legal set; an incomplete set has the wrong normalizer"
        )
    if not loss_is_cross_entropy:
        raise ValueError(
            "the identity assumes token-level cross_entropy with signed "
            "per-completion weights; a different loss does not give -A*s"
        )

    adv_sum = math.fsum(advs)
    if abs(adv_sum) > tol:
        raise AssertionError(
            f"advantages are not exactly centered (sum={adv_sum!r} > {tol}); "
            "the logsumexp normalizer will not cancel and CE != surrogate"
        )

    lse = _logsumexp(scores)
    sampled_scores = [scores[i] for i in indices]
    sampled_logpi = [s - lse for s in sampled_scores]
    surrogate = -math.fsum(a * lp for a, lp in zip(advs, sampled_logpi))
    signed_ce = -math.fsum(a * s for a, s in zip(advs, sampled_scores))
    diff = surrogate - signed_ce

    if abs(diff) > 1e-7:
        raise AssertionError(
            f"objective identity failed numerically: surrogate-CE={diff!r}"
        )

    return ObjectiveIdentity(
        surrogate_loss=surrogate,
        signed_ce_loss=signed_ce,
        difference=diff,
        logsumexp=lse,
        explanation=(
            "logsumexp(s) * sum(A) cancelled because sum(A)=0; valid for one "
            "on-policy step over the complete legal set trained with signed-"
            "weight cross_entropy"
        ),
    )


def _logsumexp(xs: Sequence[float]) -> float:
    peak = max(xs)
    return peak + math.log(math.fsum(math.exp(x - peak) for x in xs))


# --------------------------------------------------------------------------- #
# 6. Pure diagnostics                                                          #
# --------------------------------------------------------------------------- #


def policy_ess(probabilities: Sequence[float]) -> float:
    """Effective sample size of a categorical: ``1 / sum_a p(a)^2``.

    Ranges from ``1`` (a one-hot, peaked policy) to ``len(p)`` (uniform).  It is
    the reciprocal of the collision (Simpson) probability and answers "how many
    moves is this policy really considering?".
    """

    ps = [float(p) for p in probabilities]
    if not ps:
        raise ValueError("ESS needs a non-empty distribution")
    denom = math.fsum(p * p for p in ps)
    if denom <= 0:
        raise ValueError("ESS denominator must be positive")
    return 1.0 / denom


def kl_divergence(current: Sequence[float], parent: Sequence[float]) -> float:
    """``KL(current || parent) = sum_a c(a) * log(c(a) / p(a))`` in nats."""

    cs = [float(c) for c in current]
    ps = [float(p) for p in parent]
    if len(cs) != len(ps):
        raise ValueError("KL needs aligned distributions of equal length")
    if not cs:
        raise ValueError("KL needs a non-empty distribution")
    return math.fsum(
        c * (math.log(max(c, 1e-300)) - math.log(max(p, 1e-300)))
        for c, p in zip(cs, ps)
    )


def empirical_unique_actions(samples: Sequence[SampledAction]) -> int:
    """How many distinct legal moves a group of rollouts actually explored."""

    return len({s.uci for s in samples})


def reward_spread(rewards: Sequence[float]) -> float:
    """max - min reward: the raw dynamic range GRPO standardization divides by."""

    if not rewards:
        raise ValueError("reward spread needs at least one reward")
    rs = [float(r) for r in rewards]
    return max(rs) - min(rs)


def top_agreement(current: Sequence[float], reference: Sequence[float]) -> float:
    """1.0 if both distributions put their mass peak on the same action, else 0.0."""

    cs = [float(c) for c in current]
    rs = [float(r) for r in reference]
    if len(cs) != len(rs) or not cs:
        raise ValueError("top agreement needs aligned non-empty distributions")
    return float(max(range(len(cs)), key=cs.__getitem__) == max(range(len(rs)), key=rs.__getitem__))


def rank_correlation(a: Sequence[float], b: Sequence[float]) -> float:
    """Spearman rank correlation between two orderings, with tie-averaged ranks.

    A practical, dependency-free monotonic-agreement score in ``[-1, 1]``:
    ``+1`` when the two rankings agree perfectly, ``-1`` when reversed, ``0`` for
    no monotone relationship.  Returns ``nan`` if either side is constant (rank
    variance is zero, so correlation is undefined).
    """

    xs = [float(x) for x in a]
    ys = [float(y) for y in b]
    if len(xs) != len(ys) or len(xs) < 2:
        raise ValueError("rank correlation needs aligned sequences of length >= 2")
    rx = _tie_averaged_ranks(xs)
    ry = _tie_averaged_ranks(ys)
    mx = statistics.fmean(rx)
    my = statistics.fmean(ry)
    cov = math.fsum((a - mx) * (b - my) for a, b in zip(rx, ry))
    vx = math.fsum((a - mx) ** 2 for a in rx)
    vy = math.fsum((b - my) ** 2 for b in ry)
    if vx <= 0 or vy <= 0:
        return float("nan")
    return cov / math.sqrt(vx * vy)


def _tie_averaged_ranks(values: Sequence[float]) -> list[float]:
    order = sorted(range(len(values)), key=values.__getitem__)
    ranks = [0.0] * len(values)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and values[order[j + 1]] == values[order[i]]:
            j += 1
        avg = (i + j) / 2.0  # 0-based average rank for the tied block
        for k in range(i, j + 1):
            ranks[order[k]] = avg
        i = j + 1
    return ranks


@dataclass(frozen=True)
class GroupDiagnostics:
    """A rollup of the pure diagnostics for one on-policy group."""

    empirical_unique_actions: int
    reward_spread: float
    policy_ess: float
    clip_fraction: float
    kl_current_vs_parent: float
    rank_correlation: float
    parent_rank_correlation: float
    ranking_drift: float
    top_agreement: float


def group_diagnostics(
    samples: Sequence[SampledAction],
    rewards: Sequence[float],
    *,
    current_probabilities: Sequence[float],
    parent_probabilities: Sequence[float],
    parent_values_cp: Sequence[float],
    clip_fraction: float,
) -> GroupDiagnostics:
    """Bundle the per-group diagnostics a learner reads after each RL step.

    ``rank_correlation`` and ``top_agreement`` compare the *current* policy's
    move ordering against the Stockfish value ordering (``parent_values_cp``).
    ``parent_rank_correlation`` freezes the same comparison for the untouched
    parent and ``ranking_drift`` is current minus parent: positive means the
    learned ordering moved toward Stockfish, negative means it drifted away.
    """

    if not samples:
        raise ValueError("group diagnostics need at least one sampled action")
    current_rank = rank_correlation(current_probabilities, parent_values_cp)
    parent_rank = rank_correlation(parent_probabilities, parent_values_cp)
    drift = (
        float("nan")
        if not (math.isfinite(current_rank) and math.isfinite(parent_rank))
        else current_rank - parent_rank
    )
    return GroupDiagnostics(
        empirical_unique_actions=empirical_unique_actions(samples),
        reward_spread=reward_spread(rewards),
        policy_ess=policy_ess(current_probabilities),
        clip_fraction=float(clip_fraction),
        kl_current_vs_parent=kl_divergence(current_probabilities, parent_probabilities),
        rank_correlation=current_rank,
        parent_rank_correlation=parent_rank,
        ranking_drift=drift,
        top_agreement=top_agreement(current_probabilities, parent_values_cp),
    )


# --------------------------------------------------------------------------- #
# 7. Alignment validator: the string we train on is the string we scored       #
# --------------------------------------------------------------------------- #


def validate_alignment(
    dist: ActionDistribution, samples: Sequence[SampledAction]
) -> None:
    """Hard-fail if any sampled record disagrees with its distribution entry.

    A sampled action carries its own ``uci``/``completion``/``behavior_probability``
    for the trainer's convenience, but those are only trustworthy if they still
    match the distribution they were drawn from.  This validator catches the
    classic bug where the completion string sent to the loss has drifted from
    the one that was scored (a re-tokenization, a trailing space, an off-by-one
    action index) -- which would make the behaviour probability, and hence the
    importance weight, a lie.
    """

    n = len(dist.actions)
    for k, s in enumerate(samples):
        if not (0 <= s.action_index < n):
            raise ValueError(f"sample {k}: action_index {s.action_index} out of range [0,{n})")
        a = dist.actions[s.action_index]
        if s.uci != a.uci:
            raise ValueError(
                f"sample {k}: uci {s.uci!r} != distribution uci {a.uci!r} at index {s.action_index}"
            )
        if s.completion != a.completion:
            raise ValueError(
                f"sample {k}: completion for {s.uci!r} does not match the scored completion"
            )
        if s.sequence_logprob != a.sequence_logprob:
            raise ValueError(
                f"sample {k}: sequence_logprob for {s.uci!r} does not match the scored value"
            )
        expected_p = dist.probabilities[s.action_index]
        if not math.isclose(s.behavior_probability, expected_p, rel_tol=0.0, abs_tol=1e-12):
            raise ValueError(
                f"sample {k}: behavior_probability {s.behavior_probability!r} != "
                f"distribution probability {expected_p!r} for {s.uci!r}"
            )
