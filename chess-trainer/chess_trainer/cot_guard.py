"""
cot_guard -- the CoT explanation-interface guard, shared and enforceable
========================================================================

Task #323. The task-297 A/B proved that a short terse-heavy continuation from
a mixed-format parent can silently destroy the CoT commentary interface even
with the standard ~8% same-checkpoint commentary rehearsal blended in (parent
greedy legal 66.7% -> 52.5% for the plain 8% control, -> 0% for the target
arm, after only 4,096 logical rows). Two consequences live here:

1. ``cot_guard(parent_cot, child_cot)`` -- ONE guard implementation shared by
   every continuation-style trainer (``legal_policy_run``, the rehearsal
   sweep, and anything future). A child metric that *became unmeasurable*
   (parent had it, child is None -- e.g. no legal greedy move ever parsed)
   counts as a FAIL, never as "skipped": a broken interface must not pass by
   producing nothing gradable.

2. ``enforce_cot_guard(...)`` -- the hard gate. A failing guard raises
   :class:`CotGuardFailure` so the surrounding run exits non-zero and can
   never be reported as a pass. Deliberately destructive experiments (like
   the sweep itself, which must *record* failures) opt out explicitly with
   ``COT_GUARD_ENFORCE=0``.

``CONTINUATION_DEFAULTS`` is the rehearsal recipe every continuation-style
trainer uses unless overridden -- the winner of the task-323 controlled sweep.
"""

from __future__ import annotations

import os

# Guard thresholds (kept identical to the task-297 decision rule).
COT_LEGAL_GUARD_PP = 0.05        # legal/format rate may drop at most 5pp
COT_REGRET_GUARD = 25.0          # mean cp regret may worsen at most 25cp
COT_GROUNDED_GUARD_PP = 0.10     # groundedness may drop at most 10pp

# The default rehearsal recipe for continuation-style trainers
# (legal_policy_train-style runs). Task-323 sweep verdict
# (docs/research/COT_REHEARSAL_SWEEP.md): NO recipe tested (share 8-50%,
# loss weight x4, tail ordering) kept the FULL interface -- higher share
# preserves legal/format but degrades paired regret and groundedness, and
# weighting/ordering are actively harmful. So the defaults stay the standard
# corpus blend, and THE HARD GATE (not the recipe) is what makes
# continuations safe: any run that breaks the interface fails loudly.
CONTINUATION_DEFAULTS = {
    "commentary_fraction": 0.08,
    "commentary_weight": 1.0,
    "ordering": "interleaved",
}


class CotGuardFailure(RuntimeError):
    """The CoT explanation interface degraded past the guard thresholds."""


def _drop(base: dict, child: dict, key: str):
    """Positive == child worse. None only when the PARENT lacks the metric."""
    b = base.get(key)
    if b is None:
        return None, False
    t = child.get(key)
    if t is None:
        # Parent had this metric; the child made it unmeasurable. That is a
        # broken interface, not missing data.
        return None, True
    return round(b - t, 6), False


def cot_guard(base_cot: dict, child_cot: dict) -> tuple[dict, bool]:
    """Compare a child checkpoint's CoT interface metrics to a baseline.

    Returns ``(guard_detail, ok)``. ``ok`` is False when any measured drop
    exceeds its threshold OR any parent-measured metric became unmeasurable
    in the child.
    """
    ok = True

    legal_drop, broken = _drop(base_cot, child_cot, "greedy_legal_rate")
    ok &= not broken and not (legal_drop is not None and legal_drop > COT_LEGAL_GUARD_PP)

    format_drop, broken = _drop(base_cot, child_cot, "greedy_format_rate")
    if format_drop is None and not broken:
        format_drop, broken = _drop(base_cot, child_cot, "greedy_format_ok_rate")
    ok &= not broken and not (format_drop is not None and format_drop > COT_LEGAL_GUARD_PP)

    # Quality checks (regret, groundedness). Unpaired aggregates are
    # SURVIVAL-CONFOUNDED when legality differs: a child that answers more
    # positions is graded on harder cases the parent never attempted. When
    # both sides carry per-position records, compare on the intersection of
    # positions BOTH answered legally instead.
    paired = _paired_quality(base_cot, child_cot)

    regret_worse = None
    if paired is not None:
        regret_worse = paired["regret_worse"]
        if regret_worse is None:
            ok = False  # nothing jointly gradable == broken interface
        elif regret_worse > COT_REGRET_GUARD:
            ok = False
    else:
        b, t = base_cot.get("mean_regret_cp"), child_cot.get("mean_regret_cp")
        if b is not None:
            if t is None:
                ok = False
            else:
                regret_worse = round(t - b, 3)
                if regret_worse > COT_REGRET_GUARD:
                    ok = False

    # Groundedness stays an aggregate per-claim rate: unlike regret it is not
    # survival-confounded (every position's reasoning span is graded whether
    # or not the move parsed legally), and ungrounded claims are exactly the
    # failure the explanation mode must not ship.
    grounded_drop, broken = _drop(base_cot, child_cot, "grounded_claim_rate")
    ok &= not broken and not (
        grounded_drop is not None and grounded_drop > COT_GROUNDED_GUARD_PP
    )

    guard = {
        "legal_rate_drop": legal_drop,
        "format_rate_drop": format_drop,
        "cp_regret_worse": regret_worse,
        "grounded_rate_drop": grounded_drop,
    }
    if paired is not None:
        guard["paired"] = True
        guard["paired_positions"] = paired["n"]
        # Task #449: the mean's shape, so a good paired mean can never be
        # believed without its median + better/worse split next to it.
        if paired.get("changed_decisions"):
            guard["changed_decisions"] = paired["changed_decisions"]
            if paired["changed_decisions"].get("warning"):
                guard["split_warning"] = paired["changed_decisions"]["warning"]
    return guard, bool(ok)


def _paired_quality(base_cot: dict, child_cot: dict) -> dict | None:
    """Paired regret/groundedness on the both-legal position intersection.

    Returns None when either side lacks aligned ``per_position`` records
    (older results), falling back to the unpaired aggregate checks.
    """
    bp, cp = base_cot.get("per_position"), child_cot.get("per_position")
    if not bp or not cp or len(bp) != len(cp):
        return None
    # ``regret_cp`` is None for a legal-but-unlabelled move (see
    # frozen_eval.evaluate_pack); such rows cannot be paired on quality.
    both = [(b, c) for b, c in zip(bp, cp)
            if b["legal"] and c["legal"]
            and b.get("regret_cp") is not None and c.get("regret_cp") is not None]
    regret_worse = None
    split = None
    if both:
        b_mean = sum(b["regret_cp"] for b, _ in both) / len(both)
        c_mean = sum(c["regret_cp"] for _, c in both) / len(both)
        regret_worse = round(c_mean - b_mean, 3)
        # Task #449: a paired MEAN alone can be carried by a fat tail of a
        # few positions. Report the median + better/worse/tied of the
        # decisions that actually changed, with a near-even split flagged.
        from chess_trainer import decision_split

        deltas = [c["regret_cp"] - b["regret_cp"] for b, c in both
                  if c["regret_cp"] != b["regret_cp"]]
        split = decision_split.split_paired_deltas(deltas)
    return {"n": len(both), "regret_worse": regret_worse,
            "changed_decisions": split}


def enforcement_enabled() -> bool:
    return os.environ.get("COT_GUARD_ENFORCE", "1") != "0"


def enforce_cot_guard(base_cot: dict, child_cot: dict, *, context: str = "") -> dict:
    """Hard gate: raise :class:`CotGuardFailure` when the guard fails.

    Returns the guard detail on pass. ``COT_GUARD_ENFORCE=0`` downgrades the
    raise to a loud print (for experiments that must record failures).
    """
    guard, ok = cot_guard(base_cot, child_cot)
    if not ok:
        message = (
            f"CoT interface guard FAILED{f' ({context})' if context else ''}: "
            f"{guard} (thresholds: legal/format {COT_LEGAL_GUARD_PP:.0%}, "
            f"regret {COT_REGRET_GUARD:.0f}cp, grounded {COT_GROUNDED_GUARD_PP:.0%})"
        )
        if enforcement_enabled():
            raise CotGuardFailure(message)
        print(f"WARNING (COT_GUARD_ENFORCE=0): {message}")
    return guard
