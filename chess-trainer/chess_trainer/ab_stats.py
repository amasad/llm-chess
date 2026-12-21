"""Shared A/B decision statistics (task #500).

Two different comparisons hide under one "noise threshold":

* **Head-to-head (one-sample).** One measured rate scored against a fixed
  constant -- e.g. the h2h bench's child-vs-parent match score against the
  0.5 null. Both policies play in the SAME games, so there is exactly one
  measured quantity. ~2 SE = ``2*sqrt(p(1-p)/n)``; at p=0.5 over 50 games
  that is +-0.141.

* **Cross-bench (two-sample).** The gap between two INDEPENDENTLY measured
  arms -- e.g. arm-minus-control match scores from separate 50-game benches.
  The variance of a difference of independent measurements is the SUM of
  their variances, so the band is sqrt(2) wider: +-0.200 at 50+50.

Until task #500 every campaign hand-rolled ``2*sqrt(.25/games)`` and applied
it to cross-bench gaps: deltas between 0.141 and 0.200 were called BEAT/LOSE
while still inside two-arm noise. The perception lane computed the difference
SE from the start (``_rate_diff_noise``); this module makes that the shared
decision path instead of a lesson trapped in one file.

Widening a pre-registered band is direction-neutral -- the tight band would
have manufactured a BEAT exactly as readily as a LOSE -- so pointing existing
campaign rules here is an instrument correction, not a post-hoc peek at the
data. Verdicts already published under the old bands are not edited; the
instrument changes going forward.
"""

from __future__ import annotations

import math

__all__ = [
    "rate_se",
    "h2h_threshold",
    "cross_arm_threshold",
    "noise_threshold",
    "rate_diff_threshold",
    "policy_note",
]


def rate_se(p: float, n: float) -> float:
    """Standard error of a rate ``p`` measured over ``n`` independent trials
    (variance floored away from zero so a 0%/100% rate keeps a finite band)."""
    return math.sqrt(max(p * (1.0 - p), 1e-6) / max(n, 1))


def h2h_threshold(games: float, *, p: float = 0.5, z: float = 2.0) -> float:
    """~z-SE band for ONE measured rate against a fixed null.

    Correct for head-to-head gates only: child vs parent scored in the same
    games against the 0.5 null. NOT for arm-minus-control gaps between two
    separately benched arms -- use :func:`cross_arm_threshold` there."""
    return z * rate_se(p, games)


def cross_arm_threshold(
    games_a: float, games_b: float | None = None, *, p: float = 0.5, z: float = 2.0
) -> float:
    """~z-SE band for the DIFFERENCE of two independently measured rates.

    Conservative p=0.5 variance per game on both sides (the same convention
    the old one-arm bands used); ``games_b`` defaults to ``games_a`` for the
    usual equal-size arms. At 50+50 games this is +-0.200 where the old
    one-arm band said +-0.141."""
    if games_b is None:
        games_b = games_a
    var = (p * (1.0 - p)) / max(games_a, 1) + (p * (1.0 - p)) / max(games_b, 1)
    return z * math.sqrt(max(var, 1e-12))


def noise_threshold(games: float, *, comparison: str) -> float:
    """Dispatch on the comparison kind so call sites must SAY which one they
    are: ``comparison="h2h"`` (one-sample) or ``comparison="cross"`` (two
    independent arms, equal game counts)."""
    if comparison == "h2h":
        return h2h_threshold(games)
    if comparison == "cross":
        return cross_arm_threshold(games)
    raise ValueError(
        f"unknown comparison kind {comparison!r}: pass 'h2h' (one measured "
        "arm vs a fixed null, e.g. the 0.5 head-to-head score) or 'cross' "
        "(two independently measured arms; the SE of the difference)"
    )


def rate_diff_threshold(
    p1: float, n1: float, p2: float, n2: float, *, z: float = 2.0
) -> float:
    """~z-SE band for the difference of two OBSERVED per-move/per-game rates,
    pooled (the perception lane's ``_rate_diff_noise``, promoted to the shared
    path). NaN when either side is unmeasured."""
    if not (n1 and n2 and 0 <= p1 <= 1 and 0 <= p2 <= 1):
        return float("nan")
    pooled = (p1 * n1 + p2 * n2) / (n1 + n2)
    var = max(pooled * (1.0 - pooled), 1e-6) * (1.0 / n1 + 1.0 / n2)
    return z * math.sqrt(var)


def policy_note(bench: dict | None, axis: str = "") -> str | None:
    """One verdict-facing line describing the policy a bench measured.

    Reads the ``policy`` stamp wide_bench writes into its annotations
    (task #500). Returns None when the bench predates the stamp -- old
    verdicts are not retroactively narrated."""
    pol = bench.get("policy") if isinstance(bench, dict) else None
    if not isinstance(pol, dict):
        return None
    prefix = f"{axis}: " if axis else ""
    label = pol.get("label") or "unlabelled policy"
    if pol.get("shipped"):
        return f"{prefix}bench policy: {label} [the shipped serving policy]"
    div = "; ".join(pol.get("divergence") or []) or "divergence unspecified"
    return (
        f"{prefix}bench policy: {label} -- NOT the shipped serving policy "
        f"({div})"
    )
