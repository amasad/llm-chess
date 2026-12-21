"""
decision_split -- never trust a mean centipawn-regret delta alone
=================================================================

Task #449. The two-ply search lane (SEARCH_TWO_PLY_VERDICT.md, "The shape of
that offline win") passed every offline gate on a **mean** regret improvement
of -23.6cp and then rated **zero Elo** in 320 ladder games. Restricting to the
decisions the change actually touched told the real story before any game was
played:

    mean delta   -72.5 cp     <- what the gate saw
    median delta  -7.0 cp     <- what the games got
    better/worse  38 / 26     <- a per-decision coin flip with a fat good tail

A change that is a coin flip per decision can post an excellent mean when a
handful of rare large rescues carry it -- and over ~55 moves a game the coin
flips average out while the tail is too rare to pay for itself. That is
exactly a -27 Elo, p = 0.57 outcome, and it cost a full ladder A/B to
discover because the diagnosis was computed after the fact, by hand.

This module makes the diagnosis automatic. Every reporting path that states a
paired mean centipawn-regret delta for a policy/checkpoint change calls
:func:`split_paired_deltas` on the same per-decision deltas and reports the
**median** and the **better / worse / tied counts** alongside the mean -- and
when the split is near-even, the summary carries a loud warning instead of
leaving a reader to notice.

Convention: a delta is ``changed - baseline`` in centipawns of regret, so
**negative = the change helped** that decision.
"""

from __future__ import annotations

import math
import statistics

# The split is "near-even" when the sign test cannot tell it from a coin
# flip at ~2 sigma: z = (better - worse) / sqrt(better + worse) < 2. The
# search lane's 38/26 gives z = 1.5 -- exactly the case this exists to flag.
NEAR_EVEN_Z = 2.0


def near_even_warning(better: int, worse: int) -> str | None:
    """A loud warning when the per-decision split is statistically a coin
    flip, or ``None`` when the direction is clear. Also fires when the
    changed decisions were mostly *worse* -- a good mean over a worse-leaning
    split is the purest form of the tail artifact."""
    n = better + worse
    if n == 0:
        return None
    z = (better - worse) / math.sqrt(n)
    if z >= NEAR_EVEN_Z:
        return None
    return (
        f"NEAR-EVEN SPLIT: {better} better / {worse} worse "
        f"(sign-test z = {z:.2f} < {NEAR_EVEN_Z:.0f}). A good mean here is "
        "carried by a fat tail of rare rescues, not a per-decision edge, and "
        "the two-ply search lane proved that shape is worth zero Elo in games "
        "(task #449). Do not pass a gate on the mean alone."
    )


def split_paired_deltas(deltas) -> dict:
    """Summarise the paired per-decision regret deltas of a policy change.

    ``deltas`` are ``changed - baseline`` centipawns for the decisions the
    change actually touched (negative = better). Returns the mean **and** the
    median, the better/worse/tied counts, and a ``warning`` string when the
    split is near-even (see :func:`near_even_warning`).
    """
    ds = [float(d) for d in deltas if d is not None]
    better = sum(d < 0 for d in ds)
    worse = sum(d > 0 for d in ds)
    tied = sum(d == 0 for d in ds)
    return {
        "n": len(ds),
        "better": better,
        "worse": worse,
        "tied": tied,
        "mean_delta_cp": round(statistics.fmean(ds), 1) if ds else None,
        "median_delta_cp": round(statistics.median(ds), 1) if ds else None,
        "warning": near_even_warning(better, worse),
    }


def format_split(split: dict, *, label: str = "changed decisions") -> str:
    """One console/report line for a split, warning included."""
    if not split or not split.get("n"):
        return f"{label}: none"
    line = (
        f"{label}: n={split['n']} mean {split['mean_delta_cp']:+.1f}cp "
        f"median {split['median_delta_cp']:+.1f}cp -- "
        f"{split['better']} better / {split['worse']} worse / {split['tied']} tied"
    )
    if split.get("warning"):
        line += f"\n  WARNING: {split['warning']}"
    return line
