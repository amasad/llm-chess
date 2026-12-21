"""
verdict_fallback.py -- shared rules for campaign auto-verdicts
==============================================================

Task #394. The egsweep campaign's auto-verdict once recommended the 60% arm
(which had NO greedy-completion gain over control) because the true winner
tripped a secondary guard and the fallback walked down the primary-axis
ranking WITHOUT requiring each fallback candidate to actually beat control on
the primary metric beyond noise.

The rule every campaign verdict must follow:

    A recommendation other than "keep the current default" requires the arm
    to (a) beat the control on the PRIMARY metric beyond the noise threshold
    AND (b) pass every secondary guard. If no arm does both, the verdict is
    "keep the current default/control" -- never the next-best arm on a
    ranking that ignores the primary axis.

Task #456 adds the two corroboration guards that started life inside the rank
campaign's verdict writer, after its Elo ladder outright reversed a bench win
(the bench's winner was the ladder's worst arm):

    1. ``ordering_along_axis`` -- an effect must be ORDERED along the
       treatment axis. A lone interior arm clearing the noise bar while the
       top of the axis sits back at the control is run-to-run variance, not a
       dose response.
    2. ``independent_check`` -- an independent measurement of the same policy
       (the Elo ladder) must agree on which arm is best. A gain that appears
       on the bench and reverses on the ladder is a property of the
       measurement, not of the treatment, and the campaign must report
       "not corroborated" instead of a win.

``corroborate`` bundles both for campaign verdict writers: pass it the bench
winner and it either lets the win stand or demotes it to "keep the control"
with notes explaining why.
"""

from __future__ import annotations

from typing import Callable, Iterable


def pick_guarded_winner(
    candidates: Iterable[str],
    primary_gain: Callable[[str], float | None],
    guard_ok: Callable[[str], bool],
    thr: float,
) -> tuple[str | None, list[str]]:
    """Return the first candidate that beats control on the primary axis
    beyond noise AND passes its guards, or None ("keep current default").

    Args:
      candidates: arm names ordered best-first on the primary axis
        (the control itself must NOT be in this list).
      primary_gain: arm -> gain vs control on the PRIMARY metric
        (None / NaN = unmeasured, which disqualifies the arm).
      guard_ok: arm -> whether every secondary guard passes.
      thr: noise threshold on the primary metric; the gain must be >= thr.

    Returns (winner_or_None, notes) where notes explain every skip.
    """
    notes: list[str] = []
    for arm in candidates:
        g = primary_gain(arm)
        measured = g is not None and g == g  # not None, not NaN
        if not measured or g < thr:
            shown = f"{g:+.3f}" if measured else "unmeasured"
            notes.append(
                f"arm {arm} does not beat control on the primary metric "
                f"beyond noise ({shown}, need >= +{thr:.3f}); not eligible")
            continue
        if not guard_ok(arm):
            notes.append(
                f"arm {arm} beats control on the primary metric "
                f"({g:+.3f}) but fails a secondary guard; not eligible")
            continue
        return arm, notes
    notes.append(
        "no arm both beats control on the primary metric beyond noise and "
        "passes every guard; keep the current default")
    return None, notes


# --------------------------------------------------------------------------- #
# Task #456: corroboration guards (generalised from the rank campaign)
# --------------------------------------------------------------------------- #
def ordering_along_axis(
    points: Iterable[tuple[object, float | None]],
    control: object,
    thr: float,
    *,
    label: str = "arm",
) -> tuple[str, str]:
    """Whether the primary metric is actually ordered along the treatment axis.

    ``points`` are ``(arm, score)`` pairs sorted ASCENDING along the treatment
    axis (rank, dose fraction, ...); unmeasured scores (None/NaN) are dropped.
    Returns one of:

    ``monotone``      the top of the axis is also the best arm;
    ``interior-peak`` an interior arm peaks while the top of the axis sits
                      within noise of the control -- the signature of
                      run-to-run variance, not of a treatment effect;
    ``inverted``      the top of the axis is worse than the control beyond
                      noise (for a treatment that cannot hurt, this is also
                      variance; for a dose that CAN hurt it may be a genuine
                      peaked dose response -- the caller decides);
    ``insufficient``  fewer than three arms scored, so ordering says nothing.
    """
    pts = [(a, float(s)) for a, s in points
           if isinstance(s, (int, float)) and s == s]
    if len(pts) < 3:
        return "insufficient", "fewer than three arms scored"
    ctl = dict(pts).get(control)
    top_arm, top_score = pts[-1]
    peak_arm, peak_score = max(pts, key=lambda p: p[1])
    if peak_arm == top_arm:
        return "monotone", (f"{label} {top_arm} is both the highest {label} "
                            f"and the best arm ({top_score:.3f})")
    detail = (f"{label} {peak_arm} peaks at {peak_score:.3f} while the top "
              f"{label} {top_arm} scores {top_score:.3f}")
    if ctl is not None and top_score < ctl - thr:
        return "inverted", (f"{detail}, *below* the {label}-{control} "
                            f"control ({ctl:.3f})")
    return "interior-peak", detail


def rating_point(v) -> float | None:
    """Point estimate out of a ladder entry (full rating block or bare number)."""
    if isinstance(v, dict):
        v = v.get("elo")
    return float(v) if isinstance(v, (int, float)) else None


def independent_check(
    ratings: dict,
    winner,
    control,
    *,
    label: str = "arm",
    instrument: str = "the ladder",
    unit: str = "Elo",
) -> tuple[str, str]:
    """Does an independent measurement back the bench winner?

    The wide bench and the Elo ladder measure the same shipped policy by
    different means -- move agreement against Stockfish's choice versus game
    results against a rung of opponents. When they disagree about which arm
    is strongest, the spread between arms is measurement noise, and a win on
    either one alone must not be reported as a treatment finding.

    Returns ``("corroborates" | "contradicts" | "n/a", note)``.
    """
    pts = {a: e for a, v in (ratings or {}).items()
           if (e := rating_point(v)) is not None}
    if winner is None or winner not in pts or len(pts) < 2:
        return "n/a", ""
    best = max(pts, key=lambda a: pts[a])
    if best == winner:
        return "corroborates", (
            f"{instrument} agrees -- {label} {winner} also rates highest, "
            f"at {pts[winner]:.0f} {unit}")
    tail = ""
    if control in pts and pts[control] > pts[winner]:
        tail = (f", and below the {label}-{control} control's "
                f"{pts[control]:.0f}")
    return "contradicts", (
        f"{instrument} disagrees -- {label} {winner} rates "
        f"{pts[winner]:.0f} {unit}, below {label} {best}'s "
        f"{pts[best]:.0f}{tail}")


def registry_elo(checkpoint_id: str | None):
    """The Elo-ladder rating annotated on a checkpoint, if any.

    Keeps the whole rating block (elo + confidence interval + display string)
    when present, so verdict tables can quote the interval; a bare number is
    returned as-is. Missing / unrated checkpoints return None, which
    ``independent_check`` treats as "this arm was not measured".
    """
    if not checkpoint_id:
        return None
    from chess_trainer import checkpoints

    entry = checkpoints.get_checkpoint(checkpoint_id) or {}
    el = ((entry.get("metrics") or {}).get("elo_ladder") or {}).get("elo")
    if isinstance(el, dict) and isinstance(el.get("elo"), (int, float)):
        return el
    return el if isinstance(el, (int, float)) else None


def corroborate(
    winner,
    thr: float,
    *,
    axis_points: Iterable[tuple[object, float | None]] | None = None,
    control=None,
    treatment_cannot_hurt: bool = False,
    ratings: dict | None = None,
    label: str = "arm",
    instrument: str = "the ladder",
) -> tuple[object | None, dict, list[str]]:
    """Apply both corroboration guards to a bench winner.

    Args:
      winner: the arm picked off the primary bench metric (None passes
        straight through -- there is nothing to corroborate).
      thr: the campaign's noise threshold on the primary metric.
      axis_points: ``(arm, primary_score)`` pairs sorted ascending along the
        treatment axis, control included. Omit for categorical arms (no axis).
      control: the control arm's key (as it appears in axis_points/ratings).
      treatment_cannot_hurt: True when more of the treatment cannot make the
        model worse (e.g. adapter capacity) -- then an ``inverted`` axis also
        vetoes the win. For a dose that can genuinely hurt, an inverted top
        arm is a real peaked dose response and only a lone interior spike
        (``interior-peak``) is treated as variance.
      ratings: per-arm independent ratings (e.g. ``registry_elo`` per
        checkpoint); arms without a rating are simply not compared.

    Returns ``(winner_or_None, decision, notes)`` where ``decision`` records
    both checks and ``corroborated`` says whether the win stands.
    """
    decision = {
        "ordering": None, "ordering_detail": "",
        "independent_verdict": "n/a", "independent_note": "",
        "corroborated": winner is not None,
    }
    notes: list[str] = []
    if winner is None:
        return None, decision, notes
    if axis_points is not None:
        cls, detail = ordering_along_axis(axis_points, control, thr,
                                          label=label)
        decision["ordering"], decision["ordering_detail"] = cls, detail
        if cls == "interior-peak" or (treatment_cannot_hurt
                                      and cls == "inverted"):
            notes.append(
                f"NOT ORDERED along the {label} axis: {detail} -- a lone arm "
                "clearing the noise bar off the axis is run-to-run variance, "
                "not a treatment effect; keep the control")
            decision["corroborated"] = False
            winner = None
    if winner is not None and ratings:
        verdict, note = independent_check(ratings, winner, control,
                                          label=label, instrument=instrument)
        decision["independent_verdict"] = verdict
        decision["independent_note"] = note
        if verdict == "contradicts":
            notes.append(
                f"NOT CORROBORATED: {note} -- the bench and {instrument} "
                "score the same policy and disagree on which arm is best, so "
                "the spread is measurement noise, not a win; keep the control")
            decision["corroborated"] = False
            winner = None
    return winner, decision, notes
