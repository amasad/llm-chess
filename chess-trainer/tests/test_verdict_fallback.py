"""Task #394: fallback recommendations must beat control on the primary axis."""

import math

from chess_trainer import verdict_fallback


def _pick(candidates, gains, guards, thr=0.14):
    return verdict_fallback.pick_guarded_winner(
        candidates,
        primary_gain=lambda a: gains[a],
        guard_ok=lambda a: guards.get(a, True),
        thr=thr,
    )


def test_guard_failing_winner_falls_back_to_control_not_next_ranked():
    # The egsweep incident: 30% wins the primary axis but trips a guard;
    # 60% has NO primary gain -- must NOT be recommended.
    winner, notes = _pick(
        ["eg60", "eg45"],  # best (eg30) already excluded by the caller
        gains={"eg60": 0.0, "eg45": 0.02},
        guards={"eg60": True, "eg45": True},
    )
    assert winner is None
    assert any("keep the current default" in n for n in notes)


def test_fallback_arm_that_beats_control_and_passes_guard_wins():
    winner, _ = _pick(
        ["eg45", "eg60"],
        gains={"eg45": 0.20, "eg60": 0.16},
        guards={"eg45": False, "eg60": True},
    )
    assert winner == "eg60"


def test_first_eligible_in_order_wins():
    winner, _ = _pick(
        ["a", "b"], gains={"a": 0.30, "b": 0.20}, guards={})
    assert winner == "a"


def test_nan_or_none_primary_gain_disqualifies():
    winner, notes = _pick(
        ["a", "b"], gains={"a": float("nan"), "b": None}, guards={})
    assert winner is None
    assert sum("unmeasured" in n for n in notes) == 2


def test_gain_exactly_at_threshold_qualifies():
    winner, _ = _pick(["a"], gains={"a": 0.14}, guards={}, thr=0.14)
    assert winner == "a"


def test_gain_below_threshold_rejected_even_if_guard_passes():
    winner, notes = _pick(["a"], gains={"a": 0.10}, guards={"a": True})
    assert winner is None
    assert any("does not beat control" in n for n in notes)


# --------------------------------------------------------------------------- #
# Task #456: the shared corroboration guards
# --------------------------------------------------------------------------- #
def _axis(scores: dict):
    return sorted(scores.items())


def test_ordering_monotone_when_the_top_of_the_axis_is_best():
    cls, detail = verdict_fallback.ordering_along_axis(
        _axis({32: 0.50, 64: 0.65, 128: 0.80}), 32, 0.04, label="rank")
    assert cls == "monotone"
    assert "128" in detail


def test_ordering_flags_a_lone_interior_spike():
    cls, _ = verdict_fallback.ordering_along_axis(
        _axis({32: 0.50, 64: 0.80, 128: 0.51}), 32, 0.04)
    assert cls == "interior-peak"


def test_ordering_flags_an_inverted_axis():
    cls, detail = verdict_fallback.ordering_along_axis(
        _axis({32: 0.17, 64: 0.24, 128: 0.12}), 32, 0.03, label="rank")
    assert cls == "inverted"
    assert "control" in detail


def test_ordering_needs_three_measured_points():
    cls, _ = verdict_fallback.ordering_along_axis(
        _axis({32: 0.50, 128: 0.80}), 32, 0.04)
    assert cls == "insufficient"
    # Unmeasured arms do not count as points.
    cls, _ = verdict_fallback.ordering_along_axis(
        _axis({32: 0.50, 64: math.nan, 128: 0.80}), 32, 0.04)
    assert cls == "insufficient"


def test_independent_check_corroborates_and_contradicts():
    v, note = verdict_fallback.independent_check(
        {32: 900, 64: 1000, 128: 1200}, 128, 32)
    assert v == "corroborates" and "1200" in note
    v, note = verdict_fallback.independent_check(
        {32: 918, 64: 860, 128: 700}, 128, 32)
    assert v == "contradicts"
    assert "below" in note and "918" in note  # names the control's rating too


def test_independent_check_reads_full_rating_blocks():
    v, _ = verdict_fallback.independent_check(
        {32: {"elo": 918, "display": "918 (CI)"}, 128: {"elo": 700}}, 128, 32)
    assert v == "contradicts"


def test_independent_check_is_na_without_a_rated_winner_or_comparison():
    assert verdict_fallback.independent_check({32: 900}, 128, 32)[0] == "n/a"
    assert verdict_fallback.independent_check({}, 128, 32)[0] == "n/a"
    assert verdict_fallback.independent_check({32: 900, 128: 950},
                                              None, 32)[0] == "n/a"


def test_corroborate_demotes_a_ladder_reversed_win_to_not_corroborated():
    winner, decision, notes = verdict_fallback.corroborate(
        128, 0.04,
        axis_points=_axis({32: 0.50, 64: 0.62, 128: 0.80}),
        control=32,
        ratings={32: 918, 64: 860, 128: 700})
    assert winner is None
    assert decision["ordering"] == "monotone"
    assert decision["independent_verdict"] == "contradicts"
    assert decision["corroborated"] is False
    assert any("NOT CORROBORATED" in n for n in notes)


def test_corroborate_lets_an_agreed_win_stand():
    winner, decision, notes = verdict_fallback.corroborate(
        128, 0.04,
        axis_points=_axis({32: 0.50, 64: 0.62, 128: 0.80}),
        control=32,
        ratings={32: 900, 128: 1200})
    assert winner == 128
    assert decision["corroborated"] is True
    assert notes == []


def test_corroborate_vetoes_a_lone_interior_spike():
    winner, decision, notes = verdict_fallback.corroborate(
        64, 0.04,
        axis_points=_axis({32: 0.50, 64: 0.80, 128: 0.51}),
        control=32)
    assert winner is None
    assert decision["ordering"] == "interior-peak"
    assert any("NOT ORDERED" in n for n in notes)


def test_corroborate_inverted_axis_vetoes_only_when_treatment_cannot_hurt():
    axis = _axis({32: 0.50, 64: 0.80, 128: 0.30})
    # A dose that CAN hurt: an inverted top arm is a genuine peaked response.
    winner, decision, _ = verdict_fallback.corroborate(
        64, 0.04, axis_points=axis, control=32)
    assert winner == 64 and decision["ordering"] == "inverted"
    # A treatment that cannot hurt (capacity): the same shape is variance.
    winner, _, notes = verdict_fallback.corroborate(
        64, 0.04, axis_points=axis, control=32, treatment_cannot_hurt=True)
    assert winner is None
    assert any("NOT ORDERED" in n for n in notes)


def test_corroborate_passes_none_straight_through():
    winner, decision, notes = verdict_fallback.corroborate(
        None, 0.04, axis_points=_axis({32: 0.5, 64: 0.6, 128: 0.7}),
        control=32, ratings={32: 900, 128: 1200})
    assert winner is None and notes == []
    assert decision["corroborated"] is False


def test_corroborate_without_ratings_or_axis_is_a_no_op():
    winner, decision, notes = verdict_fallback.corroborate("arm", 0.04)
    assert winner == "arm" and notes == []
    assert decision["corroborated"] is True


def test_registry_elo_reads_the_checkpoint_annotation(monkeypatch):
    from chess_trainer import checkpoints

    entries = {
        "a": {"metrics": {"elo_ladder": {"elo": {"elo": 918, "display": "x"}}}},
        "b": {"metrics": {"elo_ladder": {"elo": 700}}},
        "c": {"metrics": {}},
    }
    monkeypatch.setattr(checkpoints, "get_checkpoint",
                        lambda cid: entries.get(cid))
    assert verdict_fallback.registry_elo("a") == {"elo": 918, "display": "x"}
    assert verdict_fallback.registry_elo("b") == 700
    assert verdict_fallback.registry_elo("c") is None
    assert verdict_fallback.registry_elo(None) is None
