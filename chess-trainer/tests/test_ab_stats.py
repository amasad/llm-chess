"""Shared A/B decision statistics (task #500): head-to-head one-sample bands
vs cross-bench difference-SE bands, and the verdict-facing policy note."""

import math

import pytest

from chess_trainer import ab_stats


def test_h2h_threshold_is_the_one_sample_band():
    # The historical +-0.141 at 50 games -- correct for child-vs-parent
    # scored in the SAME games against the 0.5 null.
    assert ab_stats.h2h_threshold(50) == pytest.approx(2 * math.sqrt(0.25 / 50))
    assert ab_stats.h2h_threshold(50) == pytest.approx(0.1414, abs=1e-3)


def test_cross_arm_threshold_is_sqrt2_wider():
    # Two independent 50-game arms: the difference SE is sqrt(2) larger.
    assert ab_stats.cross_arm_threshold(50) == pytest.approx(0.2, abs=1e-9)
    assert ab_stats.cross_arm_threshold(50) == pytest.approx(
        math.sqrt(2) * ab_stats.h2h_threshold(50))
    # Unequal arms: between the equal-size extremes.
    mixed = ab_stats.cross_arm_threshold(50, 200)
    assert ab_stats.cross_arm_threshold(200) < mixed < ab_stats.cross_arm_threshold(50)


def test_dispatcher_requires_a_named_comparison():
    assert ab_stats.noise_threshold(50, comparison="h2h") == ab_stats.h2h_threshold(50)
    assert ab_stats.noise_threshold(50, comparison="cross") == ab_stats.cross_arm_threshold(50)
    with pytest.raises(ValueError):
        ab_stats.noise_threshold(50, comparison="whatever")


def test_the_gap_band_that_motivated_the_fix():
    # A +0.16 arm-minus-control gap at 50+50 games: the old one-arm band
    # (0.141) called it BEAT; the difference band (0.200) says noise.
    gap = 0.16
    assert gap > ab_stats.h2h_threshold(50)
    assert gap < ab_stats.cross_arm_threshold(50)


def test_rate_diff_threshold_matches_the_perception_lane_formula():
    p1, n1, p2, n2 = 0.219, 1900, 0.187, 2100
    pooled = (p1 * n1 + p2 * n2) / (n1 + n2)
    var = max(pooled * (1 - pooled), 1e-6) * (1 / n1 + 1 / n2)
    assert ab_stats.rate_diff_threshold(p1, n1, p2, n2) == pytest.approx(
        2 * math.sqrt(var))
    assert math.isnan(ab_stats.rate_diff_threshold(0.2, 0, 0.3, 100))
    assert math.isnan(ab_stats.rate_diff_threshold(float("nan"), 100, 0.3, 100))


def test_rate_se_floors_the_variance():
    # A 0% rate keeps a finite band instead of claiming zero uncertainty.
    assert ab_stats.rate_se(0.0, 100) > 0


def test_policy_note_reads_the_bench_stamp():
    assert ab_stats.policy_note(None) is None
    assert ab_stats.policy_note({"greedy": {}}) is None  # pre-#500 bench

    shipped = {"policy": {"label": "argmax + opening variance",
                          "shipped": True, "divergence": []}}
    note = ab_stats.policy_note(shipped, axis="sampled bench")
    assert note.startswith("sampled bench: ")
    assert "shipped serving policy" in note

    diverged = {"policy": {"label": "greedy", "shipped": False,
                           "divergence": ["always_score: off (shipped: on)"]}}
    note = ab_stats.policy_note(diverged)
    assert "NOT the shipped serving policy" in note
    assert "always_score: off (shipped: on)" in note
