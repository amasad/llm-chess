"""The bench-vs-Elo join is only as trustworthy as its policy matching.

These tests pin the two places where a wrong answer would be silent rather
than loud: the canonicalisation that decides whether a rating and a bench
measured the *same policy*, and the duplicate detector that keeps a bench
annotation copied onto a second checkpoint from entering the regression as a
free data point.
"""

from __future__ import annotations

from chess_trainer import bench_elo_fit as bef


# --------------------------------------------------------------------------- #
# canon_policy -- the join key
# --------------------------------------------------------------------------- #
def test_missing_guard_suffix_means_no_guards():
    """A pre-guard rating must pair with a no-guard bench, not be dropped.

    The ``+ finishing guards (...)`` suffix only exists on labels written
    after the guard work landed. Reading its absence as "unknown" would throw
    away most of the paired set; reading it as "no guards" is what actually
    happened -- the guards could not fire because they did not exist.
    """
    assert bef.canon_policy("always-score argmax") == ("argmax", frozenset())
    assert bef.canon_policy(
        "always-score argmax + finishing guards (none)") == ("argmax", frozenset())


def test_guard_suffix_is_parsed_into_a_set():
    fam, guards = bef.canon_policy(
        "always-score argmax + finishing guards (mate, draw)")
    assert fam == "argmax"
    assert guards == frozenset({"mate", "draw"})


def test_guard_sets_do_not_collide():
    """Two guard arms of the same weights are different policies."""
    a = bef.canon_policy("always-score argmax + finishing guards (mate, draw)")
    b = bef.canon_policy(
        "always-score argmax + finishing guards (mate, draw, hang)")
    assert a != b


def test_families_are_distinguished():
    assert bef.canon_policy("best-of-11 legal majority vote")[0] == "vote"
    assert bef.canon_policy("greedy + argmax-legal rescue")[0] == "rescue"


def test_unrecognised_label_is_none_not_a_guess():
    """An unknown policy must exclude the row, never be coerced to a family."""
    assert bef.canon_policy("some future policy") is None
    assert bef.canon_policy("") is None
    assert bef.canon_policy(None) is None


def test_guards_from_report_reads_live_flags_only():
    assert bef._guards_from_report(None) == frozenset()
    assert bef._guards_from_report(
        {"mate_guard": True, "draw_guard": False, "hang_guard": True}
    ) == frozenset({"mate", "hang"})


def test_every_bench_arm_maps_to_a_known_family():
    """A new arm must be classified deliberately, not defaulted."""
    for arm, halves in bef.BENCH_ARMS.items():
        for half, spec in halves.items():
            if spec is None:
                continue
            family, grade = spec
            assert family in bef.FAMILIES, (arm, half)
            assert grade in ("exact", "approx"), (arm, half)


# --------------------------------------------------------------------------- #
# Copied bench annotations
# --------------------------------------------------------------------------- #
def _bench(cid, source, metrics, key="wide_bench", half="greedy"):
    return bef.Bench(checkpoint_id=cid, key=key, half=half, family="vote",
                     guards=[], grade="approx", games=50, metrics=metrics,
                     ts=None, source=source)


def test_registry_copy_of_a_measured_bench_is_dropped():
    """An exported twin that inherited its parent's numbers is not a datum."""
    metrics = {"match_score": 0.08, "avg_game_plies": 97.0,
               "median_forfeit_ply": 93.0}
    out = {
        ("measured", "wide_bench", "greedy"):
            _bench("measured", "runs/widebench_measured.bench.jsonl@t", dict(metrics)),
        ("copy", "wide_bench", "greedy"):
            _bench("copy", "registry:copy.metrics.wide_bench", dict(metrics)),
    }
    dropped: list[dict] = []
    bef._drop_copied_annotations(out, dropped)

    assert ("copy", "wide_bench", "greedy") not in out
    assert ("measured", "wide_bench", "greedy") in out, \
        "the run-artifact-backed row is the measurement and must survive"
    assert len(dropped) == 1
    assert dropped[0]["checkpoint"] == "copy"
    assert "measured" in dropped[0]["reason"]


def test_int_float_round_trip_still_counts_as_identical():
    """The registry stores 93, the run log stores 93.0 -- same measurement."""
    out = {
        ("measured", "wide_bench", "greedy"): _bench(
            "measured", "runs/x.bench.jsonl@t",
            {"match_score": 0.08, "avg_game_plies": 97.0,
             "median_forfeit_ply": 93.0}),
        ("copy", "wide_bench", "greedy"): _bench(
            "copy", "registry:copy.metrics.wide_bench",
            {"match_score": 0.08, "avg_game_plies": 97,
             "median_forfeit_ply": 93}),
    }
    dropped: list[dict] = []
    bef._drop_copied_annotations(out, dropped)
    assert ("copy", "wide_bench", "greedy") not in out


def test_degenerate_but_independent_benches_are_kept():
    """Collapsed runs share their discrete numbers; they are still real.

    Several 0%-completion RL checkpoints all bench at match 0, completion 0,
    forfeit ply 13. Only the continuous per-game shape separates them, which
    is why it is part of the fingerprint.
    """
    out = {
        ("a", "wide_bench", "greedy"): _bench(
            "a", "registry:a.metrics.wide_bench",
            {"match_score": 0.0, "completion_rate": 0.0,
             "median_forfeit_ply": 13, "avg_game_plies": 12.9}),
        ("b", "wide_bench", "greedy"): _bench(
            "b", "registry:b.metrics.wide_bench",
            {"match_score": 0.0, "completion_rate": 0.0,
             "median_forfeit_ply": 13, "avg_game_plies": 13.9}),
    }
    dropped: list[dict] = []
    bef._drop_copied_annotations(out, dropped)
    assert len(out) == 2 and not dropped


# --------------------------------------------------------------------------- #
# Disagreements
# --------------------------------------------------------------------------- #
def _pair(cid, match, elo, se):
    return bef.Pair(checkpoint_id=cid, grade="exact", policy="argmax",
                    bench_key="wide_bench_argmax", bench_half="greedy",
                    bench_games=50, elo=elo,
                    elo_ci=[elo - 1.96 * se, elo + 1.96 * se], elo_se=se,
                    elo_games=300, below_floor=False,
                    metrics={"match_score": match}, provenance={})


def test_inversion_inside_ladder_noise_is_counted_but_not_named():
    """A flipped ordering worth 5 Elo is the ladder being imprecise."""
    rows = [_pair("a", 0.50, 1300, 30.0), _pair("b", 0.40, 1305, 30.0)]
    res = bef._disagreements(rows, "match_score", +1)
    assert res["inversions"] == 1
    assert res["significant_disagreements"] == []


def test_inversion_beyond_ladder_noise_is_named():
    rows = [_pair("weak", 0.70, 1200, 20.0), _pair("strong", 0.40, 1500, 20.0)]
    res = bef._disagreements(rows, "match_score", +1)
    assert res["inversion_rate"] == 1.0
    named = res["significant_disagreements"]
    assert len(named) == 1
    assert named[0]["better_on_bench"] == "weak"
    assert named[0]["better_on_ladder"] == "strong"


def test_agreeing_order_reports_no_inversions():
    rows = [_pair("a", 0.40, 1200, 20.0), _pair("b", 0.70, 1500, 20.0)]
    res = bef._disagreements(rows, "match_score", +1)
    assert res["inversions"] == 0 and res["pairs_compared"] == 1


def test_direction_is_respected_for_lower_is_better_metrics():
    """Blunder rate improves downward; the same ordering must not read as an
    inversion just because the metric's sign convention differs."""
    rows = [_pair("a", 0.0, 1200, 20.0), _pair("b", 0.0, 1500, 20.0)]
    rows[0].metrics["blunder_rate"] = 0.20
    rows[1].metrics["blunder_rate"] = 0.10
    assert bef._disagreements(rows, "blunder_rate", -1)["inversions"] == 0


# --------------------------------------------------------------------------- #
# Statistics (no scipy in this environment -- these are hand-rolled)
# --------------------------------------------------------------------------- #
def test_pearson_and_spearman_on_a_known_relationship():
    xs = [1.0, 2.0, 3.0, 4.0, 5.0]
    assert abs(bef.pearson(xs, [2.0, 4.0, 6.0, 8.0, 10.0]) - 1.0) < 1e-9
    assert abs(bef.spearman(xs, [1.0, 4.0, 9.0, 16.0, 25.0]) - 1.0) < 1e-9
    assert abs(bef.pearson(xs, [5.0, 4.0, 3.0, 2.0, 1.0]) + 1.0) < 1e-9


def test_spearman_handles_ties():
    """Tied bench scores are common; they must not blow up the rank stat."""
    rho = bef.spearman([1.0, 2.0, 2.0, 3.0], [10.0, 20.0, 20.0, 30.0])
    assert rho is not None and abs(rho - 1.0) < 1e-9


def test_permutation_p_is_deterministic():
    xs = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]
    ys = [2.0, 1.0, 4.0, 3.0, 6.0, 5.0]
    assert bef.perm_p(xs, ys, bef.pearson) == bef.perm_p(xs, ys, bef.pearson)


def test_ols_recovers_a_known_slope():
    fit = bef.ols([0.0, 1.0, 2.0, 3.0], [10.0, 20.0, 30.0, 40.0])
    assert abs(fit["slope"] - 10.0) < 1e-9
    assert abs(fit["intercept"] - 10.0) < 1e-9
