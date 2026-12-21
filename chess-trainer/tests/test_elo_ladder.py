"""The Elo ladder must fit honestly (no extrapolation past the calibrated
ladder), count fallback fires (the harness must not hide model regressions),
and keep game semantics identical to the shipped webapp policy."""

import math
import random

import chess
import pytest

from chess_trainer.elo_ladder import (
    EloFit,
    LadderOutcome,
    aggregate_level,
    fit_elo,
    play_ladder_games,
    _expected_score,
    early_stop_settings,
    out_of_depth,
)
from chess_trainer.evaluate import PolicyMove


# --------------------------------------------------------------------------- #
# fit_elo
# --------------------------------------------------------------------------- #
def test_fit_recovers_a_known_rating():
    # Synthesize exact expected scores for a 1600-rated player: the MLE must
    # land on (essentially) 1600 and the CI must contain it.
    true = 1600
    levels = [(opp, 1000, 1000 * _expected_score(true, opp)) for opp in (1320, 1500, 1700, 1900)]
    fit = fit_elo(levels)
    assert fit.elo is not None
    assert abs(fit.elo - true) <= 2
    assert fit.ci_low <= true <= fit.ci_high


def test_shutout_reports_below_floor_not_a_number():
    fit = fit_elo([(1320, 50, 0.0), (1500, 50, 0.0)])
    assert fit.below_floor
    assert fit.elo is None
    assert fit.display == "< 1320"


def test_clean_sweep_reports_above_ceiling():
    fit = fit_elo([(1700, 50, 50.0), (1900, 50, 50.0)])
    assert fit.above_ceiling
    assert fit.display == "> 1900"


def test_near_shutout_flags_the_calibration_floor():
    # One draw in 200 games: a point estimate exists but sits far below 1320;
    # the display must say so instead of quoting a bare extrapolated number.
    fit = fit_elo([(1320, 50, 0.5), (1500, 50, 0.0), (1700, 50, 0.0), (1900, 50, 0.0)])
    assert fit.elo is not None and fit.elo < 1320
    assert fit.below_floor
    assert "calibration floor" in fit.display


def test_more_games_tighten_the_ci():
    lv = lambda n: [(o, n, n * _expected_score(1550, o)) for o in (1320, 1500, 1700)]
    small, big = fit_elo(lv(20)), fit_elo(lv(500))
    assert (big.ci_high - big.ci_low) < (small.ci_high - small.ci_low)


# --------------------------------------------------------------------------- #
# the shipped-policy game loop
# --------------------------------------------------------------------------- #
def _random_opponent(board: chess.Board) -> chess.Move:
    return random.Random(board.fen()).choice(list(board.legal_moves))


def _policy_of(fn):
    def batch(boards):
        return [fn(b) for b in boards]

    return batch


def test_fallback_keeps_games_alive_and_is_counted():
    # A policy that is *always* illegal: under eval rules this forfeits ply 0;
    # under the shipped policy every model move is a counted fallback fire and
    # the game still reaches a real end (or the cap).
    always_illegal = _policy_of(lambda b: PolicyMove(move=None, from_model=False, forfeit=True))
    outcomes = play_ladder_games(
        always_illegal, _random_opponent, 4, max_plies=40, concurrency=2,
        rng=random.Random(0),
    )
    assert len(outcomes) == 4
    for o in outcomes:
        assert o.result in ("win", "draw", "loss")
        assert o.fallback_fires == o.model_plies > 0
        assert not o.honest


def test_legal_policy_counts_zero_fires():
    first_legal = _policy_of(
        lambda b: PolicyMove(move=next(iter(b.legal_moves)), from_model=True, forfeit=False)
    )
    outcomes = play_ladder_games(
        first_legal, _random_opponent, 2, max_plies=30, concurrency=2,
    )
    for o in outcomes:
        assert o.fallback_fires == 0
        assert o.honest


def test_aggregate_level_tallies():
    rep = aggregate_level(
        1500,
        [
            LadderOutcome(result="win", plies=60, model_plies=30, fallback_fires=0),
            LadderOutcome(result="loss", plies=40, model_plies=20, fallback_fires=5),
            LadderOutcome(result="draw", plies=80, model_plies=40, fallback_fires=0),
        ],
    )
    assert (rep.wins, rep.draws, rep.losses) == (1, 1, 1)
    assert rep.score == pytest.approx(0.5)
    assert rep.fallback_games == 1
    assert rep.honest_completions == 2
    assert rep.fallback_fire_rate == pytest.approx(5 / 90)
    m = rep.as_metrics()
    assert m["opponent_elo"] == 1500 and m["honest_completions"] == 2


def test_ladder_fallback_uses_rescue_when_given():
    """All-illegal plies play the rescue move (counted as a fire), not random."""
    import chess
    from chess_trainer.elo_ladder import play_ladder_games
    from chess_trainer.evaluate import PolicyMove

    calls = {"n": 0}

    def batch_policy(boards):
        # Forfeit on the model's first ply, then always play a legal vote.
        out = []
        for b in boards:
            if calls["n"] == 0:
                calls["n"] += 1
                out.append(PolicyMove(move=None, from_model=False, forfeit=True))
            else:
                out.append(PolicyMove(move=next(iter(b.legal_moves)),
                                      from_model=True, forfeit=False))
        return out

    rescued = []

    def rescue(board):
        mv = list(board.legal_moves)[-1]
        rescued.append(mv)
        return mv

    def opponent(board):
        return next(iter(board.legal_moves))

    outcomes = play_ladder_games(
        batch_policy, opponent, games=1, max_plies=6, concurrency=1,
        rescue=rescue,
    )
    assert len(rescued) == 1
    assert outcomes[0].fallback_fires == 1


# --------------------------------------------------------------------------- #
# Early stop (task #478): stop climbing once the model is clearly out of its
# depth -- two consecutive shutout rungs mean every higher rung is a shutout
# too, and those games add nothing to the fit.
# --------------------------------------------------------------------------- #
def test_out_of_depth_needs_consecutive_shutouts():
    # One bad rung is variance, not a verdict.
    assert not out_of_depth([(1320, 0.5), (1500, 0.02)], 1700, 0.05, 2)
    # Two consecutive shutouts below the candidate rung: stop.
    assert out_of_depth([(1320, 0.12), (1500, 0.01), (1700, 0.0)], 1900, 0.05, 2)


def test_out_of_depth_only_consults_lower_rungs():
    # A reused strong result ABOVE the candidate never masks (or triggers)
    # the streak; only the strongest resolved rungs below it are consulted.
    resolved = [(1500, 0.0), (1700, 0.0), (2300, 0.4)]
    assert out_of_depth(resolved, 1900, 0.05, 2)
    # And a good score sitting between the shutouts breaks the streak.
    assert not out_of_depth([(1320, 0.0), (1500, 0.3), (1700, 0.0)], 1900, 0.05, 2)


def test_out_of_depth_insufficient_data_never_stops():
    assert not out_of_depth([], 1500, 0.05, 2)
    assert not out_of_depth([(1320, 0.0)], 1500, 0.05, 2)
    # NaN scores (0-game levels) are ignored, not treated as shutouts.
    assert not out_of_depth([(1320, float("nan")), (1500, 0.0)], 1700, 0.05, 2)


def test_early_stop_env_optout(monkeypatch):
    monkeypatch.delenv("ELO_EARLY_STOP", raising=False)
    enabled, threshold, consecutive = early_stop_settings()
    assert enabled and threshold == pytest.approx(0.05) and consecutive == 2
    monkeypatch.setenv("ELO_EARLY_STOP", "0")
    assert early_stop_settings()[0] is False
    monkeypatch.setenv("ELO_EARLY_STOP", "1")
    monkeypatch.setenv("ELO_STOP_SCORE", "0.1")
    monkeypatch.setenv("ELO_STOP_RUNGS", "3")
    assert early_stop_settings() == (True, 0.1, 3)


def test_early_stop_fit_matches_full_ladder_on_stored_data():
    # Verified against a stored ladder result (the bigger-base pilot's slow
    # arm): dropping the rungs the early stop would have skipped must leave
    # the fitted Elo and CI unchanged within noise.
    full = [
        (962, 50, 50 * 0.77), (1087, 50, 50 * 0.51), (1320, 50, 50 * 0.12),
        (1500, 50, 50 * 0.04), (1700, 50, 50 * 0.03), (1900, 50, 0.0),
        (2100, 50, 50 * 0.02), (2300, 50, 0.0),
    ]
    # Early stop triggers after 1500 (0.04) + 1700 (0.03): 1900+ not played.
    truncated = full[:5]
    f_full, f_trunc = fit_elo(full), fit_elo(truncated)
    assert f_full.elo is not None and f_trunc.elo is not None
    assert abs(f_full.elo - f_trunc.elo) <= 15
    assert abs(f_full.ci_low - f_trunc.ci_low) <= 15
    assert abs(f_full.ci_high - f_trunc.ci_high) <= 15


# --------------------------------------------------------------------------- #
# Stale-rating detection (task #259): a stored ladder rating measured under a
# superseded shipped policy must be flagged, not presented as current.
# --------------------------------------------------------------------------- #

def test_stage_policy_label_matches_format():
    from chess_trainer.elo_ladder import shipped_policy_label_for_stage

    # Terse stages measure the shipped always-score policy (task #265);
    # ENGINE_ALWAYS_SCORE=0 falls back to greedy+rescue.
    assert "always-score" in shipped_policy_label_for_stage("scale30m_sft")
    assert "always-score" in shipped_policy_label_for_stage(None)
    import os
    from unittest import mock
    with mock.patch.dict(os.environ, {"ENGINE_ALWAYS_SCORE": "0"}):
        assert "greedy" in shipped_policy_label_for_stage("scale30m_sft")
    assert "vote" in shipped_policy_label_for_stage("cot_rl")
    assert "vote" in shipped_policy_label_for_stage("dense_sft")
    assert "vote" in shipped_policy_label_for_stage("r1z_rl")


def test_annotate_stale_elo_flags_only_superseded_policies():
    from chess_trainer.elo_ladder import shipped_policy_label_for_stage
    from chess_trainer.webapp.server import _annotate_stale_elo

    stale = _annotate_stale_elo({
        "stage": "scale_sft",
        "metrics": {"elo_ladder": {
            "policy": "shipped vote (best-of-8 legal @ T=0.5) + random-legal fallback",
            "elo": {"elo": 900},
        }},
    })
    assert stale["elo_ladder"]["policy_stale"] is True
    assert "always-score" in stale["elo_ladder"]["current_policy"]

    current = _annotate_stale_elo({
        "stage": "rl",
        "metrics": {"elo_ladder": {
            "policy": shipped_policy_label_for_stage("rl"),
            "elo": {"elo": 1061},
        }},
    })
    assert "policy_stale" not in current["elo_ladder"]

    # No ladder metrics at all: passthrough, no crash.
    assert _annotate_stale_elo({"stage": "rl", "metrics": {}}) == {}


# --------------------------------------------------------------------------- #
# Honest-rating floor (task #500): random substitutions are counted separately
# from model-derived rescue fires, and a fit built on random play is flagged
# instead of published as model Elo.
# --------------------------------------------------------------------------- #
def test_random_fires_counted_separately_from_rescue_fires():
    always_illegal = _policy_of(
        lambda b: PolicyMove(move=None, from_model=False, forfeit=True))
    # No rescue: every fire is a random substitution.
    outcomes = play_ladder_games(
        always_illegal, _random_opponent, 2, max_plies=20, concurrency=1,
        rng=random.Random(0),
    )
    for o in outcomes:
        assert o.random_fires == o.fallback_fires > 0
    # With a working rescue: fires happen, but none are random.
    outcomes = play_ladder_games(
        always_illegal, _random_opponent, 2, max_plies=20, concurrency=1,
        rng=random.Random(0), rescue=lambda b: next(iter(b.legal_moves)),
    )
    for o in outcomes:
        assert o.fallback_fires > 0
        assert o.random_fires == 0


def test_broken_rescue_degrades_to_random_and_counts_it():
    always_illegal = _policy_of(
        lambda b: PolicyMove(move=None, from_model=False, forfeit=True))

    def broken_rescue(board):
        raise RuntimeError("boom")

    outcomes = play_ladder_games(
        always_illegal, _random_opponent, 1, max_plies=10, concurrency=1,
        rng=random.Random(0), rescue=broken_rescue,
    )
    assert outcomes[0].random_fires == outcomes[0].fallback_fires > 0


def test_aggregate_level_random_split():
    rep = aggregate_level(1500, [
        LadderOutcome(result="win", plies=60, model_plies=30, fallback_fires=0),
        LadderOutcome(result="loss", plies=40, model_plies=20,
                      fallback_fires=5, random_fires=2),
        LadderOutcome(result="draw", plies=80, model_plies=40, fallback_fires=3),
    ])
    assert rep.random_fires == 2
    assert rep.random_fallback_games == 1
    assert rep.fallback_games == 2
    m = rep.as_metrics()
    assert m["random_fires"] == 2 and m["random_fallback_games"] == 1


def test_honest_floor_flags_a_broken_policy(monkeypatch):
    from chess_trainer.elo_ladder import (
        honest_completion_summary,
        honest_rating_suspect,
    )

    monkeypatch.delenv("ELO_HONEST_FLOOR", raising=False)
    broken = [
        {"games": 50, "random_fallback_games": 45},
        {"games": 50, "random_fallback_games": 40},
    ]
    s = honest_completion_summary(broken)
    assert s["games"] == 100 and s["random_fallback_games"] == 85
    assert s["honest_completion_rate"] == pytest.approx(0.15)
    reason = honest_rating_suspect(broken)
    assert reason is not None
    assert "random-move substitution" in reason

    # Rescue-heavy but random-free play is honest model-derived play.
    rescue_heavy = [{"games": 50, "fallback_games": 50,
                     "random_fallback_games": 0}]
    assert honest_rating_suspect(rescue_heavy) is None

    # Levels stored before the split: fallback_games is the conservative
    # stand-in (exact for always-score/vote ladders, which have no rescue).
    legacy = [{"games": 50, "fallback_games": 45}]
    assert honest_rating_suspect(legacy) is not None

    # Skipped rungs (0 games) carry no evidence and must not crash the rate.
    assert honest_rating_suspect([{"games": 0}]) is None

    monkeypatch.setenv("ELO_HONEST_FLOOR", "0")
    assert honest_rating_suspect(broken) is None
    monkeypatch.setenv("ELO_HONEST_FLOOR", "0.99")
    assert honest_rating_suspect([{"games": 50, "random_fallback_games": 2}])


def test_always_score_label_carries_opening_variance(monkeypatch):
    from chess_trainer.elo_ladder import _shipped_policy_label

    monkeypatch.delenv("ENGINE_ALWAYS_SCORE", raising=False)
    monkeypatch.delenv("ENGINE_OPENING_VARIANCE", raising=False)
    label = _shipped_policy_label(terse=True)
    assert "always-score" in label and "opening variance" in label
    monkeypatch.setenv("ENGINE_OPENING_VARIANCE", "0")
    assert "opening variance" not in _shipped_policy_label(terse=True)
    # greedy+rescue and vote labels never carry the knob (it is an
    # always-score-only feature).
    monkeypatch.setenv("ENGINE_OPENING_VARIANCE", "1")
    monkeypatch.setenv("ENGINE_ALWAYS_SCORE", "0")
    assert "opening variance" not in _shipped_policy_label(terse=True)
    assert "opening variance" not in _shipped_policy_label(terse=False)
