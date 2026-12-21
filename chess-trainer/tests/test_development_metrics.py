"""Guard the survival-normalised development metrics against regressing to the
raw-count confound.

The opening-development benchmark once ranked a *stronger* checkpoint as *worse*
because its raw move counts were inflated by simply surviving longer: a
checkpoint that forfeits at ply ~10 plays fewer moves of every kind (including
wing-pawn pushes) than one that reaches the full window, so the weaker one could
post a lower raw wing-pawn count and a better raw index purely from truncation.

The fix was to add survival-normalised views -- per-move ``*_rate`` metrics, a
survival-independent ``dev_shape_index``, and end-of-window counts restricted to
the games that actually reached the window. These tests pin that behaviour so a
future refactor cannot silently reintroduce the confound.
"""

from __future__ import annotations

import json
import math

from chess_trainer.development_benchmark import DevelopmentReport, GameDevelopment


OPENING_MOVES = 12


def _weak_game() -> GameDevelopment:
    """An early-forfeiting game: it only survives 4 model moves, 3 of which are
    wing-pawn pushes, and it forfeits before reaching the opening window."""
    return GameDevelopment(
        model_moves=4,
        minors_developed=0,
        castled=False,
        minor_dev_moves=0,
        central_pawn_moves=1,
        wing_pawn_moves=3,
        other_moves=0,
        forfeited=True,
    )


def _strong_game() -> GameDevelopment:
    """A full-window game: it plays all 12 opening moves, develops minors and
    fights for the center, with the *same raw* wing-pawn count as a weak game."""
    return GameDevelopment(
        model_moves=12,
        minors_developed=3,
        castled=True,
        minor_dev_moves=4,
        central_pawn_moves=3,
        wing_pawn_moves=3,   # identical raw wing count to the weak game
        other_moves=1,
        forfeited=False,
    )


def _report(games: list[GameDevelopment]) -> DevelopmentReport:
    r = DevelopmentReport(opening_moves=OPENING_MOVES)
    for g in games:
        r.games += 1
        r.per_game.append(g)
    return r


def test_raw_wing_count_cannot_distinguish_weak_from_strong():
    """Sanity-check the setup: the raw per-game wing-pawn count is identical for
    the weak and strong reports, so a ranking that trusted the raw count alone
    could not tell them apart -- even though the strong report plays the same
    number of wing pushes across three times as many moves."""
    weak = _report([_weak_game(), _weak_game()])
    strong = _report([_strong_game(), _strong_game()])

    # Identical raw wing counts: the raw number is blind to the difference.
    assert weak.avg_wing_pawn_moves == strong.avg_wing_pawn_moves == 3.0
    # But the strong report survived far longer, so those 3 pushes are a much
    # smaller share of its play -- which only the rate metric exposes.
    assert strong.total_model_moves > weak.total_model_moves


def test_normalised_metrics_rank_strong_above_weak():
    """The survival-normalised metrics must rank the stronger report correctly
    despite equal raw wing counts: lower wing-pawn *rate* and higher
    *dev_shape_index*."""
    weak = _report([_weak_game(), _weak_game()])
    strong = _report([_strong_game(), _strong_game()])

    # 3 wing pushes out of 4 moves (0.75) vs 3 out of 12 (0.25).
    assert strong.wing_pawn_rate < weak.wing_pawn_rate
    assert math.isclose(weak.wing_pawn_rate, 0.75)
    assert math.isclose(strong.wing_pawn_rate, 0.25)

    # Shape index: minor_dev_rate - 0.5*wing_rate. Weak is negative, strong positive.
    assert strong.dev_shape_index > weak.dev_shape_index
    assert weak.dev_shape_index < 0 < strong.dev_shape_index


def test_full_window_metrics_only_count_games_that_reached_the_window():
    """End-of-window counts must be restricted to games that actually reached the
    full opening window -- forfeited/short games must not drag the average."""
    # Mix strong (full-window) and weak (forfeited) games in one report.
    mixed = _report([_strong_game(), _weak_game(), _strong_game(), _weak_game()])

    # Only the two strong games reached the window.
    assert len(mixed.full_window_games) == 2
    assert all(not g.forfeited and g.model_moves >= OPENING_MOVES
               for g in mixed.full_window_games)

    # Averaged only over those two, not diluted by the two forfeited games.
    assert math.isclose(mixed.avg_minors_developed_full_window, 3.0)
    assert math.isclose(mixed.pct_castled_full_window, 1.0)


def test_full_window_excludes_unforfeited_but_short_games():
    """A game that ended early *without* forfeiting (e.g. a quick checkmate)
    still never reached the window, so it must be excluded too."""
    short_ok = GameDevelopment(
        model_moves=5, minors_developed=1, castled=False,
        minor_dev_moves=1, central_pawn_moves=1, wing_pawn_moves=1,
        other_moves=2, forfeited=False,
    )
    r = _report([_strong_game(), short_ok])
    assert len(r.full_window_games) == 1
    assert math.isclose(r.avg_minors_developed_full_window, 3.0)


def test_empty_report_as_metrics_is_valid_json():
    """An empty report must not blow up: every non-finite value (NaN from empty
    samples, inf from a zero denominator) has to serialise as null, so
    ``as_metrics()`` stays valid JSON with ``allow_nan=False``."""
    empty = DevelopmentReport(opening_moves=OPENING_MOVES)
    metrics = empty.as_metrics()

    # allow_nan=False raises on NaN/Infinity -- the assertion is that it does not.
    encoded = json.dumps(metrics, allow_nan=False)
    decoded = json.loads(encoded)

    # The survival-normalised fields have no data to compute, so they are null.
    for key in (
        "wing_pawn_rate", "central_pawn_rate", "minor_dev_rate",
        "central_to_wing_ratio", "dev_shape_index",
        "avg_minors_developed_full_window", "pct_castled_full_window",
        "avg_wing_pawn_moves_raw", "development_index_raw",
    ):
        assert decoded[key] is None, key

    assert decoded["full_window_games"] == 0
    assert decoded["forfeits"] == 0
    assert decoded["games"] == 0
