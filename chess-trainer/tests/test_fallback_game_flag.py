"""Task #207: full games count fallback-rescued moves (format_ok=False), so a
rescued-spam reasoning arm self-flags in the completion benchmark."""

import random

import chess

from chess_trainer.completion_benchmark import (
    CompletionReport,
    play_completion_game,
    play_completion_games_lockstep,
)
from chess_trainer.evaluate import PolicyMove, play_policy_game


def _random_opponent(seed=0):
    rng = random.Random(seed)
    return lambda b: rng.choice(list(b.legal_moves))


def _alternating_fallback_policy():
    """Legal random moves, every second one flagged as fallback-rescued."""
    rng = random.Random(1)
    state = {"i": 0}

    def policy(board: chess.Board) -> PolicyMove:
        state["i"] += 1
        return PolicyMove(
            move=rng.choice(list(board.legal_moves)),
            from_model=True,
            forfeit=False,
            format_ok=(state["i"] % 2 == 1),
        )

    return policy


def test_play_policy_game_counts_fallback_moves():
    g = play_policy_game(
        _alternating_fallback_policy(), _random_opponent(), True, max_plies=20
    )
    assert g.model_moves == 10
    assert g.fallback_moves == 5


def test_completion_game_outcome_carries_fallback_share():
    o = play_completion_game(
        _alternating_fallback_policy(), _random_opponent(), True, max_plies=20
    )
    assert o.model_moves == 10
    assert o.fallback_moves == 5
    assert o.fallback_share == 0.5


def test_lockstep_counts_fallback_and_report_aggregates():
    rng = random.Random(2)

    def batch_policy(boards):
        # every move fallback-rescued
        return [
            PolicyMove(
                move=rng.choice(list(b.legal_moves)),
                from_model=True,
                forfeit=False,
                format_ok=False,
            )
            for b in boards
        ]

    outcomes = play_completion_games_lockstep(
        batch_policy, _random_opponent(3), games=3, max_plies=10, concurrency=2
    )
    assert all(o.model_moves == 5 for o in outcomes)
    assert all(o.fallback_moves == 5 for o in outcomes)

    report = CompletionReport()
    for o in outcomes:
        report.games += 1
        report.game_plies.append(o.plies)
        report.model_moves += o.model_moves
        report.fallback_moves += o.fallback_moves
        report.game_fallback_shares.append(o.fallback_share)
        report.draws += 1
    assert report.fallback_move_rate == 1.0
    assert report.max_game_fallback_share == 1.0
    m = report.as_metrics()
    assert m["fallback_move_rate"] == 1.0
    assert m["max_game_fallback_share"] == 1.0


def test_clean_policy_reports_zero_fallback():
    rng = random.Random(4)

    def batch_policy(boards):
        return [
            PolicyMove(
                move=rng.choice(list(b.legal_moves)), from_model=True, forfeit=False
            )
            for b in boards
        ]

    outcomes = play_completion_games_lockstep(
        batch_policy, _random_opponent(5), games=2, max_plies=8, concurrency=2
    )
    assert all(o.fallback_moves == 0 for o in outcomes)
    assert all(o.fallback_share == 0.0 for o in outcomes)


def test_forfeit_game_still_reports_prior_fallbacks():
    calls = {"n": 0}
    rng = random.Random(6)

    def policy(board: chess.Board) -> PolicyMove:
        calls["n"] += 1
        if calls["n"] > 3:
            return PolicyMove(move=None, from_model=False, forfeit=True)
        return PolicyMove(
            move=rng.choice(list(board.legal_moves)),
            from_model=True,
            forfeit=False,
            format_ok=False,
        )

    g = play_policy_game(policy, _random_opponent(7), True, max_plies=50)
    assert g.result == "illegal"
    assert g.model_moves == 3
    assert g.fallback_moves == 3
