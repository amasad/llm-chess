"""The concurrent lockstep benchmark must preserve sequential game semantics:
forfeit on no legal move, max_plies → draw, alternating colors, and identical
aggregate accounting to the one-game-at-a-time path."""

import random

import chess

from chess_trainer.completion_benchmark import play_completion_games_lockstep


def _random_legal_batch_policy(seed: int):
    rng = random.Random(seed)

    def policy(boards):
        from chess_trainer.evaluate import PolicyMove

        return [
            PolicyMove(move=rng.choice(list(b.legal_moves)), from_model=True, forfeit=False)
            for b in boards
        ]

    return policy


def _random_opponent(seed: int):
    rng = random.Random(seed)
    return lambda board: rng.choice(list(board.legal_moves))


def test_lockstep_plays_all_games_to_a_result():
    outcomes = play_completion_games_lockstep(
        _random_legal_batch_policy(0),
        _random_opponent(1),
        games=6,
        max_plies=40,
        concurrency=4,
    )
    assert len(outcomes) == 6
    for o in outcomes:
        assert o.result in {"win", "draw", "loss"}
        assert o.forfeit_ply is None
        assert o.plies <= 41  # opponent may push the final ply past the cap check


def test_lockstep_forfeits_immediately_on_batch_policy_forfeit():
    from chess_trainer.evaluate import PolicyMove

    def always_forfeit(boards):
        return [PolicyMove(move=None, from_model=False, forfeit=True) for _ in boards]

    outcomes = play_completion_games_lockstep(
        always_forfeit, _random_opponent(2), games=4, max_plies=40, concurrency=2
    )
    assert len(outcomes) == 4
    # Games where the model is white forfeit at ply 0; black games at ply 1.
    for i, o in enumerate(outcomes):
        assert o.result == "illegal"
        assert o.forfeit_ply == (0 if i % 2 == 0 else 1)


def test_lockstep_batches_across_games():
    """All games waiting on the model in a round must arrive in ONE call."""
    sizes = []

    def recording_policy(boards):
        from chess_trainer.evaluate import PolicyMove

        sizes.append(len(boards))
        rng = random.Random(42)
        return [
            PolicyMove(move=rng.choice(list(b.legal_moves)), from_model=True, forfeit=False)
            for b in boards
        ]

    play_completion_games_lockstep(
        recording_policy, _random_opponent(3), games=4, max_plies=10, concurrency=4
    )
    # With 4 concurrent games alternating colors, early rounds must batch >1 board.
    assert max(sizes) > 1


def test_lockstep_reports_progress_before_the_wave_finishes():
    seen = []

    play_completion_games_lockstep(
        _random_legal_batch_policy(4),
        _random_opponent(5),
        games=4,
        max_plies=10,
        concurrency=2,
        progress_callback=lambda done, total: seen.append((done, total)),
    )

    assert seen
    assert all(total == 4 for _, total in seen)
    assert seen[-1] == (4, 4)
    assert any(done < 4 for done, _ in seen)
