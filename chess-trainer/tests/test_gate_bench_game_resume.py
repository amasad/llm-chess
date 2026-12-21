"""Campaign gate benches must be reboot-proof at game granularity too.

The wide bench already resumes mid-half via the per-game JSONL cache; the
20+20 chunk-gate benches (run_completion_benchmark, used by vote_campaign /
r1zero drivers) used to restart from game 1 after a workflow reboot. These
tests pin the resume semantics for both paths:

* sequential (single-board policy): per-game records, resume at the first
  unplayed game;
* lockstep (batch policy): records land at wave boundaries, resume at the
  last complete wave (a partial trailing wave is discarded).

In both cases the cache is keyed by checkpoint name and consumed when the
bench lands.
"""

import os
import random
from dataclasses import asdict

import pytest

from chess_trainer import campaign_resume as cr
from chess_trainer import completion_benchmark as cb
from chess_trainer.completion_benchmark import (
    GameOutcome,
    outcome_from_record,
    play_completion_games_lockstep,
    run_completion_benchmark,
)
from chess_trainer.config import CONFIG


def _outcome(i, result="loss"):
    return GameOutcome(result=result, plies=10 + i, forfeit_ply=None,
                       scored_moves=2, blunders=1, severe_blunders=0,
                       model_moves=5, fallback_moves=0)


def test_outcome_from_record_ignores_extras():
    out = _outcome(0)
    rec = asdict(out)
    rec["extra"] = {"x": 1}
    assert outcome_from_record(rec) == out


# ---------------------------------------------------------------------------
# Sequential (single-board policy) path
# ---------------------------------------------------------------------------
def _run_sequential(monkeypatch, games, cache, played, interrupt_after=None):
    monkeypatch.setenv("BENCH_BLUNDERS", "0")
    monkeypatch.setattr(cb, "stockfish_opponent", lambda e, s: None)
    base = len(cr.load_bench_games(cache, "x/ck"))
    calls = {"n": 0}

    def fake_play(policy, opponent, model_is_white, *, max_plies=None, scorer=None):
        if interrupt_after is not None and calls["n"] >= interrupt_after:
            raise KeyboardInterrupt
        idx = base + calls["n"]
        calls["n"] += 1
        assert model_is_white == (idx % 2 == 0)  # colours stay aligned
        played.append(idx)
        return _outcome(idx)

    monkeypatch.setattr(cb, "play_completion_game", fake_play)
    return run_completion_benchmark(
        None, None, None, CONFIG, games, skill_level=0,
        policy=lambda b: None,
        game_cache=cache, ckpt="x/ck",
    )


def test_sequential_gate_resumes_at_first_unplayed_game(tmp_path, monkeypatch):
    cache = str(tmp_path / "gate.greedy.json.games.jsonl")
    played1 = []
    with pytest.raises(KeyboardInterrupt):
        _run_sequential(monkeypatch, 6, cache, played1, interrupt_after=4)
    assert played1 == [0, 1, 2, 3]
    assert len(cr.load_bench_games(cache, "x/ck")) == 4

    played2 = []
    report = _run_sequential(monkeypatch, 6, cache, played2)
    assert played2 == [4, 5]
    assert report.games == 6
    assert report.game_plies == [10, 11, 12, 13, 14, 15]
    assert report.losses == 6
    # Bench landed -> per-game cache consumed.
    assert not os.path.exists(cache)


def test_sequential_gate_ckpt_mismatch_starts_fresh(tmp_path, monkeypatch):
    cache = str(tmp_path / "gate.games.jsonl")
    # Different trailing checkpoint NAME (the cache key) -> miss.
    cr.append_bench_game(cache, "other/ck-old", asdict(_outcome(0)))
    played = []
    report = _run_sequential(monkeypatch, 2, cache, played)
    assert played == [0, 1]
    assert report.games == 2


# ---------------------------------------------------------------------------
# Lockstep (batch policy) path -- wave-granular records
# ---------------------------------------------------------------------------
def _random_legal_batch_policy(seed):
    rng = random.Random(seed)

    def policy(boards):
        from chess_trainer.evaluate import PolicyMove

        return [PolicyMove(move=rng.choice(list(b.legal_moves)),
                           from_model=True, forfeit=False) for b in boards]

    return policy


def _random_opponent(seed):
    rng = random.Random(seed)
    return lambda board: rng.choice(list(board.legal_moves))


def test_lockstep_appends_records_per_wave_and_resumes(tmp_path):
    cache = str(tmp_path / "gate.games.jsonl")
    # First run: 6 games in waves of 2 -> 6 records land in wave order.
    outcomes = play_completion_games_lockstep(
        _random_legal_batch_policy(0), _random_opponent(1),
        games=6, max_plies=20, concurrency=2,
        game_cache=cache, ckpt="x/ck",
    )
    cached = cr.load_bench_games(cache, "x/ck")
    assert [outcome_from_record(r) for r in cached] == outcomes

    # Second run over the same cache: everything replayed, nothing sampled.
    def exploding_policy(boards):
        raise AssertionError("resumed run must not sample any moves")

    outcomes2 = play_completion_games_lockstep(
        exploding_policy, _random_opponent(2),
        games=6, max_plies=20, concurrency=2,
        game_cache=cache, ckpt="x/ck",
    )
    assert outcomes2 == outcomes


def test_lockstep_partial_trailing_wave_is_discarded(tmp_path):
    cache = str(tmp_path / "gate.games.jsonl")
    # Simulate a reboot that left 3 records with wave_size=2: only the first
    # complete wave (2 games) is usable; game 2 replays.
    for i in range(3):
        cr.append_bench_game(cache, "x/ck", asdict(_outcome(i)))
    sampled_plies = []

    def counting_policy(boards):
        from chess_trainer.evaluate import PolicyMove

        rng = random.Random(7)
        sampled_plies.append(len(boards))
        return [PolicyMove(move=rng.choice(list(b.legal_moves)),
                           from_model=True, forfeit=False) for b in boards]

    outcomes = play_completion_games_lockstep(
        counting_policy, _random_opponent(3),
        games=4, max_plies=10, concurrency=2,
        game_cache=cache, ckpt="x/ck",
    )
    assert len(outcomes) == 4
    assert outcomes[0] == _outcome(0)
    assert outcomes[1] == _outcome(1)
    assert sampled_plies  # games 2-3 were actually played
    # The stale record for game 2 (plies=12) must have been truncated: games
    # 2-3 were REPLAYED under max_plies=10, so no restored outcome may carry
    # the synthetic ply counts. The full sequence must round-trip exactly.
    assert outcomes[2] != _outcome(2)
    assert all(o.plies <= 10 for o in outcomes[2:])
    cached = cr.load_bench_games(cache, "x/ck")
    assert [outcome_from_record(r) for r in cached] == outcomes


def test_lockstep_partial_wave_survives_second_restart(tmp_path):
    """Resume after a partial wave, get interrupted again before the cache is
    consumed, resume once more: the cache must contain exactly the accepted
    records (stale mid-wave residue truncated), so the third run restores the
    true outcomes in order and samples nothing."""
    cache = str(tmp_path / "gate.games.jsonl")
    # Reboot #1 left 3 records with wave_size=2 -> only games 0-1 usable.
    for i in range(3):
        cr.append_bench_game(cache, "x/ck", asdict(_outcome(i)))

    # Run #2 completes all 4 games (replays games 2-3 for real).
    outcomes2 = play_completion_games_lockstep(
        _random_legal_batch_policy(9), _random_opponent(3),
        games=4, max_plies=10, concurrency=2,
        game_cache=cache, ckpt="x/ck",
    )
    # The cache now holds exactly the accepted 4 records -- no stale game-2
    # residue ahead of the replayed wave.
    cached = cr.load_bench_games(cache, "x/ck")
    assert [outcome_from_record(r) for r in cached] == outcomes2

    # Run #3 (restart before the driver consumed the cache): full replay,
    # identical outcomes, zero sampling.
    def exploding_policy(boards):
        raise AssertionError("fully-cached rerun must not sample")

    outcomes3 = play_completion_games_lockstep(
        exploding_policy, _random_opponent(4),
        games=4, max_plies=10, concurrency=2,
        game_cache=cache, ckpt="x/ck",
    )
    assert outcomes3 == outcomes2


def test_run_completion_benchmark_lockstep_consumes_cache(tmp_path, monkeypatch):
    monkeypatch.setenv("BENCH_BLUNDERS", "0")
    monkeypatch.setattr(cb, "stockfish_opponent", lambda e, s: _random_opponent(4))
    cache = str(tmp_path / "gate.games.jsonl")
    report = run_completion_benchmark(
        None, None, None, CONFIG, 4, skill_level=0,
        batch_policy=_random_legal_batch_policy(5),
        max_plies=10, concurrency=2,
        game_cache=cache, ckpt="x/ck",
    )
    assert report.games == 4
    assert not os.path.exists(cache)
