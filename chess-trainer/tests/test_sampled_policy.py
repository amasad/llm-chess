"""Pin the *sampled* ("as-shipped") evaluation policy: best-of-N legal majority
vote, and an honest forfeit -- not a random move -- when every candidate is
illegal.

Our headline strength numbers are measured greedily, but the app plays by
majority vote (several samples at a non-zero temperature, play the most common
legal move). These tests hold the evaluation copy of that policy to the same
rule, and prove that when no sample is legal the policy forfeits (just like
greedy) rather than sneaking in a random move that would flatter a broken policy.
"""

from __future__ import annotations

import chess

from chess_trainer import evaluate
from chess_trainer.completion_benchmark import CompletionReport
from chess_trainer.config import Config
from chess_trainer.tinker_io import Sample


def _samples(texts: list[str]) -> list[Sample]:
    return [Sample(text=t, token_ids=[0], logprobs=None) for t in texts]


def _patch_samples(monkeypatch, texts: list[str]) -> None:
    """Make ``evaluate.sample_moves`` return a fixed set of candidate completions,
    regardless of prompt -- so the vote/fallback logic is exercised offline."""
    monkeypatch.setattr(evaluate, "sample_moves", lambda *a, **k: _samples(texts))


def test_majority_vote_picks_most_common_legal(monkeypatch):
    board = chess.Board()
    # e2e4 twice, d2d4 once, plus two illegal/garbage tokens -> e2e4 wins the vote.
    _patch_samples(monkeypatch, ["e2e4", "e2e4", "d2d4", "z9z9", "not-a-move"])
    sm = evaluate.sampled_model_move(
        None, None, board, Config(), n_samples=5, temperature=0.5
    )
    assert sm.move == chess.Move.from_uci("e2e4")
    assert sm.legal_votes == 3  # three legal candidates counted


def test_all_illegal_forfeits_no_random_move(monkeypatch):
    board = chess.Board()
    _patch_samples(monkeypatch, ["z9z9", "nonsense", "----"])
    sm = evaluate.sampled_model_move(
        None, None, board, Config(), n_samples=3, temperature=0.5
    )
    assert sm.move is None      # no legal vote -> forfeit, NOT a random move
    assert sm.legal_votes == 0


def test_sampled_policy_forfeits_when_all_illegal(monkeypatch):
    board = chess.Board()
    _patch_samples(monkeypatch, ["z9z9", "nonsense"])
    policy = evaluate.sampled_policy(None, None, Config(), n_samples=2, temperature=0.5)
    pm = policy(board)
    assert pm.forfeit is True   # forfeits just like greedy -- no random fallback
    assert pm.move is None
    assert pm.from_model is False


def test_sampled_policy_plays_the_voted_move(monkeypatch):
    board = chess.Board()
    _patch_samples(monkeypatch, ["e2e4", "e2e4", "d2d4"])
    policy = evaluate.sampled_policy(None, None, Config(), n_samples=3, temperature=0.5)
    pm = policy(board)
    assert pm.forfeit is False
    assert pm.from_model is True
    assert pm.move == chess.Move.from_uci("e2e4")


def test_greedy_policy_forfeits_on_illegal(monkeypatch):
    board = chess.Board()
    # model_move samples a single completion; make it illegal.
    monkeypatch.setattr(evaluate, "sample_moves", lambda *a, **k: _samples(["z9z9"]))
    policy = evaluate.greedy_policy(None, None, Config())
    pm = policy(board)
    assert pm.forfeit is True
    assert pm.move is None
    assert pm.from_model is False


def test_completion_rate_is_honest_non_forfeit_rate():
    """Completion counts games finished without forfeiting -- under sampling a
    forfeit means every candidate was illegal, so no random move can inflate it."""
    r = CompletionReport()
    r.games = 4
    r.wins, r.draws, r.losses = 2, 1, 1
    r.forfeits = 1             # one game the model couldn't finish
    assert r.completion_rate == 0.75           # 3/4 finished without forfeiting
    assert r.score == (2 + 0.5) / 4            # match score reflects actual results


def test_greedy_completion_rate_matches_legacy_non_forfeit():
    """completion == (games - forfeits)/games, the historical definition -- both
    policies now share it since neither substitutes a random move."""
    r = CompletionReport()
    r.games = 10
    r.wins, r.draws, r.losses = 1, 0, 9
    r.forfeits = 4
    assert r.completion_rate == 0.6
