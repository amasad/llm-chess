"""Pin the value-reranked *hybrid* policy: the engine's own samples are the
ballot, the value model picks among them, and legality semantics are identical
to the plain majority vote.

The hybrid class exists to answer "does the value model make the shipped
policy stronger?" -- so these tests hold it to the properties that make that
comparison honest:

* only LLM-emitted legal moves can be played (no rules-engine candidates);
* all-illegal still forfeits (no random or value-argmax rescue);
* when the value model scores nothing, the policy plays the majority vote --
  a broken value deployment can never cost a game the vote would have played.
"""

from __future__ import annotations

import chess
import pytest

from chess_trainer import evaluate
from chess_trainer import provider_io
from chess_trainer.config import Config
from chess_trainer.tinker_io import Sample


def _samples(texts: list[str]) -> list[Sample]:
    return [Sample(text=t, token_ids=[0], logprobs=None) for t in texts]


def _patch_samples(monkeypatch, texts: list[str]) -> None:
    monkeypatch.setattr(evaluate, "sample_moves", lambda *a, **k: _samples(texts))


def _patch_scores(monkeypatch, scorer) -> None:
    """Replace the provider value-scoring seam with ``scorer(prompts)``."""
    monkeypatch.setattr(
        provider_io,
        "batch_score_value_prompts",
        lambda client, prompts, *, system_prompt: scorer(prompts),
    )


def _uci_of(prompt: str) -> str:
    """Recover the candidate UCI from a rendered value prompt."""
    for line in prompt.splitlines():
        if line.startswith("Candidate move (UCI):"):
            return line.split(":")[1].strip()
    raise AssertionError(f"no candidate line in prompt: {prompt!r}")


def test_value_score_overrides_the_vote(monkeypatch):
    board = chess.Board()
    # e2e4 wins the raw vote 2-1, but the value model prefers d2d4.
    _patch_samples(monkeypatch, ["e2e4", "e2e4", "d2d4"])
    _patch_scores(
        monkeypatch,
        lambda prompts: [0.9 if _uci_of(p) == "d2d4" else 0.4 for p in prompts],
    )
    hm = evaluate.value_reranked_move(
        None, None, board, Config(), None, n_samples=3, temperature=0.5
    )
    assert hm.move == chess.Move.from_uci("d2d4")
    assert hm.used_value is True
    assert hm.legal_votes == 3
    assert hm.candidates == 2 and hm.scored == 2


def test_only_llm_candidates_are_on_the_ballot(monkeypatch):
    """The value model never sees moves the engine didn't emit -- even if it
    would score them higher (this is what separates hybrid from value-argmax)."""
    board = chess.Board()
    _patch_samples(monkeypatch, ["e2e4", "g1f3", "z9z9"])
    seen: list[str] = []

    def scorer(prompts):
        seen.extend(_uci_of(p) for p in prompts)
        return [0.5 for _ in prompts]

    _patch_scores(monkeypatch, scorer)
    evaluate.value_reranked_move(
        None, None, board, Config(), None, n_samples=3, temperature=0.5
    )
    assert set(seen) == {"e2e4", "g1f3"}  # illegal sample excluded, nothing added


def test_all_illegal_forfeits_without_calling_value_model(monkeypatch):
    board = chess.Board()
    _patch_samples(monkeypatch, ["z9z9", "nonsense"])
    _patch_scores(
        monkeypatch,
        lambda prompts: pytest.fail("value model must not be called on a forfeit"),
    )
    hm = evaluate.value_reranked_move(
        None, None, board, Config(), None, n_samples=2, temperature=0.5
    )
    assert hm.move is None and hm.used_value is False and hm.candidates == 0


def test_nothing_scored_falls_back_to_majority_vote(monkeypatch):
    board = chess.Board()
    _patch_samples(monkeypatch, ["d2d4", "e2e4", "e2e4"])
    _patch_scores(monkeypatch, lambda prompts: [None for _ in prompts])
    hm = evaluate.value_reranked_move(
        None, None, board, Config(), None, n_samples=3, temperature=0.5
    )
    assert hm.move == chess.Move.from_uci("e2e4")  # the vote winner
    assert hm.used_value is False and hm.scored == 0


def test_unscored_candidate_ranks_below_any_scored_one(monkeypatch):
    board = chess.Board()
    # e2e4 wins the vote but is unscorable; d2d4 scores (even low) and wins.
    _patch_samples(monkeypatch, ["e2e4", "e2e4", "d2d4"])
    _patch_scores(
        monkeypatch,
        lambda prompts: [None if _uci_of(p) == "e2e4" else 0.1 for p in prompts],
    )
    hm = evaluate.value_reranked_move(
        None, None, board, Config(), None, n_samples=3, temperature=0.5
    )
    assert hm.move == chess.Move.from_uci("d2d4")
    assert hm.used_value is True and hm.scored == 1


def test_score_tie_breaks_toward_the_vote_winner(monkeypatch):
    board = chess.Board()
    _patch_samples(monkeypatch, ["e2e4", "e2e4", "d2d4"])
    _patch_scores(monkeypatch, lambda prompts: [0.5 for _ in prompts])
    hm = evaluate.value_reranked_move(
        None, None, board, Config(), None, n_samples=3, temperature=0.5
    )
    assert hm.move == chess.Move.from_uci("e2e4")  # tie -> most-voted first


def test_policy_forfeit_and_stats(monkeypatch):
    board = chess.Board()
    _patch_samples(monkeypatch, ["e2e4", "d2d4"])
    _patch_scores(
        monkeypatch,
        lambda prompts: [0.8 if _uci_of(p) == "d2d4" else 0.2 for p in prompts],
    )
    policy = evaluate.value_reranked_policy(
        None, None, Config(), None, n_samples=2, temperature=0.5
    )
    pm = policy(board)
    assert pm.forfeit is False and pm.move == chess.Move.from_uci("d2d4")
    assert policy.stats["moves"] == 1
    assert policy.stats["value_picks"] == 1
    assert policy.stats["vote_fallbacks"] == 0

    _patch_samples(monkeypatch, ["z9z9"])
    pm2 = policy(board)
    assert pm2.forfeit is True and pm2.move is None
    assert policy.stats["moves"] == 1  # forfeits don't count as moves played
