"""Opening variance (task #326): variance confined to the opening window,
pure argmax everywhere else, and benches stay deterministic by default."""

from __future__ import annotations

import random

import chess
import pytest

from chess_trainer import chess_core, evaluate


# --------------------------------------------------------------------------- #
# select_scored_index: the core sampler
# --------------------------------------------------------------------------- #
def test_argmax_when_opening_off():
    scores = [-3.0, -0.5, -2.0]
    for seed in range(20):
        i = evaluate.select_scored_index(
            scores, opening=False, margin=1.0, rng=random.Random(seed)
        )
        assert i == 1  # exact argmax, regardless of rng


def test_opening_never_picks_outside_margin():
    # Only indices 1 (best) and 2 (within 1.0) are eligible; 0 is 3 nats off.
    scores = [-3.5, -0.5, -1.2]
    seen = set()
    for seed in range(200):
        seen.add(evaluate.select_scored_index(
            scores, opening=True, margin=1.0, rng=random.Random(seed)
        ))
    assert seen == {1, 2}  # both near-best get played; never the far one


def test_opening_with_single_near_best_is_deterministic():
    scores = [-5.0, -0.5, -4.0]
    for seed in range(20):
        i = evaluate.select_scored_index(
            scores, opening=True, margin=1.0, rng=random.Random(seed)
        )
        assert i == 1


def test_opening_softmax_prefers_better_moves():
    # Two near-best moves 0.9 nats apart: the better one should win the
    # large majority of samples (softmax weight ratio e^0.9 ~ 2.46).
    scores = [-0.5, -1.4]
    picks = [
        evaluate.select_scored_index(
            scores, opening=True, margin=1.0, rng=random.Random(seed)
        )
        for seed in range(500)
    ]
    assert picks.count(0) > picks.count(1) > 0


# --------------------------------------------------------------------------- #
# The opening window: ply cutoff via board.move_stack
# --------------------------------------------------------------------------- #
def test_opening_window_respects_ply_cutoff(monkeypatch):
    monkeypatch.setenv("ENGINE_OPENING_PLIES", "4")
    board = chess.Board()
    assert evaluate._opening_now(board, True)
    for uci in ("e2e4", "e7e5", "g1f3", "b8c6"):
        board.push_uci(uci)
    assert not evaluate._opening_now(board, True)  # ply 4 = past the window
    assert not evaluate._opening_now(chess.Board(), False)  # knob off


def test_knobs_read_env(monkeypatch):
    monkeypatch.setenv("ENGINE_OPENING_PLIES", "7")
    monkeypatch.setenv("ENGINE_OPENING_MARGIN", "0.25")
    assert evaluate.opening_variance_knobs() == (7, 0.25)


# --------------------------------------------------------------------------- #
# constrained_terse_argmax honors the flag end-to-end (fake Tinker client)
# --------------------------------------------------------------------------- #
class _Tok:
    def encode(self, text, **kw):
        return [1] * max(1, len(text) // 4)


class _FakeFuture:
    def __init__(self, lps):
        self._lps = lps

    def result(self):
        return self._lps


def _fake_client(candidates, scores_by_uci):
    """Fake Tinker sampling client: constrained_terse_argmax calls
    compute_logprobs once per candidate in ``legal_moves_sorted`` order, so a
    queue keyed by that order lets us encode any total score in the last
    token's logprob (the harness sums the completion span)."""

    class Client:
        _pending = list(candidates)

        def get_tokenizer(self):
            return _Tok()

        def compute_logprobs(self, model_input):
            uci = self._pending.pop(0)
            lps = [0.0] * len(model_input.to_ints())
            lps[-1] = scores_by_uci[uci]
            return _FakeFuture(lps)

    return Client()


def _scores(candidates, **named):
    scores = {u: -10.0 for u in candidates}
    scores.update(named)
    return scores


def test_constrained_argmax_deterministic_without_flag():
    board = chess.Board()
    candidates = chess_core.legal_moves_sorted(board)
    scores = _scores(candidates, e2e4=-0.5, d2d4=-1.0)
    move = evaluate.constrained_terse_argmax(
        _fake_client(candidates, scores), board, tokenizer=_Tok()
    )
    assert move.uci() == "e2e4"  # exact argmax at ply 0 with the flag off


def test_constrained_argmax_variance_stays_within_margin(monkeypatch):
    monkeypatch.setenv("ENGINE_OPENING_PLIES", "12")
    monkeypatch.setenv("ENGINE_OPENING_MARGIN", "1.0")
    board = chess.Board()
    candidates = chess_core.legal_moves_sorted(board)
    scores = _scores(candidates, e2e4=-0.5, d2d4=-1.0, g1f3=-5.0)
    picked = set()
    for seed in range(60):
        move = evaluate.constrained_terse_argmax(
            _fake_client(candidates, scores), board, tokenizer=_Tok(),
            opening_variance=True, rng=random.Random(seed),
        )
        picked.add(move.uci())
    assert picked == {"e2e4", "d2d4"}  # diverges, but never beyond the margin


def test_constrained_argmax_variance_off_past_cutoff(monkeypatch):
    monkeypatch.setenv("ENGINE_OPENING_PLIES", "2")
    monkeypatch.setenv("ENGINE_OPENING_MARGIN", "1.0")
    board = chess.Board()
    for uci in ("e2e4", "e7e5"):
        board.push_uci(uci)
    candidates = chess_core.legal_moves_sorted(board)
    scores = _scores(candidates, g1f3=-0.5, b1c3=-0.6)
    for seed in range(20):
        move = evaluate.constrained_terse_argmax(
            _fake_client(candidates, scores), board, tokenizer=_Tok(),
            opening_variance=True, rng=random.Random(seed),
        )
        assert move.uci() == "g1f3"  # pure argmax past the window
