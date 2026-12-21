"""Prompt-shape guard (task #450): a scored prompt must carry the real move
history.

``render_prompt`` rebuilds "Moves so far: ..." from ``board.move_stack``, so
any site that copies a board with ``copy(stack=False)`` -- or rebuilds one from
a bare FEN -- before a scoring call silently scores under a
"Moves so far: (none)" prompt, a shape the engine never uses in play. That
exact bug in the search expansion invalidated a whole ladder A/B and was worth
94 Elo (SEARCH_TWO_PLY_VERDICT.md); it was caught by the cost meter, not a
test, because bare-FEN eval packs have no history on either side.

These tests exercise every scoring entry point with a board that has **played
several real moves first** -- the only board shape that can expose the bug --
and assert the prompt the model actually sees carries that history.
"""

from __future__ import annotations

import chess
import pytest

from chess_trainer import chess_core, evaluate, move_cost


HISTORY = ("e2e4", "e7e5", "g1f3", "b8c6")
HISTORY_LINE = "Moves so far: " + " ".join(HISTORY)


def _board_with_history() -> chess.Board:
    board = chess.Board()
    for u in HISTORY:
        board.push_uci(u)
    return board


class _CharTok:
    """Char-ord tokenizer so the fake client can decode the exact prompt text
    back out of the teacher-forced token ids (same fake as test_search.py)."""

    def encode(self, text, add_special_tokens=False):
        return [ord(c) for c in text]

    def decode(self, ids):
        return "".join(chr(i) for i in ids)


class _Future:
    def __init__(self, lps):
        self._lps = lps

    def result(self):
        return self._lps


class _PromptRecordingClient:
    """A fake Tinker client that records the decoded text of every scoring
    call, so a test can assert on the *prompt the model actually saw*."""

    def __init__(self, table=None, default=-5.0):
        self.table = table or {}
        self.default = default
        self.texts: list[str] = []

    def get_tokenizer(self):
        return _CharTok()

    def compute_logprobs(self, model_input):
        text = "".join(chr(i) for i in model_input.to_ints())
        self.texts.append(text)
        uci = text.strip().split()[-1]
        lps = [0.0] * len(model_input.to_ints())
        lps[-1] = self.table.get(uci, self.default)
        return _Future(lps)


def _assert_history_carried(texts: list[str]) -> None:
    assert texts, "no scoring call reached the model"
    for text in texts:
        assert "Moves so far: (none)" not in text, (
            "a scoring prompt lost its move history:\n" + text
        )
        assert HISTORY_LINE in text, (
            "a scoring prompt does not carry the played history:\n" + text
        )


# --------------------------------------------------------------------------- #
# The scoring primitive itself
# --------------------------------------------------------------------------- #
def test_score_legal_moves_prompt_carries_the_move_history():
    board = _board_with_history()
    client = _PromptRecordingClient()
    candidates, scores = evaluate.score_legal_moves(
        board=board, sampling_client=client, tokenizer=_CharTok()
    )
    assert len(candidates) == board.legal_moves.count() == len(scores)
    _assert_history_carried(client.texts)


# --------------------------------------------------------------------------- #
# The shipped always-score picker (webapp + Elo ladder + Lichess bridge all
# call this; the webapp and the bridge rebuild the board from the full UCI
# history, so this is the prompt every serving path scores under)
# --------------------------------------------------------------------------- #
def test_always_score_picker_prompts_carry_the_move_history(monkeypatch):
    monkeypatch.delenv("ENGINE_SEARCH", raising=False)
    board = _board_with_history()
    client = _PromptRecordingClient({"d1h5": -0.1})
    move_cost.reset()
    move = evaluate.constrained_terse_argmax(client, board, tokenizer=_CharTok())
    move_cost.reset()
    assert move in board.legal_moves
    _assert_history_carried(client.texts)


# --------------------------------------------------------------------------- #
# Two-ply search: every expanded child's prompt must EXTEND the history (the
# fixed reference case -- this is the copy(stack=False) bug that cost 94 Elo)
# --------------------------------------------------------------------------- #
def test_search_child_prompts_extend_not_lose_the_history(monkeypatch):
    monkeypatch.setenv("ENGINE_SEARCH", "1")
    monkeypatch.setenv("ENGINE_SEARCH_CANDIDATES", "2")
    monkeypatch.setenv("ENGINE_SEARCH_CONCURRENCY", "1")
    board = _board_with_history()
    client = _PromptRecordingClient({"f1b5": -0.1, "f1c4": -0.2})
    move_cost.reset()
    evaluate.constrained_terse_argmax(client, board, tokenizer=_CharTok())
    move_cost.reset()
    _assert_history_carried(client.texts)
    # At least one scoring call must be a child (root history + one more ply).
    assert any((HISTORY_LINE + " ") in t for t in client.texts), (
        "search never scored a child position with an extended history"
    )
    assert len(board.move_stack) == len(HISTORY)  # root board never mutated


# --------------------------------------------------------------------------- #
# The board-rebuild convention every stateless caller relies on
# --------------------------------------------------------------------------- #
def test_board_rebuilt_from_uci_history_renders_the_history():
    # The webapp and the Lichess bridge are stateless: each request rebuilds
    # the board by pushing the full UCI history. That convention is what makes
    # their scored prompts correct, so pin it down.
    board = _board_with_history()
    prompt = chess_core.render_prompt(board)
    assert HISTORY_LINE in prompt
    assert "(none)" not in prompt

    # ... while a board rebuilt from the FEN alone silently loses it. This is
    # exactly why bare-FEN eval packs cannot catch prompt-history bugs.
    stripped = chess.Board(board.fen())
    assert "Moves so far: (none)" in chess_core.render_prompt(stripped)

    # And copy(stack=False) is the same trap in copy form.
    assert "Moves so far: (none)" in chess_core.render_prompt(
        board.copy(stack=False)
    )
    assert HISTORY_LINE in chess_core.render_prompt(board.copy())
