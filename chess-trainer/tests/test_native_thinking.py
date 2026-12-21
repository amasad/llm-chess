"""Tests for the native Qwen3 thinking path (evaluation-only experiment).

These pin the parts that make native thinking correct and safe, all offline
(no Tinker, no network):

* **Gating** -- the flag is off by default, so the terse/CoT paths and the
  deployed engine are untouched unless you opt in.
* **Sampling params** -- native thinking uses the big token budget and stops at
  the chat template's ``<|im_end|>``.
* **Rendering** -- the position goes through the tokenizer's chat template with
  ``enable_thinking=True`` (verified with a stub tokenizer so no model is needed).
* **Extraction** -- the final move is the legal UCI token *after* ``</think>``,
  with sensible fallbacks for a truncated trace or an illegal answer.
"""

from __future__ import annotations

import chess

from chess_trainer import chess_core
from chess_trainer.config import Config
from chess_trainer.tinker_io import make_sampling_params


# --- gating ------------------------------------------------------------------
def test_native_thinking_off_by_default():
    assert Config().native_thinking is False


def test_native_sampling_params_use_big_budget_and_im_end_stop():
    cfg = Config()
    cfg.native_thinking = True
    sp = make_sampling_params(cfg, temperature=0.0)
    assert sp.max_tokens == cfg.native_thinking_max_tokens
    assert sp.stop == chess_core.NATIVE_STOP_SEQUENCES
    assert sp.stop == ["<|im_end|>"]
    # Off by default -> terse budget/stop, native flag ignored.
    terse = make_sampling_params(Config(), temperature=0.0)
    assert terse.stop == chess_core.STOP_SEQUENCES


def test_native_beats_cot_precedence():
    # When both flags are on, native wins (its completion shape is what we sample).
    cfg = Config()
    cfg.native_thinking = True
    cfg.rl_cot = True
    sp = make_sampling_params(cfg, temperature=0.0)
    assert sp.stop == chess_core.NATIVE_STOP_SEQUENCES


# --- rendering ---------------------------------------------------------------
class _StubTok:
    """Records the apply_chat_template call and mimics Qwen3's rendering shape."""

    def __init__(self):
        self.last_kwargs = None

    def apply_chat_template(self, messages, **kwargs):
        self.last_kwargs = kwargs
        content = messages[0]["content"]
        return f"<|im_start|>user\n{content}<|im_end|>\n<|im_start|>assistant\n"


def test_render_native_uses_chat_template_with_thinking():
    board = chess.Board()
    tok = _StubTok()
    prompt = chess_core.render_native_prompt(board, tok)
    assert tok.last_kwargs["enable_thinking"] is True
    assert tok.last_kwargs["add_generation_prompt"] is True
    assert tok.last_kwargs["tokenize"] is False
    assert prompt.startswith("<|im_start|>user\n")
    assert prompt.endswith("<|im_start|>assistant\n")
    # The position facts are carried inside the user turn, no legal-move list.
    assert board.fen() in prompt
    assert "UCI" in prompt


def test_native_user_content_is_tokenizer_free_and_terse_untouched():
    board = chess.Board()
    content = chess_core.render_native_user_content(board)
    assert "FEN:" in content and "Side to move: white" in content
    # The terse prompt format is completely unchanged.
    assert chess_core.render_prompt(board, cot=False).endswith("Best move (UCI):")


# --- extraction --------------------------------------------------------------
def test_parses_move_after_think_tag():
    board = chess.Board()
    text = "<think>\nThe centre is key, e4 is standard.\n</think>\n\ne2e4"
    parsed = chess_core.parse_native_move(text, board)
    assert parsed.legal and parsed.move == chess.Move.from_uci("e2e4")
    assert parsed.format_ok is True


def test_ignores_moves_inside_the_think_trace():
    board = chess.Board()
    # The trace mentions d2d4 but the committed answer is g1f3.
    text = "<think>\nI could play d2d4 or develop.\n</think>\n\ng1f3"
    parsed = chess_core.parse_native_move(text, board)
    assert parsed.legal and parsed.move == chess.Move.from_uci("g1f3")


def test_illegal_answer_after_think_reported_illegal():
    board = chess.Board()
    text = "<think>\nreasoning\n</think>\n\ne2e5"  # e2e5 is not legal from start
    parsed = chess_core.parse_native_move(text, board)
    assert parsed.legal is False and parsed.move is None
    assert parsed.raw == "e2e5"
    assert parsed.format_ok is True  # trace was properly closed


def test_truncated_trace_falls_back_to_last_legal_uci():
    board = chess.Board()
    # No closing </think> (budget ran out); a legal move still appears in-trace.
    text = "<think>\nLet me consider e2e4 which controls the centre"
    parsed = chess_core.parse_native_move(text, board)
    assert parsed.legal and parsed.move == chess.Move.from_uci("e2e4")
    assert parsed.format_ok is False  # recovered from the trace, not a clean answer


def test_no_move_at_all_is_not_legal():
    board = chess.Board()
    parsed = chess_core.parse_native_move("<think>\nhmm no idea\n</think>\n\npass", board)
    assert parsed.legal is False and parsed.move is None
