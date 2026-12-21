"""Tests for the chain-of-thought (CoT) experiment path.

These pin the two things that make CoT correct and safe:

* **Extraction** -- the reward must score the model's *delimited final move*, not
  the first token of its reasoning (``chess_core.parse_cot_move``).
* **Shaping** -- the CoT format/length penalties must nudge behavior without ever
  inverting the core reward ordering (a legal move always beats an illegal one).

They also assert the terse path is completely unchanged when the flag is off.
All of this runs offline (real Stockfish at a shallow depth, no Tinker).
"""

from __future__ import annotations

import chess

from chess_trainer import chess_core, rl_env
from chess_trainer.config import Config
from chess_trainer.tinker_io import make_sampling_params


def _cot_cfg() -> Config:
    cfg = Config()
    cfg.rl_cot = True
    cfg.teacher_depth = 6
    cfg.rl_reward_depth = 6
    return cfg


# --- prompt / sampling params ------------------------------------------------
def test_cot_prompt_differs_and_invites_reasoning():
    board = chess.Board()
    terse = chess_core.render_prompt(board, cot=False)
    cot = chess_core.render_prompt(board, cot=True)
    assert terse != cot
    assert "<move>" in cot and "Reasoning:" in cot
    # The terse prompt is untouched by the CoT work.
    assert terse.endswith("Best move (UCI):")


def test_cot_sampling_params_use_bigger_budget_and_move_stop():
    cfg = _cot_cfg()
    sp = make_sampling_params(cfg, temperature=0.0)
    assert sp.max_tokens == cfg.cot_max_tokens
    assert sp.stop == chess_core.COT_STOP_SEQUENCES
    # Off by default -> terse budget/stop.
    terse = make_sampling_params(Config(), temperature=0.0)
    assert terse.stop == chess_core.STOP_SEQUENCES


# --- extraction --------------------------------------------------------------
def test_parses_delimited_move_not_first_token():
    board = chess.Board()
    text = "The knight develops well here.\n<move>g1f3</move>"
    parsed = chess_core.parse_cot_move(text, board)
    assert parsed.legal and parsed.move == chess.Move.from_uci("g1f3")
    assert parsed.format_ok is True


def test_parses_move_when_closing_tag_stripped_by_stop():
    # The </move> stop sequence is stripped from the returned text.
    board = chess.Board()
    parsed = chess_core.parse_cot_move("...so I play <move>e2e4", board)
    assert parsed.legal and parsed.move == chess.Move.from_uci("e2e4")
    assert parsed.format_ok is True


def test_takes_the_last_move_tag():
    board = chess.Board()
    text = "Maybe <move>a2a3</move> ... no, better: <move>d2d4</move>"
    parsed = chess_core.parse_cot_move(text, board)
    assert parsed.move == chess.Move.from_uci("d2d4")


def test_fallback_scans_for_last_legal_uci_when_no_tag():
    board = chess.Board()
    parsed = chess_core.parse_cot_move("I think e2e4 or g1f3 are fine.", board)
    assert parsed.legal and parsed.move == chess.Move.from_uci("g1f3")
    # Recovered by fallback, not a proper tag.
    assert parsed.format_ok is False


def test_tagged_but_illegal_move_keeps_format_ok_but_is_illegal():
    board = chess.Board()
    parsed = chess_core.parse_cot_move("<move>e2e5</move>", board)  # illegal opening
    assert parsed.well_formed is True
    assert parsed.legal is False
    assert parsed.format_ok is True


def test_no_move_at_all_returns_none():
    board = chess.Board()
    parsed = chess_core.parse_cot_move("I have no idea what to do.", board)
    assert parsed.move is None and parsed.legal is False


def test_parse_move_dispatch_matches_underlying_parsers():
    board = chess.Board()
    assert chess_core.parse_move("e2e4", board, cot=False).move == chess.Move.from_uci("e2e4")
    assert chess_core.parse_move("<move>e2e4</move>", board, cot=True).move == chess.Move.from_uci("e2e4")


# --- reward shaping ----------------------------------------------------------
def test_cot_illegal_move_is_still_minus_one(engine):
    cfg = _cot_cfg()
    r = rl_env.compute_reward(engine, chess.Board(), "reasoning... <move>e2e5</move>", cfg)
    assert r.reward == -1.0 and r.legal is False


def test_cot_legal_move_scores_positive(engine):
    cfg = _cot_cfg()
    r = rl_env.compute_reward(engine, chess.Board(), "<move>e2e4</move>", cfg)
    assert r.legal is True and r.reward > 0.0


def test_missing_tag_costs_the_format_penalty(engine):
    cfg = _cot_cfg()
    board = chess.Board()
    tagged = rl_env.compute_reward(engine, board, "<move>e2e4</move>", cfg)
    # Same move, same length-ish, but recovered by fallback (no tag).
    untagged = rl_env.compute_reward(engine, board, "I will play e2e4", cfg)
    assert abs((tagged.reward - untagged.reward) - cfg.cot_format_penalty) < 1e-9


def test_padding_costs_length_penalty(engine):
    cfg = _cot_cfg()
    board = chess.Board()
    short = rl_env.compute_reward(engine, board, "<move>e2e4</move>", cfg)
    padded = "x" * (cfg.cot_length_free_chars * 2) + "<move>e2e4</move>"
    longr = rl_env.compute_reward(engine, board, padded, cfg)
    assert longr.reward < short.reward
    # Full ramp at 2x free length.
    assert abs((short.reward - longr.reward) - cfg.cot_length_penalty) < 1e-6


def test_legal_cot_move_always_beats_illegal_even_with_penalties(engine):
    cfg = _cot_cfg()
    board = chess.Board()
    # Worst-case legal: fallback (format penalty) AND very long (length penalty).
    padded_legal = "y" * (cfg.cot_length_free_chars * 3) + " play e2e4"
    legal = rl_env.compute_reward(engine, board, padded_legal, cfg)
    illegal = rl_env.compute_reward(engine, board, "<move>e2e5</move>", cfg)
    assert legal.legal is True and illegal.legal is False
    assert legal.reward > illegal.reward
