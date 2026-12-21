"""Tests for the harness-enumerated pick format (chess_core pick section,
sampling params, reward semantics, corpus rows, and benchmark grading)."""

import chess
import pytest

from chess_trainer import chess_core
from chess_trainer import rl_env
from chess_trainer.config import Config
from chess_trainer.pick_data_pipeline import pick_example


# --- rendering --------------------------------------------------------------

def test_pick_prompt_lists_all_legal_moves_sorted():
    board = chess.Board()
    prompt = chess_core.render_pick_prompt(board)
    legal = chess_core.legal_moves_sorted(board)
    assert legal == sorted(legal)
    assert len(legal) == 20
    assert "Legal moves: " + " ".join(legal) in prompt
    assert "FEN: " + board.fen() in prompt
    assert "Side to move: white" in prompt
    assert prompt.endswith("Best move:")


def test_pick_prompt_has_no_history_line():
    board = chess.Board()
    board.push_uci("e2e4")
    prompt = chess_core.render_pick_prompt(board)
    assert "Moves so far" not in prompt
    assert "Side to move: black" in prompt


def test_pick_completion_round_trips_through_parser():
    board = chess.Board()
    completion = chess_core.render_pick_completion("e2e4")
    assert completion == " <move>e2e4</move>"
    parsed = chess_core.parse_pick_move(completion, board)
    assert parsed.legal and parsed.move == chess.Move.from_uci("e2e4")
    assert parsed.format_ok and parsed.well_formed


# --- parsing ----------------------------------------------------------------

def test_parse_pick_accepts_unclosed_tag():
    # The sampler strips the stop sequence, so "</move>" is usually missing.
    board = chess.Board()
    parsed = chess_core.parse_pick_move(" <move>g1f3", board)
    assert parsed.legal and parsed.move == chess.Move.from_uci("g1f3")


def test_parse_pick_off_list_is_wrong_answer_not_crash():
    board = chess.Board()
    # Well-formed UCI, but not legal from the start position.
    parsed = chess_core.parse_pick_move("<move>e2e5</move>", board)
    assert parsed.well_formed and not parsed.legal and parsed.move is None


def test_parse_pick_bare_move_fallback_flags_format():
    board = chess.Board()
    parsed = chess_core.parse_pick_move(" e2e4", board)
    assert parsed.legal and parsed.move == chess.Move.from_uci("e2e4")
    assert not parsed.format_ok


def test_parse_pick_garbage_is_malformed():
    board = chess.Board()
    parsed = chess_core.parse_pick_move("the best move is unclear", board)
    assert not parsed.well_formed and not parsed.legal and parsed.move is None


# --- sampling params ----------------------------------------------------------

def test_make_sampling_params_pick_budget_and_stop():
    pytest.importorskip("tinker")
    from chess_trainer.tinker_io import make_sampling_params

    config = Config()
    sp = make_sampling_params(config, pick=True)
    assert sp.max_tokens == config.pick_max_tokens
    assert sp.stop == chess_core.PICK_STOP_SEQUENCES


# --- reward semantics ---------------------------------------------------------

def test_compute_reward_pick_off_list_hits_floor():
    config = Config()
    config.pick_format = True
    board = chess.Board()
    mr = rl_env.compute_reward(None, board, "<move>e2e5</move>", config, evaluate=lambda b: 0)
    assert mr.reward == -1.0 and not mr.legal


def test_compute_reward_pick_on_list_uses_cp_loss():
    config = Config()
    config.pick_format = True
    board = chess.Board()
    mr = rl_env.compute_reward(
        None, board, " <move>e2e4</move>", config, baseline_cp=0, evaluate=lambda b: 0
    )
    assert mr.legal and mr.move_uci == "e2e4"
    assert mr.reward == pytest.approx(1.0)  # zero cp-loss => 2*winprob(0) = 1.0


def test_rl_prompt_seam_uses_pick_format():
    config = Config()
    config.pick_format = True
    board = chess.Board()
    assert rl_env._render_rl_prompt(board, config) == chess_core.render_pick_prompt(board)
    config.pick_format = False
    assert "Legal moves:" not in rl_env._render_rl_prompt(board, config)


# --- corpus -------------------------------------------------------------------

def test_pick_example_renders_and_filters():
    ex = pick_example(chess.Board().fen(), "e2e4")
    assert ex is not None
    assert "Legal moves:" in ex.prompt
    assert ex.completion == " <move>e2e4</move>"
    # Off-list label rows are dropped, not emitted.
    assert pick_example(chess.Board().fen(), "e2e5") is None
    assert pick_example("not a fen", "e2e4") is None


# --- benchmark grading ----------------------------------------------------------

def test_grade_cp_losses_excludes_off_list(monkeypatch):
    from chess_trainer import pick_benchmark as pb

    board = chess.Board()
    g = pb._PickGame(board=chess.Board(), model_is_white=True, rng=None)
    g.model_moves = [
        (board.fen(), "e2e4", False),
        (board.fen(), "a2a3", True),  # off-list ply: substituted, excluded
    ]

    class FakePool:
        def __init__(self, size=4, path=None):
            pass

        def evaluate_many(self, boards, depth):
            return [0] * len(boards)

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return None

    monkeypatch.setattr(pb.sf, "EnginePool", FakePool)
    losses = pb.grade_cp_losses([g], Config())
    assert losses == [0]  # only the on-list pick is graded
