"""Dense enumerate-and-score checkpoints in the webapp: stage classification
and sampling-param scoping.

A dense checkpoint reasons out loud (the scored legal-move list) before
committing inside <move></move>, so the webapp must (a) flag its stage as a
reasoning engine and (b) give it the dense prompt + token budget — WITHOUT a
campaign-wide DENSE_COT=1 leaking the dense budget into the terse/CoT presets
used by every other checkpoint.
"""

import chess

from chess_trainer import tinker_io
from chess_trainer.chess_core import (
    COT_STOP_SEQUENCES,
    DENSE_STOP_SEQUENCES,
    STOP_SEQUENCES,
)
from chess_trainer.config import Config
from chess_trainer.webapp import server


def test_stage_classification():
    assert server._is_dense_stage("dense_sft")
    assert not server._is_dense_stage("cot_rl")
    assert not server._is_dense_stage("scale10m_sft")
    assert not server._is_dense_stage(None)
    # Dense stages are NOT "cot" stages by name; the server treats them as
    # reasoning via `dense or _is_cot_stage(...)` in _engine_move.
    assert not server._is_cot_stage("dense_sft")


def test_dense_params_have_dense_budget_and_stop():
    cfg = Config()
    p = tinker_io.make_sampling_params(cfg, temperature=0.0, cot=False, dense=True)
    assert p.max_tokens == cfg.dense_max_tokens
    assert list(p.stop) == DENSE_STOP_SEQUENCES


def test_global_dense_cot_flag_does_not_leak_into_other_presets(monkeypatch):
    # Regression: with DENSE_COT=1 in the campaign config, the webapp's terse
    # and CoT presets must keep their own budgets/stops because params are
    # selected per checkpoint stage.
    cfg = Config()
    monkeypatch.setattr(cfg, "dense_cot", True)
    terse = tinker_io.make_sampling_params(cfg, temperature=0.0, cot=False, dense=False)
    assert terse.max_tokens == cfg.max_move_tokens
    assert list(terse.stop) == STOP_SEQUENCES
    cot = tinker_io.make_sampling_params(cfg, temperature=0.0, cot=True, dense=False)
    assert cot.max_tokens == cfg.cot_max_tokens
    assert list(cot.stop) == COT_STOP_SEQUENCES
    # And when dense is left to default, the flag applies (trainer/eval usage).
    default = tinker_io.make_sampling_params(cfg, temperature=0.0)
    assert default.max_tokens == cfg.dense_max_tokens


def test_extract_reasoning_shows_dense_trace():
    board = chess.Board()
    text = "e2e4:M\ng1f3:L\nb1c3:K\n<move>e2e4</move>"
    reasoning = server._extract_reasoning(text)
    assert reasoning is not None
    assert "e2e4:M" in reasoning and "<move>" not in reasoning
    # And the shared CoT parser commits the tagged move legally.
    from chess_trainer import chess_core

    parsed = chess_core.parse_move(text, board, True)
    assert parsed.legal and parsed.move == chess.Move.from_uci("e2e4")
