"""Characterization tests for the RL reward (`rl_env.compute_reward`).

These pin the *shape* of the reward so any refactor (parallel scoring, lower
depth, batched sampling) that changes the training signal fails loudly. They use
real Stockfish at a shallow depth; the invariants below hold at any depth.
"""

from __future__ import annotations

import chess

from chess_trainer import rl_env
from chess_trainer.config import Config


def test_illegal_but_wellformed_move_is_minus_one(engine, fast_config):
    # e2e5 is valid UCI but not a legal opening move.
    r = rl_env.compute_reward(engine, chess.Board(), "e2e5", fast_config)
    assert r.reward == -1.0
    assert r.legal is False
    assert r.well_formed is True


def test_malformed_move_is_minus_one(engine, fast_config):
    r = rl_env.compute_reward(engine, chess.Board(), "banana", fast_config)
    assert r.reward == -1.0
    assert r.legal is False
    assert r.well_formed is False


def test_checkmate_scores_the_maximum(engine, fast_config):
    # Fool's mate: 1. f3 e5 2. g4  and now Qh4# is mate.
    board = chess.Board()
    for uci in ("f2f3", "e7e5", "g2g4"):
        board.push(chess.Move.from_uci(uci))
    r = rl_env.compute_reward(engine, board, "d8h4", fast_config)
    assert r.reward == 2.0
    assert r.legal is True


def test_best_move_beats_a_lazy_move(engine, fast_config):
    # White to move: the e4 pawn can capture a hanging black queen on d5.
    board = chess.Board("4k3/8/8/3q4/4P3/8/8/4K3 w - - 0 1")
    capture = rl_env.compute_reward(engine, board, "e4d5", fast_config)  # wins the queen
    quiet = rl_env.compute_reward(engine, board, "e4e5", fast_config)    # ignores the free queen
    assert capture.legal and quiet.legal
    # The whole reason the reward was reshaped: a good move must out-score a lazy
    # legal one. If this ever ties, GRPO loses its quality gradient.
    assert capture.reward > quiet.reward


def test_best_move_ranks_first_at_rl_reward_depth(engine):
    # Phase 3 safety check: the shallower RL reward depth must still rank the
    # obviously best move (winning a free queen) above every legal alternative.
    cfg = Config()
    cfg.rl_reward_depth = 8
    board = chess.Board("4k3/8/8/3q4/4P3/8/8/4K3 w - - 0 1")
    best = rl_env.compute_reward(engine, board, "e4d5", cfg)
    assert best.legal
    for alt in ("e4e5", "e1f1", "e1f2", "e1e2"):
        r = rl_env.compute_reward(engine, board, alt, cfg)
        if r.legal:
            assert best.reward > r.reward


def test_legal_nonterminal_reward_is_bounded(engine, fast_config):
    # A legal, non-terminal move scores 2*winprob(-cp_loss) in (0, 1]; only
    # checkmate reaches 2.0.
    r = rl_env.compute_reward(engine, chess.Board(), "e2e4", fast_config)
    assert r.legal is True
    assert 0.0 < r.reward <= 1.0 + 1e-9
