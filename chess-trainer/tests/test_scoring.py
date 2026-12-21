"""Equivalence tests for parallel Stockfish scoring (`rl_env.score_batch`).

The whole point of the parallel path is that it is *faster but identical*. These
tests assert the parallel batch produces exactly the same rewards (and legality
flags) as the serial `compute_reward` loop it replaces. Exact equality is safe
because single-threaded Stockfish at a fixed depth is deterministic.
"""

from __future__ import annotations

import chess

from chess_trainer import rl_env
from chess_trainer import stockfish_engine as sf
from chess_trainer.config import Config

# A deliberately mixed batch: legal moves, a hanging-queen capture vs a lazy push,
# an illegal-but-well-formed move, and outright garbage.
BATCH = [
    (chess.Board(), ["e2e4", "g1f3", "e2e5", "banana", "d2d4"]),
    (chess.Board("4k3/8/8/3q4/4P3/8/8/4K3 w - - 0 1"), ["e4d5", "e4e5", "e1f1"]),
    (chess.Board("r1bqkbnr/pppp1ppp/2n5/4p3/4P3/5N2/PPPP1PPP/RNBQKB1R w KQkq - 2 3"),
     ["f1c4", "b1c3", "z9z9"]),
]


def _cfg() -> Config:
    cfg = Config()
    cfg.teacher_depth = 6
    cfg.rl_reward_depth = 6
    return cfg


def test_batch_scoring_matches_serial(engine):
    cfg = _cfg()

    serial = []
    for board, texts in BATCH:
        base = rl_env.position_baseline_cp(engine, board, cfg)
        serial.append(
            [rl_env.compute_reward(engine, board, t, cfg, baseline_cp=base).reward for t in texts]
        )

    with sf.EnginePool(size=3) as pool:
        scored = rl_env.score_batch(pool, BATCH, cfg)
    parallel = [[mr.reward for mr in group] for group in scored]

    assert parallel == serial


def test_batch_scoring_preserves_legality_flags(engine):
    cfg = _cfg()
    with sf.EnginePool(size=2) as pool:
        scored = rl_env.score_batch(pool, BATCH, cfg)

    assert scored[0][0].legal is True   # e2e4
    assert scored[0][2].legal is False  # e2e5 (illegal)
    assert scored[0][3].legal is False  # "banana" (malformed)
    assert scored[2][2].legal is False  # "z9z9" (malformed)


def test_engine_pool_evaluate_many_matches_single_engine(engine):
    boards = [
        chess.Board(),
        chess.Board("4k3/8/8/3q4/4P3/8/8/4K3 w - - 0 1"),
        chess.Board("r1bqkbnr/pppp1ppp/2n5/4p3/4P3/5N2/PPPP1PPP/RNBQKB1R w KQkq - 2 3"),
    ]
    serial = [sf.evaluate_cp(engine, b, depth=6) for b in boards]
    with sf.EnginePool(size=2) as pool:
        parallel = pool.evaluate_many(boards, depth=6)
    assert parallel == serial
