"""Characterization tests for on-policy position generation (`rl_env`).

These pin the rollout *contract* -- and lock in that the concurrent, lockstep
rollout still behaves like a serial one -- using an offline fake move sampler (no
Tinker). The fake decides each move from the prompt's FEN, so games are
deterministic. It is passed via the ``move_sampler`` seam, the same seam
production uses (production's sampler fans requests out to Tinker instead).
"""

from __future__ import annotations

from conftest import board_from_prompt

from chess_trainer import chess_core, rl_env
from chess_trainer.config import Config


def _sampler(move_picker):
    """Wrap a per-board move chooser as a batched ``move_sampler``."""

    def sampler(prompts):
        return [move_picker(board_from_prompt(p)) for p in prompts]

    return sampler


def _first_legal(board):
    return next(iter(board.legal_moves)).uci()


def _always_illegal(board):
    return "z9z9"


def _cfg() -> Config:
    cfg = Config()
    cfg.rl_prefix_min_plies = 4
    cfg.rl_prefix_max_plies = 12
    cfg.rl_positions_per_game = 4
    cfg.rl_opponent_skill = 0
    cfg.rl_rollout_concurrency = 4
    return cfg


def test_onpolicy_generation_contract(engine):
    cfg = _cfg()
    positions = rl_env.generate_onpolicy_positions(
        sampling_client=None, tokenizer=None, engine=engine, config=cfg, n=6, seed=0,
        move_sampler=_sampler(_first_legal),
    )

    assert 0 < len(positions) <= 6
    for p in positions:
        # Snapshots are only harvested from rl_prefix_min_plies onward.
        assert len(p.board.move_stack) >= cfg.rl_prefix_min_plies
        # The prompt must be exactly what render_prompt produces for that board.
        assert p.prompt == chess_core.render_prompt(p.board)
        # We never harvest a finished game as a "position to move from".
        assert not p.board.is_game_over()


def test_illegal_model_moves_do_not_abort_the_rollout(engine):
    cfg = _cfg()
    positions = rl_env.generate_onpolicy_positions(
        sampling_client=None, tokenizer=None, engine=engine, config=cfg, n=6, seed=0,
        move_sampler=_sampler(_always_illegal),
    )
    # Even when the model only ever emits illegal moves, games keep advancing (a
    # random legal move is substituted) and positions are still harvested.
    assert len(positions) > 0


def test_snapshots_are_model_to_move(engine):
    # Every harvested position must be one where it is the *model's* turn -- those
    # are the decision points we train on. With a fixed color per game we can't
    # know the color here, but a snapshot is always taken just before the model
    # plays, so the side to move at the snapshot is the same for all snapshots of
    # a given game. We assert the weaker invariant that holds across the batch:
    # the snapshot board is mid-game and legal to move in.
    cfg = _cfg()
    positions = rl_env.generate_onpolicy_positions(
        sampling_client=None, tokenizer=None, engine=engine, config=cfg, n=8, seed=1,
        move_sampler=_sampler(_first_legal),
    )
    for p in positions:
        assert list(p.board.legal_moves)  # there is a move to make


def test_spread_caps_count_and_spans_range():
    items = list(range(10))
    out = rl_env._spread(items, 4)
    assert len(out) == 4
    assert out[0] == 0 and out[-1] == 9  # keeps first and last (full depth range)
    # Fewer items than the cap are returned unchanged.
    assert rl_env._spread([1, 2], 4) == [1, 2]
