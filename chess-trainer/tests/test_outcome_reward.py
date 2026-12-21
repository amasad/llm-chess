"""Characterization tests for the completion-aware reward (`rl_env.score_batch_outcome`).

The completion wall is a *greedy legality* problem: the model forfeits mid-game.
The per-move cp-loss reward never grades that -- it scores each move locally and
is blind to whether the model can carry the game on. `score_batch_outcome` adds a
term that plays each candidate's game forward greedily (the model against the weak
rollout opponent) and rewards moves that keep the game *finishable*.

These tests pin that contract with an offline fake move sampler (no Tinker), the
same `move_sampler` seam production uses. Stockfish is real (the opponent) at a
shallow depth. The invariants below are what the training signal relies on:

* an illegal candidate keeps the -1.0 floor (no continuation is played);
* a move the model can sustain outscores one it forfeits from immediately;
* the blend never leaves [reward] outside the ordering GRPO depends on;
* with the flag's weight at 0, the blended reward equals the pure cp-loss reward.
"""

from __future__ import annotations

import chess

from conftest import board_from_prompt

from chess_trainer import rl_env
from chess_trainer import stockfish_engine as sf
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


def _cfg(weight: float = 0.5, plies: int = 6) -> Config:
    cfg = Config()
    cfg.teacher_depth = 6
    cfg.rl_reward_depth = 6
    cfg.rl_opponent_skill = 0
    cfg.rl_outcome_reward = True
    cfg.rl_outcome_weight = weight
    cfg.rl_outcome_rollout_plies = plies
    return cfg


def test_illegal_candidate_keeps_the_floor(engine):
    # An illegal / malformed candidate is never continued -- it stays at -1.0, and
    # its legality flags survive the outcome pass unchanged.
    cfg = _cfg()
    batch = [(chess.Board(), ["e2e5", "banana", "e2e4"])]
    with sf.EnginePool(size=2) as pool:
        scored = rl_env.score_batch_outcome(pool, batch, cfg, engine, _sampler(_first_legal))

    assert scored[0][0].reward == -1.0 and scored[0][0].legal is False  # e2e5 illegal
    assert scored[0][1].reward == -1.0 and scored[0][1].legal is False  # malformed
    assert scored[0][2].legal is True  # e2e4 was continued


def test_survivable_move_outscores_a_forfeiting_one(engine):
    # Same legal candidate, two different continuation policies: one plays on
    # forever (first legal move), one forfeits the moment it is the model's turn.
    # The move whose game the model can sustain must score strictly higher.
    board = chess.Board()
    batch = [(board, ["e2e4"])]

    with sf.EnginePool(size=2) as pool:
        survives = rl_env.score_batch_outcome(pool, batch, _cfg(), engine, _sampler(_first_legal))
        forfeits = rl_env.score_batch_outcome(pool, batch, _cfg(), engine, _sampler(_always_illegal))

    assert survives[0][0].reward > forfeits[0][0].reward


def test_weight_zero_recovers_pure_cp_loss_reward(engine):
    # With the outcome weight at 0 the blend is a no-op: the completion-aware path
    # must reduce *exactly* to the per-move cp-loss reward. This is the safety rail
    # behind "default off is byte-for-byte reproducible".
    cfg = _cfg(weight=0.0)
    batch = [(chess.Board(), ["e2e4", "g1f3", "e2e5", "banana"])]
    with sf.EnginePool(size=2) as pool:
        base = rl_env.score_batch(pool, batch, cfg)
        blended = rl_env.score_batch_outcome(pool, batch, cfg, engine, _sampler(_first_legal))

    for b, o in zip(base[0], blended[0]):
        assert o.reward == b.reward
        assert o.legal == b.legal and o.well_formed == b.well_formed


def test_blend_stays_within_the_reward_ordering(engine):
    # The blend of two [0,1] terms must stay in [0,1] for legal non-terminal moves:
    # always above the -1.0 illegal floor and below the 2.0 checkmate reward, so the
    # GRPO advantage ordering (illegal < legal < mate) is preserved.
    board = chess.Board()
    batch = [(board, ["e2e4", "d2d4", "g1f3"])]
    with sf.EnginePool(size=2) as pool:
        scored = rl_env.score_batch_outcome(pool, batch, _cfg(), engine, _sampler(_first_legal))
    for mr in scored[0]:
        assert mr.legal
        assert 0.0 <= mr.reward <= 1.0 + 1e-9


def test_immediate_checkmate_keeps_the_terminal_reward(engine):
    # A candidate that *ends* the game immediately (fool's mate) has nothing to
    # continue -- it must keep its 2.0 terminal reward, not be blended down.
    board = chess.Board()
    for uci in ("f2f3", "e7e5", "g2g4"):
        board.push(chess.Move.from_uci(uci))
    batch = [(board, ["d8h4"])]  # Qh4#
    with sf.EnginePool(size=2) as pool:
        scored = rl_env.score_batch_outcome(pool, batch, _cfg(), engine, _sampler(_first_legal))
    assert scored[0][0].reward == 2.0
    assert scored[0][0].legal is True


def test_forfeit_term_grows_with_survival_length():
    # Unit test on the term mapping (no Stockfish): dying later beats dying now,
    # and every legal end beats any forfeit. This is the gradient the policy climbs.
    cfg = _cfg()
    budget = cfg.rl_outcome_rollout_plies

    die_early = rl_env._OutcomeGame(
        board=chess.Board(), model_color=chess.WHITE, budget=budget, plies_done=1, forfeited=True
    )
    die_late = rl_env._OutcomeGame(
        board=chess.Board(), model_color=chess.WHITE, budget=budget,
        plies_done=budget - 1, forfeited=True,
    )
    survived = rl_env._OutcomeGame(
        board=chess.Board(), model_color=chess.WHITE, budget=budget, plies_done=budget,
    )
    won = rl_env._OutcomeGame(
        board=chess.Board(), model_color=chess.WHITE, budget=budget,
        reached_terminal=True, result="win",
    )
    lost = rl_env._OutcomeGame(
        board=chess.Board(), model_color=chess.WHITE, budget=budget,
        reached_terminal=True, result="loss",
    )

    assert rl_env._outcome_term(die_early, cfg) < rl_env._outcome_term(die_late, cfg)
    assert rl_env._outcome_term(die_late, cfg) < rl_env._outcome_term(survived, cfg)
    # Even a legal loss (checkmated but never forfeited) beats forfeiting outright.
    assert rl_env._outcome_term(lost, cfg) > rl_env._outcome_term(die_early, cfg)
    assert rl_env._outcome_term(won, cfg) == cfg.rl_outcome_win_value


def test_late_forfeit_never_beats_any_legal_end():
    # Attempt-3 fix: completion_rate counts any non-forfeit as a completed
    # game, so a legal loss must outrank even a last-ply forfeit. The old ramp
    # scale (survive_value) violated that: 0.6 * 7/8 = 0.525 > loss 0.5.
    cfg = _cfg()
    budget = cfg.rl_outcome_rollout_plies
    last_ply_forfeit = rl_env._OutcomeGame(
        board=chess.Board(), model_color=chess.WHITE, budget=budget,
        plies_done=budget - 1, forfeited=True,
    )
    lost = rl_env._OutcomeGame(
        board=chess.Board(), model_color=chess.WHITE, budget=budget,
        reached_terminal=True, result="loss",
    )
    survived = rl_env._OutcomeGame(
        board=chess.Board(), model_color=chess.WHITE, budget=budget, plies_done=budget,
    )
    assert rl_env._outcome_term(last_ply_forfeit, cfg) < rl_env._outcome_term(lost, cfg)
    assert rl_env._outcome_term(last_ply_forfeit, cfg) < rl_env._outcome_term(survived, cfg)


def test_score_batch_outcome_fills_diagnostics(engine):
    # The campaign watches the survive fraction to grow the outcome window
    # before the term saturates; the scorer reports how continuations ended.
    cfg = _cfg()
    board = chess.Board()
    diag: list = []
    batch = [(board, [_first_legal(board), "z9z9"])]
    with sf.EnginePool(size=2) as pool:
        rl_env.score_batch_outcome(pool, batch, cfg, engine, _sampler(_first_legal),
                                   diagnostics=diag)
    assert len(diag) == 1  # only the legal candidate is continued
    d = diag[0]
    assert (d["pi"], d["ci"]) == (0, 0)
    assert d["survived"] == (not d["forfeited"] and not d["terminal"])
    assert 0 <= d["plies"] <= cfg.rl_outcome_rollout_plies
