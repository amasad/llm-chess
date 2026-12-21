"""Characterization tests for the vote-aware reward (`rl_env.make_vote_move_sampler`).

The app ships a best-of-N legal *majority-vote* policy, and every cp-loss GRPO
campaign eroded it: anti-collapse knobs guard within-group variance, not the
breadth of legal probability mass the vote lives on. The vote-aware reward grades
GRPO candidates by playing continuations under the *vote itself* -- these tests
pin that sampler's contract offline (no Tinker) through the injectable
``sample_fn`` seam, plus the config gating that keeps the default path untouched.
"""

from __future__ import annotations

import chess

from chess_trainer import rl_env, chess_core
from chess_trainer import stockfish_engine as sf
from chess_trainer.config import Config


def _cfg(**kw) -> Config:
    cfg = Config()
    cfg.teacher_depth = 6
    cfg.rl_reward_depth = 6
    cfg.rl_opponent_skill = 0
    cfg.rl_vote_reward = True
    cfg.rl_vote_samples = 4
    cfg.rl_vote_temperature = 0.5
    cfg.rl_outcome_weight = 0.5
    cfg.rl_outcome_rollout_plies = 4
    for k, v in kw.items():
        setattr(cfg, k, v)
    return cfg


def _fixed_sample_fn(texts_per_prompt: list[str]):
    """A sample_fn that returns the same candidate list for every prompt."""

    def fn(prompts, n):
        return [list(texts_per_prompt) for _ in prompts]

    return fn


def _prompt(board: chess.Board) -> str:
    return chess_core.render_prompt(board, cot=False)


def test_vote_sampler_plays_the_majority_legal_move():
    # 2 votes for d2d4 beat 1 vote for e2e4; illegal candidates never vote.
    cfg = _cfg()
    sampler = rl_env.make_vote_move_sampler(
        None, None, cfg, sample_fn=_fixed_sample_fn(["e2e4", "d2d4", "z9z9", "d2d4"])
    )
    board = chess.Board()
    [text] = sampler([_prompt(board)])
    parsed = chess_core.parse_move(text, board, cfg.rl_cot)
    assert parsed.legal and parsed.move == chess.Move.from_uci("d2d4")


def test_vote_sampler_forfeits_when_every_candidate_is_illegal():
    # All-illegal: the returned text must parse illegal downstream, so the
    # continuation forfeits -- no random-legal rescue, same rule as the benchmark.
    cfg = _cfg()
    sampler = rl_env.make_vote_move_sampler(
        None, None, cfg, sample_fn=_fixed_sample_fn(["banana", "z9z9", "e2e5", "e2e5"])
    )
    board = chess.Board()
    [text] = sampler([_prompt(board)])
    parsed = chess_core.parse_move(text, board, cfg.rl_cot)
    assert not parsed.legal


def test_vote_sampler_tie_breaks_by_first_to_top_count():
    # A 2-2 tie between e2e4 (seen first) and d2d4 resolves to e2e4 -- the same
    # Counter.most_common insertion-order rule as evaluate.sampled_model_move.
    cfg = _cfg()
    sampler = rl_env.make_vote_move_sampler(
        None, None, cfg, sample_fn=_fixed_sample_fn(["e2e4", "d2d4", "e2e4", "d2d4"])
    )
    board = chess.Board()
    [text] = sampler([_prompt(board)])
    parsed = chess_core.parse_move(text, board, cfg.rl_cot)
    assert parsed.move == chess.Move.from_uci("e2e4")


def test_vote_sampler_is_batched_one_text_per_prompt():
    cfg = _cfg()
    calls: list[tuple[int, int]] = []

    def fn(prompts, n):
        calls.append((len(prompts), n))
        return [["g1f3"] * n for _ in prompts]

    sampler = rl_env.make_vote_move_sampler(None, None, cfg, sample_fn=fn)
    boards = [chess.Board(), chess.Board()]
    texts = sampler([_prompt(b) for b in boards])
    assert len(texts) == 2
    # One batched call for the whole ply, n = rl_vote_samples per prompt.
    assert calls == [(2, cfg.rl_vote_samples)]


def test_board_from_prompt_round_trips_the_fen():
    board = chess.Board()
    board.push(chess.Move.from_uci("e2e4"))
    recovered = rl_env._board_from_prompt(_prompt(board))
    assert recovered.fen() == board.fen()


def test_vote_continuation_feeds_score_batch_outcome(engine):
    # End to end (offline sampler, real Stockfish): a candidate whose *vote* can
    # sustain the game outscores one whose vote forfeits immediately.
    cfg = _cfg()
    board = chess.Board()
    batch = [(board, ["e2e4"])]

    def legal_votes(prompts, n):
        return [
            [next(iter(rl_env._board_from_prompt(p).legal_moves)).uci()] * n
            for p in prompts
        ]

    def illegal_votes(prompts, n):
        return [["z9z9"] * n for p in prompts]

    with sf.EnginePool(size=2) as pool:
        survives = rl_env.score_batch_outcome(
            pool, batch, cfg, engine,
            rl_env.make_vote_move_sampler(None, None, cfg, sample_fn=legal_votes),
        )
        forfeits = rl_env.score_batch_outcome(
            pool, batch, cfg, engine,
            rl_env.make_vote_move_sampler(None, None, cfg, sample_fn=illegal_votes),
        )
    assert survives[0][0].reward > forfeits[0][0].reward


def test_vote_reward_is_off_by_default():
    cfg = Config()
    assert cfg.rl_vote_reward is False
    # Defaults mirror the shipped policy knobs.
    assert cfg.rl_vote_samples == 8
    assert cfg.rl_vote_temperature == 0.5
