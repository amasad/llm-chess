"""Conversion reward + won-position corpus (task #411).

The Lichess audit found the engine's weakness is *finishing*: it converted only
~56% of the games it reached +300 in, took ~60% of its mate-in-ones, and blunders
worst when it is already crushing. Plain cp-loss cannot express that -- the
win-probability logistic saturates, so from +2000 a 400cp slip (still winning)
and an 1800cp collapse (now equal) score almost the same.

These tests pin the shaping that restores the distinction, and -- most
importantly -- that the whole thing is inert when the flag is off, so the
default reward stays byte-for-byte the one every previous result was measured
with.
"""

from __future__ import annotations

import dataclasses
import json
import os

import chess
import pytest

from chess_trainer import conversion_corpus, rl_env
from chess_trainer import stockfish_engine as sf
from chess_trainer.config import Config


MATE = sf.MATE_VALUE_CP
# Kf6 + Qg5 vs Kh8: mate in one (Qg7#) with a stalemate (Qg6) right beside it --
# the audit's thrown-away-win shape in miniature.
STALEMATE_TRAP = "7k/8/5K2/6Q1/8/8/8/8 w - - 0 1"


@pytest.fixture
def conv_config(fast_config: Config) -> Config:
    return dataclasses.replace(fast_config, rl_conversion_reward=True)


# --- mate distance recovered from the centipawn encoding --------------------
def test_mate_distance_reads_the_score_encoding():
    assert rl_env.mate_distance(MATE - 3) == 3
    assert rl_env.mate_distance(-(MATE - 2)) == -2
    assert rl_env.mate_distance(MATE) == 0
    # Ordinary evaluations, however lopsided, are not mates.
    assert rl_env.mate_distance(900) is None
    assert rl_env.mate_distance(-2500) is None


# --- the threshold-crossing penalty -----------------------------------------
def test_drop_penalty_fires_only_when_the_win_is_given_up(conv_config):
    # Still winning after the move: no penalty, however much was conceded.
    assert rl_env.conversion_shaping(2000, 800, conv_config)[0] == 0.0
    # Dropped below the winning line: penalised, ramped by how far below.
    small = rl_env.conversion_shaping(1200, 250, conv_config)[0]
    large = rl_env.conversion_shaping(1200, -200, conv_config)[0]
    assert 0 < small < large == pytest.approx(conv_config.rl_conversion_drop_penalty)
    # Never winning to begin with: this lane says nothing about the position.
    assert rl_env.conversion_shaping(120, -600, conv_config)[0] == 0.0


def test_drop_penalty_outweighs_the_saturated_cp_loss_tail(conv_config):
    """The reason the term exists: cp-loss ranks a *slip near the top* as a
    bigger deal than crossing the winning line, because the logistic saturates
    once the loss is large."""
    off = dataclasses.replace(conv_config, rl_conversion_reward=False)

    def reward(cfg, after_cp, baseline=2000):
        # ``evaluate`` returns the opponent's view of the post-move position.
        return rl_env.compute_reward(
            None, chess.Board(), "e2e4", cfg,
            baseline_cp=baseline, evaluate=lambda b: -after_cp).reward

    # A 100cp inaccuracy in a balanced position: the reward drops by ~0.28.
    inaccuracy_gap = reward(off, 0, baseline=0) - reward(off, -100, baseline=0)
    # Unshaped, giving the *whole win* away costs less than that.
    thrown_gap_off = reward(off, 1600) - reward(off, 0)
    assert thrown_gap_off < inaccuracy_gap
    # Shaped, crossing the winning line dominates.
    thrown_gap_on = reward(conv_config, 1600) - reward(conv_config, 0)
    assert thrown_gap_on > inaccuracy_gap
    assert thrown_gap_on - thrown_gap_off == pytest.approx(
        conv_config.rl_conversion_drop_penalty)


# --- mate progress -----------------------------------------------------------
def test_mate_credit_grades_progress_not_just_presence(conv_config):
    shorter = rl_env.conversion_shaping(MATE - 3, MATE - 2, conv_config)[1]
    stalled = rl_env.conversion_shaping(MATE - 3, MATE - 5, conv_config)[1]
    lost = rl_env.conversion_shaping(MATE - 3, 1500, conv_config)[1]
    assert shorter == pytest.approx(conv_config.rl_conversion_mate_bonus)
    assert stalled == pytest.approx(
        conv_config.rl_conversion_mate_bonus * conv_config.rl_conversion_mate_stall)
    assert lost == 0.0
    assert shorter > stalled > lost
    # No mate before the move -> nothing to credit, even if one appears.
    assert rl_env.conversion_shaping(800, MATE - 4, conv_config)[1] == 0.0


def test_delivering_mate_still_beats_keeping_it(conv_config):
    # Back-rank mate available: Ra8# ends it, Ra7 keeps a mate on the board.
    board = chess.Board("6k1/5ppp/8/8/8/8/5PPP/R5K1 w - - 0 1")
    delivered = rl_env.compute_reward(
        None, board, "a1a8", conv_config, baseline_cp=MATE - 1, evaluate=lambda b: 0)
    kept = rl_env.compute_reward(
        None, board, "a1a7", conv_config,
        baseline_cp=MATE - 1, evaluate=lambda b: -(MATE - 2))
    assert delivered.reward == 2.0
    assert kept.reward < delivered.reward


# --- the reward stays in its lane -------------------------------------------
def test_legal_moves_never_reach_the_illegal_floor(conv_config):
    """Even the worst-shaped legal move must outrank an illegal one."""
    cfg = dataclasses.replace(
        conv_config, rl_conversion_drop_penalty=5.0)  # absurd, deliberately
    worst = rl_env.compute_reward(
        None, chess.Board(), "e2e4", cfg, baseline_cp=2000, evaluate=lambda b: 3000)
    illegal = rl_env.compute_reward(
        None, chess.Board(), "e2e9", cfg, baseline_cp=2000, evaluate=lambda b: 0)
    assert worst.legal and not illegal.legal
    assert worst.reward > illegal.reward


def test_stalemating_a_won_game_is_punished(conv_config, engine):
    """The audit's worst conversion failure: a won game ended in a draw."""
    # Kf6 + Qg5 vs Kh8: Qg7 is mate, Qg6 stalemates instead.
    board = chess.Board(STALEMATE_TRAP)
    stalemate = rl_env.compute_reward(engine, board, "g5g6", conv_config,
                                      baseline_cp=MATE - 5)
    off = dataclasses.replace(conv_config, rl_conversion_reward=False)
    unshaped = rl_env.compute_reward(engine, board, "g5g6", off,
                                     baseline_cp=MATE - 5)
    after = board.copy()
    after.push(chess.Move.from_uci("g5g6"))
    assert after.is_stalemate(), "test fixture must actually stalemate"
    assert unshaped.reward == 0.5
    assert stalemate.reward == pytest.approx(
        0.5 - conv_config.rl_conversion_drop_penalty)


def test_flag_off_reproduces_the_shipped_reward_exactly(fast_config, engine):
    """Pinning test: every previous result was measured with the flag off."""
    on = dataclasses.replace(fast_config, rl_conversion_reward=True,
                             rl_conversion_drop_penalty=0.0,
                             rl_conversion_mate_bonus=0.0)
    off = dataclasses.replace(fast_config, rl_conversion_reward=False)
    boards = [
        chess.Board(),
        chess.Board("6k1/5ppp/8/8/8/8/5PPP/R5K1 w - - 0 1"),
        chess.Board(STALEMATE_TRAP),
    ]
    for board in boards:
        for text in [m.uci() for m in list(board.legal_moves)[:4]] + ["z9z9", ""]:
            a = rl_env.compute_reward(engine, board, text, off)
            b = rl_env.compute_reward(engine, board, text, on)
            assert a == b, (board.fen(), text, a, b)


# --- corpus ------------------------------------------------------------------
def _rows():
    return [
        {"fen": chess.Board().fen(), "pre_cp": 400, "stratum": "winning"},
        {"fen": "6k1/5ppp/8/8/8/8/5PPP/R5K1 w - - 0 1", "pre_cp": 1200,
         "stratum": "crushing"},
        {"fen": STALEMATE_TRAP, "pre_cp": MATE - 5, "stratum": "mate"},
        {"fen": "8/8/8/8/8/5k2/6q1/7K b - - 0 1", "pre_cp": -(MATE - 2),
         "stratum": "winning"},
    ]


def test_stratified_draw_reaches_the_rare_buckets():
    """Round-robin, not proportional: crushing/mate are rare but the point."""
    rows = _rows() + [dict(r, fen=f"{r['fen']} {i}") for i, r in enumerate(_rows()[:1] * 50)]
    drawn = conversion_corpus.stratified(rows, 30, seed=1)
    assert len(drawn) == 30
    seen = {r["stratum"] for r in drawn}
    assert seen == {"winning", "crushing", "mate"}
    # Deterministic in the seed.
    assert conversion_corpus.stratified(rows, 30, seed=1) == drawn


def test_extract_keeps_only_our_won_decision_points():
    game = {
        "game_id": "g1", "our_color": "white", "source": "test",
        # 1. e4 e5 2. Nf3 Nc6
        "moves": ["e2e4", "e7e5", "g1f3", "b8c6"],
    }
    evals = {"g1": [
        {"cp": 900, "mate": None, "best": "e2e4"},     # ply 0, ours, crushing
        {"cp": 800, "mate": None, "best": "e7e5"},     # ply 1, opponent's move
        {"cp": 100, "mate": None, "best": "g1f3"},     # ply 2, ours, not winning
        {"cp": 700, "mate": None, "best": "b8c6"},     # ply 3, opponent's move
    ]}
    rows = conversion_corpus.extract_rows([game], evals)
    assert [r["ply"] for r in rows] == [0]
    assert rows[0]["stratum"] == "crushing"
    assert rows[0]["fen"] == chess.Board().fen()
    assert rows[0]["played"] == "e2e4"


def test_extract_dedupes_and_strata_match_the_audit_thresholds():
    game = {"game_id": "g", "our_color": "white", "source": "t",
            "moves": ["e2e4", "e7e5", "d1h5", "b8c6"]}
    evals = {"g": [{"cp": 350, "mate": None}, {}, {"cp": MATE - 4, "mate": 4}, {}]}
    rows = conversion_corpus.extract_rows([game, game], evals)  # same game twice
    assert [r["stratum"] for r in rows] == ["winning", "mate"]  # deduped by FEN
    assert conversion_corpus.WINNING_CP == 300
    assert conversion_corpus._stratum({"cp": 299, "mate": None}) is None


def test_archive_games_carry_every_key_the_audit_reads(tmp_path):
    """Bench archives feed the audit's blunder-by-eval-bucket pass too, so the
    reshaped games must satisfy game_facts -- not just this module's extractor."""
    from chess_trainer import lichess_audit

    archive = tmp_path / "widebench_argmax_test_ck.greedy.json.games.archive.jsonl"
    archive.write_text("\n".join([
        json.dumps({"ckpt": "tinker://test"}),
        json.dumps({"result": "win", "plies": 4, "forfeit_ply": None,
                    "moves": ["e2e4", "e7e5", "d1h5", "b8c6"],
                    "model_is_white": True, "game_index": 0}),
    ]))
    games = conversion_corpus.games_from_archives(str(archive))
    assert len(games) == 1
    evals = [{"cp": 900, "mate": None, "best": "e2e4"}] * 5
    facts = lichess_audit.game_facts(games[0], evals)
    assert facts["reached_winning"] and facts["outcome"] == "win"
    # A bench game has no rating, so it can never distort performance_rating.
    assert lichess_audit.performance_rating([facts])["games"] == 0


def test_campaign_points_the_rl_loop_at_the_won_position_corpus():
    """The launcher must SET the corpus env, not merely load the corpus itself.

    The first attempt at this lane trained with the conversion reward but with
    ``RL_CONVERSION_POSITIONS`` unset, so ``rl_env.sample_positions`` fell back
    to the ordinary pool and the reward (which only fires from +300) barely
    registered.  Run it in a subprocess: importing the launcher mutates env.
    """
    import subprocess
    import sys

    trainer_root = os.path.dirname(os.path.dirname(
        os.path.abspath(conversion_corpus.__file__)))
    code = (
        "import chess_trainer.conversion_rl_run as run\n"
        "from chess_trainer import conversion_corpus\n"
        "from chess_trainer.config import Config\n"
        "cfg = Config()\n"
        "assert cfg.rl_conversion_positions == conversion_corpus.default_path(), (\n"
        "    cfg.rl_conversion_positions, conversion_corpus.default_path())\n"
        "assert cfg.rl_conversion_reward, 'conversion reward must be on'\n"
        "assert not cfg.rl_onpolicy, 'on-policy harvest must be off'\n"
        "print('WIRED')\n"
    )
    env = {**os.environ, "PYTHONPATH": trainer_root}
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True,
                          text=True, timeout=300, env=env)
    assert "WIRED" in proc.stdout, proc.stdout + proc.stderr


def test_corpus_positions_take_priority_over_other_position_sources(tmp_path):
    """A lane that targets a distribution must not silently fall back to it."""
    path = tmp_path / "conv.jsonl"
    path.write_text("\n".join(json.dumps(r) for r in _rows()))
    cfg = dataclasses.replace(Config(), rl_conversion_positions=str(path),
                              rl_onpolicy=True)  # on-policy must NOT win
    positions = rl_env.sample_positions(cfg, n=6, seed=0)
    assert len(positions) == 6
    fens = {p.board.fen() for p in positions}
    assert fens <= {r["fen"] for r in _rows()}
    assert all("FEN:" in p.prompt for p in positions)
