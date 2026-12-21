"""Unit tests for the mass-covering rehearsal anchor and boundary gating.

Offline (no Tinker): the rehearsal loss wiring is verified through datum
construction with a stub tokenizer, the corpus selection through the injectable
reward path with real (shallow) Stockfish, and the gating through the pure
`is_solved_group` predicate.
"""

from __future__ import annotations

import json

import chess
import pytest

from chess_trainer import rehearsal, rl_env, rl_train, chess_core
from chess_trainer import stockfish_engine as sf
from chess_trainer.config import Config


class _StubTok:
    """Character-level tokenizer, matching tinker_io's own offline self-test."""

    def encode(self, text, add_special_tokens=False):
        return [ord(c) for c in text]

    def decode(self, ids):
        return "".join(chr(i) for i in ids)


def _cfg(**kw) -> Config:
    cfg = Config()
    cfg.teacher_depth = 6
    cfg.rl_reward_depth = 6
    for k, v in kw.items():
        setattr(cfg, k, v)
    return cfg


def _pos(board: chess.Board) -> rl_env.RLPosition:
    return rl_env.RLPosition(board=board, prompt=chess_core.render_prompt(board, False))


# --------------------------------------------------------------------------- #
# Defaults: everything off == current behavior
# --------------------------------------------------------------------------- #
def test_anchor_and_gate_are_off_by_default():
    cfg = Config()
    assert cfg.rl_rehearsal_weight == 0.0
    assert cfg.rl_boundary_gate is False


# --------------------------------------------------------------------------- #
# Loss-term wiring: weighted SFT datums
# --------------------------------------------------------------------------- #
def test_rehearsal_datum_scales_completion_weights():
    pairs = [{"prompt": "ABC", "completion": "XY"}]
    [datum] = rehearsal.build_rehearsal_datums(_StubTok(), pairs, weight=0.2)
    w = datum.loss_fn_inputs["weights"].to_numpy().tolist()
    # 0 on the prompt region, the rehearsal weight on every completion token.
    assert w == [0.0, 0.0, pytest.approx(0.2), pytest.approx(0.2)]
    tt = [int(t) for t in datum.loss_fn_inputs["target_tokens"].to_numpy().tolist()]
    assert [chr(t) for t in tt] == ["B", "C", "X", "Y"]
    assert datum.model_input.length == len(w)


def test_weight_one_matches_plain_sft_datum():
    from chess_trainer.tinker_io import build_sft_datum

    tok = _StubTok()
    a = build_sft_datum(tok, "ABC", "XY")
    b = build_sft_datum(tok, "ABC", "XY", weight=1.0)
    assert (
        a.loss_fn_inputs["weights"].to_numpy().tolist()
        == b.loss_fn_inputs["weights"].to_numpy().tolist()
        == [0.0, 0.0, 1.0, 1.0]
    )


def test_rehearsal_slice_round_robins_deterministically():
    pairs = list(range(5))
    assert rehearsal.rehearsal_slice(pairs, step=0, batch=2) == [0, 1]
    assert rehearsal.rehearsal_slice(pairs, step=1, batch=2) == [2, 3]
    # Wrap-around, still deterministic.
    assert rehearsal.rehearsal_slice(pairs, step=2, batch=2) == [4, 0]
    # Same step twice -> same slice (resume replays the schedule).
    assert rehearsal.rehearsal_slice(pairs, step=2, batch=2) == [4, 0]
    # Batch larger than the corpus caps at corpus size.
    assert rehearsal.rehearsal_slice(pairs, step=0, batch=99) == [0, 1, 2, 3, 4]
    assert rehearsal.rehearsal_slice([], step=0, batch=4) == []


# --------------------------------------------------------------------------- #
# Corpus selection: keep only what the reference handles well (DPH-RL split)
# --------------------------------------------------------------------------- #
def test_select_pairs_keeps_legal_low_cploss_drops_the_rest(engine):
    cfg = _cfg(rl_rehearsal_max_cp_loss=40)
    board = chess.Board()
    positions = [_pos(board), _pos(board), _pos(board)]
    texts = ["e2e4", "banana", "g2g4"]  # good, illegal, a known blunder
    with sf.EnginePool(size=2) as pool:
        graded = rl_env.score_batch(
            pool, [(p.board, [t]) for p, t in zip(positions, texts)], cfg
        )
    rewards = [g[0] for g in graded]
    kept = rehearsal.select_pairs(positions, texts, rewards, cfg)
    moves = [p["move"] for p in kept]
    assert "e2e4" in moves
    assert all(m != "banana" for m in moves)
    assert "g2g4" not in moves  # cp-loss well above the 40cp margin
    for p in kept:
        assert p["prompt"] and p["completion"] and p["fen"]


def test_select_pairs_rejects_misaligned_inputs():
    with pytest.raises(ValueError):
        rehearsal.select_pairs([_pos(chess.Board())], [], [], Config())


def test_min_keep_reward_matches_reward_squash():
    cfg = _cfg(rl_rehearsal_max_cp_loss=0)
    # Zero margin: only a perfect move (reward 1.0 = 2*winprob(0)) survives.
    assert rehearsal.min_keep_reward(cfg) == pytest.approx(1.0)
    cfg40 = _cfg(rl_rehearsal_max_cp_loss=40)
    assert 0.8 < rehearsal.min_keep_reward(cfg40) < 1.0


# --------------------------------------------------------------------------- #
# Corpus I/O: deterministic cache identity, loud failures
# --------------------------------------------------------------------------- #
def test_corpus_key_and_path_are_deterministic(tmp_path):
    cfg = _cfg(rl_rehearsal_source="scale2m", rl_rehearsal_size=1000,
               rl_rehearsal_max_cp_loss=40, rl_rehearsal_path="")
    assert rehearsal.corpus_key(cfg) == "rehearsal_scale2m_n1000_cp40"
    assert rehearsal.corpus_path(cfg).endswith("rehearsal_scale2m_n1000_cp40.jsonl")
    cfg.rl_rehearsal_path = str(tmp_path / "override.jsonl")
    assert rehearsal.corpus_path(cfg) == str(tmp_path / "override.jsonl")


def test_load_corpus_round_trip_and_loud_failures(tmp_path):
    path = str(tmp_path / "corpus.jsonl")
    with pytest.raises(FileNotFoundError):
        rehearsal.load_corpus(path)
    pairs = [{"prompt": "P1", "completion": "C1"}, {"prompt": "P2", "completion": "C2"}]
    with open(path, "w") as f:
        for p in pairs:
            f.write(json.dumps(p) + "\n")
    assert rehearsal.load_corpus(path) == pairs
    empty = str(tmp_path / "empty.jsonl")
    open(empty, "w").close()
    with pytest.raises(ValueError):
        rehearsal.load_corpus(empty)


def test_build_corpus_with_fake_sampler_fills_and_filters():
    # The reference plays the first legal move everywhere -- always legal, and in
    # quiet positions usually low-cp-loss enough to keep some pairs.
    cfg = _cfg(rl_rehearsal_size=4, rl_rehearsal_max_cp_loss=400,
               rl_prefix_min_plies=0, rl_prefix_max_plies=8,
               rl_positions_per_game=2, rl_rollout_concurrency=2, rl_score_workers=2)

    def sampler(prompts):
        out = []
        for p in prompts:
            board = rl_env._board_from_prompt(p)
            out.append(next(iter(board.legal_moves)).uci())
        return out

    pairs = rehearsal.build_corpus(cfg, move_sampler=sampler, seed=1)
    assert 0 < len(pairs) <= 4
    for p in pairs:
        board = chess.Board(p["fen"])
        assert chess.Move.from_uci(p["move"]) in board.legal_moves


def test_build_corpus_pipelined_matches_serial(monkeypatch):
    # The prefetch pipeline must not change corpus content: waves are consumed
    # in seed order, so prefetch=3 yields byte-identical pairs to prefetch=1.
    # Position generation is pinned to a seed-deterministic fake (the real one
    # plays a skill-limited Stockfish opponent, which is not reproducible even
    # serially); grading runs the real parallel Stockfish path.
    openings = ["e2e4", "d2d4", "c2c4", "g1f3", "b2b3", "g2g3", "e2e3", "d2d3"]

    def fake_positions(sampling_client, tokenizer, engine, config, n, seed=0, move_sampler=None):
        board = chess.Board()
        board.push_uci(openings[seed % len(openings)])
        return [_pos(board), _pos(board)]

    monkeypatch.setattr(rl_env, "generate_onpolicy_positions", fake_positions)

    def sampler(prompts):
        out = []
        for p in prompts:
            board = rl_env._board_from_prompt(p)
            out.append(sorted(m.uci() for m in board.legal_moves)[0])
        return out

    def cfg(prefetch):
        return _cfg(rl_rehearsal_size=6, rl_rehearsal_max_cp_loss=400,
                    rl_score_workers=2, rl_rehearsal_prefetch=prefetch)

    serial = rehearsal.build_corpus(cfg(1), move_sampler=sampler, seed=7)
    piped = rehearsal.build_corpus(cfg(3), move_sampler=sampler, seed=7)
    assert serial == piped
    assert len(serial) == 6
    # Waves consumed in seed order: pair FENs follow the seeded opening sequence.
    fens = [p["fen"] for p in serial]
    assert fens == sorted(fens, key=lambda f: fens.index(f))  # stable wave grouping
    first_board = chess.Board()
    first_board.push_uci(openings[7 % len(openings)])
    assert fens[0] == first_board.fen()


# --------------------------------------------------------------------------- #
# Boundary gating
# --------------------------------------------------------------------------- #
def test_solved_group_is_gated():
    # 8/8 near-best candidates: solved, drop.
    assert rl_train.is_solved_group([0.95] * 8, 0.9, 0.9)
    # 7/8 >= 0.9 with threshold 0.9 -> 87.5% < 90%: keep training.
    assert not rl_train.is_solved_group([0.95] * 7 + [0.2], 0.9, 0.9)
    # Any illegal candidate (-1.0) keeps the group on the frontier.
    assert not rl_train.is_solved_group([0.95] * 7 + [-1.0], 0.9, 0.9)
    # Empty group: nothing to gate.
    assert not rl_train.is_solved_group([], 0.9, 0.9)


def test_gate_threshold_edges():
    # Exactly at the fraction counts as solved (>=).
    assert rl_train.is_solved_group([0.9, 0.9, 0.9, 0.1], 0.9, 0.75)
    # Reward exactly at solved_reward counts (>=).
    assert rl_train.is_solved_group([0.9], 0.9, 1.0)
    assert not rl_train.is_solved_group([0.8999], 0.9, 1.0)
