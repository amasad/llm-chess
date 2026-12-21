"""Tests for the action-value distillation lane (harness-assisted policy class).

Covers the value prompt/target format, the win%-bucket discretization, the
ChessBench bagz record decoding, the dataset builder's validation, and the
value-argmax policy's move selection (with the network scorer stubbed out).
"""

import struct

import chess
import pytest

from chess_trainer import chess_core
from chess_trainer import value_data_pipeline as vdp


# --------------------------------------------------------------------------- #
# Buckets
# --------------------------------------------------------------------------- #
def test_bucket_roundtrip_covers_range():
    for b in range(chess_core.VALUE_BUCKETS):
        p = chess_core.bucket_to_win_prob(b)
        assert chess_core.win_prob_to_bucket(p) == b


def test_bucket_edges_clamped():
    assert chess_core.win_prob_to_bucket(-0.5) == 0
    assert chess_core.win_prob_to_bucket(0.0) == 0
    assert chess_core.win_prob_to_bucket(1.0) == chess_core.VALUE_BUCKETS - 1
    assert chess_core.win_prob_to_bucket(1.5) == chess_core.VALUE_BUCKETS - 1


def test_letter_mapping_is_monotonic():
    letters = [chess_core.bucket_letter(b) for b in range(chess_core.VALUE_BUCKETS)]
    assert letters == sorted(letters)  # A..Z ordering == value ordering
    assert chess_core.letter_to_bucket("A") == 0
    assert chess_core.letter_to_bucket("Z") == chess_core.VALUE_BUCKETS - 1
    assert chess_core.letter_to_bucket("?") is None
    assert chess_core.letter_to_bucket("") is None


def test_parse_value_bucket_tolerates_noise():
    assert chess_core.parse_value_bucket("  q\n") == chess_core.letter_to_bucket("Q")
    assert chess_core.parse_value_bucket("nonsense") is None or isinstance(
        chess_core.parse_value_bucket("nonsense"), int
    )
    assert chess_core.parse_value_bucket("") is None


def test_centipawns_to_win_prob_monotonic_and_bounded():
    assert chess_core.centipawns_to_win_prob(0) == pytest.approx(0.5)
    assert chess_core.centipawns_to_win_prob(300) > 0.7
    assert chess_core.centipawns_to_win_prob(-300) < 0.3
    assert 0.0 < chess_core.centipawns_to_win_prob(-100000) < 0.01
    assert 0.99 < chess_core.centipawns_to_win_prob(100000) < 1.0


# --------------------------------------------------------------------------- #
# Prompt / target format
# --------------------------------------------------------------------------- #
def test_value_prompt_from_board_and_fen_agree():
    board = chess.Board()
    move = chess.Move.from_uci("e2e4")
    a = chess_core.render_value_prompt(board, move)
    b = chess_core.render_value_prompt(board.fen(), "e2e4")
    assert a == b
    assert board.fen() in a
    assert "e2e4" in a
    assert "white" in a


def test_value_completion_is_single_letter():
    c = chess_core.render_value_completion(0.73)
    assert len(c) == 1 and c in chess_core.VALUE_BUCKET_LETTERS
    assert chess_core.parse_value_bucket(c) == chess_core.win_prob_to_bucket(0.73)


# --------------------------------------------------------------------------- #
# ChessBench bagz decoding
# --------------------------------------------------------------------------- #
def _encode_record(fen: str, move: str, wp: float) -> bytes:
    def varint(n: int) -> bytes:
        out = b""
        while True:
            b = n & 0x7F
            n >>= 7
            out += bytes([b | (0x80 if n else 0)])
            if not n:
                return out

    fb, mb = fen.encode(), move.encode()
    return varint(len(fb)) + fb + varint(len(mb)) + mb + struct.pack(">d", wp)


def test_stream_chessbench_records_decodes_local_file(tmp_path):
    rows = [
        (chess.Board().fen(), "e2e4", 0.52),
        (chess.Board().fen(), "d2d4", 0.51),
    ]
    blob = b"".join(_encode_record(*r) for r in rows)
    # Simulate the tail index region: sequential decode must stop cleanly.
    blob += struct.pack("<Q", 12345)
    path = tmp_path / "shard.bag"
    path.write_bytes(blob)
    out = list(vdp.stream_chessbench_records(str(path)))
    assert [(f, m) for f, m, _ in out[:2]] == [(r[0], r[1]) for r in rows]
    for (_, _, wp), r in zip(out, rows):
        assert wp == pytest.approx(r[2])


def test_chessbench_examples_spot_check_catches_garbage(tmp_path):
    # An illegal move for the position must fail the spot check (row 1 is checked).
    blob = _encode_record(chess.Board().fen(), "e2e5", 0.5)
    path = tmp_path / "bad.bag"
    path.write_bytes(blob)
    with pytest.raises(RuntimeError, match="spot-check"):
        list(vdp._chessbench_examples(str(path), set(), validate_every=1))


def test_chessbench_examples_dedupe_and_format(tmp_path):
    fen = chess.Board().fen()
    blob = _encode_record(fen, "e2e4", 0.9) + _encode_record(fen, "e2e4", 0.9)
    path = tmp_path / "dupe.bag"
    path.write_bytes(blob)
    out = list(vdp._chessbench_examples(str(path), set()))
    assert len(out) == 1
    ex = out[0]
    assert ex.fen == fen and ex.best_move == "e2e4"
    assert ex.completion == chess_core.render_value_completion(0.9)
    assert ex.prompt == chess_core.render_value_prompt(fen, "e2e4")


def test_build_removes_mostly_empty_dataset(tmp_path, monkeypatch):
    out = tmp_path / "value.jsonl"

    def boom(**kwargs):
        yield from ()
        raise RuntimeError("stream died")

    def gen(**kwargs):
        raise RuntimeError("stream died")

    monkeypatch.setattr(vdp, "generate_examples", gen)
    with pytest.raises(RuntimeError):
        vdp.build(str(out), max_examples=100)
    assert not out.exists()


# --------------------------------------------------------------------------- #
# Value-argmax policy (harness-assisted)
# --------------------------------------------------------------------------- #
def test_value_argmax_policy_plays_highest_scored_move(monkeypatch):
    from chess_trainer import provider_io
    from chess_trainer.config import Config
    from chess_trainer.evaluate import value_argmax_policy

    board = chess.Board()
    moves = list(board.legal_moves)
    target = moves[7].uci()

    def fake_scores(client, prompts, *, system_prompt):
        assert system_prompt == chess_core.VALUE_SYSTEM_PROMPT
        return [0.9 if f"(UCI): {target}\n" in p else 0.2 for p in prompts]

    monkeypatch.setattr(provider_io, "batch_score_value_prompts", fake_scores)
    policy = value_argmax_policy(object(), Config())
    pm = policy(board)
    assert pm.move.uci() == target
    assert pm.from_model and not pm.forfeit
    assert pm.move in board.legal_moves  # legal by construction


def test_value_argmax_policy_never_forfeits_when_unscored(monkeypatch):
    from chess_trainer import provider_io
    from chess_trainer.config import Config
    from chess_trainer.evaluate import value_argmax_policy

    monkeypatch.setattr(
        provider_io,
        "batch_score_value_prompts",
        lambda client, prompts, *, system_prompt: [None] * len(prompts),
    )
    board = chess.Board()
    policy = value_argmax_policy(object(), Config())
    pm = policy(board)
    assert pm.move is not None and not pm.forfeit
    assert not pm.from_model  # honest: the harness picked, not the model
    assert pm.move in board.legal_moves


# --------------------------------------------------------------------------- #
# Cache keys
# --------------------------------------------------------------------------- #
def test_cache_key_depends_on_source_and_buckets():
    a = vdp._cache_key("https://example.com/shard-0.bag")
    b = vdp._cache_key("https://example.com/shard-1.bag")
    assert a != b
    assert f"k{chess_core.VALUE_BUCKETS}" in a
