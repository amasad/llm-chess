"""Tests for the public-corpus / endgame caching layer.

Rebuilding the SFT corpus must reuse a local cache instead of re-streaming the
multi-GB public evaluations DB (or re-probing the tablebases). These tests pin
that a repeat build with the same params does no network/generation work, that a
param change (min-depth / seed) correctly rebuilds a fresh cache, and that a
larger request tops the cache up rather than starting over.
"""

from __future__ import annotations

import chess
import pytest

from chess_trainer import public_data_pipeline as general
from chess_trainer import tablebase_pipeline as endgame


# --------------------------------------------------------------------------- #
# Public general-corpus cache
# --------------------------------------------------------------------------- #
def _eval_rows(n: int, depth: int = 25) -> list[str]:
    """n distinct real positions, each with a legal best-PV move, as JSONL lines."""
    import json

    lines: list[str] = []
    board = chess.Board()
    for _ in range(n):
        legal = list(board.legal_moves)
        if not legal:
            board = chess.Board()
            legal = list(board.legal_moves)
        move = legal[0]
        row = {
            "fen": board.fen(),
            "evals": [{"depth": depth, "pvs": [{"cp": 12, "line": move.uci()}]}],
        }
        lines.append(json.dumps(row) + "\n")
        board.push(move)
    return lines


@pytest.fixture(autouse=True)
def _cache_in_tmp(tmp_path, monkeypatch):
    monkeypatch.setenv("PUBLIC_CACHE_DIR", str(tmp_path / "cache"))
    monkeypatch.setenv("ENDGAME_CACHE_DIR", str(tmp_path / "cache"))
    # Keep these tests hermetic: never touch the real object-storage bucket even
    # when one is provisioned in the environment. The object-storage backend has
    # its own dedicated tests (test_dataset_registry.py) using a fake client.
    monkeypatch.setenv("DATASET_OBJECT_STORAGE", "0")


def _counting_stream(rows: list[str], calls: dict):
    def _stream(url_or_path):
        calls["n"] = calls.get("n", 0) + 1
        yield from rows

    return _stream


def test_public_second_build_hits_cache(monkeypatch):
    rows = _eval_rows(30)
    calls: dict = {}
    monkeypatch.setattr(general, "_open_public_stream", _counting_stream(rows, calls))

    first = list(general.generate_examples(max_positions=10, min_depth=20))
    assert len(first) == 10
    assert calls["n"] == 1, "first build must stream the DB"

    second = list(general.generate_examples(max_positions=10, min_depth=20))
    assert len(second) == 10
    assert calls["n"] == 1, "second build must reuse the cache (no re-stream)"
    assert [e.fen for e in first] == [e.fen for e in second]


def test_public_min_depth_change_rebuilds(monkeypatch):
    calls: dict = {}
    monkeypatch.setattr(
        general, "_open_public_stream", _counting_stream(_eval_rows(30), calls)
    )
    list(general.generate_examples(max_positions=5, min_depth=20))
    assert calls["n"] == 1
    # A different min_depth is a different cache key -> must stream fresh.
    list(general.generate_examples(max_positions=5, min_depth=30))
    assert calls["n"] == 2


def test_public_larger_request_tops_up_cache(monkeypatch):
    calls: dict = {}
    monkeypatch.setattr(
        general, "_open_public_stream", _counting_stream(_eval_rows(30), calls)
    )
    small = list(general.generate_examples(max_positions=5, min_depth=20))
    assert len(small) == 5 and calls["n"] == 1
    big = list(general.generate_examples(max_positions=20, min_depth=20))
    assert len(big) == 20, "cache tops up to satisfy the larger request"
    assert calls["n"] == 2
    # The leading rows are the same cached rows, in order.
    assert [e.fen for e in big[:5]] == [e.fen for e in small]


def test_public_seen_fens_overlap_still_meets_count(monkeypatch):
    """Cached read that collides with seen_fens must still yield the full count."""
    rows = _eval_rows(30)
    calls: dict = {}
    monkeypatch.setattr(general, "_open_public_stream", _counting_stream(rows, calls))

    # Learn the accepted FEN order from an uncached run, then pre-seed the first 3.
    # Dedupe keys are canonical (counter-normalised) FENs -- the realistic-counter
    # resample happens after the seen_fens filter -- so learn them with the
    # transform pinned off.
    order = [
        e.fen
        for e in general.generate_examples(
            max_positions=8, use_cache=False, realistic_counters=False
        )
    ]
    seen = set(order[:3])

    out = list(
        general.generate_examples(
            max_positions=5, min_depth=20, seen_fens=seen, realistic_counters=False
        )
    )
    assert len(out) == 5, "must top up past seen collisions to reach max_positions"
    assert all(e.fen not in order[:3] for e in out), "seen FENs must be excluded"


def test_public_use_cache_false_always_streams(monkeypatch):
    calls: dict = {}
    monkeypatch.setattr(
        general, "_open_public_stream", _counting_stream(_eval_rows(30), calls)
    )
    list(general.generate_examples(max_positions=5, min_depth=20, use_cache=False))
    list(general.generate_examples(max_positions=5, min_depth=20, use_cache=False))
    assert calls["n"] == 2, "use_cache=False must never touch the cache"


# --------------------------------------------------------------------------- #
# Endgame cache
# --------------------------------------------------------------------------- #
def _fake_raw(rows: list, calls: dict):
    def _gen(*, num_positions, syzygy_path, seed, win_bias, seen_fens=None):
        calls["n"] = calls.get("n", 0) + 1
        for ex in rows[:num_positions]:
            yield ex

    return _gen


def _endgame_rows(n: int) -> list:
    from chess_trainer.data_pipeline import Example

    out = []
    board = chess.Board()
    for i in range(n):
        move = list(board.legal_moves)[0]
        out.append(
            Example(prompt=f"p{i}", completion=" x", best_move=move.uci(), fen=f"fen-{i}")
        )
        board.push(move)
        if board.is_game_over():
            board = chess.Board()
    return out


def test_endgame_second_build_reuses_cache(monkeypatch):
    calls: dict = {}
    monkeypatch.setattr(endgame, "_generate_raw", _fake_raw(_endgame_rows(20), calls))

    first = list(endgame.generate_examples(num_positions=10, seed=0))
    assert len(first) == 10 and calls["n"] == 1

    second = list(endgame.generate_examples(num_positions=10, seed=0))
    assert len(second) == 10
    assert calls["n"] == 1, "same seed/count must not regenerate"
    assert [e.fen for e in first] == [e.fen for e in second]


def test_endgame_seed_change_regenerates(monkeypatch):
    calls: dict = {}
    monkeypatch.setattr(endgame, "_generate_raw", _fake_raw(_endgame_rows(20), calls))
    list(endgame.generate_examples(num_positions=5, seed=0))
    assert calls["n"] == 1
    list(endgame.generate_examples(num_positions=5, seed=1))
    assert calls["n"] == 2, "a different seed is a different cache key"


def test_endgame_seen_fens_overlap_still_meets_count(monkeypatch):
    """Cached endgame rows that collide with seen_fens must grow to meet the count."""
    calls: dict = {}
    monkeypatch.setattr(endgame, "_generate_raw", _fake_raw(_endgame_rows(20), calls))
    seen = {"fen-0", "fen-1", "fen-2"}
    out = list(endgame.generate_examples(num_positions=5, seed=0, seen_fens=seen))
    assert len(out) == 5, "cache must grow past seen collisions to reach num_positions"
    assert [e.fen for e in out] == ["fen-3", "fen-4", "fen-5", "fen-6", "fen-7"]


def test_endgame_smaller_request_reads_subset(monkeypatch):
    calls: dict = {}
    monkeypatch.setattr(endgame, "_generate_raw", _fake_raw(_endgame_rows(20), calls))
    ten = list(endgame.generate_examples(num_positions=10, seed=0))
    assert len(ten) == 10 and calls["n"] == 1
    five = list(endgame.generate_examples(num_positions=5, seed=0))
    assert len(five) == 5
    assert calls["n"] == 1, "smaller request reads a leading slice of the cache"
    assert [e.fen for e in five] == [e.fen for e in ten[:5]]
