"""Tests for the public-corpus builder's endgame-slice guarantees.

The "general + endgame" corpus is only honest if the Syzygy endgame slice
actually lands. Opening an empty tablebase directory does *not* raise -- it just
skips every position -- so without a guard the build would silently degrade to a
general-only corpus while still reporting success. These tests pin the two
hard-fail gates that prevent that.
"""

from __future__ import annotations

import os

import pytest

from chess_trainer import build_public_corpus as bpc
from chess_trainer import tablebase_pipeline as endgame
from chess_trainer.data_pipeline import Example


def _fake_endgame_example(uci: str = "a1a2") -> Example:
    # 3-man KvKP-ish snapshot; contents don't matter, only that it's a row.
    fen = "8/8/8/8/8/8/P7/K6k w - - 0 1"
    return Example(prompt="p", completion=f" {uci}", best_move=uci, fen=fen)


def test_missing_tablebases_hard_fails(tmp_path, monkeypatch):
    """An empty Syzygy dir must raise, not silently produce zero endgame rows."""
    # Don't hit the network trying to download tables.
    monkeypatch.setattr(endgame, "ensure_tablebases", lambda path=None: path)
    monkeypatch.setenv("SYZYGY_PATH", str(tmp_path / "empty_syzygy"))
    monkeypatch.setenv("ENDGAME_ONLY", "1")  # skip the (network) general stream
    out = tmp_path / "corpus.jsonl"

    with pytest.raises(RuntimeError, match="Syzygy"):
        bpc.build(out_path=str(out), num_endgame=5)


def test_zero_endgame_rows_hard_fails_and_cleans_up(tmp_path, monkeypatch):
    """Tables present but generation yields nothing => refuse + remove partial file."""
    syz = tmp_path / "syzygy"
    syz.mkdir()
    # Make _require_tablebases pass without a real download.
    (syz / "KQvK.rtbw").write_bytes(b"x")
    (syz / "KQvK.rtbz").write_bytes(b"x")
    monkeypatch.setattr(endgame, "ensure_tablebases", lambda path=None: path)
    monkeypatch.setattr(endgame, "generate_examples", lambda **kw: iter(()))
    monkeypatch.setenv("SYZYGY_PATH", str(syz))
    monkeypatch.setenv("ENDGAME_ONLY", "1")
    out = tmp_path / "corpus.jsonl"

    with pytest.raises(RuntimeError, match="generated 0"):
        bpc.build(out_path=str(out), num_endgame=5)
    assert not out.exists(), "partial general-only corpus must be removed on failure"


def test_endgame_slice_included_when_tables_present(tmp_path, monkeypatch):
    """Happy path: with tables present and rows generated, the slice is counted."""
    syz = tmp_path / "syzygy"
    syz.mkdir()
    (syz / "KQvK.rtbw").write_bytes(b"x")
    (syz / "KQvK.rtbz").write_bytes(b"x")
    monkeypatch.setattr(endgame, "ensure_tablebases", lambda path=None: path)
    monkeypatch.setattr(
        endgame,
        "generate_examples",
        lambda **kw: iter([_fake_endgame_example("a1a2"), _fake_endgame_example("a1b1")]),
    )
    monkeypatch.setenv("SYZYGY_PATH", str(syz))
    monkeypatch.setenv("ENDGAME_ONLY", "1")
    out = tmp_path / "corpus.jsonl"

    report = bpc.build(out_path=str(out), num_endgame=2)
    assert report["endgame_rows"] == 2
    assert report["general_rows"] == 0
    assert out.exists()
    assert len(out.read_text().strip().splitlines()) == 2


def test_general_only_skips_tablebase_requirement(tmp_path, monkeypatch):
    """GENERAL_ONLY must not require tablebases at all (no false hard-fail)."""
    called = {"ensure": False}

    def _boom(path=None):
        called["ensure"] = True
        return path

    monkeypatch.setattr(endgame, "ensure_tablebases", _boom)
    monkeypatch.setattr(
        bpc.general,
        "generate_examples",
        lambda **kw: iter([_fake_endgame_example("e2e4")]),
    )
    monkeypatch.setenv("GENERAL_ONLY", "1")
    monkeypatch.delenv("ENDGAME_ONLY", raising=False)
    monkeypatch.setenv("SYZYGY_PATH", str(tmp_path / "nope"))
    out = tmp_path / "corpus.jsonl"

    report = bpc.build(out_path=str(out), num_endgame=20000)
    assert report["endgame_rows"] == 0
    assert report["general_rows"] == 1
    assert called["ensure"] is False, "general-only build must not touch tablebases"
