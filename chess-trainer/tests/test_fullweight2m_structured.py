from __future__ import annotations

import json
from pathlib import Path

import pytest

import chess_trainer.fullweight2m_structured as s


def _row(fen: str, move: str = "e2e3") -> dict:
    return {
        "fen": fen,
        "prompt": "Reasoning:",
        "completion": f" A legal plan.\\n<move>{move}</move>",
    }


def test_counter_only_duplicates_have_one_canonical_identity():
    a = _row("8/8/8/8/8/8/4P3/4K2k w - - 0 1")
    b = _row("8/8/8/8/8/8/4P3/4K2k w - - 52 98")
    assert s._validate_row(a, source_key="x", line_number=1) == \
        s._validate_row(b, source_key="x", line_number=2)


def test_illegal_tagged_move_fails():
    row = _row(
        "8/8/8/8/8/8/4P3/4K2k w - - 0 1",
        move="e2e5",
    )
    with pytest.raises(SystemExit, match="illegal"):
        s._validate_row(row, source_key="x", line_number=1)


def test_materialize_deduplicates_and_backfills(tmp_path, monkeypatch):
    monkeypatch.setattr(s, "ROWS", 2)
    primary = tmp_path / "primary.jsonl"
    fallback = tmp_path / "fallback.jsonl"
    rows = {
        s.PRIMARY_KEY: [
            _row("8/8/8/8/8/8/4P3/4K2k w - - 0 1"),
            _row("8/8/8/8/8/8/4P3/4K2k w - - 40 80"),
        ],
        s.BACKFILL_KEY: [
            _row("8/8/8/8/8/8/3P4/4K2k w - - 0 1", "d2d3"),
        ],
    }
    paths = {s.PRIMARY_KEY: primary, s.BACKFILL_KEY: fallback}
    for key, path in paths.items():
        with path.open("w") as f:
            for row in rows[key]:
                f.write(json.dumps(row) + "\n")

    monkeypatch.setattr(
        s, "_pull_source",
        lambda cache_dir, key: (
            str(paths[key]), {"rows": len(rows[key])}))
    pushed = {}

    def fake_push(key, body, meta, **kwargs):
        pushed.update(key=key, body=body, meta=meta, kwargs=kwargs)
        return True

    monkeypatch.setattr(s.dataset_registry, "push", fake_push)
    output = tmp_path / "sealed.jsonl"
    report = s.materialize(
        str(output),
        pack={"positions_sha256": "a" * 64, "holdout": {}},
        cache_dir=str(tmp_path / "cache"),
    )

    assert report["rows"] == 2
    assert report["unique_positions"] == 2
    assert [x["selected_rows"] for x in report["sources"]] == [1, 1]
    assert report["removed"]["duplicate_position"] == 1
    assert pushed["kwargs"]["rows"] == 2
    assert len(output.read_text().splitlines()) == 2