"""Interrupted R1-Zero v2 finalization must not duplicate durable outputs."""

from __future__ import annotations

import json

from chess_trainer import checkpoints, run_status
from chess_trainer.pointer_file import append_marked_text_once


def test_registry_register_once_reuses_full_sampler_uri(monkeypatch, tmp_path):
    pointer = tmp_path / "checkpoints.json"
    monkeypatch.setattr(checkpoints, "_POINTER_FILE", str(pointer))

    one = checkpoints.register_checkpoint_once(
        "r1z2_rl", "river://session-a/sampler_weights/r1z2-chunk2"
    )
    replay = checkpoints.register_checkpoint_once(
        "r1z2_rl", "river://session-a/sampler_weights/r1z2-chunk2"
    )
    other = checkpoints.register_checkpoint_once(
        "r1z2_rl", "river://session-b/sampler_weights/r1z2-chunk2"
    )

    assert replay == one
    assert other != one
    data = json.loads(pointer.read_text())
    assert len(data["registry"]["checkpoints"]) == 2


def test_bench_record_once_uses_durable_record_key(tmp_path):
    writer = run_status.RunStatus("r1z2", "rl", dir=str(tmp_path))
    first = writer.record_bench_once(
        16,
        record_key="chunk2:exact-checkpoint",
        greedy={"completion_rate": 0.0},
        sampled={"completion_rate": 0.3},
    )
    replay = writer.record_bench_once(
        16,
        record_key="chunk2:exact-checkpoint",
        greedy={"completion_rate": 0.0},
        sampled={"completion_rate": 0.3},
    )

    assert replay == first
    assert len(run_status.load_bench("r1z2", str(tmp_path))) == 1


def test_notes_append_once_uses_durable_marker(tmp_path):
    notes = tmp_path / "campaign.md"

    append_marked_text_once(str(notes), "chunk-2-exact", "| 2 | first |\n")
    append_marked_text_once(str(notes), "chunk-2-exact", "| 2 | duplicate |\n")

    text = notes.read_text()
    assert text.count("<!-- chunk-2-exact -->") == 1
    assert "| 2 | first |" in text
    assert "duplicate" not in text