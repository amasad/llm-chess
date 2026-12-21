"""R1-Zero v2 must never repeat optimizer steps after evaluation is interrupted."""

from __future__ import annotations

import pytest

from chess_trainer import frozen_eval


def test_pending_chunk_selects_evaluation_only_resume():
    pending = {
        "chunk": 2,
        "steps_total": 16,
        "ckpt": "river://session/sampler_weights/r1z2-chunk2",
        "pack": {"greedy_legal_rate": 0.64},
    }

    assert frozen_eval.pending_chunk_for(
        {"steps_done": 16, "pending_chunk": pending}, 2
    ) is pending


@pytest.mark.parametrize(
    "pending",
    [
        {"chunk": 3, "steps_total": 16, "ckpt": "river://wrong"},
        {"chunk": 2, "steps_total": 16},
        {"chunk": 2, "ckpt": "river://missing-steps"},
    ],
)
def test_invalid_pending_chunk_fails_closed(pending):
    with pytest.raises(RuntimeError):
        frozen_eval.pending_chunk_for({"pending_chunk": pending}, 2)


def test_no_pending_chunk_uses_normal_training_path():
    assert frozen_eval.pending_chunk_for({"steps_done": 8}, 2) is None