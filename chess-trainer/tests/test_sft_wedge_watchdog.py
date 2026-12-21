"""A wedged Tinker training future must kill the trainer, not the run.

Observed on the phase-specialist campaign (task #441): ``forward_backward``
stopped returning at step 146 and the process sat at zero CPU with no output.
Nothing above it could tell that apart from "a step is taking a while", so the
whole campaign quietly stopped making progress. These tests pin the two halves
of the fix: the call is bounded, and the death it produces is the *resumable*
kind that campaign orchestrators restart from a checkpoint.
"""

from __future__ import annotations

import threading

import pytest

from chess_trainer import sft_train


class _Future:
    """A Tinker-ish future whose ``result()`` blocks until released."""

    def __init__(self, value=None, block: bool = False):
        self._value = value
        self._gate = threading.Event()
        if not block:
            self._gate.set()

    def result(self):
        self._gate.wait()
        return self._value

    def release(self):
        self._gate.set()


def test_a_resolved_future_passes_its_value_through(monkeypatch):
    monkeypatch.setenv("SFT_STEP_TIMEOUT", "30")
    assert sft_train._await_training_future(_Future("ok"), "forward_backward") == "ok"


def test_a_wedged_future_exits_with_the_resumable_code(monkeypatch):
    monkeypatch.setenv("SFT_STEP_TIMEOUT", "0.2")
    fut = _Future(block=True)
    codes: list[int] = []

    def _exit(code):
        codes.append(code)
        raise SystemExit(code)  # stand in for os._exit, which the test can't survive

    monkeypatch.setattr(sft_train.os, "_exit", _exit)
    try:
        with pytest.raises(SystemExit):
            sft_train._await_training_future(fut, "forward_backward (step 146)")
    finally:
        fut.release()
    assert codes == [sft_train.WEDGE_EXIT]


def test_the_watchdog_can_be_turned_off(monkeypatch):
    """0 means "wait forever" -- the pre-watchdog behaviour, kept as an escape
    hatch for anyone debugging a genuinely slow step."""
    monkeypatch.setenv("SFT_STEP_TIMEOUT", "0")
    fut = _Future("slow-but-fine")
    assert sft_train._await_training_future(fut, "optim_step") == "slow-but-fine"
