"""Explain resample: when no first-round trace argues for the played move,
the server resamples once at a higher temperature before giving up — a
mismatched explanation defends a move that wasn't played, which is worse
than no explanation at all.

Guarantees:
1. A first-round match never triggers the retry round.
2. A first-round miss triggers exactly one retry at EXPLAIN_RETRY_TEMPERATURE,
   and a retry-round match is served with ``matchesMove: True``.
3. When both rounds miss, the fallback trace is returned flagged
   ``matchesMove: False`` and ``resampled: True`` so the UI can decline to
   show a wrong-move argument.
"""

from __future__ import annotations

import chess
import pytest

from chess_trainer.webapp import server


class _FakeSample:
    def __init__(self, text: str):
        self.text = text
        self.reasoning = None


def _trace(move: str, prose: str = "The knight on g1 develops.") -> _FakeSample:
    return _FakeSample(f" {prose}\n<move>{move}</move>")


@pytest.fixture()
def explain_env(monkeypatch):
    """Wire _explain_move up to canned samples; record draw calls."""
    calls: list[dict] = []
    rounds: list[list[_FakeSample]] = []

    def fake_draw(loaded, prompt, n_samples, *, cot, dense, temperature=None):
        calls.append({"n": n_samples, "temperature": temperature, "prompt": prompt})
        return rounds.pop(0) if rounds else []

    entry = {"id": "mix_sft-test", "modes": ["terse", "cot"], "stage": "mix_sft"}
    monkeypatch.setattr(server, "_draw_samples", fake_draw)
    monkeypatch.setattr(server.checkpoints, "get_checkpoint", lambda cid: entry)
    monkeypatch.setattr(server, "_entry_served", lambda e: True)
    monkeypatch.setattr(
        server, "_get_engine_client", lambda cid: {"id": cid, "client": None, "tokenizer": None}
    )
    return calls, rounds


HISTORY = ["e2e4"]  # explain White's 1. e4 from the start position


def test_first_round_match_skips_retry(explain_env):
    calls, rounds = explain_env
    rounds.append([_trace("e2e4")])
    out = server._explain_move(HISTORY, "mix_sft-test")
    assert out["matchesMove"] is True
    assert out["resampled"] is False
    assert len(calls) == 1 and calls[0]["temperature"] is None


def test_miss_triggers_hotter_retry_and_match_is_served(explain_env):
    calls, rounds = explain_env
    rounds.append([_trace("d2d4"), _trace("g1f3")])  # round 1: argues other moves
    rounds.append([_trace("e2e4", "e4 grabs the centre.")])  # retry: commits to e4
    out = server._explain_move(HISTORY, "mix_sft-test")
    assert out["matchesMove"] is True
    assert out["resampled"] is True
    assert "centre" in out["explanation"]
    assert len(calls) == 2
    assert calls[1]["temperature"] == server.EXPLAIN_RETRY_TEMPERATURE
    assert calls[1]["n"] == server.EXPLAIN_RETRY_SAMPLES


def test_both_rounds_miss_falls_to_steered_round(explain_env):
    calls, rounds = explain_env
    rounds.append([_trace("d2d4", "first fallback prose")])
    rounds.append([_trace("c2c4")])
    # steered round: prefilled opening, model finishes defending e4
    rounds.append([_FakeSample(" It grabs the centre.\n<move>e2e4</move>")])
    out = server._explain_move(HISTORY, "mix_sft-test")
    assert out["matchesMove"] is True
    assert out["steered"] is True
    assert out["explanation"].startswith("The best move looks like")
    assert "grabs the centre" in out["explanation"]
    assert len(calls) == 3
    assert "The best move looks like" in calls[2]["prompt"]


def test_all_rounds_miss_flags_mismatch(explain_env):
    calls, rounds = explain_env
    rounds.append([_trace("d2d4", "first fallback prose")])
    rounds.append([_trace("c2c4")])
    rounds.append([_trace("d2d4")])  # steered round still argues d4
    out = server._explain_move(HISTORY, "mix_sft-test")
    assert out["matchesMove"] is False
    assert out["resampled"] is True
    assert out["steered"] is False
    assert out["explanation"] == "first fallback prose"
    assert len(calls) == 3


def test_retry_disabled_by_zero_samples(explain_env, monkeypatch):
    monkeypatch.setattr(server, "EXPLAIN_RETRY_SAMPLES", 0)
    monkeypatch.setattr(server, "EXPLAIN_STEER_SAMPLES", 0)
    calls, rounds = explain_env
    rounds.append([_trace("d2d4")])
    out = server._explain_move(HISTORY, "mix_sft-test")
    assert out["matchesMove"] is False
    assert out["resampled"] is False
    assert len(calls) == 1
