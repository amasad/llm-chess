"""Tests for campaign_resume -- the shared reboot-proof resume helpers.

The R1-Zero campaign's two reboot survival tricks (step-level resume via a
``steps_done`` sidecar counter, and greedy bench-half disk caching keyed by
checkpoint *name*) are factored here so every chunked campaign gets them.
"""

import json
import os

import pytest

from chess_trainer import campaign_resume as cr
from chess_trainer.completion_benchmark import CompletionReport


# ---------------------------------------------------------------------------
# State sidecar
# ---------------------------------------------------------------------------
def test_state_roundtrip_and_missing(tmp_path):
    p = str(tmp_path / "s.json")
    assert cr.load_state(p) == {}
    cr.save_state(p, {"chunks": [1, 2]})
    assert cr.load_state(p) == {"chunks": [1, 2]}


def test_corrupt_sidecar_degrades_to_fresh(tmp_path, capsys):
    p = str(tmp_path / "s.json")
    with open(p, "w") as f:
        f.write("{torn write")
    assert cr.load_state(p) == {}
    assert "WARNING" in capsys.readouterr().out


def test_save_state_is_atomic_no_tmp_left(tmp_path):
    p = str(tmp_path / "s.json")
    cr.save_state(p, {"a": 1})
    assert not os.path.exists(p + ".tmp")


# ---------------------------------------------------------------------------
# steps_done: monotonic, env-routed, merge-not-clobber
# ---------------------------------------------------------------------------
def test_record_steps_done_monotonic_and_merging(tmp_path, monkeypatch):
    p = str(tmp_path / "s.json")
    cr.save_state(p, {"results": ["keep me"]})
    monkeypatch.setenv(cr.STATE_FILE_ENV, p)
    cr.record_steps_done(3)
    cr.record_steps_done(2)  # never regresses
    state = cr.load_state(p)
    assert state["steps_done"] == 3
    assert state["results"] == ["keep me"]  # other keys survive


def test_record_steps_done_noop_without_sidecar(tmp_path, monkeypatch):
    monkeypatch.delenv(cr.STATE_FILE_ENV, raising=False)
    cr.record_steps_done(7)  # must not raise or write anywhere


# ---------------------------------------------------------------------------
# first_step: resume skips completed steps, never redoes the chunk
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    "steps_done,chunk_idx,chunk_steps,expected",
    [
        (0, 0, 4, 0),   # fresh
        (3, 0, 4, 3),   # mid-chunk reboot: 3 steps checkpointed
        (4, 0, 4, 4),   # chunk trained, bench pending
        (6, 1, 4, 2),   # second chunk, 2 in
        (6, 2, 4, 0),   # future chunk untouched
        (99, 0, 4, 4),  # clamped to chunk size
    ],
)
def test_first_step(steps_done, chunk_idx, chunk_steps, expected):
    assert cr.first_step(steps_done, chunk_idx, chunk_steps) == expected


# ---------------------------------------------------------------------------
# Greedy bench-half cache: keyed by trailing checkpoint NAME (session UUIDs
# and sampler suffixes change on every resume; the name does not).
# ---------------------------------------------------------------------------
def test_bench_half_keyed_by_name_not_uri(tmp_path):
    c = str(tmp_path / "b.json")
    assert cr.load_bench_half(c, "river://sess-A/sampler_weights/r1z-chunk1") is None
    cr.save_bench_half(c, "river://sess-A/sampler_weights/r1z-chunk1", {"mfp": 33})
    # A resumed session re-saves the same weights under a fresh UUID: still a hit.
    hit = cr.load_bench_half(c, "river://sess-B/sampler_weights/r1z-chunk1")
    assert hit and hit["mfp"] == 33
    # A different checkpoint name is a miss.
    assert cr.load_bench_half(c, "river://sess-B/sampler_weights/r1z-chunk2") is None


def test_bench_half_clear_consumes(tmp_path):
    c = str(tmp_path / "b.json")
    cr.save_bench_half(c, "x/name", {"m": 1})
    cr.clear_bench_half(c)
    assert not os.path.exists(c)
    cr.clear_bench_half(c)  # idempotent


def test_bench_half_corrupt_cache_is_a_miss(tmp_path):
    c = str(tmp_path / "b.json")
    with open(c, "w") as f:
        f.write("not json")
    assert cr.load_bench_half(c, "x/name") is None


def test_completion_report_roundtrip(tmp_path):
    c = str(tmp_path / "r.json")
    report = CompletionReport(
        games=20, wins=2, draws=1, losses=17, forfeits=12,
        forfeit_plies=[5, 9], game_plies=[10] * 20,
    )
    cr.save_bench_half(c, "tinker://a/weights/chess-rl-sampler-abc",
                       cr.report_to_cache(report))
    cached = cr.load_bench_half(c, "tinker://b/weights/chess-rl-sampler-abc")
    restored = cr.report_from_cache(cached)
    assert restored == report
    assert restored.completion_rate == report.completion_rate
    assert restored.as_metrics() == report.as_metrics()


def test_torn_sidecar_valid_prefix_is_recovered(tmp_path, capsys):
    p = str(tmp_path / "state.json")
    cr.save_state(p, {"steps_done": 7, "chunk": 2})
    with open(p, "a") as f:
        f.write('garbage } tail')
    state = cr.load_state(p)
    assert state == {"steps_done": 7, "chunk": 2}
    assert "trailing garbage" in capsys.readouterr().out
