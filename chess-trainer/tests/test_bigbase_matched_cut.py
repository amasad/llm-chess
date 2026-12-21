"""Matched-step auto-fallback for the bigger-base pilot (task #425).

The two arms train against different provider pools, and Tinker contention is
per-base-model, so "wait until both finish the 2M-row pass" has no bounded
completion time. Past a wall-clock deadline the campaign grades both arms at
the highest step BOTH reached. These tests pin the part that decides *which*
checkpoints get graded -- the fairness of the whole pilot rests on it pairing
equal-step checkpoints and refusing to pair unequal ones.
"""
from __future__ import annotations

import json
import os

import pytest

# Importing the driver assigns campaign env (PRODMIX_NAME etc.). Snapshot and
# restore it so this module cannot colour any other test's environment.
_ENV_BEFORE = dict(os.environ)
from chess_trainer import bigbase_run as bb  # noqa: E402

# Capture what the import derived, then put the environment back immediately
# (not in a teardown) so no other test module can inherit the campaign env,
# whatever order pytest happens to run in.
_BENCH_EVERY = int(os.environ["SFT_BENCH_EVERY"])
os.environ.clear()
os.environ.update(_ENV_BEFORE)


# --------------------------------------------------------------- deadline --
@pytest.mark.parametrize("raw", ["", "off", "none", "never", "0", "  "])
def test_deadline_disabled(monkeypatch, raw):
    monkeypatch.setenv("BIGBASE_MATCHED_DEADLINE", raw)
    assert bb._deadline() is None


def test_deadline_parses_iso_and_epoch(monkeypatch):
    monkeypatch.setenv("BIGBASE_MATCHED_DEADLINE", "2026-08-05T09:00:00Z")
    iso = bb._deadline()
    monkeypatch.setenv("BIGBASE_MATCHED_DEADLINE", str(iso))
    assert bb._deadline() == pytest.approx(iso)
    # 09:00Z on the stated day, not local time.
    from datetime import datetime, timezone
    assert datetime.fromtimestamp(iso, timezone.utc).hour == 9


# ---------------------------------------------------------- bench history --
def _write_bench(tmp_path, key, rows):
    d = tmp_path / "runs"
    d.mkdir(exist_ok=True)
    path = d / f"bigbase_{key}_sft.bench.jsonl"
    with open(path, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    return path


def test_bench_points_missing_file_is_empty(monkeypatch, tmp_path):
    monkeypatch.setattr(bb, "ART", str(tmp_path))
    assert bb._bench_points("ctl8b") == []


def test_bench_points_skips_unusable_rows(monkeypatch, tmp_path):
    monkeypatch.setattr(bb, "ART", str(tmp_path))
    path = _write_bench(tmp_path, "big", [
        {"step": 0, "sampler_path": "tinker://zero"},      # step 0: no weights
        {"step": 500},                                     # no sampler export
        {"step": 1000, "sampler_path": "tinker://a"},
    ])
    # A torn tail line (crash mid-append) must not lose the good rows above it.
    with open(path, "a") as f:
        f.write('{"step": 2000, "sampler_pa')
    assert bb._bench_points("big") == [
        {"step": 1000, "sampler_path": "tinker://a"}]


# ------------------------------------------------------------ matched cut --
def test_matched_cut_needs_both_arms(monkeypatch, tmp_path):
    monkeypatch.setattr(bb, "ART", str(tmp_path))
    _write_bench(tmp_path, "ctl8b", [{"step": 1000, "sampler_path": "c1"}])
    # The big arm has nothing yet -- there is no fair comparison to make.
    assert bb._matched_cut_points() is None


def test_matched_cut_takes_highest_common_step(monkeypatch, tmp_path):
    monkeypatch.setattr(bb, "ART", str(tmp_path))
    monkeypatch.setattr(bb, "_CUT_TOL", 500)
    _write_bench(tmp_path, "ctl8b", [
        {"step": 1000, "sampler_path": "c1"},
        {"step": 2050, "sampler_path": "c2"},
        {"step": 3100, "sampler_path": "c3"},
    ])
    _write_bench(tmp_path, "big", [
        {"step": 1010, "sampler_path": "b1"},
        {"step": 2000, "sampler_path": "b2"},
    ])
    cut = bb._matched_cut_points()
    # 3100 has no partner; the highest genuinely matched pair is ~2000.
    assert cut["step"] == 2000
    assert cut["ctl8b"]["sampler_path"] == "c2"
    assert cut["big"]["sampler_path"] == "b2"


def test_matched_cut_refuses_mismatched_pairs(monkeypatch, tmp_path):
    """The fairness guarantee: never pair checkpoints trained on different
    amounts of data just because they are the newest ones available."""
    monkeypatch.setattr(bb, "ART", str(tmp_path))
    monkeypatch.setattr(bb, "_CUT_TOL", 500)
    _write_bench(tmp_path, "ctl8b", [{"step": 11000, "sampler_path": "c"}])
    _write_bench(tmp_path, "big", [{"step": 600, "sampler_path": "b"}])
    assert bb._matched_cut_points() is None


def test_matched_cut_reports_the_lower_step_of_the_pair(monkeypatch, tmp_path):
    monkeypatch.setattr(bb, "ART", str(tmp_path))
    monkeypatch.setattr(bb, "_CUT_TOL", 500)
    _write_bench(tmp_path, "ctl8b", [{"step": 11302, "sampler_path": "c"}])
    _write_bench(tmp_path, "big", [{"step": 11000, "sampler_path": "b"}])
    cut = bb._matched_cut_points()
    # Report the conservative (lower) figure, never the flattering one.
    assert cut["step"] == 11000


def test_cut_tolerance_is_half_the_bench_interval():
    """Tolerance must be < the bench spacing, or one point could match two."""
    assert bb._CUT_TOL == _BENCH_EVERY // 2
    assert bb._CUT_TOL < _BENCH_EVERY


# ------------------------------------------------------------ grace window --
def _write_run(tmp_path, key, step, total, rate):
    import json as _json
    d = tmp_path / "runs"
    d.mkdir(exist_ok=True)
    doc = {"step": step, "total_steps": total,
           "metrics": {"examples_per_hour": rate}}
    (d / f"bigbase_{key}_sft.json").write_text(_json.dumps(doc))


def test_arm_eta_needs_a_usable_rate(monkeypatch, tmp_path):
    monkeypatch.setattr(bb, "ART", str(tmp_path))
    assert bb._arm_eta_hours("big") is None          # no run doc at all
    _write_run(tmp_path, "big", 100, 1000, 0)        # a zero rate is not an ETA
    assert bb._arm_eta_hours("big") is None
    _write_run(tmp_path, "big", 1000, 1000, 5000)    # already finished
    assert bb._arm_eta_hours("big") == 0.0


def test_arm_eta_uses_remaining_examples(monkeypatch, tmp_path):
    monkeypatch.setattr(bb, "ART", str(tmp_path))
    _write_run(tmp_path, "big", 500, 1500, bb.pm.BATCH * 100)
    # 1000 steps left at 100 steps/hour.
    assert bb._arm_eta_hours("big") == pytest.approx(10.0)


def test_grace_waits_when_the_planned_pass_is_nearly_done(monkeypatch, tmp_path):
    """A matched cut is a fallback; do not spend it on a nearly-finished run."""
    monkeypatch.setattr(bb, "ART", str(tmp_path))
    monkeypatch.setattr(bb, "_CUT_GRACE_H", 4.0)
    _write_run(tmp_path, "ctl8b", 1500, 1500, bb.pm.BATCH * 100)   # done
    _write_run(tmp_path, "big", 1300, 1500, bb.pm.BATCH * 100)     # 2h left
    assert bb._grace_wait(now=0.0, hard_stop=10.0) == pytest.approx(2.0)


def test_grace_declines_when_the_arm_is_far_out(monkeypatch, tmp_path):
    monkeypatch.setattr(bb, "ART", str(tmp_path))
    monkeypatch.setattr(bb, "_CUT_GRACE_H", 4.0)
    _write_run(tmp_path, "ctl8b", 1500, 1500, bb.pm.BATCH * 100)
    _write_run(tmp_path, "big", 500, 1500, bb.pm.BATCH * 100)      # 10h left
    assert bb._grace_wait(now=0.0, hard_stop=10.0) is None


def test_grace_is_bounded_by_the_hard_stop(monkeypatch, tmp_path):
    """A slow arm must never postpone the verdict indefinitely."""
    monkeypatch.setattr(bb, "ART", str(tmp_path))
    monkeypatch.setattr(bb, "_CUT_GRACE_H", 4.0)
    _write_run(tmp_path, "ctl8b", 1500, 1500, bb.pm.BATCH * 100)
    _write_run(tmp_path, "big", 1400, 1500, bb.pm.BATCH * 100)     # 1h left
    # Inside the window it waits; past the hard stop it cuts regardless.
    assert bb._grace_wait(now=0.0, hard_stop=10.0) == pytest.approx(1.0)
    assert bb._grace_wait(now=10.0, hard_stop=10.0) is None


def test_grace_declines_when_no_arm_reports_progress(monkeypatch, tmp_path):
    monkeypatch.setattr(bb, "ART", str(tmp_path))
    assert bb._grace_wait(now=0.0, hard_stop=10.0) is None
