"""Tests for the raw-text vs commentary A/B campaign's decision rule (#434).

The verdict of a multi-hour campaign hangs on ``_decide``: the three
pre-registered outcomes have to come out the same way whoever reads the
numbers, including the awkward cases (primary axis won but a guard tripped,
primary axis unmeasured).
"""

from __future__ import annotations

import pytest

from chess_trainer import rawtext_run as rt


def _arms(sampled_match=(0.40, 0.40), argmax_match=(0.40, 0.40),
          completion=(0.50, 0.50)) -> dict:
    """(ctl, raw) values -> the arms_out shape the campaign builds."""
    out = {}
    for i, arm in enumerate(("ctl", "raw")):
        out[arm] = {
            "wide_bench": {
                "sampled": {"match_score": sampled_match[i],
                            "completion_rate": completion[i]},
                "greedy": {"match_score": 0.3, "completion_rate": 0.2},
            },
            "wide_bench_argmax": {
                "greedy": {"match_score": argmax_match[i],
                           "completion_rate": 0.9},
            },
        }
    return out


THR = rt._noise_threshold(50)


def test_noise_threshold_is_the_difference_se():
    # Task #500: arm and control are benched in INDEPENDENT games, so the
    # band is the SE of the difference -- sqrt(2) wider than the old one-arm
    # band (0.141 at 50 games), which over-called BEAT/LOSE.
    assert rt._noise_threshold(50) == pytest.approx(0.2, abs=1e-9)
    assert rt._noise_threshold(100) < rt._noise_threshold(50)


def test_beat_requires_primary_gain_beyond_noise():
    arms = _arms(sampled_match=(0.40, 0.65))
    outcome, notes = rt._decide(arms, THR)
    assert outcome == "BEAT"
    assert any("primary" in n for n in notes)


def test_primary_gain_inside_noise_is_a_match():
    arms = _arms(sampled_match=(0.40, 0.48))
    assert rt._decide(arms, THR)[0] == "MATCH"


def test_a_one_arm_band_win_is_now_inside_noise():
    # A +0.16 gap cleared the old 0.141 band; two independent 50-game arms
    # cannot support that call and it must come out MATCH.
    arms = _arms(sampled_match=(0.40, 0.56))
    assert rt._decide(arms, THR)[0] == "MATCH"


def test_primary_loss_beyond_noise_is_a_lose():
    arms = _arms(sampled_match=(0.65, 0.40))
    assert rt._decide(arms, THR)[0] == "LOSE"


def test_guard_trip_without_primary_win_is_a_lose():
    """Shipped-policy (argmax) regression counts even when sampled match ties."""
    arms = _arms(sampled_match=(0.40, 0.42), argmax_match=(0.65, 0.40))
    outcome, notes = rt._decide(arms, THR)
    assert outcome == "LOSE"
    assert any("argmax" in n for n in notes)


def test_survival_confound_guard_blocks_a_hollow_beat():
    """A match-score win bought by dying early is not a win."""
    arms = _arms(sampled_match=(0.40, 0.65), completion=(0.80, 0.40))
    outcome, _ = rt._decide(arms, THR)
    assert outcome == "LOSE"


def test_unmeasured_primary_never_silently_decides():
    arms = _arms()
    arms["raw"]["wide_bench"]["sampled"]["match_score"] = None
    outcome, notes = rt._decide(arms, THR)
    assert outcome == "MATCH"
    assert any("unmeasured" in n for n in notes)


def test_cot_rows_are_detected_by_their_prompt_suffix():
    assert rt._is_cot_row({"prompt": "FEN: ...\nReasoning:"})
    assert not rt._is_cot_row({"prompt": "FEN: ...\nMove:"})
    assert not rt._is_cot_row({"prompt": "Chess text:\n"})


def test_arms_share_one_control_and_declare_their_modes():
    kinds = {a: (kind, modes) for a, _, kind, modes in rt.ARMS}
    assert kinds["ctl"] == ("commentary_cot", "terse,cot")
    # The raw arm trains zero CoT rows: it must not advertise a CoT interface.
    assert kinds["raw"] == ("rawtext", "terse")
    assert rt.CONTROL == "ctl"
    assert rt.TERSE_ROWS + rt.COT_ROWS == rt.TOTAL
