"""Synthetic, low-draw tests for the frozen ceiling analysis."""

import json
from pathlib import Path

import pytest

from chess_trainer.chess_native_ceiling_analysis import (
    CeilingAnalysisError,
    analyze_ceiling,
)


ROOT = Path(__file__).resolve().parents[1]
OPENINGS = json.loads(
    (ROOT / "docs/research/chess_native_reference/ceiling/openings.json").read_text()
)
RUNGS = [1700, 1900, 2000, 2100, 2300, 2500, 2700, 2900]
EDGES = [
    (1700, 1900), (1900, 2000), (2000, 2100), (2100, 2300),
    (2300, 2500), (2500, 2700), (2700, 2900), (1700, 2000),
    (1900, 2100), (2100, 2500), (2500, 2900),
]


def evidence(candidate_mode="normal", cap=False):
    cal = []
    for oi, (opening, _, family, *_rest) in enumerate(OPENINGS["calibration"]):
        for ei, (low, high) in enumerate(EDGES):
            for low_white in (False, True):
                # Lower-rated endpoint usually loses, with enough reversals and
                # draws to keep every synthetic family bootstrap identified.
                marker = (oi + ei + int(low_white)) % 8
                result = "win" if marker == 0 else "draw" if marker < 3 else "loss"
                cal.append({
                    "opening_id": opening, "family_id": family, "low": low,
                    "high": high, "low_is_white": low_white, "result": result,
                })
    cand = []
    for oi, (opening, _, family, *_rest) in enumerate(OPENINGS["candidate"]):
        for ri, rung in enumerate(RUNGS):
            for white in (False, True):
                if candidate_mode == "all_win":
                    result = "win"
                else:
                    # About 2200: dominant below, competitive at 2300, weak above.
                    marker = (oi * 3 + ri + int(white)) % 8
                    if rung <= 2100:
                        result = "loss" if marker == 0 else "draw" if marker < 3 else "win"
                    elif rung == 2300:
                        result = "win" if marker < 3 else "draw" if marker < 6 else "loss"
                    else:
                        result = "win" if marker == 0 else "draw" if marker < 3 else "loss"
                row = {
                    "opening_id": opening, "family_id": family,
                    "model_is_white": white, "rung": rung, "result": result,
                }
                if cap and oi == 0 and ri == 0 and not white:
                    row["termination"] = "ply_cap"
                cand.append(row)
    return cal, cand


def test_strong_consistent_complete_analysis_and_descriptives():
    cal, cand = evidence()
    report = analyze_ceiling(cal, cand, sealed=True, bootstrap_draws=20)
    assert report["completeness"]["complete"]
    assert report["calibration"]["rung_estimates"]["1900"] == 1900
    assert report["calibration"]["panel_supported_below_and_above_2000"]
    assert 1900 < report["candidate"]["rating"] < 2500
    assert report["candidate"]["cluster_95"] is not None
    assert report["rung_wdl_by_model_color"]["1700"]["white"]["win"] > 0
    assert report["family_scores"]


def test_saturated_candidate_has_no_finite_elo_or_pseudocount():
    cal, cand = evidence("all_win")
    report = analyze_ceiling(cal, cand, sealed=True, bootstrap_draws=5)
    assert report["status"] == "unidentified_or_saturated"
    assert report["candidate"]["rating"] is None
    assert report["candidate"]["cluster_95"] is None


def test_missing_game_is_summary_only_and_unsealed_is_refused():
    cal, cand = evidence()
    report = analyze_ceiling(cal, cand[:-1], sealed=True, bootstrap_draws=2)
    assert report["status"] == "incomplete"
    assert report["completeness"]["candidate"]["missing"] == 1
    assert report["candidate"]["rating"] is None
    with pytest.raises(CeilingAnalysisError, match="sealed"):
        analyze_ceiling(cal, cand, sealed=False, bootstrap_draws=2)


def test_cap_is_reported_without_changing_result_score():
    cal, cand = evidence(cap=True)
    report = analyze_ceiling(cal, cand, sealed=True, bootstrap_draws=3)
    assert report["inventory"]["candidate"]["caps"] == 1
    assert report["inventory"]["candidate"]["terminal"] == 511