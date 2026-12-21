"""Offline unit tests for Task577 analysis primitives."""
from __future__ import annotations

import chess
import pytest

from chess_trainer.cross_model_analysis import (
    AnalysisError, cluster_bootstrap, fit_selector, guarded_argmax, metrics,
)


def _row(split="discovery", sid="one", source="game-one"):
    board = chess.Board()
    actions = ["e2e4", "d2d4"]
    return {
        "position": {"sample_id": sid, "population": "representative", "split": split,
                     "board": board, "legal_actions": actions,
                     "source_game_fingerprint": source},
        "incumbent": {"scores": [2.0, 1.0]},
        "fullweight": {"scores": [1.0, 2.0]},
    }


def test_metric_math_oracle_random_and_transitions():
    row = _row()
    # e4 is optimal, so incumbent loss=0, candidate loss=100.
    labels = {"one": {"e2e4": 30, "d2d4": -70}}
    result = metrics([row], labels)
    assert result["incumbent"]["mean_cp_loss"] == 0
    assert result["candidate"]["mean_cp_loss"] == 100
    assert result["oracle_best_of_two"]["mean_cp_loss"] == 0
    assert result["random_legal_control_expected_loss_cp"] == 50
    assert result["candidate_vs_incumbent"] == {"rescue": 0, "harm": 1, "tie": 0}


def test_selector_standardization_is_discovery_only_and_artifact_is_frozen():
    discovery = [_row("discovery", "a"), _row("discovery", "b")]
    confirmation = _row("confirmation", "c")
    labels = {sid: {"e2e4": 10, "d2d4": 0} for sid in ("a", "b", "c")}
    first = fit_selector(discovery, labels)
    second = fit_selector(discovery + [confirmation], labels)
    assert first["mean"] == second["mean"]  # confirmation cannot enter fitting
    assert first["sha256"] == fit_selector(discovery, labels)["sha256"]


def test_cluster_bootstrap_never_falls_back_to_rows():
    row = _row()
    del row["position"]["source_game_fingerprint"]
    artifact = fit_selector([_row()], {"one": {"e2e4": 1, "d2d4": 0}})
    with pytest.raises(AnalysisError, match="refusing row bootstrap"):
        cluster_bootstrap([row], {"one": {"e2e4": 1, "d2d4": 0}}, artifact, 2)


def test_guarded_argmax_is_stable_without_guard():
    board = chess.Board()
    assert guarded_argmax(board, ["e2e4", "d2d4"], [1.0, 1.0]) == "e2e4"