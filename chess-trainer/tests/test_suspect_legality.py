"""Evals must sanity-check their own outputs.

The thinking-token budget bug produced an eval that completed "successfully"
with 12.5% legality; only a human noticed. These tests lock the plausibility
floor: any legality signal far below what a trained checkpoint plausibly
produces gets flagged as suspect in the bench jsonl / eval results instead
of being reported as a clean number.
"""

import json
import os

import pytest

from chess_trainer import run_status


# ---------------------------------------------------------------------------
# legality_suspect: the floor itself
# ---------------------------------------------------------------------------
def test_below_floor_is_suspect():
    reason = run_status.legality_suspect(0.125)
    assert reason is not None
    assert "12.50%" in reason
    assert "30%" in reason


def test_at_or_above_floor_is_clean():
    assert run_status.legality_suspect(0.30) is None
    assert run_status.legality_suspect(0.85) is None


def test_nan_and_non_numeric_are_not_flagged():
    assert run_status.legality_suspect(float("nan")) is None
    assert run_status.legality_suspect(None) is None
    assert run_status.legality_suspect("0.1") is None


def test_floor_env_override(monkeypatch):
    monkeypatch.setenv("SUSPECT_LEGALITY_FLOOR", "0.5")
    assert run_status.legality_suspect(0.4) is not None
    assert run_status.legality_suspect(0.6) is None


def test_malformed_floor_env_names_the_variable(monkeypatch):
    monkeypatch.setenv("SUSPECT_LEGALITY_FLOOR", "lots")
    with pytest.raises(ValueError, match="SUSPECT_LEGALITY_FLOOR"):
        run_status.legality_floor()


def test_explicit_floor_argument_wins(monkeypatch):
    monkeypatch.setenv("SUSPECT_LEGALITY_FLOOR", "0.9")
    assert run_status.legality_suspect(0.5, floor=0.3) is None


# ---------------------------------------------------------------------------
# annotate_suspect: row annotation
# ---------------------------------------------------------------------------
def test_annotate_top_level_legal_rate():
    row = {"step": 10, "legal_rate": 0.125}
    run_status.annotate_suspect(row)
    assert row["suspect"] is True
    assert "12.50%" in row["suspect_reason"]


def test_annotate_nested_legal_rate_names_the_policy():
    row = {"step": 10, "greedy": {"legal_rate": 0.05, "completion_rate": 0.0}}
    run_status.annotate_suspect(row)
    assert row["suspect"] is True
    assert row["suspect_reason"].startswith("greedy:")


def test_completion_rate_alone_is_never_flagged():
    # Greedy completion of 0% is a real observed result on trained
    # checkpoints; only per-move legal_rate signals may trip the floor.
    row = {"step": 10, "greedy": {"completion_rate": 0.0, "match_score": 0.0}}
    run_status.annotate_suspect(row)
    assert "suspect" not in row


def test_clean_row_is_untouched():
    row = {"step": 10, "legal_rate": 0.8, "sampled": {"legal_rate": 0.9}}
    run_status.annotate_suspect(row)
    assert "suspect" not in row


def test_explicit_suspect_key_is_preserved():
    row = {"step": 10, "legal_rate": 0.01, "suspect": False}
    run_status.annotate_suspect(row)
    assert row["suspect"] is False
    assert "suspect_reason" not in row


# ---------------------------------------------------------------------------
# append_bench: the jsonl choke point flags automatically
# ---------------------------------------------------------------------------
def test_append_bench_flags_suspect_rows(tmp_path):
    d = str(tmp_path)
    run_status.append_bench("floor-test", {"step": 5, "legal_rate": 0.1}, dir=d)
    run_status.append_bench("floor-test", {"step": 10, "legal_rate": 0.8}, dir=d)
    rows = run_status.load_bench("floor-test", dir=d)
    assert rows[0]["suspect"] is True
    assert "plausibility floor" in rows[0]["suspect_reason"]
    assert "suspect" not in rows[1]


def test_record_bench_snapshots_annotated_row(tmp_path):
    d = str(tmp_path)
    rs = run_status.RunStatus("floor-doc", "test", dir=d)
    rs.update(step=1)
    row = rs.record_bench(1, greedy={"legal_rate": 0.05, "completion_rate": 0.0})
    assert row["suspect"] is True
    doc = json.loads(open(os.path.join(d, "floor-doc.json")).read())
    assert doc["last_bench"]["suspect"] is True
