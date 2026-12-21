"""Honest cumulative training time across crash-resumes (Task: endgame-heavy SFT).

The recorded train-time metric used to reset with every process: a run that
crashed and resumed reported only the last process's wall clock (5.31h for a
~16.8h run). sft_train now persists a running `train_seconds_total` in the
durable status file, carried forward on resume. These tests exercise that
accumulation without any Tinker calls.
"""

import json

from chess_trainer.sft_train import _prior_train_seconds, _write_status, _load_status


SIG = "ds.jsonl|1000|128|128|1|0.0002"


def test_fresh_run_has_no_prior_time():
    assert _prior_train_seconds(None, SIG) == 0.0
    assert _prior_train_seconds({}, SIG) == 0.0


def test_prior_time_carried_for_same_signature():
    status = {"signature": SIG, "train_seconds_total": 1234.5}
    assert _prior_train_seconds(status, SIG) == 1234.5


def test_prior_time_ignored_for_different_run():
    status = {"signature": "other|run", "train_seconds_total": 9999.0}
    assert _prior_train_seconds(status, SIG) == 0.0


def test_prior_time_tolerates_missing_or_bad_values():
    assert _prior_train_seconds({"signature": SIG}, SIG) == 0.0
    assert _prior_train_seconds({"signature": SIG, "train_seconds_total": None}, SIG) == 0.0
    assert _prior_train_seconds({"signature": SIG, "train_seconds_total": "junk"}, SIG) == 0.0


def test_accumulation_across_simulated_resume(tmp_path):
    """Process 1 trains 100s and is reaped; process 2 resumes, trains 50s more.
    The recorded total must be 150s, not 50s."""
    status_path = str(tmp_path / "status.json")

    # Process 1: fresh run, checkpoints after 100s of training.
    prior1 = _prior_train_seconds(_load_status(status_path), SIG)
    assert prior1 == 0.0
    _write_status(
        status_path, signature=SIG, state_path="tinker://x", step=250,
        done=False, train_seconds_total=round(prior1 + 100.0, 1),
    )

    # Process 2: resumes, finishes after 50s more of training.
    prior2 = _prior_train_seconds(_load_status(status_path), SIG)
    assert prior2 == 100.0
    _write_status(
        status_path, signature=SIG, state_path="tinker://y", step=500,
        done=True, train_seconds_total=round(prior2 + 50.0, 1),
    )

    final = json.load(open(status_path))
    assert final["train_seconds_total"] == 150.0
    assert final["done"] is True
