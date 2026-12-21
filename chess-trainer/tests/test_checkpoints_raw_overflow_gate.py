"""Raw-overflow promotion gate: ``set_default`` must fail closed until benched.

The CoT blend now tops up a short commentary slice with raw prose chunks by
default (``COT_FILL=raw``, docs/research/RAWTEXT_VERDICT.md). That verdict
swapped the FULL slice at continuation scale; a structured+raw *mixture*
inside one blend has never been through a training A/B, so the first
checkpoint trained on a shortfall-triggered corpus must not silently become
the live engine. These tests pin the gate:

* A checkpoint whose recorded corpus report shows ``fill_strategy: "raw"``
  with ``raw_overflow_rows > 0`` (however deeply nested in metrics) is refused
  promotion (:class:`RawOverflowGateError`) unless
  ``metrics.raw_overflow_bench`` is a passing record that binds to this exact
  checkpoint id + sampler path, covers >= 50 games under the always-score
  policy, and records a parent-lineage comparison (or a note explaining why
  none exists).
* Missing, unbound, narrow, wrong-policy, failed, or comparison-less evidence
  all refuse *before* the registry write; the previous default is untouched.
* Checkpoints without the marker -- or whose raw fill never actually
  triggered (0 overflow rows) -- promote as before: backward compatible.
* ``python -m chess_trainer.raw_overflow_bench`` refuses to *record* junk
  evidence: narrow benches, missing policy attestation, missing parent
  comparison, and beyond-noise regressions (+/-0.14) without an accepted note.

Everything runs offline; the registry is redirected to a per-test temp file by
the autouse ``_isolate_checkpoint_registry`` fixture in conftest.
"""

from __future__ import annotations

import pytest

from chess_trainer import checkpoints, raw_overflow_bench
from chess_trainer.checkpoints import RawOverflowGateError

_SAMPLER = "tinker://run-raw/sampler_weights/final"
_OLD = "tinker://run-old/sampler_weights/final"


@pytest.fixture(autouse=True)
def _arm_file_in_tmp(monkeypatch, tmp_path):
    """Keep the Elo-ladder arm file (written on a *successful* promotion) local."""
    monkeypatch.setattr(
        checkpoints, "_ELO_ARM_FILE", str(tmp_path / ".arm-elo-ladder")
    )


# --------------------------------------------------------------------------- #
# Helpers: corpus metrics carrying the marker, and gate evidence records.
# --------------------------------------------------------------------------- #
def _cot_report(rows=1200, strategy="raw"):
    return {
        "cot_key": "commentary_cot_cp15_v5",
        "fill_strategy": strategy,
        "raw_overflow_rows": rows,
        "raw_overflow_tokens": 55_555 if rows else 0,
    }


def _corpus_metrics(rows=1200, strategy="raw"):
    """The realistic nesting: ``metrics.prodmix.corpus_report.cot.<report>``."""
    return {
        "prodmix": {
            "corpus_report": {
                "total_rows": 2_000_000,
                "cot": _cot_report(rows, strategy),
            }
        }
    }


def _seed(metrics):
    """Register an old default + the target under test; return their ids."""
    old = checkpoints.register_checkpoint("sft", _OLD, label="old-default")
    target = checkpoints.register_checkpoint(
        "sft", _SAMPLER, label="target", metrics=metrics
    )
    assert checkpoints.get_default_id() == old
    return old, target


def _evidence(target_id, **over):
    ev = {
        "checkpoint_id": target_id,
        "sampler_path": _SAMPLER,
        "passed": True,
        "verdict": "pass",
        "games": 60,
        "match_score": 0.31,
        "always_score": True,
        "parent_id": "parent01",
        "parent_match_score": 0.29,
    }
    ev.update(over)
    return ev


def _seed_with_evidence(**ev_over):
    old, target = _seed(_corpus_metrics())
    checkpoints.merge_metrics(
        target, {"raw_overflow_bench": _evidence(target, **ev_over)}
    )
    return old, target


def _assert_refused(target_id, match):
    prev = checkpoints.get_default_id()
    with pytest.raises(RawOverflowGateError, match=match):
        checkpoints.set_default(target_id)
    # Fail closed: the registry default must not have moved.
    assert checkpoints.get_default_id() == prev


# --------------------------------------------------------------------------- #
# Backward compatibility: no marker, or raw fill that never triggered.
# --------------------------------------------------------------------------- #
def test_no_marker_promotes():
    _, target = _seed({"prodmix": {"corpus_report": {"total_rows": 100}}})
    checkpoints.set_default(target)
    assert checkpoints.get_default_id() == target


def test_raw_enabled_but_never_triggered_promotes():
    """fill_strategy='raw' with 0 overflow rows = pure structured slice."""
    _, target = _seed(_corpus_metrics(rows=0))
    checkpoints.set_default(target)
    assert checkpoints.get_default_id() == target


def test_repeat_fill_promotes():
    _, target = _seed(_corpus_metrics(rows=0, strategy="repeat"))
    checkpoints.set_default(target)
    assert checkpoints.get_default_id() == target


def test_no_metrics_at_all_promotes():
    _, target = _seed(None)
    checkpoints.set_default(target)
    assert checkpoints.get_default_id() == target


# --------------------------------------------------------------------------- #
# The gate trips on the marker, wherever the trainer nested it.
# --------------------------------------------------------------------------- #
def test_marker_without_evidence_refused():
    _, target = _seed(_corpus_metrics())
    _assert_refused(target, "raw-text overflow")


def test_marker_inside_campaign_arm_list_refused():
    metrics = {
        "campaign": {
            "arms": [
                {"note": "terse-only arm"},
                {"corpus_report": {"cot": _cot_report()}},
            ]
        }
    }
    _, target = _seed(metrics)
    _assert_refused(target, "raw-text overflow")


# --------------------------------------------------------------------------- #
# Fail-closed evidence checks -- each leaves the previous default untouched.
# --------------------------------------------------------------------------- #
def test_narrow_bench_refused():
    _, target = _seed_with_evidence(games=49)
    _assert_refused(target, "games")


def test_non_integer_games_refused():
    _, target = _seed_with_evidence(games="60")
    _assert_refused(target, "games")


def test_not_always_score_refused():
    _, target = _seed_with_evidence(always_score=False)
    _assert_refused(target, "always.score")


def test_failed_pass_flag_refused():
    _, target = _seed_with_evidence(passed=False)
    _assert_refused(target, "passed is")


def test_non_pass_verdict_refused():
    _, target = _seed_with_evidence(verdict="regression")
    _assert_refused(target, "verdict")


def test_evidence_bound_to_other_checkpoint_refused():
    _, target = _seed(_corpus_metrics())
    checkpoints.merge_metrics(
        target, {"raw_overflow_bench": _evidence("some-other-checkpoint")}
    )
    _assert_refused(target, "bound to")


def test_evidence_for_moved_weights_refused():
    """Entry re-pointed at different weights since the bench: evidence stale."""
    _, target = _seed_with_evidence(
        sampler_path="tinker://elsewhere/sampler_weights/final"
    )
    _assert_refused(target, "moved")


def test_missing_match_score_refused():
    _, target = _seed_with_evidence(match_score=None)
    _assert_refused(target, "match_score")


def test_no_parent_comparison_and_no_note_refused():
    _, target = _seed_with_evidence(parent_id=None, parent_match_score=None)
    _assert_refused(target, "parent")


# --------------------------------------------------------------------------- #
# The happy paths
# --------------------------------------------------------------------------- #
def test_valid_evidence_promotes(tmp_path):
    _, target = _seed_with_evidence()
    checkpoints.set_default(target)
    assert checkpoints.get_default_id() == target
    # Promotion completed normally: Elo arming still happens after the write.
    assert (tmp_path / ".arm-elo-ladder").exists()


def test_no_parent_with_note_promotes():
    _, target = _seed_with_evidence(
        parent_id=None,
        parent_match_score=None,
        note="first of a new lineage; no comparable parent bench",
    )
    checkpoints.set_default(target)
    assert checkpoints.get_default_id() == target


# --------------------------------------------------------------------------- #
# build_evidence: refuses to create junk records.
# --------------------------------------------------------------------------- #
def _entry(ckpt_id="ck-1", sampler=_SAMPLER):
    return {"id": ckpt_id, "sampler_path": sampler}


def test_build_evidence_regression_beyond_noise_refused():
    with pytest.raises(ValueError, match="regression beyond noise"):
        raw_overflow_bench.build_evidence(
            _entry(),
            games=60,
            match_score=0.30,
            always_score=True,
            parent_match_score=0.50,
        )


def test_build_evidence_boundary_delta_is_within_noise():
    """A drop of exactly the noise band (0.14) is noise, not a regression."""
    ev = raw_overflow_bench.build_evidence(
        _entry(),
        games=60,
        match_score=0.36,
        always_score=True,
        parent_match_score=0.50,
    )
    assert ev["verdict"] == "pass"
    assert ev["accepted_regression"] is False
    assert ev["delta_vs_parent"] == -0.14


def test_build_evidence_accept_regression_requires_note():
    with pytest.raises(ValueError, match="note"):
        raw_overflow_bench.build_evidence(
            _entry(),
            games=60,
            match_score=0.30,
            always_score=True,
            parent_match_score=0.50,
            accept_regression=True,
        )
    ev = raw_overflow_bench.build_evidence(
        _entry(),
        games=60,
        match_score=0.30,
        always_score=True,
        parent_match_score=0.50,
        accept_regression=True,
        note="known tradeoff: buys completion, accepted for the dose arm",
    )
    assert ev["accepted_regression"] is True
    assert ev["verdict"] == "pass"


def test_build_evidence_narrow_bench_refused():
    with pytest.raises(ValueError, match="wide bench"):
        raw_overflow_bench.build_evidence(
            _entry(),
            games=20,
            match_score=0.30,
            always_score=True,
            parent_match_score=0.30,
        )


def test_build_evidence_requires_always_score():
    with pytest.raises(ValueError, match="always-score"):
        raw_overflow_bench.build_evidence(
            _entry(),
            games=60,
            match_score=0.30,
            always_score=False,
            parent_match_score=0.30,
        )


def test_build_evidence_requires_parent_or_note():
    with pytest.raises(ValueError, match="parent"):
        raw_overflow_bench.build_evidence(
            _entry(), games=60, match_score=0.30, always_score=True
        )


# --------------------------------------------------------------------------- #
# The CLI end to end against the temp registry.
# --------------------------------------------------------------------------- #
def test_cli_records_evidence_and_unlocks_promotion(capsys):
    old, target = _seed(_corpus_metrics())
    with pytest.raises(RawOverflowGateError):
        checkpoints.set_default(target)

    raw_overflow_bench.main(
        [
            target,
            "--games", "64",
            "--match", "0.31",
            "--always-score",
            "--parent-id", old,
            "--parent-match", "0.30",
        ]
    )
    ev = checkpoints.get_checkpoint(target)["metrics"]["raw_overflow_bench"]
    assert ev["checkpoint_id"] == target
    assert ev["sampler_path"] == _SAMPLER
    assert ev["games"] == 64

    checkpoints.set_default(target)
    assert checkpoints.get_default_id() == target


def test_cli_refuses_regression_and_records_nothing(capsys):
    _, target = _seed(_corpus_metrics())
    with pytest.raises(SystemExit, match="regression"):
        raw_overflow_bench.main(
            [
                target,
                "--games", "64",
                "--match", "0.10",
                "--always-score",
                "--parent-match", "0.30",
            ]
        )
    metrics = checkpoints.get_checkpoint(target)["metrics"] or {}
    assert "raw_overflow_bench" not in metrics


def test_cli_requires_always_score_flag(capsys):
    _, target = _seed(_corpus_metrics())
    with pytest.raises(SystemExit):
        raw_overflow_bench.main(
            [target, "--games", "64", "--match", "0.31", "--parent-match", "0.3"]
        )


def test_cli_unknown_checkpoint():
    with pytest.raises(SystemExit, match="No checkpoint"):
        raw_overflow_bench.main(
            ["nope", "--games", "64", "--match", "0.3", "--always-score",
             "--parent-match", "0.3"]
        )
