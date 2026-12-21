"""Fireworks promotion gate: ``set_default`` must fail closed (task 299).

Pointing the live engine at a ``fireworks://`` deployment is only safe once a
provider-parity suite has *proven* that the Fireworks serving stack plays
equivalently to the Tinker sampler the equivalent weights were evaluated on.
These tests pin that gate:

* A Fireworks promotion is refused unless ``metrics.provider_parity`` is a
  passing record whose on-disk evidence loads, hashes, and *binds* to the exact
  source/target checkpoints and their current sampler paths.
* Missing, malformed, mismatched, stale, incomplete, or failed evidence all
  refuse the promotion (:class:`ParityGateError`) *before* the registry write,
  so there is no silent grandfathering and the previous default is untouched.
* Non-Fireworks promotions remain backward compatible (no new requirement).

Everything runs offline against temp paths -- no Fireworks API, no network.
The registry itself is redirected to a per-test temp file by the autouse
``_isolate_checkpoint_registry`` fixture in conftest.
"""

from __future__ import annotations

import hashlib
import json

import pytest

from chess_trainer import checkpoints
from chess_trainer.checkpoints import ParityGateError

_SUITE_VERSION = "parity-suite-v1"
_SUITE_HASH = "deadbeef" * 8  # opaque suite identity string
_SOURCE_PATH = "tinker://run-src/sampler_weights/final"
_TARGET_PATH = "fireworks://accounts/acct/models/ft-target#dep-abc123"


# --------------------------------------------------------------------------- #
# Helpers: build valid evidence on disk, then a registry that references it.
# --------------------------------------------------------------------------- #
def _sha256_bytes(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def _sha256_canonical(obj: dict) -> str:
    canonical = json.dumps(obj, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _write_bytes_artifact(path, obj: dict) -> str:
    """Write ``obj`` as JSON and return the sha256 over the *raw bytes*."""
    raw = json.dumps(obj, indent=2).encode("utf-8")
    path.write_bytes(raw)
    return _sha256_bytes(raw)


def _write_canonical_artifact(path, obj: dict) -> str:
    """Write ``obj`` (pretty) and return the sha256 over its *canonical* form."""
    path.write_text(json.dumps(obj, indent=2))
    return _sha256_canonical(obj)


def _build_evidence(tmp_path, *, report_overrides=None, manifest_overrides=None):
    """Create report + manifest artifacts and the parity record referencing them.

    Returns ``(parity_record, report_path, manifest_path)``. The report is
    hashed over raw bytes; the manifest over its canonical form -- exercising
    both declared hash modes.
    """
    report = {
        "legal_scores_complete": True,
        "passed": True,
        "verdict": "pass",
        "source": {
            "checkpoint_id": "sft-source01",
            "sampler_path": _SOURCE_PATH,
        },
        "target": {
            "checkpoint_id": "sft-target01",
            "sampler_path": _TARGET_PATH,
        },
        "suite": {"version": _SUITE_VERSION, "hash": _SUITE_HASH},
    }
    report.update(report_overrides or {})

    manifest = {
        "schema_version": 1,
        "input_manifest_complete": True,
        "source": {"tinker_sampler_checkpoint": _SOURCE_PATH},
        "fireworks": {
            "model": _TARGET_PATH.removeprefix("fireworks://").split("#", 1)[0],
            "deployment": _TARGET_PATH.split("#", 1)[1],
        },
        "pointer": _TARGET_PATH,
    }
    manifest.update(manifest_overrides or {})

    report_path = tmp_path / "parity_report.json"
    manifest_path = tmp_path / "provenance_manifest.json"
    report_sha = _write_bytes_artifact(report_path, report)
    manifest_sha = _write_canonical_artifact(manifest_path, manifest)

    parity = {
        "passed": True,
        "verdict": "pass",
        "suite_version": _SUITE_VERSION,
        "suite_hash": _SUITE_HASH,
        "source_checkpoint_id": "sft-source01",
        "source_sampler_path": _SOURCE_PATH,
        "target_checkpoint_id": "sft-target01",
        "target_sampler_path": _TARGET_PATH,
        "report": {
            "path": str(report_path),
            "sha256": report_sha,
            "hash_mode": "bytes",
        },
        "manifest": {
            "path": str(manifest_path),
            "sha256": manifest_sha,
            "hash_mode": "canonical",
        },
    }
    return parity, report_path, manifest_path


def _seed_registry(parity, *, target_path=_TARGET_PATH, source_path=_SOURCE_PATH):
    """Register a source + a Fireworks target with a fixed default, return ids.

    The source is registered first so it becomes the initial default; the target
    (the checkpoint under promotion) carries the ``provider_parity`` metrics.
    """
    src = checkpoints.register_checkpoint(
        "sft", source_path, label="source", metrics={}
    )
    # Force deterministic ids used inside the evidence records.
    reg = checkpoints._read_all()
    checkpoints._ensure_registry(reg)
    entries = reg[checkpoints.REGISTRY]["checkpoints"]
    entries[-1]["id"] = "sft-source01"
    reg[checkpoints.REGISTRY]["default"] = "sft-source01"
    checkpoints._write_all(reg)

    tgt = checkpoints.register_checkpoint(
        "sft", target_path, label="target", metrics={"provider_parity": parity}
    )
    reg = checkpoints._read_all()
    entries = reg[checkpoints.REGISTRY]["checkpoints"]
    entries[-1]["id"] = "sft-target01"
    checkpoints._write_all(reg)
    return "sft-source01", "sft-target01"


@pytest.fixture(autouse=True)
def _arm_file_in_tmp(monkeypatch, tmp_path):
    """Keep the Elo-ladder arm file (written on a *successful* promotion) local."""
    monkeypatch.setattr(
        checkpoints, "_ELO_ARM_FILE", str(tmp_path / ".arm-elo-ladder")
    )


# --------------------------------------------------------------------------- #
# The happy path
# --------------------------------------------------------------------------- #
def test_valid_fireworks_promotion_succeeds(tmp_path):
    parity, _, _ = _build_evidence(tmp_path)
    _, target_id = _seed_registry(parity)

    checkpoints.set_default(target_id)

    assert checkpoints.get_default_id() == target_id
    # Elo arming happens only after the write, for the promoted target.
    assert (tmp_path / ".arm-elo-ladder").exists()


def test_non_fireworks_promotion_is_backward_compatible(tmp_path):
    """A tinker:// target needs no parity evidence at all."""
    src = checkpoints.register_checkpoint("sft", _SOURCE_PATH, label="a")
    tgt = checkpoints.register_checkpoint(
        "rl", "tinker://run-x/sampler_weights/final", label="b"
    )
    checkpoints.set_default(tgt)
    assert checkpoints.get_default_id() == tgt


# --------------------------------------------------------------------------- #
# Fail-closed cases -- each leaves the previous default untouched.
# --------------------------------------------------------------------------- #
def _assert_refused(target_id, match):
    prev_default = checkpoints.get_default_id()
    with pytest.raises(ParityGateError, match=match):
        checkpoints.set_default(target_id)
    # Fail closed: the registry default must not have moved.
    assert checkpoints.get_default_id() == prev_default


def test_no_parity_record_refused(tmp_path):
    _, target_id = _seed_registry(parity=None)  # metrics has no provider_parity
    # _seed_registry wrote provider_parity=None; strip it to simulate absence.
    reg = checkpoints._read_all()
    for e in reg[checkpoints.REGISTRY]["checkpoints"]:
        if e["id"] == target_id:
            e["metrics"] = {}
    checkpoints._write_all(reg)
    _assert_refused(target_id, "no metrics.provider_parity")


def test_missing_manifest_file_refused(tmp_path):
    parity, _, manifest_path = _build_evidence(tmp_path)
    _, target_id = _seed_registry(parity)
    manifest_path.unlink()  # deterministic path now missing
    _assert_refused(target_id, "artifact not")


def test_missing_report_file_refused(tmp_path):
    parity, report_path, _ = _build_evidence(tmp_path)
    _, target_id = _seed_registry(parity)
    report_path.unlink()
    _assert_refused(target_id, "artifact not")


def test_report_hash_mismatch_refused(tmp_path):
    parity, report_path, _ = _build_evidence(tmp_path)
    _, target_id = _seed_registry(parity)
    # Mutate the file on disk so the declared byte-hash no longer matches.
    report_path.write_text(json.dumps({"legal_scores_complete": True}) + " ")
    _assert_refused(target_id, "hash mismatch")


def test_malformed_reference_refused(tmp_path):
    parity, _, _ = _build_evidence(tmp_path)
    parity["report"] = {"path": "x", "sha256": "y"}  # no hash_mode
    _, target_id = _seed_registry(parity)
    _assert_refused(target_id, "malformed")


def test_source_mismatch_refused(tmp_path):
    """Parity was run against a source whose sampler_path has since moved."""
    parity, _, _ = _build_evidence(tmp_path)
    # Register the source at a *different* path than the parity record declares.
    _, target_id = _seed_registry(
        parity, source_path="tinker://run-src/sampler_weights/OTHER"
    )
    _assert_refused(target_id, "source_sampler_path")


def test_source_not_in_registry_refused(tmp_path):
    parity, _, _ = _build_evidence(tmp_path)
    parity["source_checkpoint_id"] = "sft-doesnotexist"
    _, target_id = _seed_registry(parity)
    _assert_refused(target_id, "not in the registry")


def test_stale_target_deployment_pointer_refused(tmp_path):
    """Target's live sampler_path (deployment) moved since the parity run."""
    parity, _, _ = _build_evidence(tmp_path)
    moved = "fireworks://accounts/acct/models/ft-target#dep-NEWDEPLOY"
    _, target_id = _seed_registry(parity, target_path=moved)
    _assert_refused(target_id, "deployment pointer moved")


def test_target_without_deployment_suffix_refused(tmp_path):
    """A bare fireworks model id (no '#deployment') cannot prove serving parity."""
    bare = "fireworks://accounts/acct/models/ft-target"
    parity, report_path, manifest_path = _build_evidence(
        tmp_path,
        report_overrides={
            "target": {"checkpoint_id": "sft-target01", "sampler_path": bare}
        },
        manifest_overrides={
            "fireworks": {
                "model": bare.removeprefix("fireworks://"),
                "deployment": None,
            },
            "pointer": bare,
        },
    )
    parity["target_sampler_path"] = bare
    # Re-hash the manifest since we changed it.
    manifest = json.loads(manifest_path.read_text())
    parity["manifest"]["sha256"] = _sha256_canonical(manifest)
    _, target_id = _seed_registry(parity, target_path=bare)
    _assert_refused(target_id, "no '#deployment' suffix")


def test_failed_parity_verdict_refused(tmp_path):
    parity, _, _ = _build_evidence(tmp_path)
    parity["passed"] = False
    _, target_id = _seed_registry(parity)
    _assert_refused(target_id, r"passed is False")


def test_incomplete_legal_scores_marker_refused(tmp_path):
    """Report is present and passing but the legal-move scoring never finished."""
    parity, _, _ = _build_evidence(
        tmp_path, report_overrides={"legal_scores_complete": False}
    )
    _, target_id = _seed_registry(parity)
    _assert_refused(target_id, "legal_scores_complete")


def test_report_score_drift_not_passed_refused(tmp_path):
    """Record claims pass, but the referenced report itself says regress."""
    parity, _, _ = _build_evidence(
        tmp_path, report_overrides={"passed": False, "verdict": "regress"}
    )
    _, target_id = _seed_registry(parity)
    _assert_refused(target_id, "report passed=False")


def test_report_suite_mismatch_refused(tmp_path):
    """Parity report disagrees with the registry record's suite version."""
    parity, _, _ = _build_evidence(
        tmp_path,
        report_overrides={
            "suite": {"version": "some-other-suite", "hash": _SUITE_HASH}
        },
    )
    # Record still claims the canonical suite version; report disagrees.
    _, target_id = _seed_registry(parity)
    _assert_refused(target_id, "parity report suite.version")


def test_incomplete_export_provenance_refused(tmp_path):
    parity, _, _ = _build_evidence(
        tmp_path, manifest_overrides={"input_manifest_complete": False}
    )
    _, target_id = _seed_registry(parity)
    _assert_refused(target_id, "provenance is incomplete")


def test_current_fireworks_default_not_grandfathered(tmp_path):
    """Re-promoting the *current* Fireworks default still validates evidence.

    Even if a Fireworks checkpoint is already the default, calling set_default
    on it must re-run the gate and fail if the evidence is missing -- no silent
    grandfathering of an already-live deployment.
    """
    parity, report_path, _ = _build_evidence(tmp_path)
    _, target_id = _seed_registry(parity)
    # Make it the current default via a first valid promotion.
    checkpoints.set_default(target_id)
    assert checkpoints.get_default_id() == target_id
    # Now the evidence disappears; re-promoting must still fail closed.
    report_path.unlink()
    with pytest.raises(ParityGateError):
        checkpoints.set_default(target_id)
