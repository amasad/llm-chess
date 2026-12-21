from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

from chess_trainer import fullweight2m_export_recovery as recovery


def _plan() -> dict:
    return {
        "corpus_sha256": "a" * 64,
        "base_model": "Qwen/Qwen3-8B",
        "base_revision": "b" * 40,
    }


def test_export_command_is_zero_step_mode_on_exact_resume():
    command = recovery.build_export_only_command(
        _plan(),
        {},
        gpu_count=8,
        resume_from="~/restore",
        out_dir="~/export",
    )
    argv = command["argv"]
    assert "--export-only" in argv
    assert argv[argv.index("--resume-from") + 1] == "~/restore"
    assert argv[argv.index("--out") + 1] == "~/export"
    assert "--export-final-hf" in argv
    assert command["export_only"] is True


def test_export_command_refuses_fresh_model():
    with pytest.raises(ValueError, match="exact resume"):
        recovery.build_export_only_command(
            _plan(), {}, gpu_count=8, resume_from="")


def _write_source(tmp_path, monkeypatch):
    root = tmp_path / "source"
    root.mkdir()
    (root / "DONE").touch()
    (root / "cursor.json").write_text(json.dumps({
        "step": 8750,
        "data_sha256": "a" * 64,
        "hf_exported": False,
    }))
    (root / "manifest.json").write_text(json.dumps({"files": {}}))
    plan = tmp_path / "plan.json"
    plan.write_text(json.dumps({"corpus_sha256": "a" * 64}))
    monkeypatch.setattr(recovery, "LOCAL_SOURCE", str(root))
    monkeypatch.setattr(recovery.run, "RUN_PLAN_PATH", str(plan))
    return root


def test_source_rejects_restore_receipt_not_bound_to_sealed_pointer(
        tmp_path, monkeypatch):
    _write_source(tmp_path, monkeypatch)
    entry = {
        "key": "fullweight2m/one_arm_full_param/ckpt_step8750",
        "campaign": "fullweight2m",
        "arm": "one_arm_full_param",
        "ckpt": "ckpt_step8750",
        "exact_resume": True,
        "files": {"cursor.json": {"size": 1, "sha256": "x"}},
    }
    fake = SimpleNamespace(
        _local_checkpoint_shape_complete=lambda _path: True,
        list_checkpoints=lambda _campaign, _arm: [entry],
        _verified_local_restore=lambda _entry, _path: False,
        validate_local_manifest=lambda _path, _files: [],
    )
    monkeypatch.setattr(recovery, "_relay_module", lambda: fake)
    with pytest.raises(SystemExit, match="restore receipt"):
        recovery._source_is_valid(8750)


def test_source_rejects_bytes_that_differ_from_sealed_pointer(
        tmp_path, monkeypatch):
    _write_source(tmp_path, monkeypatch)
    entry = {
        "key": "fullweight2m/one_arm_full_param/ckpt_step8750",
        "campaign": "fullweight2m",
        "arm": "one_arm_full_param",
        "ckpt": "ckpt_step8750",
        "exact_resume": True,
        "files": {"cursor.json": {"size": 1, "sha256": "x"}},
    }
    fake = SimpleNamespace(
        _local_checkpoint_shape_complete=lambda _path: True,
        list_checkpoints=lambda _campaign, _arm: [entry],
        _verified_local_restore=lambda _entry, _path: True,
        validate_local_manifest=lambda _path, _files: ["cursor.json SHA mismatch"],
    )
    monkeypatch.setattr(recovery, "_relay_module", lambda: fake)
    with pytest.raises(SystemExit, match="bytes differ"):
        recovery._source_is_valid(8750)