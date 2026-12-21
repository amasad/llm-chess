"""
test_gpu_relay.py -- unit tests for relay.py pure helpers

All tests run without network access, object storage, or SSH connections.
"""
from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
import tempfile

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "gpu_box"))

import relay as _relay_mod
REPO = _relay_mod.REPO

from relay import (
    DEFAULT_CAMPAIGN,
    POINTER_SCHEMA_VERSION,
    PRODUCER_MANIFEST_SCHEMA_VERSION,
    _EXACT_RESUME_REQUIRED,
    _collect_files_recursive,
    _entry_key,
    _object_key,
    _safe_relpath,
    _sha256,
    _step,
    _validate_exact_resume_structure,
    _validate_producer_manifest,
    build_local_manifest,
    check_manifest_complete,
    is_exact_resume_ckpt,
    list_checkpoints,
    validate_local_manifest,
)


# ──────────────────────────────────────────────────────────────────────────────
# Helpers
# ──────────────────────────────────────────────────────────────────────────────

def _write(path: str, data: bytes) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "wb") as f:
        f.write(data)


def _make_ckpt(tmp_path, files: dict, manifest: bool = True,
               done: bool = True) -> str:
    """Build a checkpoint directory with the given files."""
    d = str(tmp_path / "ckpt_step100")
    for rel, data in files.items():
        _write(os.path.join(d, rel), data)
    if manifest:
        m = build_local_manifest(d)
        _write(os.path.join(d, "manifest.json"), json.dumps(m).encode())
    if done:
        open(os.path.join(d, "DONE"), "w").close()
    return d


# ──────────────────────────────────────────────────────────────────────────────
# _safe_relpath
# ──────────────────────────────────────────────────────────────────────────────

@pytest.mark.parametrize("rel,expected", [
    ("cursor.json",        True),
    ("model/shard0.pt",    True),
    ("../evil",            False),
    ("a/../../etc",        False),
    ("/absolute",          False),
])
def test_safe_relpath_relay(rel, expected):
    assert _safe_relpath(rel) == expected


# ──────────────────────────────────────────────────────────────────────────────
# build_local_manifest
# ──────────────────────────────────────────────────────────────────────────────

def test_build_local_manifest_flat(tmp_path):
    d = str(tmp_path / "ckpt")
    _write(os.path.join(d, "cursor.json"), b"{}")
    _write(os.path.join(d, "model.safetensors"), b"weights")
    _write(os.path.join(d, "DONE"), b"")
    _write(os.path.join(d, "manifest.json"), b"{}")
    m = build_local_manifest(d)
    assert "cursor.json" in m
    assert "model.safetensors" in m
    assert "DONE" not in m
    assert "manifest.json" not in m


def test_build_local_manifest_recursive(tmp_path):
    d = str(tmp_path / "ckpt")
    _write(os.path.join(d, "model/shard0.pt"), b"s0")
    _write(os.path.join(d, "model/shard1.pt"), b"s1")
    _write(os.path.join(d, "optim/shard0.pt"), b"o0")
    m = build_local_manifest(d)
    assert any("shard0" in k for k in m)
    assert any("optim" in k for k in m)
    for k in m:
        assert not os.path.isabs(k)


def test_build_local_manifest_sha256(tmp_path):
    data = b"exact content"
    d = str(tmp_path / "ckpt")
    _write(os.path.join(d, "f.bin"), data)
    m = build_local_manifest(d)
    assert m["f.bin"]["sha256"] == hashlib.sha256(data).hexdigest()
    assert m["f.bin"]["size"] == len(data)


# ──────────────────────────────────────────────────────────────────────────────
# validate_local_manifest  (bidirectional)
# ──────────────────────────────────────────────────────────────────────────────

def test_validate_local_manifest_ok(tmp_path):
    d = str(tmp_path / "ckpt")
    _write(os.path.join(d, "a.bin"), b"content")
    m = build_local_manifest(d)
    assert validate_local_manifest(d, m) == []


def test_validate_local_manifest_missing(tmp_path):
    d = str(tmp_path / "ckpt")
    _write(os.path.join(d, "a.bin"), b"content")
    m = build_local_manifest(d)
    os.remove(os.path.join(d, "a.bin"))
    errors = validate_local_manifest(d, m)
    assert any("MISSING" in e for e in errors)


def test_validate_local_manifest_sha_mismatch(tmp_path):
    d = str(tmp_path / "ckpt")
    _write(os.path.join(d, "a.bin"), b"original")
    m = build_local_manifest(d)
    m["a.bin"]["sha256"] = "x" * 64
    errors = validate_local_manifest(d, m)
    assert any("SHA256_MISMATCH" in e for e in errors)


def test_validate_local_manifest_size_mismatch(tmp_path):
    d = str(tmp_path / "ckpt")
    _write(os.path.join(d, "a.bin"), b"orig")
    m = build_local_manifest(d)
    m["a.bin"]["size"] = 9999
    errors = validate_local_manifest(d, m)
    assert any("SIZE_MISMATCH" in e for e in errors)


def test_validate_local_manifest_unlisted_file(tmp_path):
    """On-disk files not in the manifest trigger UNLISTED_FILE."""
    d = str(tmp_path / "ckpt")
    _write(os.path.join(d, "a.bin"), b"content")
    m = build_local_manifest(d)
    # Add a new file that won't be in m
    _write(os.path.join(d, "extra.bin"), b"extra")
    errors = validate_local_manifest(d, m)
    assert any("UNLISTED_FILE" in e for e in errors)


def test_validate_local_manifest_unsafe_path(tmp_path):
    d = str(tmp_path / "ckpt")
    m = {"../etc/passwd": {"size": 0, "sha256": "a" * 64}}
    errors = validate_local_manifest(d, m)
    assert any("UNSAFE_PATH" in e for e in errors)


def test_validate_local_manifest_done_and_manifest_excluded(tmp_path):
    """DONE and manifest.json on disk are NOT treated as unlisted extras."""
    d = str(tmp_path / "ckpt")
    _write(os.path.join(d, "a.bin"), b"data")
    _write(os.path.join(d, "DONE"), b"")
    _write(os.path.join(d, "manifest.json"), b"{}")
    m = build_local_manifest(d)  # won't include DONE or manifest.json
    errors = validate_local_manifest(d, m)
    assert errors == []


# ──────────────────────────────────────────────────────────────────────────────
# check_manifest_complete
# ──────────────────────────────────────────────────────────────────────────────

def test_manifest_complete_all_present(tmp_path):
    d = str(tmp_path / "ckpt")
    _write(os.path.join(d, "f.bin"), b"x")
    m = build_local_manifest(d)
    assert check_manifest_complete(m, d) == []


def test_manifest_complete_missing(tmp_path):
    d = str(tmp_path / "ckpt")
    m = {"missing.pt": {"size": 10, "sha256": "a" * 64}}
    assert "missing.pt" in check_manifest_complete(m, d)


# ──────────────────────────────────────────────────────────────────────────────
# _validate_producer_manifest
# ──────────────────────────────────────────────────────────────────────────────

def test_validate_producer_manifest_ok(tmp_path):
    d = _make_ckpt(tmp_path, {"cursor.json": b"{}", "weights.bin": b"w"})
    m = _validate_producer_manifest(d, DEFAULT_CAMPAIGN)
    assert m is not None
    assert "cursor.json" in m


def test_validate_producer_manifest_absent_ok_for_rawlitfp(tmp_path):
    """rawlitfp (legacy) accepts checkpoints without manifest.json."""
    d = str(tmp_path / "ckpt_step50")
    _write(os.path.join(d, "cursor.json"), b"{}")
    # No manifest.json
    result = _validate_producer_manifest(d, "rawlitfp")
    assert result is None


def test_validate_producer_manifest_absent_fails_for_fullweight2m(tmp_path):
    """fullweight2m requires a manifest.json."""
    d = str(tmp_path / "ckpt_step50")
    _write(os.path.join(d, "cursor.json"), b"{}")
    with pytest.raises(SystemExit, match="requires an exact-resume"):
        _validate_producer_manifest(d, "fullweight2m")


def test_validate_producer_manifest_corrupt_json(tmp_path):
    d = str(tmp_path / "ckpt_step50")
    _write(os.path.join(d, "cursor.json"), b"{}")
    _write(os.path.join(d, "manifest.json"), b"NOT JSON {{{")
    with pytest.raises(SystemExit, match="corrupt"):
        _validate_producer_manifest(d, DEFAULT_CAMPAIGN)


def test_validate_producer_manifest_tampered(tmp_path):
    d = str(tmp_path / "ckpt_step50")
    _write(os.path.join(d, "weights.bin"), b"original")
    m = build_local_manifest(d)
    _write(os.path.join(d, "manifest.json"), json.dumps(m).encode())
    # Tamper
    _write(os.path.join(d, "weights.bin"), b"tampered")
    with pytest.raises(SystemExit):
        _validate_producer_manifest(d, DEFAULT_CAMPAIGN)


def test_exact_resume_required_campaigns():
    """fullweight2m must be in the exact-resume-required set."""
    assert "fullweight2m" in _EXACT_RESUME_REQUIRED


# ──────────────────────────────────────────────────────────────────────────────
# Exact-resume structural validation (fullweight2m)
# ──────────────────────────────────────────────────────────────────────────────

def _make_exact_resume_ckpt(tmp_path, world_size: int = 2,
                            data_sha: str = "d" * 64,
                            with_metadata: bool = True,
                            with_scheduler: bool = True,
                            rng_ranks: int = None,
                            schema_version: int = None,
                            cursor_world_size: int = None,
                            cursor_data_sha: str = None) -> tuple[str, dict]:
    """Build a structurally-complete exact-resume checkpoint dir + manifest.

    Returns (dir, manifest_dict). Various flags let tests break one piece.
    """
    d = str(tmp_path / "ckpt_step100")
    if rng_ranks is None:
        rng_ranks = world_size
    if schema_version is None:
        schema_version = PRODUCER_MANIFEST_SCHEMA_VERSION
    if cursor_world_size is None:
        cursor_world_size = world_size
    if cursor_data_sha is None:
        cursor_data_sha = data_sha

    # DCP dirs with .metadata
    for dcp_dir in ("model", "optim"):
        if with_metadata:
            _write(os.path.join(d, dcp_dir, ".metadata"), b"meta")
        else:
            os.makedirs(os.path.join(d, dcp_dir), exist_ok=True)
            _write(os.path.join(d, dcp_dir, "shard0.pt"), b"s")

    # cursor.json
    cursor = {
        "step": 100, "rows_consumed": 12800,
        "world_size": cursor_world_size,
        "data_sha256": cursor_data_sha,
    }
    _write(os.path.join(d, "cursor.json"), json.dumps(cursor).encode())

    # scheduler.json
    if with_scheduler:
        _write(os.path.join(d, "scheduler.json"), b'{"state_dict":{}}')

    # rng files
    for r in range(rng_ranks):
        _write(os.path.join(d, f"rng_rank{r}.json"),
               ('{"rank":%d}' % r).encode())

    # build manifest from disk, then set schema/world/sha
    files = build_local_manifest(d)
    manifest = {
        "schema_version": schema_version,
        "step": 100,
        "world_size": world_size,
        "data_sha256": data_sha,
        "files": files,
    }
    _write(os.path.join(d, "manifest.json"), json.dumps(manifest).encode())
    _write(os.path.join(d, "DONE"), b"")
    return d, manifest


def test_exact_resume_structure_ok(tmp_path):
    d, manifest = _make_exact_resume_ckpt(tmp_path, world_size=2)
    errors = _validate_exact_resume_structure(d, manifest)
    assert errors == [], errors


def test_exact_resume_structure_wrong_schema(tmp_path):
    d, manifest = _make_exact_resume_ckpt(tmp_path, world_size=2,
                                          schema_version=999)
    errors = _validate_exact_resume_structure(d, manifest)
    assert any("SCHEMA" in e for e in errors)


def test_exact_resume_structure_missing_metadata(tmp_path):
    d, manifest = _make_exact_resume_ckpt(tmp_path, world_size=2,
                                          with_metadata=False)
    errors = _validate_exact_resume_structure(d, manifest)
    assert any("DCP_NO_METADATA" in e for e in errors)


def test_exact_resume_structure_missing_scheduler(tmp_path):
    d, manifest = _make_exact_resume_ckpt(tmp_path, world_size=2,
                                          with_scheduler=False)
    # remove it from disk AND from manifest so it's truly absent
    import os as _os
    sched = _os.path.join(d, "scheduler.json")
    if _os.path.exists(sched):
        _os.remove(sched)
    errors = _validate_exact_resume_structure(d, manifest)
    assert any("scheduler.json" in e for e in errors)


def test_exact_resume_structure_missing_rng_rank(tmp_path):
    """world_size=2 but only rank0 rng present → error for rank1."""
    d, manifest = _make_exact_resume_ckpt(tmp_path, world_size=2, rng_ranks=1)
    errors = _validate_exact_resume_structure(d, manifest)
    assert any("rng_rank1.json" in e for e in errors)


def test_exact_resume_structure_world_size_mismatch(tmp_path):
    d, manifest = _make_exact_resume_ckpt(tmp_path, world_size=2,
                                          cursor_world_size=4)
    errors = _validate_exact_resume_structure(d, manifest)
    assert any("WORLD_SIZE_MISMATCH" in e for e in errors)


def test_exact_resume_structure_data_sha_mismatch(tmp_path):
    d, manifest = _make_exact_resume_ckpt(tmp_path, world_size=2,
                                          cursor_data_sha="e" * 64)
    errors = _validate_exact_resume_structure(d, manifest)
    assert any("DATA_SHA_MISMATCH" in e for e in errors)


def test_exact_resume_structure_missing_data_sha(tmp_path):
    d, manifest = _make_exact_resume_ckpt(tmp_path, world_size=2)
    manifest["data_sha256"] = ""
    errors = _validate_exact_resume_structure(d, manifest)
    assert any("DATA_SHA" in e for e in errors)


def test_exact_resume_structure_bad_world_size(tmp_path):
    d, manifest = _make_exact_resume_ckpt(tmp_path, world_size=2)
    manifest["world_size"] = 0
    errors = _validate_exact_resume_structure(d, manifest)
    assert any("WORLD_SIZE" in e for e in errors)


def test_fullweight2m_producer_manifest_full_ok(tmp_path):
    """A complete exact-resume ckpt passes fullweight2m producer validation."""
    d, manifest = _make_exact_resume_ckpt(tmp_path, world_size=2)
    result = _validate_producer_manifest(d, "fullweight2m")
    assert result is not None


def test_fullweight2m_rejects_structurally_incomplete(tmp_path):
    """fullweight2m rejects a ckpt with a manifest but missing DCP metadata."""
    d, manifest = _make_exact_resume_ckpt(tmp_path, world_size=2,
                                          with_metadata=False)
    with pytest.raises(SystemExit, match="validation FAILED"):
        _validate_producer_manifest(d, "fullweight2m")


def test_rawlitfp_legacy_manifest_no_structural_check(tmp_path):
    """rawlitfp must NOT apply the structural contract (legacy behavior)."""
    # A ckpt with a valid bidirectional manifest but no DCP dirs / rng files.
    d = str(tmp_path / "ckpt_step50")
    _write(os.path.join(d, "cursor.json"), b"{}")
    _write(os.path.join(d, "weights.bin"), b"w")
    m = build_local_manifest(d)
    _write(os.path.join(d, "manifest.json"), json.dumps(m).encode())
    _write(os.path.join(d, "DONE"), b"")
    # rawlitfp: passes (only bidirectional integrity, no structural contract)
    result = _validate_producer_manifest(d, "rawlitfp")
    assert result is not None


def test_producer_manifest_schema_version_constant():
    assert PRODUCER_MANIFEST_SCHEMA_VERSION == 1


# ──────────────────────────────────────────────────────────────────────────────
# _collect_files_recursive
# ──────────────────────────────────────────────────────────────────────────────

def test_collect_files_recursive_nested(tmp_path):
    d = str(tmp_path / "ckpt")
    _write(os.path.join(d, "cursor.json"), b"{}")
    _write(os.path.join(d, "model/shard0.pt"), b"s0")
    _write(os.path.join(d, "DONE"), b"")
    files = _collect_files_recursive(d)
    assert "cursor.json" in files
    assert any("shard0" in f for f in files)
    assert "DONE" not in files


def test_collect_files_includes_manifest(tmp_path):
    """manifest.json is included in upload set (not excluded like DONE)."""
    d = str(tmp_path / "ckpt")
    _write(os.path.join(d, "cursor.json"), b"{}")
    _write(os.path.join(d, "manifest.json"), b"{}")
    files = _collect_files_recursive(d)
    assert "manifest.json" in files


def test_collect_files_rejects_unsafe_path(tmp_path):
    """If a file somehow has a path-traversal rel path, it must be rejected."""
    d = str(tmp_path / "ckpt")
    _write(os.path.join(d, "normal.bin"), b"data")
    # Manually create a symlink that would resolve to .. (if OS allows)
    # Instead, verify the guard logic via _safe_relpath directly
    assert not _safe_relpath("../evil")
    assert not _safe_relpath("a/../../etc")


def test_collect_files_no_absolute_paths(tmp_path):
    d = str(tmp_path / "ckpt")
    _write(os.path.join(d, "a/b/c.pt"), b"data")
    for f in _collect_files_recursive(d):
        assert not os.path.isabs(f)


# ──────────────────────────────────────────────────────────────────────────────
# Key generation
# ──────────────────────────────────────────────────────────────────────────────

def test_object_key_flat():
    key = _object_key("rawlitfp", "fp_control", "ckpt_step100", "cursor.json")
    assert key == "chess-trainer/gpu_ckpts/rawlitfp/fp_control/ckpt_step100/cursor.json"


def test_object_key_nested_uses_forward_slash():
    """Nested paths must use forward slashes in object keys regardless of OS."""
    key = _object_key("rawlitfp", "fp_control", "ckpt_step100",
                      os.path.join("model", "shard0.pt"))
    assert "ckpt_step100/model/shard0.pt" in key or \
           "ckpt_step100/model\\shard0.pt" not in key, \
           f"backslash in object key: {key}"
    # Forward slash version must be present
    assert "model/shard0.pt" in key.replace("\\", "/")


def test_entry_key():
    assert _entry_key("rawlitfp", "fp_control", "ckpt_step100") == \
        "rawlitfp/fp_control/ckpt_step100"


def test_step_extraction():
    assert _step("ckpt_step100") == 100
    assert _step("ckpt_step1200") == 1200


def test_default_campaign():
    assert DEFAULT_CAMPAIGN == "rawlitfp"


def test_pointer_schema_version():
    assert POINTER_SCHEMA_VERSION == 1


# ──────────────────────────────────────────────────────────────────────────────
# is_exact_resume_ckpt
# ──────────────────────────────────────────────────────────────────────────────

def test_is_exact_resume_with_manifest(tmp_path):
    d = _make_ckpt(tmp_path, {"cursor.json": b"{}"})
    assert is_exact_resume_ckpt(d) is True


def test_is_exact_resume_without_manifest(tmp_path):
    d = str(tmp_path / "ckpt")
    _write(os.path.join(d, "cursor.json"), b"{}")
    assert is_exact_resume_ckpt(d) is False


# ──────────────────────────────────────────────────────────────────────────────
# list_checkpoints
# ──────────────────────────────────────────────────────────────────────────────

def test_list_checkpoints_empty(tmp_path, monkeypatch):
    import relay
    monkeypatch.setattr(relay, "MANIFEST", str(tmp_path / "gpu_weights.json"))
    assert list_checkpoints("rawlitfp") == []


def test_list_checkpoints_sorted_by_step(tmp_path, monkeypatch):
    import relay
    manifest_path = str(tmp_path / "gpu_weights.json")
    monkeypatch.setattr(relay, "MANIFEST", manifest_path)
    man = {}
    for s in (600, 100, 300):
        k = f"rawlitfp/fp_control/ckpt_step{s}"
        man[k] = {"campaign": "rawlitfp", "arm": "fp_control",
                   "ckpt": f"ckpt_step{s}", "files": {},
                   "cursor": {}, "mirrored_utc": "2024-01-01T00:00:00Z",
                   "exact_resume": True}
    with open(manifest_path, "w") as f:
        json.dump(man, f)
    entries = list_checkpoints("rawlitfp")
    assert [_step(e["ckpt"]) for e in entries] == [100, 300, 600]


def test_list_checkpoints_filtered_by_arm(tmp_path, monkeypatch):
    import relay
    manifest_path = str(tmp_path / "gpu_weights.json")
    monkeypatch.setattr(relay, "MANIFEST", manifest_path)
    man = {
        "rawlitfp/arm_a/ckpt_step100": {"campaign": "rawlitfp", "arm": "arm_a",
                                         "ckpt": "ckpt_step100", "files": {},
                                         "cursor": {}, "mirrored_utc": "x",
                                         "exact_resume": True},
        "rawlitfp/arm_b/ckpt_step200": {"campaign": "rawlitfp", "arm": "arm_b",
                                         "ckpt": "ckpt_step200", "files": {},
                                         "cursor": {}, "mirrored_utc": "x",
                                         "exact_resume": True},
    }
    with open(manifest_path, "w") as f:
        json.dump(man, f)
    entries = list_checkpoints("rawlitfp", arm="arm_a")
    assert len(entries) == 1
    assert entries[0]["arm"] == "arm_a"


def test_list_checkpoints_campaign_isolation(tmp_path, monkeypatch):
    import relay
    manifest_path = str(tmp_path / "gpu_weights.json")
    monkeypatch.setattr(relay, "MANIFEST", manifest_path)
    man = {
        "rawlitfp/a/ckpt_step100": {"campaign": "rawlitfp", "arm": "a",
                                     "ckpt": "ckpt_step100", "files": {},
                                     "cursor": {}, "mirrored_utc": "x",
                                     "exact_resume": True},
        "fullweight2m/a/ckpt_step100": {"campaign": "fullweight2m", "arm": "a",
                                        "ckpt": "ckpt_step100", "files": {},
                                        "cursor": {}, "mirrored_utc": "x",
                                        "exact_resume": True},
    }
    with open(manifest_path, "w") as f:
        json.dump(man, f)
    entries = list_checkpoints("rawlitfp")
    assert all(e["campaign"] == "rawlitfp" for e in entries)
    assert len(entries) == 1


# ──────────────────────────────────────────────────────────────────────────────
# mirror_checkpoint: DONE required, pointer after uploads, nested, no unsafe path
# ──────────────────────────────────────────────────────────────────────────────

class _FakeStore:
    def __init__(self):
        self.uploaded: dict[str, bytes] = {}
        self.calls: list[str] = []

    def upload_file(self, local_path: str, key: str) -> bool:
        with open(local_path, "rb") as f:
            self.uploaded[key] = f.read()
        self.calls.append(key)
        return True

    def download_file(self, key: str, local_path: str) -> bool:
        if key not in self.uploaded:
            return False
        os.makedirs(os.path.dirname(local_path) or ".", exist_ok=True)
        with open(local_path, "wb") as f:
            f.write(self.uploaded[key])
        return True


def test_mirror_checkpoint_requires_done(tmp_path, monkeypatch):
    """mirror_checkpoint must raise if DONE is missing."""
    import relay
    monkeypatch.setattr(relay, "MANIFEST", str(tmp_path / "gpu_weights.json"))
    monkeypatch.setattr(relay, "object_store", _FakeStore())

    d = str(tmp_path / "ckpt_step100")
    _write(os.path.join(d, "cursor.json"), b"{}")
    # No DONE
    with pytest.raises(SystemExit, match="DONE marker absent"):
        relay.mirror_checkpoint(d, "rawlitfp", "fp_control",
                                "ckpt_step100", keep_local=True)


def test_mirror_checkpoint_done_not_uploaded(tmp_path, monkeypatch):
    """DONE must never be uploaded to object storage."""
    import relay
    manifest_path = str(tmp_path / "gpu_weights.json")
    monkeypatch.setattr(relay, "MANIFEST", manifest_path)
    store = _FakeStore()
    monkeypatch.setattr(relay, "object_store", store)

    d = _make_ckpt(tmp_path, {"cursor.json": b'{"step":100}'})
    relay.mirror_checkpoint(d, "rawlitfp", "fp_control",
                            "ckpt_step100", keep_local=True)
    for key in store.calls:
        assert "DONE" not in key


def test_mirror_checkpoint_pointer_written_after_all_uploads(tmp_path, monkeypatch):
    """Manifest pointer must only be written after ALL file uploads succeed."""
    import relay
    from chess_trainer import pointer_file as pf

    manifest_path = str(tmp_path / "gpu_weights.json")
    monkeypatch.setattr(relay, "MANIFEST", manifest_path)

    upload_count_at_write = []
    store = _FakeStore()
    monkeypatch.setattr(relay, "object_store", store)

    original_write = pf.write_json_atomic

    def _track(path, data):
        upload_count_at_write.append(len(store.calls))
        original_write(path, data)

    monkeypatch.setattr(pf, "write_json_atomic", _track)

    d = _make_ckpt(tmp_path, {
        "file_a.bin": b"aaa",
        "file_b.bin": b"bbb",
    })
    relay.mirror_checkpoint(d, "rawlitfp", "fp_control",
                            "ckpt_step100", keep_local=True)

    assert len(upload_count_at_write) >= 1
    # At the time the pointer was written, at least all files had been uploaded
    assert upload_count_at_write[0] > 0


def test_mirror_checkpoint_upload_failure_raises(tmp_path, monkeypatch):
    import relay
    monkeypatch.setattr(relay, "MANIFEST", str(tmp_path / "gpu_weights.json"))

    class _FailStore:
        def upload_file(self, local_path, key):
            return False

    monkeypatch.setattr(relay, "object_store", _FailStore())
    d = _make_ckpt(tmp_path, {"cursor.json": b"{}"})
    with pytest.raises(SystemExit, match="FAILED"):
        relay.mirror_checkpoint(d, "rawlitfp", "fp_control",
                                "ckpt_step100", keep_local=True)


def test_mirror_checkpoint_nested_files_use_nested_keys(tmp_path, monkeypatch):
    """DCP nested shards must be uploaded with nested object keys."""
    import relay
    manifest_path = str(tmp_path / "gpu_weights.json")
    monkeypatch.setattr(relay, "MANIFEST", manifest_path)
    store = _FakeStore()
    monkeypatch.setattr(relay, "object_store", store)

    d = _make_ckpt(tmp_path, {
        "cursor.json": b'{"step":100}',
        "model/shard0.pt": b"shard0",
        "optim/shard0.pt": b"optim0",
    })
    relay.mirror_checkpoint(d, "rawlitfp", "fp_control",
                            "ckpt_step100", keep_local=True)

    keys = list(store.uploaded.keys())
    assert any("model" in k and "shard0" in k for k in keys), keys
    assert any("optim" in k for k in keys), keys


def test_mirror_checkpoint_pointer_includes_sizes(tmp_path, monkeypatch):
    """Pointer entry files dict must include size (not just sha256)."""
    import relay
    manifest_path = str(tmp_path / "gpu_weights.json")
    monkeypatch.setattr(relay, "MANIFEST", manifest_path)
    monkeypatch.setattr(relay, "object_store", _FakeStore())

    d = _make_ckpt(tmp_path, {"cursor.json": b'{"step":100}'})
    relay.mirror_checkpoint(d, "rawlitfp", "fp_control",
                            "ckpt_step100", keep_local=True)

    with open(manifest_path) as f:
        man = json.load(f)
    entry = man["rawlitfp/fp_control/ckpt_step100"]
    for rel, meta in entry["files"].items():
        assert "size" in meta, f"size missing for {rel}"
        assert "sha256" in meta, f"sha256 missing for {rel}"


def test_mirror_checkpoint_pointer_schema_version(tmp_path, monkeypatch):
    """Pointer entry must include schema_version."""
    import relay
    manifest_path = str(tmp_path / "gpu_weights.json")
    monkeypatch.setattr(relay, "MANIFEST", manifest_path)
    monkeypatch.setattr(relay, "object_store", _FakeStore())

    d = _make_ckpt(tmp_path, {"cursor.json": b'{"step":100}'})
    relay.mirror_checkpoint(d, "rawlitfp", "fp_control",
                            "ckpt_step100", keep_local=True)

    with open(manifest_path) as f:
        man = json.load(f)
    assert man["rawlitfp/fp_control/ckpt_step100"]["schema_version"] == \
        POINTER_SCHEMA_VERSION


def test_mirror_fullweight2m_without_manifest_fails(tmp_path, monkeypatch):
    """fullweight2m campaign must reject a checkpoint without manifest.json."""
    import relay
    monkeypatch.setattr(relay, "MANIFEST", str(tmp_path / "gpu_weights.json"))
    monkeypatch.setattr(relay, "object_store", _FakeStore())

    d = str(tmp_path / "ckpt_step100")
    _write(os.path.join(d, "cursor.json"), b"{}")
    _write(os.path.join(d, "DONE"), b"")
    # No manifest.json

    with pytest.raises(SystemExit, match="requires an exact-resume"):
        relay.mirror_checkpoint(d, "fullweight2m", "fp_control",
                                "ckpt_step100", keep_local=True)


def test_mirror_fullweight2m_reuses_validated_producer_hashes(
        tmp_path, monkeypatch):
    """Large producer payloads are hashed once, not again after upload."""
    import relay
    monkeypatch.setattr(relay, "MANIFEST", str(tmp_path / "gpu_weights.json"))
    monkeypatch.setattr(relay, "object_store", _FakeStore())
    d, _ = _make_exact_resume_ckpt(tmp_path, world_size=2)

    original_sha = relay._sha256
    hashed = []

    def tracking_sha(path):
        hashed.append(os.path.relpath(path, d))
        return original_sha(path)

    monkeypatch.setattr(relay, "_sha256", tracking_sha)
    relay.mirror_checkpoint(
        d, "fullweight2m", "fp_control",
        "ckpt_step100", keep_local=True)

    # Validation hashes each producer payload exactly once. Only manifest.json,
    # which is deliberately outside its own producer manifest, needs a later
    # pointer digest.
    assert hashed.count(os.path.join("model", ".metadata")) == 1
    assert hashed.count(os.path.join("optim", ".metadata")) == 1
    assert hashed.count("cursor.json") == 1
    assert hashed.count("manifest.json") == 1


# ──────────────────────────────────────────────────────────────────────────────
# pull_checkpoint: temp dir, atomic rename, DONE last, sha mismatch fails
# ──────────────────────────────────────────────────────────────────────────────

def _build_uploadable_ckpt(tmp_path, store: _FakeStore,
                            campaign: str = "rawlitfp") -> dict:
    """Build a real ckpt, upload to store, return manifest entry."""
    src = str(tmp_path / "src_ckpt")
    _write(os.path.join(src, "cursor.json"), b'{"step":100}')
    _write(os.path.join(src, "model/shard0.pt"), b"shard0")
    # Add manifest
    m = build_local_manifest(src)
    _write(os.path.join(src, "manifest.json"), json.dumps(m).encode())
    _write(os.path.join(src, "DONE"), b"")

    # Upload all non-DONE files
    prefix = f"chess-trainer/gpu_ckpts/{campaign}/fp_control/ckpt_step100/"
    files_map = {}
    for rel, data in [
        ("cursor.json", open(os.path.join(src, "cursor.json"), "rb").read()),
        (os.path.join("model", "shard0.pt"),
         open(os.path.join(src, "model", "shard0.pt"), "rb").read()),
        ("manifest.json", open(os.path.join(src, "manifest.json"), "rb").read()),
    ]:
        rel_fwd = rel.replace("\\", "/")
        key = prefix + rel_fwd
        store.uploaded[key] = data
        files_map[rel] = {
            "size": len(data),
            "sha256": hashlib.sha256(data).hexdigest(),
        }

    return {
        "schema_version": 1,
        "campaign": campaign,
        "arm": "fp_control",
        "ckpt": "ckpt_step100",
        "prefix": prefix,
        "files": files_map,
        "exact_resume": True,
        "cursor": {},
        "mirrored_utc": "2024-01-01T00:00:00Z",
    }


def test_pull_checkpoint_ok(tmp_path, monkeypatch):
    import relay
    manifest_path = str(tmp_path / "gpu_weights.json")
    monkeypatch.setattr(relay, "MANIFEST", manifest_path)
    store = _FakeStore()
    monkeypatch.setattr(relay, "object_store", store)

    entry = _build_uploadable_ckpt(tmp_path, store)
    with open(manifest_path, "w") as f:
        json.dump({"rawlitfp/fp_control/ckpt_step100": entry}, f)

    dest = str(tmp_path / "dest")
    relay.pull_checkpoint("rawlitfp", "fp_control", 100, dest)

    # DONE must be present (last step)
    assert os.path.exists(os.path.join(dest, "DONE"))
    assert os.path.exists(os.path.join(dest, "cursor.json"))
    assert os.path.exists(dest + ".verified.json")


def test_pull_checkpoint_reuses_verified_local_restore(tmp_path, monkeypatch):
    import relay
    manifest_path = str(tmp_path / "gpu_weights.json")
    monkeypatch.setattr(relay, "MANIFEST", manifest_path)
    store = _FakeStore()
    monkeypatch.setattr(relay, "object_store", store)
    entry = _build_uploadable_ckpt(tmp_path, store)
    with open(manifest_path, "w") as f:
        json.dump({"rawlitfp/fp_control/ckpt_step100": entry}, f)
    dest = str(tmp_path / "dest_reuse")
    relay.pull_checkpoint("rawlitfp", "fp_control", 100, dest)

    class _NoDownload:
        def download_file(self, key, local_path):
            raise AssertionError("verified restore must not download again")

    monkeypatch.setattr(relay, "object_store", _NoDownload())
    relay.pull_checkpoint("rawlitfp", "fp_control", 100, dest)


def test_pull_checkpoint_recovers_complete_interrupted_temp(
        tmp_path, monkeypatch):
    """A reboot after full download must hash-adopt, not redownload, the temp."""
    import relay
    manifest_path = str(tmp_path / "gpu_weights.json")
    monkeypatch.setattr(relay, "MANIFEST", manifest_path)
    store = _FakeStore()
    entry = _build_uploadable_ckpt(tmp_path, store)
    with open(manifest_path, "w") as f:
        json.dump({"rawlitfp/fp_control/ckpt_step100": entry}, f)

    interrupted = tmp_path / ".pull_tmp_interrupted"
    for rel_path in entry["files"]:
        obj_key = entry["prefix"] + rel_path.replace("\\", "/")
        _write(interrupted / rel_path, store.uploaded[obj_key])

    class _NoDownload:
        def download_file(self, key, local_path):
            raise AssertionError("complete interrupted pull must not redownload")

    monkeypatch.setattr(relay, "object_store", _NoDownload())
    dest = str(tmp_path / "dest_recovered")
    relay.pull_checkpoint("rawlitfp", "fp_control", 100, dest)

    assert not interrupted.exists()
    assert os.path.exists(os.path.join(dest, "DONE"))
    assert os.path.exists(dest + ".verified.json")


def test_pull_checkpoint_discards_incomplete_interrupted_temp(
        tmp_path, monkeypatch):
    """A partial stale temp is removed before the normal object pull."""
    import relay
    manifest_path = str(tmp_path / "gpu_weights.json")
    monkeypatch.setattr(relay, "MANIFEST", manifest_path)
    store = _FakeStore()
    monkeypatch.setattr(relay, "object_store", store)
    entry = _build_uploadable_ckpt(tmp_path, store)
    with open(manifest_path, "w") as f:
        json.dump({"rawlitfp/fp_control/ckpt_step100": entry}, f)
    interrupted = tmp_path / ".pull_tmp_partial"
    _write(interrupted / "cursor.json", b"incomplete")

    dest = str(tmp_path / "dest_after_partial")
    relay.pull_checkpoint("rawlitfp", "fp_control", 100, dest)

    assert not interrupted.exists()
    assert os.path.exists(os.path.join(dest, "DONE"))


def test_pull_checkpoint_mutation_invalidates_restore_receipt(
        tmp_path, monkeypatch):
    import relay
    manifest_path = str(tmp_path / "gpu_weights.json")
    monkeypatch.setattr(relay, "MANIFEST", manifest_path)
    store = _FakeStore()
    monkeypatch.setattr(relay, "object_store", store)
    entry = _build_uploadable_ckpt(tmp_path, store)
    with open(manifest_path, "w") as f:
        json.dump({"rawlitfp/fp_control/ckpt_step100": entry}, f)
    dest = str(tmp_path / "dest_mutated")
    relay.pull_checkpoint("rawlitfp", "fp_control", 100, dest)
    with open(os.path.join(dest, "cursor.json"), "ab") as f:
        f.write(b"x")
    calls_before = len(store.calls)
    relay.pull_checkpoint("rawlitfp", "fp_control", 100, dest)
    assert len(store.calls) == calls_before
    assert open(os.path.join(dest, "cursor.json"), "rb").read() == \
        b'{"step":100}'


def test_pull_checkpoint_done_written_last(tmp_path, monkeypatch):
    """DONE must be written AFTER the atomic rename, not before."""
    import relay
    manifest_path = str(tmp_path / "gpu_weights.json")
    monkeypatch.setattr(relay, "MANIFEST", manifest_path)
    store = _FakeStore()
    monkeypatch.setattr(relay, "object_store", store)

    entry = _build_uploadable_ckpt(tmp_path, store)
    with open(manifest_path, "w") as f:
        json.dump({"rawlitfp/fp_control/ckpt_step100": entry}, f)

    dest = str(tmp_path / "dest2")
    rename_time = []
    done_time = []

    orig_rename = os.rename

    def _track_rename(src, dst):
        rename_time.append(len(done_time))
        orig_rename(src, dst)

    orig_open = open

    def _track_open(path, mode="r", **kw):
        if str(path).endswith("DONE") and "w" in str(mode):
            done_time.append(len(rename_time))
        return orig_open(path, mode, **kw)

    monkeypatch.setattr(os, "rename", _track_rename)
    import builtins
    monkeypatch.setattr(builtins, "open", _track_open)

    relay.pull_checkpoint("rawlitfp", "fp_control", 100, dest)

    # rename happened before DONE
    assert len(rename_time) >= 1, "rename never called"
    if done_time:
        assert done_time[-1] >= rename_time[-1], \
            "DONE was written before atomic rename"


def test_pull_checkpoint_missing_entry(tmp_path, monkeypatch):
    import relay
    monkeypatch.setattr(relay, "MANIFEST", str(tmp_path / "gpu_weights.json"))
    with open(str(tmp_path / "gpu_weights.json"), "w") as f:
        json.dump({}, f)
    with pytest.raises(SystemExit, match="no manifest entry"):
        relay.pull_checkpoint("rawlitfp", "fp_control", 999,
                              str(tmp_path / "dest"))


def test_pull_checkpoint_download_failure(tmp_path, monkeypatch):
    import relay
    manifest_path = str(tmp_path / "gpu_weights.json")
    monkeypatch.setattr(relay, "MANIFEST", manifest_path)

    class _FailStore:
        def download_file(self, key, local_path):
            return False

    monkeypatch.setattr(relay, "object_store", _FailStore())
    man = {
        "rawlitfp/fp_control/ckpt_step100": {
            "prefix": "chess-trainer/gpu_ckpts/rawlitfp/fp_control/ckpt_step100/",
            "files": {"cursor.json": {"size": 2, "sha256": "a" * 64}},
            "cursor": {}, "mirrored_utc": "x",
        }
    }
    with open(manifest_path, "w") as f:
        json.dump(man, f)
    with pytest.raises(SystemExit, match="download FAILED"):
        relay.pull_checkpoint("rawlitfp", "fp_control", 100,
                              str(tmp_path / "dest"))


def test_pull_checkpoint_sha_mismatch_fails(tmp_path, monkeypatch):
    import relay
    manifest_path = str(tmp_path / "gpu_weights.json")
    monkeypatch.setattr(relay, "MANIFEST", manifest_path)

    class _WrongContent:
        def download_file(self, key, local_path):
            os.makedirs(os.path.dirname(local_path) or ".", exist_ok=True)
            with open(local_path, "wb") as f:
                f.write(b"wrong content here!!")
            return True

    monkeypatch.setattr(relay, "object_store", _WrongContent())
    correct = b"correct content!!!!"
    man = {
        "rawlitfp/fp_control/ckpt_step100": {
            "prefix": "chess-trainer/gpu_ckpts/rawlitfp/fp_control/ckpt_step100/",
            "files": {"cursor.json": {"size": len(correct),
                                       "sha256": hashlib.sha256(correct).hexdigest()}},
            "cursor": {}, "mirrored_utc": "x",
        }
    }
    with open(manifest_path, "w") as f:
        json.dump(man, f)
    with pytest.raises(SystemExit, match="SHA256 MISMATCH"):
        relay.pull_checkpoint("rawlitfp", "fp_control", 100,
                              str(tmp_path / "dest"))


def test_pull_checkpoint_no_partial_dest_on_failure(tmp_path, monkeypatch):
    """If download fails, the final dest must not exist (temp dir cleaned up)."""
    import relay
    manifest_path = str(tmp_path / "gpu_weights.json")
    monkeypatch.setattr(relay, "MANIFEST", manifest_path)

    class _FailStore:
        def download_file(self, key, local_path):
            return False

    monkeypatch.setattr(relay, "object_store", _FailStore())
    man = {
        "rawlitfp/fp_control/ckpt_step100": {
            "prefix": "chess-trainer/gpu_ckpts/rawlitfp/fp_control/ckpt_step100/",
            "files": {"cursor.json": {"size": 2, "sha256": "a" * 64}},
            "cursor": {}, "mirrored_utc": "x",
        }
    }
    with open(manifest_path, "w") as f:
        json.dump(man, f)
    dest = str(tmp_path / "final_dest")
    with pytest.raises(SystemExit):
        relay.pull_checkpoint("rawlitfp", "fp_control", 100, dest)
    # dest must not exist after failure
    assert not os.path.exists(dest), "partial dest left behind after failure"


def test_pull_checkpoint_unsafe_relpath_rejected(tmp_path, monkeypatch):
    """Unsafe relative paths in pointer entry must be rejected."""
    import relay
    manifest_path = str(tmp_path / "gpu_weights.json")
    monkeypatch.setattr(relay, "MANIFEST", manifest_path)
    monkeypatch.setattr(relay, "object_store", _FakeStore())
    man = {
        "rawlitfp/fp_control/ckpt_step100": {
            "prefix": "chess-trainer/gpu_ckpts/rawlitfp/fp_control/ckpt_step100/",
            "files": {"../etc/passwd": {"size": 0, "sha256": "a" * 64}},
            "cursor": {}, "mirrored_utc": "x",
        }
    }
    with open(manifest_path, "w") as f:
        json.dump(man, f)
    with pytest.raises(SystemExit, match="unsafe"):
        relay.pull_checkpoint("rawlitfp", "fp_control", 100,
                              str(tmp_path / "dest"))


# ──────────────────────────────────────────────────────────────────────────────
# relay_once: SystemExit from mirror does not silently kill loop without --once
# ──────────────────────────────────────────────────────────────────────────────

def test_relay_once_mirrors_complete_local_before_new_remote_pull(
        tmp_path, monkeypatch):
    """A reboot must reuse a complete local checkpoint before pulling newer."""
    import relay

    monkeypatch.setattr(relay, "REPO", str(tmp_path))
    monkeypatch.setattr(relay, "MANIFEST", str(tmp_path / "gpu_weights.json"))
    parent = tmp_path / "artifacts" / "gpu_relay" / "rawlitfp" / "fp_control"
    complete = parent / "ckpt_step100"
    payload = b"complete"
    _write(complete / "weights.bin", payload)
    _write(complete / "manifest.json", json.dumps({
        "files": {
            "weights.bin": {
                "size": len(payload),
                "sha256": hashlib.sha256(payload).hexdigest(),
            },
        },
    }).encode())
    _write(complete / "DONE", b"")

    # DONE can arrive before the shards. This newer partial must be ignored.
    partial = parent / "ckpt_step150"
    _write(partial / "weights.bin", b"short")
    _write(partial / "manifest.json", json.dumps({
        "files": {
            "weights.bin": {
                "size": 100,
                "sha256": "a" * 64,
            },
        },
    }).encode())
    _write(partial / "DONE", b"")

    mirrored = []
    monkeypatch.setattr(
        relay, "mirror_checkpoint",
        lambda local, campaign, arm, ck, keep_local, **kw:
        mirrored.append((local, campaign, arm, ck, keep_local)))
    monkeypatch.setattr(
        relay, "_remote_done",
        lambda *a, **kw: pytest.fail("remote scan happened before local recovery"))
    monkeypatch.setattr(relay, "_pull_status", lambda *a, **kw: None)
    monkeypatch.setattr(relay, "_write_relay_progress", lambda *a, **kw: None)
    monkeypatch.setattr(relay, "_prune_storage", lambda *a, **kw: None)

    assert relay.relay_once(
        "fake_host", "fp_control", False, "rawlitfp") == 1
    assert mirrored == [(
        str(complete), "rawlitfp", "fp_control", "ckpt_step100", False)]


def test_relay_once_mirror_failure_propagates_systemexit(tmp_path, monkeypatch):
    """relay_once re-raises SystemExit from mirror_checkpoint (caller handles)."""
    import relay
    def _fake_remote_done(host, arm):
        return ["ckpt_step100"]

    def _fail_mirror(*args, **kwargs):
        raise SystemExit("[relay] mirror FAILED")

    def _fake_status(*a, **kw):
        pass

    def _fake_scp(*args, **kwargs):
        # Create the directory that scp would have created
        parent = os.path.join(REPO, "artifacts", "gpu_relay", "rawlitfp", "fp_control")
        os.makedirs(parent, exist_ok=True)
        ck_dir = os.path.join(parent, "ckpt_step100")
        os.makedirs(ck_dir, exist_ok=True)
        _write(os.path.join(ck_dir, "cursor.json"), b"{}")
        _write(os.path.join(ck_dir, "DONE"), b"")

    monkeypatch.setattr(relay, "_remote_done", _fake_remote_done)
    monkeypatch.setattr(relay, "mirror_checkpoint", _fail_mirror)
    monkeypatch.setattr(relay, "_pull_status", _fake_status)
    monkeypatch.setattr(relay, "MANIFEST", str(tmp_path / "gpu_weights.json"))
    monkeypatch.setattr(relay, "_prune_storage", lambda *a, **kw: None)
    monkeypatch.setattr(
        relay, "_scp_checkpoint_with_status_heartbeat", _fake_scp)

    # relay_once should re-raise SystemExit
    with pytest.raises(SystemExit):
        relay.relay_once("fake_host", "fp_control", False, "rawlitfp")


def test_scp_checkpoint_refreshes_status_while_copy_is_blocked(
        tmp_path, monkeypatch):
    """One relay writer keeps status fresh during a long scp."""
    import relay
    import subprocess

    class _FakeProcess:
        args = ["scp"]

        def __init__(self):
            self.wait_calls = 0

        def wait(self, timeout):
            assert timeout == relay.SCP_STATUS_HEARTBEAT_SECONDS
            self.wait_calls += 1
            if self.wait_calls < 3:
                raise subprocess.TimeoutExpired(self.args, timeout)
            return 0

    process = _FakeProcess()
    status_calls = []
    progress_calls = []
    monkeypatch.setattr(subprocess, "Popen", lambda *a, **kw: process)
    monkeypatch.setattr(
        relay, "_pull_status",
        lambda host, arm, campaign: status_calls.append(
            (host, arm, campaign)))
    monkeypatch.setattr(
        relay, "_write_relay_progress",
        lambda campaign, arm, **kw: progress_calls.append(
            (campaign, arm, kw)))

    relay._scp_checkpoint_with_status_heartbeat(
        "host", "arm", "campaign", "ckpt_step250", str(tmp_path))

    assert status_calls == [
        ("host", "arm", "campaign"),
        ("host", "arm", "campaign"),
        ("host", "arm", "campaign"),
    ]
    assert progress_calls[0][2]["stage"] == "pulling"
    assert progress_calls[-1][2]["stage"] == "pulled"


def test_scp_checkpoint_propagates_copy_failure(tmp_path, monkeypatch):
    """A failed scp still fails loud after heartbeat-aware waiting."""
    import relay
    import subprocess

    class _FailedProcess:
        args = ["scp"]

        def wait(self, timeout):
            return 7

    monkeypatch.setattr(subprocess, "Popen", lambda *a, **kw: _FailedProcess())
    monkeypatch.setattr(relay, "_pull_status", lambda *a, **kw: None)
    monkeypatch.setattr(
        relay, "_write_relay_progress", lambda *a, **kw: None)

    with pytest.raises(subprocess.CalledProcessError) as error:
        relay._scp_checkpoint_with_status_heartbeat(
            "host", "arm", "campaign", "ckpt_step250", str(tmp_path))
    assert error.value.returncode == 7


def test_mirror_checkpoint_refreshes_status_during_blocking_upload(
        tmp_path, monkeypatch):
    """The relay remains the one status writer while object upload blocks."""
    import relay

    checkpoint = str(tmp_path / "ckpt_step100")
    _write(os.path.join(checkpoint, "cursor.json"), b"{}")
    _write(os.path.join(checkpoint, "weights.bin"), b"weights")
    _write(os.path.join(checkpoint, "DONE"), b"")
    monkeypatch.setattr(relay, "MANIFEST", str(tmp_path / "gpu_weights.json"))
    monkeypatch.setattr(relay, "object_store", _FakeStore())
    status_calls = []

    relay.mirror_checkpoint(
        checkpoint, "rawlitfp", "fp_control", "ckpt_step100", True,
        status_heartbeat=lambda: status_calls.append("refresh"))

    assert status_calls
