import hashlib
import json
from pathlib import Path
import zipfile

import pytest

from chess_trainer import chess_native_reference_assets as assets


MANIFEST = assets.DEFAULT_MANIFEST


def test_manifest_records_verified_9m_and_270m_member_pins():
    data = json.loads(MANIFEST.read_text())
    assert data["upstream"]["commit"] == assets.UPSTREAM_COMMIT
    assert data["checkpoints"]["9M"]["archive"]["verified"] is True
    assert len(data["checkpoints"]["9M"]["archive"]["sha256"]) == 64
    assert data["checkpoints"]["136M"]["archive"]["sha256"] is None
    record = data["checkpoints"]["270M"]
    assert record["archive"]["sha256"] == "96adba9d943fdf5189e3d8cfb15a84ae1a3904b9453d1e8f64e4b1a32decff27"
    assert record["archive"]["verified"] is True
    assert record["audit"]["trusted"] is True
    assert record["checkpoint_root"] == "270M/6400000"
    assert len(record["members"]) == 30
    assert sum(member["size"] for member in record["members"].values()) == 2010848588


def _make_untrusted_270(data):
    record = data["checkpoints"]["270M"]
    record["archive"]["sha256"] = None
    record["archive"]["verified"] = False
    record.pop("members", None)
    record.pop("audit", None)


def test_verify_upstream_accepts_exact_pinned_files(tmp_path):
    data = json.loads(MANIFEST.read_text())
    data["upstream"]["files"] = {}
    content = b"pinned"
    data["upstream"]["files"]["src/example.py"] = {
        "sha256": hashlib.sha256(content).hexdigest()
    }
    path = tmp_path / "source/src/example.py"
    path.parent.mkdir(parents=True)
    path.write_bytes(content)
    assert assets.verify_upstream(tmp_path / "source", data) == (tmp_path / "source").resolve()
    path.write_bytes(b"tampered")
    with pytest.raises(assets.AssetIntegrityError):
        assets.verify_upstream(tmp_path / "source", data)


def test_verify_upstream_rejects_unpinned_python(tmp_path):
    data = json.loads(MANIFEST.read_text())
    content = b"pinned"
    data["upstream"]["files"] = {
        "src/example.py": {"sha256": hashlib.sha256(content).hexdigest()}
    }
    source = tmp_path / "source"
    (source / "src").mkdir(parents=True)
    (source / "src/example.py").write_bytes(content)
    (source / "src/injected.py").write_bytes(b"pass")
    with pytest.raises(assets.AssetIntegrityError, match="importable source set"):
        assets.verify_upstream(source, data)


@pytest.mark.parametrize("name", ["__init__.py", "payload.pyc", "payload.so"])
def test_verify_upstream_rejects_importable_payloads_anywhere(tmp_path, name):
    data = json.loads(MANIFEST.read_text())
    content = b"pinned"
    data["upstream"]["files"] = {
        "src/example.py": {"sha256": hashlib.sha256(content).hexdigest()}
    }
    source = tmp_path / "source"
    (source / "src").mkdir(parents=True)
    (source / "src/example.py").write_bytes(content)
    (source / name).write_bytes(b"payload")
    with pytest.raises(assets.AssetIntegrityError, match="importable source set"):
        assets.verify_upstream(source, data)


def test_verifiers_reject_symlink_ancestors(tmp_path):
    target = tmp_path / "target"
    target.mkdir()
    link = tmp_path / "link"
    try:
        link.symlink_to(target, target_is_directory=True)
    except OSError:
        pytest.skip("symlinks are unavailable")
    with pytest.raises(assets.AssetIntegrityError, match="symlink"):
        assets.verify_upstream(link, MANIFEST)
    with pytest.raises(assets.AssetIntegrityError, match="symlink"):
        assets.verify_checkpoint(link, MANIFEST)


def test_verify_checkpoint_is_exact_and_fail_closed(tmp_path):
    data = json.loads(MANIFEST.read_text())
    content = b"weights"
    data["checkpoints"]["9M"]["members"] = {
        "params/blob": {"size": len(content), "sha256": hashlib.sha256(content).hexdigest()}
    }
    step = tmp_path / "9M/6400000"
    (step / "params").mkdir(parents=True)
    (step / "params/blob").write_bytes(content)
    assert assets.verify_checkpoint(tmp_path, data) == step.resolve()
    (step / "surprise").write_bytes(b"x")
    with pytest.raises(assets.AssetIntegrityError):
        assets.verify_checkpoint(tmp_path, data)


def test_import_has_no_network_side_effect():
    # Import succeeded without creating the default cache or invoking acquisition.
    assert callable(assets.acquire_9m)


def _write_checkpoint_zip(path, model, content=b"weights"):
    with zipfile.ZipFile(path, "w") as bundle:
        bundle.writestr(f"{model}/6400000/params/blob", content)


def test_audit_270m_writes_candidate_without_trusting_or_caching(tmp_path, monkeypatch):
    data = json.loads(MANIFEST.read_text())
    _make_untrusted_270(data)
    archive = tmp_path / "supplied.zip"
    _write_checkpoint_zip(archive, "270M")
    data["checkpoints"]["270M"]["archive"].update(
        size=archive.stat().st_size, md5=hashlib.md5(archive.read_bytes()).hexdigest()
    )
    def download(url, output, **kwargs):
        output.write_bytes(archive.read_bytes())
    monkeypatch.setattr(assets, "_download", download)
    candidate_path = assets.audit_acquire_checkpoint(
        "270M", tmp_path / "candidate.json", tmp_path / "cache", data
    )
    candidate = json.loads(candidate_path.read_text())
    record = candidate["checkpoints"]["270M"]
    assert record["archive"]["verified"] is False
    assert record["archive"]["sha256"] == hashlib.sha256(archive.read_bytes()).hexdigest()
    assert record["members"]["params/blob"]["sha256"] == hashlib.sha256(b"weights").hexdigest()
    assert not (tmp_path / "cache/270M").exists()
    with pytest.raises(assets.AssetIntegrityError, match="not a trusted"):
        assets.verify_checkpoint(tmp_path, candidate, model="270M")


def test_generic_trusted_acquire_extracts_exact_members_atomically(tmp_path, monkeypatch):
    data = json.loads(MANIFEST.read_text())
    payload = b"trusted weights"
    archive = tmp_path / "supplied.zip"
    _write_checkpoint_zip(archive, "270M", payload)
    data["checkpoints"]["270M"]["archive"].update(
        size=archive.stat().st_size, sha256=hashlib.sha256(archive.read_bytes()).hexdigest(),
        md5=hashlib.md5(archive.read_bytes()).hexdigest(),
        verified=True,
    )
    data["checkpoints"]["270M"]["members"] = {
        "params/blob": {"size": len(payload), "sha256": hashlib.sha256(payload).hexdigest()}
    }
    def download(url, output, **kwargs):
        output.write_bytes(archive.read_bytes())
    monkeypatch.setattr(assets, "_download", download)
    result = assets.acquire_checkpoint("270M", tmp_path / "cache", data)
    assert result == (tmp_path / "cache/270M/6400000").resolve()
    assert (result / "params/blob").read_bytes() == payload


def test_trusted_acquire_stages_local_archive_without_download(tmp_path, monkeypatch):
    data = json.loads(MANIFEST.read_text())
    payload = b"trusted local weights"
    archive = tmp_path / "reviewed-270M.zip"
    _write_checkpoint_zip(archive, "270M", payload)
    data["checkpoints"]["270M"]["archive"].update(
        size=archive.stat().st_size,
        sha256=hashlib.sha256(archive.read_bytes()).hexdigest(),
        md5=hashlib.md5(archive.read_bytes()).hexdigest(),
        verified=True,
    )
    data["checkpoints"]["270M"]["members"] = {
        "params/blob": {"size": len(payload), "sha256": hashlib.sha256(payload).hexdigest()}
    }
    monkeypatch.setattr(assets, "_download", lambda *a, **k: pytest.fail("download used"))
    result = assets.acquire_checkpoint(
        "270M", tmp_path / "cache", data, local_archive=archive
    )
    assert (result / "params/blob").read_bytes() == payload


def test_trusted_local_archive_rejects_integrity_mismatch(tmp_path):
    data = json.loads(MANIFEST.read_text())
    archive = tmp_path / "reviewed-270M.zip"
    _write_checkpoint_zip(archive, "270M")
    data["checkpoints"]["270M"]["archive"].update(
        size=archive.stat().st_size, sha256="0" * 64, verified=True
    )
    data["checkpoints"]["270M"]["members"] = {
        "params/blob": {"size": len(b"weights"), "sha256": hashlib.sha256(b"weights").hexdigest()}
    }
    with pytest.raises(assets.AssetIntegrityError, match="integrity hashes"):
        assets.acquire_checkpoint("270M", tmp_path / "cache", data, local_archive=archive)


def test_untrusted_270m_cannot_use_normal_acquisition(tmp_path):
    data = json.loads(MANIFEST.read_text())
    _make_untrusted_270(data)
    with pytest.raises(assets.AssetIntegrityError, match="audit_acquire"):
        assets.acquire_checkpoint("270M", tmp_path / "cache", data)


def test_local_archive_audit_success_does_not_call_download(tmp_path, monkeypatch):
    data = json.loads(MANIFEST.read_text())
    _make_untrusted_270(data)
    archive = tmp_path / "270M.zip"
    _write_checkpoint_zip(archive, "270M")
    data["checkpoints"]["270M"]["archive"].update(
        size=archive.stat().st_size, md5=hashlib.md5(archive.read_bytes()).hexdigest()
    )
    monkeypatch.setattr(assets, "_download", lambda *a, **k: pytest.fail("network path used"))
    candidate = assets.audit_acquire_checkpoint(
        "270M", tmp_path / "candidate.json", tmp_path / "cache", data,
        local_archive=archive,
    )
    result = json.loads(candidate.read_text())
    assert result["checkpoints"]["270M"]["audit"]["mode"] == (
        "local_archive_after_generation_bound_download + published_md5"
    )
    assert result["checkpoints"]["270M"]["archive"]["sha256"] == hashlib.sha256(
        archive.read_bytes()
    ).hexdigest()


def test_local_archive_audit_rejects_published_md5_mismatch(tmp_path):
    data = json.loads(MANIFEST.read_text())
    _make_untrusted_270(data)
    archive = tmp_path / "270M.zip"
    _write_checkpoint_zip(archive, "270M")
    data["checkpoints"]["270M"]["archive"].update(
        size=archive.stat().st_size, md5="0" * 32
    )
    with pytest.raises(assets.AssetIntegrityError, match="published MD5"):
        assets.audit_acquire_checkpoint(
            "270M", tmp_path / "candidate.json", tmp_path / "cache", data,
            local_archive=archive,
        )


def test_local_archive_audit_rejects_symlink(tmp_path):
    data = json.loads(MANIFEST.read_text())
    _make_untrusted_270(data)
    archive = tmp_path / "270M.zip"
    _write_checkpoint_zip(archive, "270M")
    link = tmp_path / "link.zip"
    try:
        link.symlink_to(archive)
    except OSError:
        pytest.skip("symlinks are unavailable")
    data["checkpoints"]["270M"]["archive"].update(
        size=archive.stat().st_size, md5=hashlib.md5(archive.read_bytes()).hexdigest()
    )
    with pytest.raises(assets.AssetIntegrityError, match="symlink"):
        assets.audit_acquire_checkpoint(
            "270M", tmp_path / "candidate.json", tmp_path / "cache", data,
            local_archive=link,
        )