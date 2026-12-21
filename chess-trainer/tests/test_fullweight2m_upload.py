import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from chess_trainer import fullweight2m_upload as m


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _write_json(path: Path, value: dict):
    path.write_text(json.dumps(value))


def _export_tree(tmp_path: Path):
    root = tmp_path / "ckpt_step15625"
    hf = root / "hf_export"
    hf.mkdir(parents=True)
    (root / "DONE").touch()
    (hf / "EXPORT_DONE").touch()
    (hf / "model-00001-of-00001.safetensors").write_bytes(b"weights")
    _write_json(hf / "config.json", {"model_type": "qwen3"})
    (hf / "tokenizer.json").write_text("{}")
    files = {
        path.name: {"size": path.stat().st_size, "sha256": _sha(path)}
        for path in sorted(hf.iterdir())
        if path.name not in ("export_provenance.json", "EXPORT_DONE")
    }
    corpus_sha = "c" * 64
    cursor = {
        "step": 15625,
        "rows_consumed": 2_000_000,
        "data_sha256": corpus_sha,
        "data_n_rows": 2_000_000,
        "init": "Qwen/Qwen3-8B",
        "init_revision": "b" * 40,
        "lora_rank": 0,
        "hf_exported": True,
    }
    _write_json(root / "cursor.json", cursor)
    _write_json(root / "manifest.json", {"world_size": 8, "files": {}})
    _write_json(hf / "export_provenance.json", {
        "source_step": 15625,
        "source_rows_consumed": 2_000_000,
        "source_data_sha256": corpus_sha,
        "dtype": "bfloat16",
        "files_before_provenance": files,
    })
    report = {
        "corpus_sha256": corpus_sha,
        "base_revision": "b" * 40,
    }
    return root, report


@pytest.fixture
def fake_manifest_validator(monkeypatch):
    monkeypatch.setattr(
        m, "_load_train_fp",
        lambda: SimpleNamespace(validate_manifest=lambda *a, **k: []))


def test_validate_final_export_accepts_bound_tree(
        tmp_path, fake_manifest_validator):
    root, report = _export_tree(tmp_path)
    out = m.validate_final_export(
        str(root), report, min_weight_bytes=1, max_weight_bytes=100)
    assert out["step"] == 15625
    assert out["rows_consumed"] == 2_000_000
    assert out["weight_bytes"] == len(b"weights")
    assert len(out["export_tree_sha256"]) == 64


def test_validate_final_export_rejects_corpus_mismatch(
        tmp_path, fake_manifest_validator):
    root, report = _export_tree(tmp_path)
    report["corpus_sha256"] = "d" * 64
    with pytest.raises(SystemExit, match="corpus identity mismatch"):
        m.validate_final_export(
            str(root), report, min_weight_bytes=1, max_weight_bytes=100)


def test_validate_final_export_rejects_inventory_tamper(
        tmp_path, fake_manifest_validator):
    root, report = _export_tree(tmp_path)
    (root / "hf_export" / "tokenizer.json").write_text('{"tampered":true}')
    with pytest.raises(SystemExit, match="inventory/hash mismatch"):
        m.validate_final_export(
            str(root), report, min_weight_bytes=1, max_weight_bytes=100)


def test_validate_final_export_rejects_non_bf16(
        tmp_path, fake_manifest_validator):
    root, report = _export_tree(tmp_path)
    prov_path = root / "hf_export" / "export_provenance.json"
    prov = json.loads(prov_path.read_text())
    prov["dtype"] = "float32"
    _write_json(prov_path, prov)
    with pytest.raises(SystemExit, match="not BF16"):
        m.validate_final_export(
            str(root), report, min_weight_bytes=1, max_weight_bytes=100)


def test_validate_final_export_rejects_undersized_production_weights(
        tmp_path, fake_manifest_validator):
    root, report = _export_tree(tmp_path)
    with pytest.raises(SystemExit, match="outside the Qwen3-8B range"):
        m.validate_final_export(str(root), report)


def test_tree_digest_is_stable():
    a = {"b": {"size": 2, "sha256": "2"},
         "a": {"size": 1, "sha256": "1"}}
    b = {"a": {"sha256": "1", "size": 1},
         "b": {"sha256": "2", "size": 2}}
    assert m._tree_digest(a) == m._tree_digest(b)


def test_provider_get_retries_transient_timeout(monkeypatch):
    calls = []

    class FakeFireworks:
        def _get(self, path):
            calls.append(path)
            if len(calls) < 3:
                raise TimeoutError("transient")
            return {"state": "READY"}

    publisher = object.__new__(m.FireworksPublisher)
    publisher.fw = FakeFireworks()
    monkeypatch.setattr(m.time, "sleep", lambda _seconds: None)
    assert publisher._get_retry("/v1/model") == {"state": "READY"}
    assert calls == ["/v1/model", "/v1/model", "/v1/model"]


def test_reactivate_reuses_ready_model_and_returns_capped_deployment(
        monkeypatch):
    publisher = object.__new__(m.FireworksPublisher)
    publisher.fw = object()
    monkeypatch.setattr(
        publisher, "_get_retry", lambda _path: {"state": "READY"})
    monkeypatch.setattr(
        publisher,
        "_ensure_deployment",
        lambda model, model_id: (
            "accounts/a/deployments/d",
            {"minReplicaCount": 0, "maxReplicaCount": 1},
        ),
    )

    result = publisher.reactivate("accounts/a/models/model-id")

    assert result["sampler_path"] == (
        "fireworks://accounts/a/models/model-id#"
        "accounts/a/deployments/d"
    )
    assert result["quiescence"]["min_replica_count"] == 0
    assert result["quiescence"]["max_replica_count"] == 1


def test_reactivate_rejects_model_that_is_not_ready(monkeypatch):
    publisher = object.__new__(m.FireworksPublisher)
    publisher.fw = object()
    monkeypatch.setattr(
        publisher, "_get_retry", lambda _path: {"state": "UPDATING"})

    with pytest.raises(SystemExit, match="not READY"):
        publisher.reactivate("accounts/a/models/model-id")