"""Validated fullweight2m checkpoint export and Fireworks publication.

This module is deliberately separate from the training controller.  It never
launches Lambda and never mutates the serving default.  It:

1. validates a relay-restored exact-resume checkpoint and its final HF export;
2. uploads the complete HF file set as one Fireworks custom-base batch;
3. creates/reuses one max-one-replica deployment and patches it to min=0;
4. returns provider evidence for append-only checkpoint registration.

All provider calls are behind ``FireworksPublisher`` so the orchestration can
be tested without paid APIs.
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any


MIN_QWEN8B_BF16_BYTES = 12_000_000_000
MAX_QWEN8B_BF16_BYTES = 24_000_000_000


def _sha256(path: str | os.PathLike[str]) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(8 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _tree_digest(entries: dict[str, dict]) -> str:
    payload = json.dumps(
        entries, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(payload).hexdigest()


def _load_json(path: str | os.PathLike[str]) -> dict:
    try:
        with open(path) as f:
            value = json.load(f)
    except (OSError, json.JSONDecodeError) as exc:
        raise SystemExit(f"[fullweight2m-upload] invalid JSON {path}: {exc}")
    if not isinstance(value, dict):
        raise SystemExit(f"[fullweight2m-upload] {path} must contain an object")
    return value


def _load_train_fp():
    gpu_dir = str(Path(__file__).resolve().parents[1] / "gpu_box")
    if gpu_dir not in sys.path:
        sys.path.insert(0, gpu_dir)
    import train_fp  # type: ignore
    return train_fp


def validate_final_export(
    checkpoint_dir: str,
    corpus_report: dict,
    *,
    min_weight_bytes: int = MIN_QWEN8B_BF16_BYTES,
    max_weight_bytes: int = MAX_QWEN8B_BF16_BYTES,
) -> dict:
    """Validate exact-resume + HF-export identity before any upload."""
    root = Path(checkpoint_dir)
    for rel in ("DONE", "manifest.json", "cursor.json"):
        if not (root / rel).is_file():
            raise SystemExit(
                f"[fullweight2m-upload] checkpoint missing {rel}")

    manifest = _load_json(root / "manifest.json")
    cursor = _load_json(root / "cursor.json")
    train_fp = _load_train_fp()
    errors = train_fp.validate_manifest(
        str(root), manifest, world_size=int(manifest.get("world_size") or 0))
    if errors:
        raise SystemExit(
            "[fullweight2m-upload] checkpoint manifest invalid:\n  "
            + "\n  ".join(errors[:10]))

    expected_sha = corpus_report.get("corpus_sha256")
    if not isinstance(expected_sha, str) or len(expected_sha) != 64:
        raise SystemExit(
            "[fullweight2m-upload] corpus report has no sealed sha256")
    if cursor.get("data_sha256") != expected_sha:
        raise SystemExit(
            "[fullweight2m-upload] checkpoint corpus identity mismatch")
    if cursor.get("data_n_rows") != 2_000_000:
        raise SystemExit(
            "[fullweight2m-upload] checkpoint is not bound to exactly 2M rows")
    if cursor.get("rows_consumed", 0) > 2_000_000:
        raise SystemExit(
            "[fullweight2m-upload] checkpoint exceeds the 2M row cap")
    if cursor.get("init") != "Qwen/Qwen3-8B":
        raise SystemExit(
            "[fullweight2m-upload] checkpoint base model mismatch")
    expected_revision = corpus_report.get("base_revision")
    if cursor.get("init_revision") != expected_revision:
        raise SystemExit(
            "[fullweight2m-upload] checkpoint base revision mismatch")
    if cursor.get("lora_rank") != 0 or cursor.get("hf_exported") is not True:
        raise SystemExit(
            "[fullweight2m-upload] final full-weight HF export is absent")

    hf_dir = root / "hf_export"
    provenance = _load_json(hf_dir / "export_provenance.json")
    if provenance.get("source_step") != cursor.get("step"):
        raise SystemExit(
            "[fullweight2m-upload] export/checkpoint step mismatch")
    if provenance.get("source_rows_consumed") != cursor.get("rows_consumed"):
        raise SystemExit(
            "[fullweight2m-upload] export/checkpoint cursor mismatch")
    if provenance.get("source_data_sha256") != expected_sha:
        raise SystemExit(
            "[fullweight2m-upload] export corpus identity mismatch")
    if provenance.get("dtype") != "bfloat16":
        raise SystemExit(
            "[fullweight2m-upload] export is not BF16")

    declared = provenance.get("files_before_provenance")
    if not isinstance(declared, dict) or not declared:
        raise SystemExit(
            "[fullweight2m-upload] export provenance file inventory missing")
    actual: dict[str, dict[str, Any]] = {}
    for path in sorted(hf_dir.iterdir()):
        if (not path.is_file()
                or path.name in ("export_provenance.json", "EXPORT_DONE")):
            continue
        actual[path.name] = {
            "size": path.stat().st_size,
            "sha256": _sha256(path),
        }
    if actual != declared:
        raise SystemExit(
            "[fullweight2m-upload] export file inventory/hash mismatch")

    weight_files = [
        name for name in actual
        if name.endswith(".safetensors") and name.startswith("model")
    ]
    weight_bytes = sum(actual[name]["size"] for name in weight_files)
    if not weight_files or not (min_weight_bytes <= weight_bytes <= max_weight_bytes):
        raise SystemExit(
            f"[fullweight2m-upload] BF16 weight bytes {weight_bytes:,} outside "
            f"the Qwen3-8B range [{min_weight_bytes:,}, {max_weight_bytes:,}]")
    if "config.json" not in actual:
        raise SystemExit("[fullweight2m-upload] config.json missing from export")

    return {
        "checkpoint_dir": str(root),
        "hf_dir": str(hf_dir),
        "step": int(cursor["step"]),
        "rows_consumed": int(cursor["rows_consumed"]),
        "corpus_sha256": expected_sha,
        "producer_manifest_sha256": _sha256(root / "manifest.json"),
        "export_tree_sha256": _tree_digest(actual),
        "weight_files": weight_files,
        "weight_bytes": weight_bytes,
        "files": actual,
    }


class FireworksPublisher:
    """Idempotent custom-base upload + max-one, scale-to-zero deployment."""

    def __init__(self) -> None:
        from chess_trainer import fireworks_io
        self.fw = fireworks_io

    def _get_retry(
        self, path: str, *, attempts: int = 5, delay_s: float = 5.0
    ) -> dict:
        """Retry idempotent provider reads after transient transport failures."""
        last: BaseException | None = None
        for attempt in range(attempts):
            try:
                return self.fw._get(path)
            except (TimeoutError, OSError) as exc:
                last = exc
                if attempt + 1 < attempts:
                    time.sleep(delay_s)
        assert last is not None
        raise last

    def _get_or_create_model(
            self, model_id: str, files: list[str], config: dict) -> str:
        account = self.fw.get_account()
        model = f"{account}/models/{model_id}"
        try:
            existing = self._get_retry(f"/v1/{model}")
        except RuntimeError as exc:
            if "(404)" not in str(exc):
                raise
            body = {
                "modelId": model_id,
                "model": {
                    "displayName": model_id,
                    "kind": "HF_BASE_MODEL",
                    "baseModelDetails": {
                        "checkpointFormat": "HUGGINGFACE",
                        "modelType": config.get("model_type", ""),
                        "moe": bool(
                            config.get("num_experts")
                            or config.get("num_local_experts")),
                        "worldSize": 1,
                        "huggingfaceFiles": files,
                    },
                },
            }
            self.fw._post(f"/v1/{account}/models", body)
            return model
        state = existing.get("state")
        if state in ("FAILED", "UPLOAD_FAILED", "DELETING", "DELETED"):
            raise SystemExit(
                f"[fullweight2m-upload] existing model state is {state}")
        details = existing.get("baseModelDetails") or {}
        declared = details.get("huggingfaceFiles")
        if declared is not None and sorted(declared) != files:
            raise SystemExit(
                "[fullweight2m-upload] existing model file declaration differs")
        return model

    def _upload_all(self, model: str, hf_dir: str, files: list[str]) -> None:
        sizes = {
            name: os.path.getsize(os.path.join(hf_dir, name))
            for name in files
        }
        response = self.fw._post(
            f"/v1/{model}:getUploadEndpoint",
            {"filenameToSize": {
                name: str(size) for name, size in sizes.items()}},
        )
        urls = response.get("filenameToSignedUrls") or {}
        missing = [name for name in files if name not in urls]
        if missing:
            raise SystemExit(
                f"[fullweight2m-upload] upload endpoint missing {missing}")

        def put(name: str) -> None:
            stream = open(os.path.join(hf_dir, name), "rb")
            req = urllib.request.Request(
                urls[name], data=stream, method="PUT",
                headers={
                    "Content-Type": "application/octet-stream",
                    "Content-Length": str(sizes[name]),
                    "x-goog-content-length-range":
                        f"{sizes[name]},{sizes[name]}",
                })
            try:
                with urllib.request.urlopen(req, timeout=2400) as response:
                    if response.status != 200:
                        raise RuntimeError(
                            f"upload {name} returned {response.status}")
            finally:
                stream.close()

        # One endpoint call and one complete batch; retries restart this method.
        with ThreadPoolExecutor(max_workers=3) as pool:
            list(pool.map(put, files))

    def _wait_model_ready(self, model: str, timeout_s: int = 3600) -> dict:
        self._get_retry(f"/v1/{model}:validateUpload")
        deadline = time.monotonic() + timeout_s
        while time.monotonic() < deadline:
            current = self._get_retry(f"/v1/{model}")
            state = current.get("state")
            if state == "READY":
                return current
            if state in ("FAILED", "UPLOAD_FAILED", "DELETED"):
                raise SystemExit(
                    f"[fullweight2m-upload] model entered {state}")
            time.sleep(30)
        raise SystemExit("[fullweight2m-upload] model READY timeout")

    def _patch_zero(self, deployment: str) -> dict:
        url = (
            f"{self.fw._API_BASE}/v1/{deployment}"
            "?update_mask=min_replica_count")
        req = urllib.request.Request(
            url,
            data=json.dumps({"minReplicaCount": 0}).encode(),
            headers=self.fw._headers(),
            method="PATCH",
        )
        with urllib.request.urlopen(req, timeout=60) as response:
            if response.status not in (200, 201):
                raise RuntimeError(
                    f"deployment scale-to-zero returned {response.status}")
        current = self._get_retry(f"/v1/{deployment}")
        if (current.get("minReplicaCount") != 0
                or current.get("maxReplicaCount") != 1):
            raise SystemExit(
                "[fullweight2m-upload] provider did not confirm 0..1 replicas")
        return current

    def _ensure_deployment(self, model: str, model_id: str) -> tuple[str, dict]:
        deployment = next(
            (row for row in self.fw.list_deployments()
             if row.get("baseModel") == model
             and row.get("state") not in ("FAILED", "DELETING", "DELETED")),
            None,
        )
        if deployment is None:
            account = self.fw.get_account()
            deployment = self.fw._post(
                f"/v1/{account}/deployments",
                {
                    "displayName": f"{model_id}-evaluation",
                    "baseModel": model,
                    "acceleratorType": os.environ.get(
                        "FIREWORKS_ACCELERATOR", "NVIDIA_H100_80GB"),
                    "acceleratorCount": 1,
                    "precision": "BF16",
                    "minReplicaCount": 1,
                    "maxReplicaCount": 1,
                },
            )
        name = deployment.get("name")
        if not name:
            raise SystemExit(
                "[fullweight2m-upload] deployment response has no name")
        deadline = time.monotonic() + 1800
        try:
            while time.monotonic() < deadline:
                current = self._get_retry(f"/v1/{name}")
                state = current.get("state")
                if state == "READY":
                    return name, self._patch_zero(name)
                if state in ("FAILED", "DELETED"):
                    raise SystemExit(
                        f"[fullweight2m-upload] deployment entered {state}")
                time.sleep(20)
            raise SystemExit(
                "[fullweight2m-upload] deployment READY timeout")
        except BaseException:
            # Best effort to stop billing on every normal/exception path.
            try:
                self._patch_zero(name)
            except Exception:
                pass
            raise

    def publish(self, hf_dir: str, model_id: str) -> dict:
        files = sorted(
            path.name for path in Path(hf_dir).iterdir()
            if path.is_file()
            and path.name not in ("export_provenance.json", "EXPORT_DONE"))
        config = _load_json(Path(hf_dir) / "config.json")
        model = self._get_or_create_model(model_id, files, config)
        state = self._get_retry(f"/v1/{model}").get("state")
        if state != "READY":
            self._upload_all(model, hf_dir, files)
            self._wait_model_ready(model)
        deployment, dep = self._ensure_deployment(model, model_id)
        checked_at = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        return {
            "model": model,
            "deployment": deployment,
            "sampler_path": f"fireworks://{model}#{deployment}",
            "quiescence": {
                "provider": "fireworks",
                "deployment": deployment,
                "confirmed_by": "fireworks_api_min_replica_zero",
                "checked_at": checked_at,
                "min_replica_count": dep.get("minReplicaCount"),
                "max_replica_count": dep.get("maxReplicaCount"),
            },
        }

    def reactivate(self, model: str) -> dict:
        """Create a fresh capped deployment for an already-READY model."""
        if not isinstance(model, str) or "/models/" not in model:
            raise SystemExit(
                "[fullweight2m-upload] invalid existing model identity")
        current = self._get_retry(f"/v1/{model}")
        if current.get("state") != "READY":
            raise SystemExit(
                "[fullweight2m-upload] existing model is not READY")
        model_id = model.rsplit("/models/", 1)[-1]
        deployment, dep = self._ensure_deployment(model, model_id)
        checked_at = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        return {
            "model": model,
            "deployment": deployment,
            "sampler_path": f"fireworks://{model}#{deployment}",
            "quiescence": {
                "provider": "fireworks",
                "deployment": deployment,
                "confirmed_by": "fireworks_api_min_replica_zero",
                "checked_at": checked_at,
                "min_replica_count": dep.get("minReplicaCount"),
                "max_replica_count": dep.get("maxReplicaCount"),
            },
        }