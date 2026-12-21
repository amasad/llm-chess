"""export_provenance -- versioned JSON provenance manifest for Fireworks exports.

A full-weight Fireworks export merges a Tinker LoRA sampler into the Qwen3-8B
bf16 base and uploads the result as a custom base model.  That pipeline throws
away its ~48GB scratch directory the moment the model goes READY, so *nothing*
records what actually shipped: which base revision, which adapter, which
tensors got a delta, what the merged shards hashed to, or which Fireworks model
and deployment now serve those weights.

This module builds a single, versioned manifest that captures all of that.  It
is deliberately dependency-light (``numpy`` + ``safetensors`` only, no torch)
so it can run inside the merge box and be unit-tested offline:

* :func:`hash_file` / :func:`file_entry` -- SHA256 + size for any file.
* :func:`safetensors_header` -- parse a ``.safetensors`` header without
  loading tensor data (offset math only).
* :func:`resolve_hf_revision` -- derive the resolved base commit hash from the
  ``huggingface_hub`` local-dir download metadata; ``None`` if unavailable.
* :func:`adapter_inventory` / :func:`shard_inventory` -- tensor
  count/dtype/shape summaries, including the explicit
  ``model.unembed_tokens.weight -> lm_head.weight`` head remap.
* :func:`build_adapter_section` / :func:`build_merged_section` -- the two big
  local-artifact sections the merge step can emit.
* :func:`validate_manifest` -- structural + cross-file checks run *before*
  upload and again before finalization.
* :func:`write_manifest` / :func:`durable_copy_path` -- atomic write and the
  git-tracked durable location under ``artifacts/fireworks_exports/``.

The manifest ``schema_version`` is bumped whenever the shape changes so older
manifests remain identifiable.
"""

from __future__ import annotations

import hashlib
import json
import os
import struct
from typing import Any

from chess_trainer.pointer_file import write_json_atomic

# Bump when the manifest structure changes in a backward-incompatible way.
SCHEMA_VERSION = 1

# The Tinker adapter names the untied output head ``model.unembed_tokens``;
# the HF Qwen3-8B base names it ``lm_head``.  The merge remaps it, so the
# provenance must record the mapping explicitly (see the merge script and the
# fireworks-full-weight-export memory).
HEAD_REMAP = {"model.unembed_tokens.weight": "lm_head.weight"}

# Files whose SHA256 we always record individually (tokenizer + config), on top
# of the safetensors shards.  Anything matching is hashed if present.
CONFIG_TOKENIZER_FILES = (
    "config.json",
    "generation_config.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "tokenizer.model",
    "special_tokens_map.json",
    "vocab.json",
    "merges.txt",
    "added_tokens.json",
    "model.safetensors.index.json",
    "chat_template.jinja",
)

_CHUNK = 1 << 20  # 1 MiB streaming read


def hash_file(path: str) -> str:
    """Return the hex SHA256 of a file, streamed so 5GB shards don't OOM."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            chunk = f.read(_CHUNK)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def file_entry(path: str) -> dict[str, Any]:
    """``{name, size, sha256}`` for one file (name is the basename)."""
    return {
        "name": os.path.basename(path),
        "size": os.path.getsize(path),
        "sha256": hash_file(path),
    }


def safetensors_header(path: str) -> dict[str, Any]:
    """Parse a ``.safetensors`` header (the leading JSON), no tensor data read.

    Returns the raw header dict, including any ``__metadata__`` block.  The
    header alone gives dtype/shape/offsets for every tensor, which is all the
    inventory needs -- reading the 4-5GB payload would defeat the point.
    """
    with open(path, "rb") as f:
        (n,) = struct.unpack("<Q", f.read(8))
        header = json.loads(f.read(n))
    return header


def _tensor_summary(header: dict[str, Any]) -> dict[str, Any]:
    """Per-tensor {dtype, shape} + aggregate count/dtype-histogram for a header."""
    tensors: dict[str, dict[str, Any]] = {}
    dtype_counts: dict[str, int] = {}
    for key, info in header.items():
        if key == "__metadata__":
            continue
        dtype = info["dtype"]
        tensors[key] = {"dtype": dtype, "shape": info["shape"]}
        dtype_counts[dtype] = dtype_counts.get(dtype, 0) + 1
    return {
        "tensor_count": len(tensors),
        "dtypes": dict(sorted(dtype_counts.items())),
        "tensors": tensors,
    }


def resolve_hf_revision(base_dir: str, *, probe_files: list[str] | None = None) -> str | None:
    """Derive the resolved base commit hash from HF local-dir download metadata.

    ``snapshot_download(local_dir=...)`` writes ``.cache/huggingface/download/
    <file>.metadata`` whose first line is the resolving commit hash.  Reading
    it back gives the *resolved* revision (a full 40-hex commit) even when the
    caller only asked for ``main``.  Returns the common commit hash across the
    probed files, or ``None`` if metadata is absent / inconsistent (the caller
    decides whether that is fatal).
    """
    meta_root = os.path.join(base_dir, ".cache", "huggingface", "download")
    if not os.path.isdir(meta_root):
        return None
    if probe_files is None:
        probe_files = [
            fn
            for fn in os.listdir(base_dir)
            if fn.endswith(".safetensors") or fn == "config.json"
        ]
    hashes: set[str] = set()
    for fn in probe_files:
        meta_path = os.path.join(meta_root, fn + ".metadata")
        if not os.path.isfile(meta_path):
            continue
        with open(meta_path) as f:
            commit = f.readline().strip()
        if commit:
            hashes.add(commit)
    if len(hashes) == 1:
        return next(iter(hashes))
    # Zero (no metadata) or a mix (inconsistent snapshot) => cannot resolve.
    return None


def adapter_inventory(adapter_dir: str) -> dict[str, Any]:
    """Inventory the LoRA adapter: config SHA, tensor summary, head remap.

    Records the adapter_config SHA256 and its parsed contents, the full tensor
    inventory (count/dtypes/shapes) of ``adapter_model.safetensors``, and the
    explicit ``model.unembed_tokens.weight -> lm_head.weight`` mapping so a
    reader can see the head delta was carried into the merge.
    """
    cfg_path = os.path.join(adapter_dir, "adapter_config.json")
    st_path = os.path.join(adapter_dir, "adapter_model.safetensors")
    with open(cfg_path) as f:
        cfg = json.load(f)
    header = safetensors_header(st_path)
    summary = _tensor_summary(header)

    # Which base weights the adapter targets, with the head remap applied.
    targeted_base_keys: list[str] = []
    for key in summary["tensors"]:
        if ".lora_A." not in key:
            continue
        mod = key.split(".lora_A.")[0]
        base_key = mod.replace("base_model.model.", "") + ".weight"
        base_key = HEAD_REMAP.get(base_key, base_key)
        targeted_base_keys.append(base_key)

    return {
        "adapter_config": cfg,
        "adapter_config_file": file_entry(cfg_path),
        "adapter_model_file": file_entry(st_path),
        "tensor_count": summary["tensor_count"],
        "dtypes": summary["dtypes"],
        "tensors": summary["tensors"],
        "head_remap": dict(HEAD_REMAP),
        "targeted_base_keys": sorted(set(targeted_base_keys)),
        "targeted_base_key_count": len(set(targeted_base_keys)),
    }


def shard_inventory(merged_dir: str) -> dict[str, Any]:
    """Inventory every merged safetensor shard + tokenizer/config files.

    Returns per-shard hash/size + tensor summary, aggregate tensor
    count/dtypes across all shards, and SHA256 entries for the
    tokenizer/config files that ship alongside the weights.
    """
    shards: dict[str, Any] = {}
    total_tensors = 0
    total_dtypes: dict[str, int] = {}
    shard_files = sorted(
        fn for fn in os.listdir(merged_dir) if fn.endswith(".safetensors")
    )
    for fn in shard_files:
        path = os.path.join(merged_dir, fn)
        summary = _tensor_summary(safetensors_header(path))
        shards[fn] = {
            "file": file_entry(path),
            "tensor_count": summary["tensor_count"],
            "dtypes": summary["dtypes"],
            "tensors": summary["tensors"],
        }
        total_tensors += summary["tensor_count"]
        for dtype, n in summary["dtypes"].items():
            total_dtypes[dtype] = total_dtypes.get(dtype, 0) + n

    aux_files: dict[str, Any] = {}
    for fn in CONFIG_TOKENIZER_FILES:
        path = os.path.join(merged_dir, fn)
        if os.path.isfile(path):
            aux_files[fn] = file_entry(path)

    return {
        "shard_count": len(shard_files),
        "shards": shards,
        "config_tokenizer_files": aux_files,
        "total_tensor_count": total_tensors,
        "total_dtypes": dict(sorted(total_dtypes.items())),
    }


def build_adapter_section(
    *,
    tinker_ckpt: str,
    hf_base_id: str,
    hf_base_revision: str | None,
    adapter_dir: str,
) -> dict[str, Any]:
    """Assemble the source-side section: sampler, base id/revision, adapter."""
    return {
        "tinker_sampler_checkpoint": tinker_ckpt,
        "hf_base_id": hf_base_id,
        "hf_base_revision": hf_base_revision,
        "adapter": adapter_inventory(adapter_dir),
    }


def manifest_is_complete(manifest: dict[str, Any]) -> bool:
    """Whether a finalized export manifest contains every auditable input.

    Historical copies may carry an explicit ``input_manifest_complete: false``
    because their scratch files were deleted before provenance was introduced.
    New exports set this bit only after the full source, merge, upload, model,
    and deployment validation has succeeded.
    """
    return manifest.get("input_manifest_complete") is True


def build_merged_section(merged_dir: str) -> dict[str, Any]:
    """Assemble the merged-artifact section (shards + tokenizer/config)."""
    return shard_inventory(merged_dir)


class ProvenanceValidationError(ValueError):
    """Raised when a manifest fails structural or cross-file validation."""


def validate_manifest(manifest: dict[str, Any], *, require_revision: bool = True) -> None:
    """Validate a manifest before upload / before finalization.

    Checks presence of every required top-level section and key, the head
    remap mapping, per-shard/adapter SHA256s, non-empty tensor inventories, and
    (when ``require_revision``) a resolved base revision.  Raises
    :class:`ProvenanceValidationError` on the first problem so a bad export
    never uploads or finalizes silently.
    """
    if manifest.get("schema_version") != SCHEMA_VERSION:
        raise ProvenanceValidationError(
            f"schema_version {manifest.get('schema_version')!r} != {SCHEMA_VERSION}"
        )
    complete = manifest.get("input_manifest_complete")
    if complete not in (True, False):
        raise ProvenanceValidationError(
            "input_manifest_complete must be an explicit boolean"
        )
    if require_revision and complete is not True:
        raise ProvenanceValidationError(
            "new exports must declare input_manifest_complete: true"
        )

    src = manifest.get("source")
    if not isinstance(src, dict):
        raise ProvenanceValidationError("missing 'source' section")
    if not src.get("tinker_sampler_checkpoint"):
        raise ProvenanceValidationError("missing tinker_sampler_checkpoint")
    if not src.get("hf_base_id"):
        raise ProvenanceValidationError("missing hf_base_id")
    rev = src.get("hf_base_revision")
    if require_revision and not rev:
        raise ProvenanceValidationError(
            "hf_base_revision could not be resolved from base snapshot metadata"
        )

    adapter = src.get("adapter")
    if not isinstance(adapter, dict):
        raise ProvenanceValidationError("missing 'source.adapter' section")
    if not adapter.get("adapter_config_file", {}).get("sha256"):
        raise ProvenanceValidationError("missing adapter_config_file sha256")
    if not adapter.get("adapter_model_file", {}).get("sha256"):
        raise ProvenanceValidationError("missing adapter_model_file sha256")
    if not adapter.get("tensor_count"):
        raise ProvenanceValidationError("adapter tensor inventory is empty")
    if adapter.get("head_remap") != HEAD_REMAP:
        raise ProvenanceValidationError(
            f"head_remap {adapter.get('head_remap')!r} != {HEAD_REMAP!r}"
        )
    if "lm_head.weight" not in adapter.get("targeted_base_keys", []):
        raise ProvenanceValidationError(
            "adapter does not target lm_head.weight (head delta would be lost)"
        )

    merged = manifest.get("merged")
    if not isinstance(merged, dict):
        raise ProvenanceValidationError("missing 'merged' section")
    if not merged.get("shard_count"):
        raise ProvenanceValidationError("no merged shards recorded")
    for fn, shard in merged.get("shards", {}).items():
        if not shard.get("file", {}).get("sha256"):
            raise ProvenanceValidationError(f"shard {fn} missing sha256")
        if not shard.get("tensor_count"):
            raise ProvenanceValidationError(f"shard {fn} has no tensors")
    if not merged.get("total_tensor_count"):
        raise ProvenanceValidationError("merged total_tensor_count is zero")
    if not merged.get("total_dtypes"):
        raise ProvenanceValidationError("merged total_dtypes is empty")
    if not merged.get("config_tokenizer_files"):
        raise ProvenanceValidationError("no tokenizer/config files recorded")


def validate_upload_section(manifest: dict[str, Any]) -> None:
    """Validate the upload/Fireworks section (run before finalization)."""
    upload = manifest.get("upload")
    if not isinstance(upload, dict):
        raise ProvenanceValidationError("missing 'upload' section")
    files = upload.get("files")
    if not isinstance(files, list) or not files:
        raise ProvenanceValidationError("upload.files is empty")
    for entry in files:
        if not entry.get("sha256"):
            raise ProvenanceValidationError(
                f"upload file {entry.get('name')!r} missing sha256"
            )

    fw = manifest.get("fireworks")
    if not isinstance(fw, dict):
        raise ProvenanceValidationError("missing 'fireworks' section")
    if not fw.get("model"):
        raise ProvenanceValidationError("missing fireworks.model")
    if not fw.get("deployment"):
        raise ProvenanceValidationError("missing fireworks.deployment")

    # Every uploaded file must match a hash recorded in the merged inventory.
    merged = manifest.get("merged", {})
    known: dict[str, str] = {}
    for shard in merged.get("shards", {}).values():
        fe = shard.get("file", {})
        known[fe.get("name")] = fe.get("sha256")
    for fn, fe in merged.get("config_tokenizer_files", {}).items():
        known[fn] = fe.get("sha256")
    for entry in files:
        name = entry.get("name")
        if name in known and known[name] != entry.get("sha256"):
            raise ProvenanceValidationError(
                f"upload file {name!r} sha256 disagrees with merged inventory"
            )


def durable_copy_path(model_id: str, *, root: str | None = None) -> str:
    """Git-tracked durable manifest path: artifacts/fireworks_exports/<id>.provenance.json.

    ``root`` defaults to the chess-trainer package root so callers in scripts/
    land the copy in the repo-tracked artifacts tree.
    """
    if root is None:
        root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    return os.path.join(
        root, "artifacts", "fireworks_exports", f"{model_id}.provenance.json"
    )


def write_manifest(path: str, manifest: dict[str, Any]) -> None:
    """Atomically write the manifest (crash-safe temp-file + rename)."""
    write_json_atomic(path, manifest)


def load_manifest(path: str) -> dict[str, Any] | None:
    """Load a manifest if it exists (for idempotent resume), else ``None``."""
    if not os.path.isfile(path):
        return None
    with open(path) as f:
        return json.load(f)
