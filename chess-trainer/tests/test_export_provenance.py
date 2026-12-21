"""Offline tests for the Fireworks full-weight export provenance manifest.

No network, no torch, no real weights: tiny synthetic safetensors shards and a
fake HF local-dir download-metadata layout stand in for the ~48GB export. The
tests cover hashing, header parsing, revision derivation, the explicit
unembed_tokens->lm_head head remap in the adapter inventory, structural
validation (before upload and before finalization), the durable git-tracked
copy path, and the merge script's partial-manifest emission end to end.
"""

from __future__ import annotations

import json
import os
import struct
import sys
from pathlib import Path

import numpy as np
import pytest
from safetensors.numpy import save_file

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

from chess_trainer import export_provenance as prov  # noqa: E402


# --------------------------------------------------------------------------- #
# helpers
# --------------------------------------------------------------------------- #
def _write_bf16_shard(path: str, tensors: dict[str, np.ndarray], metadata=None):
    """Write a safetensors shard with all tensors declared BF16 (uint16 view).

    We build the header by hand so dtypes read back as ``BF16`` (safetensors'
    numpy backend has no bfloat16). The payload values are irrelevant to the
    provenance layer, which only parses the header.
    """
    header = {}
    if metadata:
        header["__metadata__"] = metadata
    off = 0
    blobs = []
    for k, arr in tensors.items():
        raw = np.ascontiguousarray(arr, dtype=np.uint16).tobytes()
        end = off + len(raw)
        header[k] = {"dtype": "BF16", "shape": list(arr.shape), "data_offsets": [off, end]}
        blobs.append(raw)
        off = end
    hdr = json.dumps(header, separators=(",", ":")).encode()
    hdr += b" " * ((-len(hdr)) % 8)
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(hdr)))
        f.write(hdr)
        for raw in blobs:
            f.write(raw)


def _make_adapter(adapter_dir: Path, *, include_head=True, r=8, alpha=16):
    adapter_dir.mkdir(parents=True, exist_ok=True)
    tensors = {
        "base_model.model.model.layers.0.self_attn.q_proj.lora_A.weight":
            np.zeros((r, 64), dtype=np.float32),
        "base_model.model.model.layers.0.self_attn.q_proj.lora_B.weight":
            np.zeros((64, r), dtype=np.float32),
    }
    if include_head:
        tensors["base_model.model.model.unembed_tokens.lora_A.weight"] = \
            np.zeros((r, 64), dtype=np.float32)
        tensors["base_model.model.model.unembed_tokens.lora_B.weight"] = \
            np.zeros((128, r), dtype=np.float32)
    save_file(tensors, str(adapter_dir / "adapter_model.safetensors"))
    (adapter_dir / "adapter_config.json").write_text(
        json.dumps({"r": r, "lora_alpha": alpha, "peft_type": "LORA"})
    )


def _make_merged(merged_dir: Path):
    merged_dir.mkdir(parents=True, exist_ok=True)
    _write_bf16_shard(
        str(merged_dir / "model-00001-of-00002.safetensors"),
        {"model.embed_tokens.weight": np.zeros((128, 64), dtype=np.uint16),
         "model.layers.0.self_attn.q_proj.weight": np.zeros((64, 64), dtype=np.uint16)},
        metadata={"format": "pt"},
    )
    _write_bf16_shard(
        str(merged_dir / "model-00002-of-00002.safetensors"),
        {"lm_head.weight": np.zeros((128, 64), dtype=np.uint16)},
    )
    (merged_dir / "config.json").write_text(json.dumps({"model_type": "qwen3"}))
    (merged_dir / "tokenizer.json").write_text('{"tok": 1}')
    (merged_dir / "tokenizer_config.json").write_text('{"cfg": 1}')


def _write_hf_metadata(base_dir: Path, commit: str, files: list[str]):
    """Mimic snapshot_download(local_dir=...) download metadata files."""
    meta_root = base_dir / ".cache" / "huggingface" / "download"
    meta_root.mkdir(parents=True, exist_ok=True)
    for fn in files:
        (meta_root / (fn + ".metadata")).write_text(f"{commit}\netagvalue\n1700000000.0\n")


# --------------------------------------------------------------------------- #
# hashing + header parsing
# --------------------------------------------------------------------------- #
def test_hash_file_matches_hashlib(tmp_path):
    import hashlib
    p = tmp_path / "f.bin"
    p.write_bytes(b"chess" * 1000)
    assert prov.hash_file(str(p)) == hashlib.sha256(b"chess" * 1000).hexdigest()


def test_file_entry_fields(tmp_path):
    p = tmp_path / "config.json"
    p.write_text("{}")
    e = prov.file_entry(str(p))
    assert e["name"] == "config.json"
    assert e["size"] == 2
    assert len(e["sha256"]) == 64


def test_safetensors_header_parsed_without_payload(tmp_path):
    shard = tmp_path / "s.safetensors"
    _write_bf16_shard(str(shard), {"a": np.zeros((3, 4), dtype=np.uint16)})
    hdr = prov.safetensors_header(str(shard))
    assert hdr["a"]["dtype"] == "BF16"
    assert hdr["a"]["shape"] == [3, 4]


# --------------------------------------------------------------------------- #
# revision derivation
# --------------------------------------------------------------------------- #
def test_resolve_revision_from_metadata(tmp_path):
    base = tmp_path / "base"
    base.mkdir()
    (base / "config.json").write_text("{}")
    (base / "model-00001.safetensors").write_bytes(b"x")
    commit = "a" * 40
    _write_hf_metadata(base, commit, ["config.json", "model-00001.safetensors"])
    assert prov.resolve_hf_revision(str(base)) == commit


def test_resolve_revision_none_when_absent(tmp_path):
    base = tmp_path / "base"
    base.mkdir()
    (base / "config.json").write_text("{}")
    assert prov.resolve_hf_revision(str(base)) is None


def test_resolve_revision_none_when_inconsistent(tmp_path):
    base = tmp_path / "base"
    base.mkdir()
    (base / "config.json").write_text("{}")
    (base / "a.safetensors").write_bytes(b"x")
    meta_root = base / ".cache" / "huggingface" / "download"
    meta_root.mkdir(parents=True)
    (meta_root / "config.json.metadata").write_text("aaa\ne\n1.0\n")
    (meta_root / "a.safetensors.metadata").write_text("bbb\ne\n1.0\n")
    assert prov.resolve_hf_revision(str(base)) is None


# --------------------------------------------------------------------------- #
# adapter inventory + head remap
# --------------------------------------------------------------------------- #
def test_adapter_inventory_records_head_remap(tmp_path):
    adir = tmp_path / "adapter"
    _make_adapter(adir)
    inv = prov.adapter_inventory(str(adir))
    assert inv["head_remap"] == {"model.unembed_tokens.weight": "lm_head.weight"}
    assert "lm_head.weight" in inv["targeted_base_keys"]
    assert inv["tensor_count"] == 4
    assert inv["adapter_config"]["r"] == 8
    assert len(inv["adapter_config_file"]["sha256"]) == 64
    assert len(inv["adapter_model_file"]["sha256"]) == 64


def test_adapter_without_head_omits_lm_head(tmp_path):
    adir = tmp_path / "adapter"
    _make_adapter(adir, include_head=False)
    inv = prov.adapter_inventory(str(adir))
    assert "lm_head.weight" not in inv["targeted_base_keys"]


# --------------------------------------------------------------------------- #
# merged shard inventory
# --------------------------------------------------------------------------- #
def test_shard_inventory_aggregates(tmp_path):
    merged = tmp_path / "merged"
    _make_merged(merged)
    inv = prov.shard_inventory(str(merged))
    assert inv["shard_count"] == 2
    assert inv["total_tensor_count"] == 3
    assert inv["total_dtypes"] == {"BF16": 3}
    for shard in inv["shards"].values():
        assert len(shard["file"]["sha256"]) == 64
    assert set(inv["config_tokenizer_files"]) == {
        "config.json", "tokenizer.json", "tokenizer_config.json"}


# --------------------------------------------------------------------------- #
# validation
# --------------------------------------------------------------------------- #
def _full_manifest(tmp_path, *, revision="c" * 40):
    adir = tmp_path / "adapter"
    merged = tmp_path / "merged"
    _make_adapter(adir)
    _make_merged(merged)
    manifest = {
        "schema_version": prov.SCHEMA_VERSION,
        "input_manifest_complete": True,
        "source": prov.build_adapter_section(
            tinker_ckpt="tinker://sampler/abc",
            hf_base_id="Qwen/Qwen3-8B",
            hf_base_revision=revision,
            adapter_dir=str(adir),
        ),
        "merged": prov.build_merged_section(str(merged)),
    }
    return manifest, merged


def test_validate_manifest_passes(tmp_path):
    manifest, _ = _full_manifest(tmp_path)
    prov.validate_manifest(manifest, require_revision=True)


def test_validate_manifest_fails_missing_revision(tmp_path):
    manifest, _ = _full_manifest(tmp_path, revision=None)
    with pytest.raises(prov.ProvenanceValidationError, match="revision"):
        prov.validate_manifest(manifest, require_revision=True)
    # tolerated for an existing/re-upload export
    prov.validate_manifest(manifest, require_revision=False)


def test_validate_manifest_requires_explicit_completeness(tmp_path):
    manifest, _ = _full_manifest(tmp_path)
    manifest.pop("input_manifest_complete")
    with pytest.raises(prov.ProvenanceValidationError, match="explicit boolean"):
        prov.validate_manifest(manifest)


def test_validate_manifest_fails_bad_head_remap(tmp_path):
    manifest, _ = _full_manifest(tmp_path)
    manifest["source"]["adapter"]["head_remap"] = {}
    with pytest.raises(prov.ProvenanceValidationError, match="head_remap"):
        prov.validate_manifest(manifest)


def test_validate_manifest_fails_missing_head_target(tmp_path):
    manifest, _ = _full_manifest(tmp_path)
    manifest["source"]["adapter"]["targeted_base_keys"] = ["x.weight"]
    with pytest.raises(prov.ProvenanceValidationError, match="lm_head"):
        prov.validate_manifest(manifest)


def test_validate_upload_section(tmp_path):
    manifest, merged = _full_manifest(tmp_path)
    files = [prov.file_entry(str(merged / fn)) for fn in sorted(os.listdir(merged))]
    manifest["upload"] = {"files": files, "file_count": len(files)}
    manifest["fireworks"] = {
        "model": "accounts/acme/models/chess-x",
        "deployment": "accounts/acme/deployments/dep1",
    }
    prov.validate_upload_section(manifest)


def test_validate_upload_section_detects_hash_mismatch(tmp_path):
    manifest, merged = _full_manifest(tmp_path)
    files = [prov.file_entry(str(merged / fn)) for fn in sorted(os.listdir(merged))]
    files[0]["sha256"] = "0" * 64  # tamper
    manifest["upload"] = {"files": files, "file_count": len(files)}
    manifest["fireworks"] = {"model": "m", "deployment": "d"}
    with pytest.raises(prov.ProvenanceValidationError, match="disagrees"):
        prov.validate_upload_section(manifest)


def test_validate_upload_section_requires_deployment(tmp_path):
    manifest, merged = _full_manifest(tmp_path)
    files = [prov.file_entry(str(merged / fn)) for fn in sorted(os.listdir(merged))]
    manifest["upload"] = {"files": files}
    manifest["fireworks"] = {"model": "m", "deployment": None}
    with pytest.raises(prov.ProvenanceValidationError, match="deployment"):
        prov.validate_upload_section(manifest)


# --------------------------------------------------------------------------- #
# durable path + atomic write
# --------------------------------------------------------------------------- #
def test_durable_copy_path(tmp_path):
    p = prov.durable_copy_path("chess-x", root=str(tmp_path))
    assert p == str(tmp_path / "artifacts" / "fireworks_exports" / "chess-x.provenance.json")


def test_write_and_load_manifest_roundtrip(tmp_path):
    manifest, _ = _full_manifest(tmp_path)
    p = tmp_path / "out" / "m.json"
    prov.write_manifest(str(p), manifest)
    assert prov.load_manifest(str(p)) == manifest
    assert prov.load_manifest(str(tmp_path / "nope.json")) is None


# --------------------------------------------------------------------------- #
# merge script partial-manifest emission (integration, no torch)
# --------------------------------------------------------------------------- #
def test_merge_emits_partial_manifest(tmp_path):
    import merge_lora_bf16 as merge

    base = tmp_path / "base"
    base.mkdir()
    # Base shards must contain the exact keys the adapter targets (post-remap).
    _write_bf16_shard(
        str(base / "model-00001-of-00002.safetensors"),
        {"model.layers.0.self_attn.q_proj.weight": np.zeros((64, 64), dtype=np.uint16)},
    )
    _write_bf16_shard(
        str(base / "model-00002-of-00002.safetensors"),
        {"lm_head.weight": np.zeros((128, 64), dtype=np.uint16)},
    )
    (base / "config.json").write_text(json.dumps({"model_type": "qwen3"}))
    (base / "tokenizer.json").write_text('{"tok": 1}')
    _write_hf_metadata(base, "d" * 40, ["config.json",
                                        "model-00001-of-00002.safetensors",
                                        "model-00002-of-00002.safetensors"])

    adir = tmp_path / "adapter"
    _make_adapter(adir)

    merged = tmp_path / "merged"
    manifest_out = tmp_path / "provenance.json"
    manifest = merge.main(
        str(base), str(adir), str(merged),
        provenance_out=str(manifest_out),
        hf_base_id="Qwen/Qwen3-8B",
        tinker_ckpt="tinker://sampler/xyz",
    )
    assert manifest_out.exists()
    assert manifest["source"]["hf_base_revision"] == "d" * 40
    assert manifest["source"]["tinker_sampler_checkpoint"] == "tinker://sampler/xyz"
    # A new export must pass full validation, revision included.
    prov.validate_manifest(manifest, require_revision=True)
    # And the merge actually produced the shards it inventoried.
    assert manifest["merged"]["total_tensor_count"] == 2


def test_merge_resume_reemits_consistent_manifest(tmp_path):
    """Idempotent resume: second run (shards already present) re-emits the
    same inventory hashes, so provenance is stable across restarts."""
    import merge_lora_bf16 as merge

    base = tmp_path / "base"
    base.mkdir()
    _write_bf16_shard(
        str(base / "model-00001.safetensors"),
        {"model.layers.0.self_attn.q_proj.weight": np.zeros((64, 64), dtype=np.uint16)},
    )
    _write_bf16_shard(
        str(base / "model-00002.safetensors"),
        {"lm_head.weight": np.zeros((128, 64), dtype=np.uint16)},
    )
    (base / "config.json").write_text(json.dumps({"model_type": "qwen3"}))
    _write_hf_metadata(base, "e" * 40, ["config.json"])

    adir = tmp_path / "adapter"
    _make_adapter(adir)
    merged = tmp_path / "merged"

    m1 = merge.main(str(base), str(adir), str(merged),
                    provenance_out=str(tmp_path / "p1.json"))
    m2 = merge.main(str(base), str(adir), str(merged),
                    provenance_out=str(tmp_path / "p2.json"))
    assert m1["merged"] == m2["merged"]
