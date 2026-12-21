"""Merge a PEFT LoRA adapter into bf16 base safetensors shards (no torch).

Resumable: skips shards whose merged output already exists. Handles BF16 via
raw uint16 views (numpy has no native bfloat16).

Usage: python merge_lora_bf16.py BASE_DIR ADAPTER_DIR OUT_DIR

Also emits a partial provenance manifest (adapter inventory + merged shard
inventory) so the shipping pipeline can finalize a full record of what was
merged. See chess_trainer.export_provenance for the manifest schema.
"""
import json
import os
import shutil
import struct
import sys

import numpy as np
from safetensors import safe_open

# The provenance helper lives in the chess_trainer package; make it importable
# whether merge runs standalone or is imported by prep_fw_engine.py.
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from chess_trainer import export_provenance as prov  # noqa: E402

DTYPE_SIZE = {"BF16": 2, "F16": 2, "F32": 4, "I64": 8, "I32": 4, "U8": 1}


def bf16_to_f32(u16: np.ndarray) -> np.ndarray:
    return (u16.astype(np.uint32) << 16).view(np.float32)


def f32_to_bf16(f32: np.ndarray) -> np.ndarray:
    u32 = np.ascontiguousarray(f32, dtype=np.float32).view(np.uint32)
    bias = np.uint32(0x7FFF) + ((u32 >> 16) & np.uint32(1))  # round-to-nearest-even
    return ((u32 + bias) >> 16).astype(np.uint16)


def read_shard(path):
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        header = json.loads(f.read(n))
        data = f.read()
    return header, data


def write_shard(path, header, blobs):
    """blobs: list of (key, info, bytes) in offset order; recomputes offsets."""
    new_header = {}
    if "__metadata__" in header:
        new_header["__metadata__"] = header["__metadata__"]
    off = 0
    ordered = []
    for key, info, raw in blobs:
        end = off + len(raw)
        new_header[key] = {"dtype": info["dtype"], "shape": info["shape"], "data_offsets": [off, end]}
        ordered.append(raw)
        off = end
    hdr = json.dumps(new_header, separators=(",", ":")).encode()
    pad = (-len(hdr)) % 8
    hdr += b" " * pad
    tmp = path + ".tmp"
    with open(tmp, "wb") as f:
        f.write(struct.pack("<Q", len(hdr)))
        f.write(hdr)
        for raw in ordered:
            f.write(raw)
    os.replace(tmp, path)


def main(base_dir, adapter_dir, out_dir, provenance_out=None,
         hf_base_id="Qwen/Qwen3-8B", tinker_ckpt=""):
    """Merge the adapter into base shards; optionally emit a partial manifest.

    When ``provenance_out`` is given, a partial provenance manifest (source
    adapter inventory + merged shard inventory) is written atomically to that
    path *after* the merge completes and all adapter keys are verified present.
    The resolved HF base revision is derived from the base snapshot's download
    metadata when available; ``prep_fw_engine.py`` enforces its presence for
    new exports. Returns the partial manifest dict (or ``None``).
    """
    os.makedirs(out_dir, exist_ok=True)
    cfg = json.load(open(os.path.join(adapter_dir, "adapter_config.json")))
    scale = cfg["lora_alpha"] / cfg["r"]

    # Load adapter factors (small enough to keep in RAM as f32).
    loras = {}  # base key (without .weight) -> (A, B)
    with safe_open(os.path.join(adapter_dir, "adapter_model.safetensors"), framework="np") as f:
        for k in f.keys():
            if ".lora_A." not in k:
                continue
            mod = k.split(".lora_A.")[0]
            base_key = mod.replace("base_model.model.", "") + ".weight"
            # Tinker names the untied output head `model.unembed_tokens`;
            # HF Qwen3 checkpoints call it `lm_head`.
            if base_key == "model.unembed_tokens.weight":
                base_key = "lm_head.weight"
            A = f.get_tensor(mod + ".lora_A.weight").astype(np.float32)
            B = f.get_tensor(mod + ".lora_B.weight").astype(np.float32)
            loras[base_key] = (A, B)
    print(f"adapter modules: {len(loras)}, scale={scale}")

    merged_keys = set()
    shards = sorted(fn for fn in os.listdir(base_dir) if fn.endswith(".safetensors"))
    for fn in shards:
        out_path = os.path.join(out_dir, fn)
        src = os.path.join(base_dir, fn)
        header, data = read_shard(src)
        keys = [k for k in header if k != "__metadata__"]
        keys.sort(key=lambda k: header[k]["data_offsets"][0])
        hits = [k for k in keys if k in loras]
        merged_keys.update(hits)
        if os.path.exists(out_path):
            print(f"skip {fn} (exists), contains {len(hits)} merged tensors")
            continue
        blobs = []
        for k in keys:
            info = header[k]
            a, b = info["data_offsets"]
            raw = data[a:b]
            if k in loras:
                if info["dtype"] != "BF16":
                    raise SystemExit(f"{k}: expected BF16, got {info['dtype']}")
                A, Bm = loras[k]
                W = bf16_to_f32(np.frombuffer(raw, dtype=np.uint16)).reshape(info["shape"])
                W = W + scale * (Bm @ A)
                raw = f32_to_bf16(W.ravel()).tobytes()
            blobs.append((k, info, raw))
        write_shard(out_path, header, blobs)
        print(f"wrote {fn}: merged {len(hits)}/{len(keys)} tensors")

    missing = set(loras) - merged_keys
    if missing:
        raise SystemExit(f"ERROR: adapter keys not found in base: {sorted(missing)[:5]}")
    # Copy the non-weight files (config, tokenizer, index).
    for fn in os.listdir(base_dir):
        if fn.endswith(".safetensors") or fn.startswith("."):
            continue
        s = os.path.join(base_dir, fn)
        if os.path.isfile(s):
            shutil.copy2(s, os.path.join(out_dir, fn))
    print("done; all adapter modules merged:", len(merged_keys))

    # Emit the partial provenance manifest (source + merged sections). This is
    # cheap relative to the merge (header parsing + streamed SHA256, no tensor
    # payloads held in RAM) and safe to recompute on an idempotent re-run.
    manifest = {
        "schema_version": prov.SCHEMA_VERSION,
        "input_manifest_complete": True,
        "source": prov.build_adapter_section(
            tinker_ckpt=tinker_ckpt,
            hf_base_id=hf_base_id,
            hf_base_revision=prov.resolve_hf_revision(base_dir),
            adapter_dir=adapter_dir,
        ),
        "merged": prov.build_merged_section(out_dir),
    }
    if provenance_out:
        prov.write_manifest(provenance_out, manifest)
        print(f"wrote partial provenance manifest: {provenance_out}")
    return manifest


if __name__ == "__main__":
    prov_out = sys.argv[4] if len(sys.argv) > 4 else None
    main(*sys.argv[1:4], provenance_out=prov_out)
