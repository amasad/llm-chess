"""Ship a Tinker sampler checkpoint to Fireworks as a full-weight engine.

Generalized from prep_vote11_fw.py (which shipped vote11). Idempotent
one-shot pipeline, safe to re-run at any point (workflow reboots resume):

1. Download the Qwen3-8B bf16 base shards from HF (resumable).
2. Download the Tinker LoRA adapter (``PREP_TINKER_CKPT``, a sampler path).
3. Merge adapter -> full bf16 weights (scripts/merge_lora_bf16.py, no torch;
   lm_head delta included via the unembed_tokens->lm_head mapping).
4. Upload to Fireworks as custom base model ``PREP_MODEL_ID`` (one-batch
   rule), validate, wait for READY.
5. Create a dedicated deployment (minReplicaCount=1 at create -- min 0 at
   create wedges CREATING forever), wait READY, then PATCH min replicas to 0
   for scale-to-zero.

Prints the final ``fireworks://model#deployment`` pointer.
Run under a workflow (long download; background shells get reaped).

Env:
  PREP_MODEL_ID    Fireworks model id (required)
  PREP_TINKER_CKPT tinker:// sampler-weights path to merge (required)
  PREP_WORK_DIR    scratch dir (default workspace fw_merge_<model id>)
  PREP_ACCEL       accelerator (default NVIDIA_H100_80GB)
"""
import json
import os
import shutil
import subprocess
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from chess_trainer import export_provenance as prov  # noqa: E402
from chess_trainer import fireworks_io as fw  # noqa: E402

MODEL_ID = os.environ.get("PREP_MODEL_ID", "")
TINKER_CKPT = os.environ.get("PREP_TINKER_CKPT", "")
if not MODEL_ID or not TINKER_CKPT:
    raise SystemExit("PREP_MODEL_ID and PREP_TINKER_CKPT are required")
# /tmp is quota-limited; the ~48GB scratch lives in the workspace.
WORK = os.environ.get(
    "PREP_WORK_DIR", f"/home/runner/workspace/fw_merge_{MODEL_ID}")
BASE = os.path.join(WORK, "base")
ADAPTER = os.path.join(WORK, "adapter")
MERGED = os.path.join(WORK, "merged")
ACCEL = os.environ.get("PREP_ACCEL", "NVIDIA_H100_80GB")
HF_BASE_ID = os.environ.get("PREP_HF_BASE_ID", "Qwen/Qwen3-8B")
# Partial manifest lives in scratch (emitted by the merge step); the durable,
# git-tracked copy lands under artifacts/fireworks_exports/ before cleanup.
SCRATCH_MANIFEST = os.path.join(WORK, "provenance.json")
DURABLE_MANIFEST = prov.durable_copy_path(MODEL_ID)


def model_state() -> str:
    acct = fw.get_account()
    try:
        return fw._get(f"/v1/{acct}/models/{MODEL_ID}").get("state", "")
    except Exception:
        return "ABSENT"


def find_adapter_dir() -> str | None:
    for root, _dirs, files in os.walk(ADAPTER):
        if "adapter_model.safetensors" in files and "adapter_config.json" in files:
            return root
    return None


def ensure_model_ready() -> None:
    state = model_state()
    print(f"[prep] Fireworks model {MODEL_ID} state: {state}", flush=True)
    if state == "READY":
        return

    os.makedirs(WORK, exist_ok=True)
    os.environ.setdefault("HF_HUB_DISABLE_XET", "1")

    # 1. base weights (resumable)
    from huggingface_hub import snapshot_download
    print(f"[prep] downloading {HF_BASE_ID} base ...", flush=True)
    snapshot_download(
        HF_BASE_ID, local_dir=BASE, max_workers=8,
        allow_patterns=["*.safetensors", "*.json", "*.txt",
                        "tokenizer*", "merges*", "vocab*"],
    )
    print("[prep] base download complete", flush=True)

    # 2. adapter
    adir = find_adapter_dir()
    if adir is None:
        print("[prep] downloading Tinker adapter ...", flush=True)
        subprocess.run(
            ["tinker", "checkpoint", "download", TINKER_CKPT,
             "--output", ADAPTER],
            check=True,
        )
        adir = find_adapter_dir()
        if adir is None:
            raise SystemExit("adapter download produced no adapter_model.safetensors")
    print(f"[prep] adapter at {adir}", flush=True)

    # 3. merge (resumable per shard) + emit the partial provenance manifest.
    #    The resolved HF base revision is derived from the base snapshot's HF
    #    download metadata; for a NEW export (model ABSENT) we refuse to ship
    #    without it so the record is never missing that field.
    from merge_lora_bf16 import main as merge_main
    manifest = merge_main(
        BASE, adir, MERGED,
        provenance_out=SCRATCH_MANIFEST,
        hf_base_id=HF_BASE_ID,
        tinker_ckpt=TINKER_CKPT,
    )
    require_rev = state == "ABSENT"
    prov.validate_manifest(manifest, require_revision=require_rev)
    print("[prep] provenance manifest validated (require_revision=%s)"
          % require_rev, flush=True)

    # 4. upload to Fireworks (one endpoint call for the FULL file set)
    acct = fw.get_account()
    model = f"{acct}/models/{MODEL_ID}"
    files = sorted(
        fn for fn in os.listdir(MERGED)
        if os.path.isfile(os.path.join(MERGED, fn)) and not fn.startswith(".")
    )
    if state == "ABSENT":
        cfg = json.load(open(os.path.join(MERGED, "config.json")))
        body = {
            "modelId": MODEL_ID,
            "model": {
                "displayName": MODEL_ID,
                "kind": "HF_BASE_MODEL",
                "baseModelDetails": {
                    "checkpointFormat": "HUGGINGFACE",
                    "modelType": cfg.get("model_type", ""),
                    "moe": False,
                    "worldSize": 1,
                    "huggingfaceFiles": files,
                },
            },
        }
        resp = fw._post(f"/v1/{acct}/models", body)
        print("[prep] created model record:", resp.get("name"), flush=True)

    sizes = {fn: os.path.getsize(os.path.join(MERGED, fn)) for fn in files}
    resp = fw._post(f"/v1/{model}:getUploadEndpoint",
                    {"filenameToSize": {fn: str(s) for fn, s in sizes.items()}})
    urls = resp["filenameToSignedUrls"]
    missing = [fn for fn in files if fn not in urls]
    if missing:
        raise SystemExit(f"no signed URL for: {missing}")
    import urllib.request
    from concurrent.futures import ThreadPoolExecutor

    def put(fn):
        # Stream from disk: whole 4-5GB shards in RAM OOM this 15GB box.
        f = open(os.path.join(MERGED, fn), "rb")
        req = urllib.request.Request(
            urls[fn], data=f, method="PUT",
            headers={"Content-Type": "application/octet-stream",
                     "Content-Length": str(sizes[fn]),
                     "x-goog-content-length-range": f"{sizes[fn]},{sizes[fn]}"})
        t0 = time.time()
        try:
            with urllib.request.urlopen(req, timeout=2400) as r:
                assert r.status == 200
        finally:
            f.close()
        print(f"[prep] uploaded {fn} ({sizes[fn]/1e9:.2f} GB) "
              f"in {time.time()-t0:.0f}s", flush=True)

    with ThreadPoolExecutor(max_workers=3) as ex:
        list(ex.map(put, files))
    v = fw._get(f"/v1/{model}:validateUpload")
    print("[prep] validateUpload:", json.dumps(v)[:300], flush=True)

    # Record the exact set of uploaded files (name/size/SHA256) into the
    # manifest. Reusing the merged-shard hashes where available keeps the two
    # inventories consistent (validate_upload_section cross-checks them).
    known = {}
    for shard in manifest.get("merged", {}).get("shards", {}).values():
        fe = shard.get("file", {})
        known[fe.get("name")] = fe
    for fn, fe in manifest.get("merged", {}).get("config_tokenizer_files", {}).items():
        known[fn] = fe
    upload_files = []
    for fn in files:
        upload_files.append(known.get(fn) or prov.file_entry(os.path.join(MERGED, fn)))
    manifest["upload"] = {
        "files": upload_files,
        "file_count": len(upload_files),
        "endpoint": "getUploadEndpoint",
    }
    manifest["fireworks"] = {"model": model, "deployment": None}
    prov.write_manifest(SCRATCH_MANIFEST, manifest)

    for _ in range(120):
        state = model_state()
        print(f"[prep] model state: {state}", flush=True)
        if state == "READY":
            return
        if state in ("UPLOAD_FAILED", "FAILED"):
            raise SystemExit(f"model state {state}")
        time.sleep(30)
    raise SystemExit("timed out waiting for model READY")


def ensure_deployment() -> str:
    acct = fw.get_account()
    model = f"{acct}/models/{MODEL_ID}"
    # reuse an existing deployment of this model if present
    deps = fw._get(f"/v1/{acct}/deployments").get("deployments", [])
    dep = next((d for d in deps if d.get("baseModel") == model
                and d.get("state") not in ("DELETING", "DELETED", "FAILED")), None)
    if dep is None:
        body = {
            "displayName": f"{MODEL_ID}-serve",
            "baseModel": model,
            "acceleratorType": ACCEL,
            "minReplicaCount": 1,  # min 0 at create wedges CREATING
            "maxReplicaCount": 1,
        }
        dep = fw._post(f"/v1/{acct}/deployments", body)
        print("[prep] created deployment:", dep.get("name"), flush=True)
    name = dep["name"]
    for _ in range(120):
        d = fw._get(f"/v1/{name}")
        print(f"[prep] deployment state: {d.get('state')}", flush=True)
        if d.get("state") == "READY":
            break
        if d.get("state") in ("FAILED", "DELETED"):
            raise SystemExit(f"deployment state {d.get('state')}")
        time.sleep(30)
    else:
        raise SystemExit("timed out waiting for deployment READY")
    # scale-to-zero once READY
    try:
        fw._post(f"/v1/{name}?update_mask=min_replica_count",
                 {"minReplicaCount": 0})
    except Exception:
        # PATCH verb fallback
        import urllib.request
        req = urllib.request.Request(
            f"{fw._API_BASE}/v1/{name}?update_mask=min_replica_count",
            data=json.dumps({"minReplicaCount": 0}).encode(),
            headers=fw._headers(), method="PATCH")
        with urllib.request.urlopen(req, timeout=60) as r:
            assert r.status == 200
    print("[prep] min replicas patched to 0 (scale-to-zero)", flush=True)
    return name


def finalize_provenance(deployment: str) -> None:
    """Validate + durably persist the manifest, then free the ~48GB scratch.

    Idempotent: if the durable manifest already carries this deployment (a
    resumed run after cleanup), do nothing. Otherwise finalize from the scratch
    manifest, or -- if scratch is gone but a durable copy exists -- just patch
    in the deployment. A missing manifest with no way to rebuild is fatal: we
    never finalize an export whose provenance we cannot vouch for.
    """
    acct = fw.get_account()
    model = f"{acct}/models/{MODEL_ID}"

    existing = prov.load_manifest(DURABLE_MANIFEST)
    if existing and existing.get("fireworks", {}).get("deployment") == deployment:
        print("[prep] provenance already finalized; nothing to do", flush=True)
        return

    manifest = prov.load_manifest(SCRATCH_MANIFEST) or existing
    if manifest is None:
        raise SystemExit(
            "cannot finalize provenance: neither scratch nor durable manifest "
            f"found (expected {SCRATCH_MANIFEST} or {DURABLE_MANIFEST})")

    # Resume gap: if the model went READY in a previous run but the process
    # died before the upload section was recorded, rebuild it from the merged
    # files still on disk (same inventory the upload used -- the model's
    # validateUpload already proved Fireworks holds exactly these files).
    if "upload" not in manifest and os.path.isdir(MERGED):
        files = sorted(
            fn for fn in os.listdir(MERGED)
            if os.path.isfile(os.path.join(MERGED, fn)) and not fn.startswith(".")
        )
        known = {}
        for shard in manifest.get("merged", {}).get("shards", {}).values():
            fe = shard.get("file", {})
            known[fe.get("name")] = fe
        for fn, fe in manifest.get("merged", {}).get(
                "config_tokenizer_files", {}).items():
            known[fn] = fe
        upload_files = [known.get(fn) or prov.file_entry(os.path.join(MERGED, fn))
                        for fn in files]
        manifest["upload"] = {
            "files": upload_files,
            "file_count": len(upload_files),
            "endpoint": "getUploadEndpoint",
            "note": "rebuilt on resume from local merged files (model was "
                    "already READY; validateUpload passed in the prior run)",
        }
        print("[prep] rebuilt missing upload section from merged dir "
              f"({len(upload_files)} files)", flush=True)

    manifest.setdefault("fireworks", {})
    manifest["fireworks"]["model"] = model
    manifest["fireworks"]["deployment"] = deployment
    manifest["pointer"] = f"fireworks://{model}#{deployment}"

    # Full validation, including the upload/Fireworks section, BEFORE we write
    # the durable copy and BEFORE the scratch directory is deleted.
    prov.validate_manifest(manifest, require_revision=False)
    prov.validate_upload_section(manifest)

    prov.write_manifest(DURABLE_MANIFEST, manifest)
    print(f"[prep] durable provenance written: {DURABLE_MANIFEST}", flush=True)

    # Only now is it safe to free the ~48GB of scratch weights.
    shutil.rmtree(WORK, ignore_errors=True)
    print("[prep] scratch cleaned up", flush=True)


def main() -> None:
    ensure_model_ready()
    acct = fw.get_account()
    dep = ensure_deployment()
    # Validate + durably persist provenance, then free scratch (was previously
    # freed at model-READY, before the deployment and manifest existed).
    finalize_provenance(dep)
    pointer = f"fireworks://{acct}/models/{MODEL_ID}#{dep}"
    print(f"[prep] DONE pointer: {pointer}", flush=True)


if __name__ == "__main__":
    main()
