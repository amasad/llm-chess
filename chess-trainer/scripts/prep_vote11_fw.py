"""Ship vote11 (30M outcome-RL finisher) to Fireworks.

Idempotent one-shot pipeline, safe to re-run at any point (workflow reboots
just resume):

1. Download the Qwen3-8B bf16 base shards from HF (resumable).
2. Download the vote11 Tinker LoRA adapter (vote11_rl-da33bc09 sampler).
3. Merge adapter -> full bf16 weights (scripts/merge_lora_bf16.py, no torch;
   lm_head delta included via the unembed_tokens->lm_head mapping).
4. Upload to Fireworks as custom base model ``MODEL_ID`` (one-batch rule),
   validate, wait for READY.
5. Create a dedicated deployment (minReplicaCount=1 at create -- min 0 at
   create wedges CREATING forever), wait READY, then PATCH min replicas to 0
   for scale-to-zero.

Prints the final ``fireworks://model#deployment`` pointer.
Run under a workflow (long download; background shells get reaped).
"""
import json
import os
import shutil
import subprocess
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from chess_trainer import fireworks_io as fw  # noqa: E402

MODEL_ID = os.environ.get("PREP_MODEL_ID", "sample-e7c87e8a7f96")
TINKER_CKPT = (
    "tinker://sample-09b4e618b3fc:train:0/"
    "sampler_weights/chess-rl-sampler-9dada139"
)
# /tmp is quota-limited; the ~48GB scratch lives in the workspace.
WORK = os.environ.get("PREP_WORK_DIR", "/home/runner/workspace/fw_merge_vote11")
BASE = os.path.join(WORK, "base")
ADAPTER = os.path.join(WORK, "adapter")
MERGED = os.path.join(WORK, "merged")
ACCEL = os.environ.get("PREP_ACCEL", "NVIDIA_H100_80GB")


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
    print("[prep] downloading Qwen/Qwen3-8B base ...", flush=True)
    snapshot_download(
        "Qwen/Qwen3-8B", local_dir=BASE, max_workers=8,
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

    # 3. merge (resumable per shard)
    from merge_lora_bf16 import main as merge_main
    merge_main(BASE, adir, MERGED)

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

    for _ in range(120):
        state = model_state()
        print(f"[prep] model state: {state}", flush=True)
        if state == "READY":
            # free the ~48GB of scratch once the model is server-side
            shutil.rmtree(WORK, ignore_errors=True)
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


def main() -> None:
    ensure_model_ready()
    acct = fw.get_account()
    dep = ensure_deployment()
    pointer = f"fireworks://{acct}/models/{MODEL_ID}#{dep}"
    print(f"[prep] DONE pointer: {pointer}", flush=True)


if __name__ == "__main__":
    main()
