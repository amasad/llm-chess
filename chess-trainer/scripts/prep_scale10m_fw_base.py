"""Prep the curriculum warm-start base for the dense lane (task: dense retry).

Idempotent one-shot pipeline, safe to re-run at any point (workflow reboots
just resume):

1. Download the Qwen3-8B bf16 base shards from HF (resumable).
2. Download the scale10m best-trajectory Tinker LoRA adapter
   (scale10m_sft-057113c7, greedy 30% / sampled 75%).
3. Merge adapter -> full bf16 weights (scripts/merge_lora_bf16.py, no torch).
4. Upload to Fireworks as custom base model ``MODEL_ID`` and validate.

Exits 0 with "READY" once the Fireworks model is usable as an SFT baseModel.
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

MODEL_ID = os.environ.get("PREP_MODEL_ID", "scale10m-best-full")
TINKER_CKPT = (
    "tinker://sample-26d436945aee:train:0/"
    "sampler_weights/bench-scale10m_sft-56696-1f3502"
)
WORK = os.environ.get("PREP_WORK_DIR", "/tmp/merge")
BASE = os.path.join(WORK, "base")
ADAPTER = os.path.join(WORK, "adapter")
MERGED = os.path.join(WORK, "merged")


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


def main() -> None:
    state = model_state()
    print(f"[prep] Fireworks model {MODEL_ID} state: {state}")
    if state == "READY":
        print("[prep] READY — nothing to do.")
        return

    os.makedirs(WORK, exist_ok=True)

    # 1. base weights (resumable)
    from huggingface_hub import snapshot_download
    print("[prep] downloading Qwen/Qwen3-8B base ...")
    snapshot_download(
        "Qwen/Qwen3-8B", local_dir=BASE, max_workers=8,
        allow_patterns=["*.safetensors", "*.json", "*.txt",
                        "tokenizer*", "merges*", "vocab*"],
    )
    print("[prep] base download complete")

    # 2. adapter
    adir = find_adapter_dir()
    if adir is None:
        print("[prep] downloading Tinker adapter ...")
        subprocess.run(
            ["tinker", "checkpoint", "download", TINKER_CKPT,
             "--output", ADAPTER],
            check=True,
        )
        adir = find_adapter_dir()
        if adir is None:
            raise SystemExit("adapter download produced no adapter_model.safetensors")
    print(f"[prep] adapter at {adir}")

    # 3. merge (resumable per shard)
    from merge_lora_bf16 import main as merge_main
    merge_main(BASE, adir, MERGED)

    # 4. upload to Fireworks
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
        print("[prep] created model record:", resp.get("name"))

    # one endpoint call for the FULL file set (prefix rotates per call)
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
              f"in {time.time()-t0:.0f}s")

    with ThreadPoolExecutor(max_workers=3) as ex:
        list(ex.map(put, files))
    v = fw._get(f"/v1/{model}:validateUpload")
    print("[prep] validateUpload:", json.dumps(v)[:300])

    for _ in range(120):
        state = model_state()
        print(f"[prep] state: {state}")
        if state == "READY":
            print(f"[prep] READY: accounts path = {model}")
            # free the ~48GB of scratch once the model is server-side
            shutil.rmtree(MERGED, ignore_errors=True)
            return
        if state in ("UPLOAD_FAILED", "FAILED"):
            raise SystemExit(f"model state {state}")
        time.sleep(30)
    raise SystemExit("timed out waiting for READY")


if __name__ == "__main__":
    main()
