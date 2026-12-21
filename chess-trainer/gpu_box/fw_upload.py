"""Standalone Fireworks custom-base uploader (runs ON the box; stdlib only).

Mirror of scripts/fw_upload_model.py without chess_trainer imports (the box
has no tinker SDK). Fireworks semantics preserved: every :getUploadEndpoint
call rotates the storage prefix, so each attempt uploads the ENTIRE file set
from one endpoint call.

    export FIREWORKS_API_KEY=...
    python3 fw_upload.py MODEL_DIR MODEL_ID --create
    python3 fw_upload.py MODEL_DIR MODEL_ID            # upload all files
    python3 fw_upload.py MODEL_DIR MODEL_ID --validate # validate + poll READY
"""
from __future__ import annotations

import json
import os
import sys
import time
import urllib.request

API = "https://api.fireworks.ai"


def _headers():
    return {"Authorization": f"Bearer {os.environ['FIREWORKS_API_KEY']}",
            "Content-Type": "application/json",
            "User-Agent": "chess-trainer-gpu-box/1.0"}


def _req(method: str, path: str, body: dict | None = None) -> dict:
    data = json.dumps(body).encode() if body is not None else None
    req = urllib.request.Request(API + path, data=data, method=method,
                                 headers=_headers())
    try:
        with urllib.request.urlopen(req, timeout=120) as r:
            return json.loads(r.read())
    except urllib.error.HTTPError as e:
        raise SystemExit(f"{method} {path} -> {e.code}: "
                         f"{e.read().decode()[:400]}")


def account() -> str:
    if os.environ.get("FIREWORKS_ACCOUNT"):
        return os.environ["FIREWORKS_ACCOUNT"]
    return _req("GET", "/v1/accounts")["accounts"][0]["name"]


def main() -> None:
    model_dir, model_id = sys.argv[1], sys.argv[2]
    acct = account()
    model = f"{acct}/models/{model_id}"
    files = sorted(fn for fn in os.listdir(model_dir)
                   if os.path.isfile(os.path.join(model_dir, fn))
                   and not fn.startswith(".") and fn != "DONE"
                   and fn != "cursor.json")

    if "--create" in sys.argv:
        cfg = json.load(open(os.path.join(model_dir, "config.json")))
        body = {"modelId": model_id, "model": {
            "displayName": model_id, "kind": "HF_BASE_MODEL",
            "baseModelDetails": {
                "checkpointFormat": "HUGGINGFACE",
                "modelType": cfg.get("model_type", ""),
                "moe": False, "worldSize": 1,
                "huggingfaceFiles": files}}}
        print("created:", _req("POST", f"/v1/{acct}/models", body).get("name"))
        return

    if "--validate" in sys.argv:
        print("validateUpload:",
              json.dumps(_req("GET", f"/v1/{model}:validateUpload"))[:300])
        for _ in range(60):
            state = _req("GET", f"/v1/{model}").get("state")
            print("state:", state, flush=True)
            if state == "READY":
                return
            time.sleep(30)
        raise SystemExit("model never reached READY")

    sizes = {fn: os.path.getsize(os.path.join(model_dir, fn)) for fn in files}
    resp = _req("POST", f"/v1/{model}:getUploadEndpoint",
                {"filenameToSize": {fn: str(s) for fn, s in sizes.items()}})
    urls = resp["filenameToSignedUrls"]
    missing = [fn for fn in files if fn not in urls]
    if missing:
        raise SystemExit(f"no signed URL for {missing}; re-run --create so "
                         f"huggingfaceFiles matches")
    from concurrent.futures import ThreadPoolExecutor

    def put(fn):
        path = os.path.join(model_dir, fn)
        t0 = time.time()
        stream = open(path, "rb")
        req = urllib.request.Request(
            urls[fn], data=stream, method="PUT",
            headers={"Content-Type": "application/octet-stream",
                     "Content-Length": str(sizes[fn]),
                     "x-goog-content-length-range": f"{sizes[fn]},{sizes[fn]}"})
        try:
            with urllib.request.urlopen(req, timeout=2400) as r:
                assert r.status == 200
        finally:
            stream.close()
        print(f"uploaded {fn} ({sizes[fn]/1e9:.2f} GB) "
              f"in {time.time()-t0:.0f}s", flush=True)

    with ThreadPoolExecutor(max_workers=4) as ex:
        list(ex.map(put, files))
    print(f"uploaded all {len(files)} files; run --validate next")


if __name__ == "__main__":
    main()
