"""Upload a full HF model directory to Fireworks as a custom base model.

IMPORTANT Fireworks semantics: every ``:getUploadEndpoint`` call rotates the
model's storage prefix, and validation only sees files uploaded with the
LATEST batch of signed URLs. So a partial upload is worthless — each attempt
must upload the *entire* file set from one endpoint call. This script does
exactly that (parallel PUTs to fit in one run); rerunning after a failure
simply starts a fresh full batch.

Usage:
  python fw_upload_model.py MODEL_DIR MODEL_ID --create    # create model record
  python fw_upload_model.py MODEL_DIR MODEL_ID             # upload all files
  python fw_upload_model.py MODEL_DIR MODEL_ID --validate  # validate + state
"""
import json
import os
import sys
import time
import urllib.request

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from chess_trainer import fireworks_io as fw  # noqa: E402


def _model_files(model_dir: str) -> list[str]:
    return sorted(
        fn for fn in os.listdir(model_dir)
        if os.path.isfile(os.path.join(model_dir, fn)) and not fn.startswith(".")
    )


def main():
    model_dir, model_id = sys.argv[1], sys.argv[2]
    acct = fw.get_account()
    model = f"{acct}/models/{model_id}"
    files = _model_files(model_dir)

    if "--create" in sys.argv:
        # huggingfaceFiles must declare every filename or getUploadEndpoint
        # rejects them as "unexpected file". parameterCount is not settable.
        cfg = json.load(open(os.path.join(model_dir, "config.json")))
        body = {
            "modelId": model_id,
            "model": {
                "displayName": model_id,
                "kind": "HF_BASE_MODEL",
                "baseModelDetails": {
                    "checkpointFormat": "HUGGINGFACE",
                    "modelType": cfg.get("model_type", ""),
                    "moe": bool(cfg.get("num_experts") or cfg.get("num_local_experts")),
                    "worldSize": 1,
                    "huggingfaceFiles": files,
                },
            },
        }
        resp = fw._post(f"/v1/{acct}/models", body)
        print("created model:", resp.get("name"))
        return

    if "--validate" in sys.argv:
        v = fw._get(f"/v1/{model}:validateUpload")
        print("validateUpload:", json.dumps(v)[:300])
        m = fw._get(f"/v1/{model}")
        print("state:", m.get("state"))
        return

    # One endpoint call for the FULL file set; all PUTs use this batch's URLs.
    sizes = {fn: os.path.getsize(os.path.join(model_dir, fn)) for fn in files}
    resp = fw._post(f"/v1/{model}:getUploadEndpoint",
                    {"filenameToSize": {fn: str(s) for fn, s in sizes.items()}})
    urls = resp["filenameToSignedUrls"]
    missing = [fn for fn in files if fn not in urls]
    if missing:
        raise SystemExit(f"no signed URL for: {missing} — recreate the model "
                         f"record with --create so huggingfaceFiles matches.")
    from concurrent.futures import ThreadPoolExecutor

    def put(fn):
        path = os.path.join(model_dir, fn)
        stream = open(path, "rb")
        req = urllib.request.Request(
            urls[fn], data=stream, method="PUT",
            headers={"Content-Type": "application/octet-stream",
                     "Content-Length": str(sizes[fn]),
                     "x-goog-content-length-range": f"{sizes[fn]},{sizes[fn]}"})
        t0 = time.time()
        try:
            with urllib.request.urlopen(req, timeout=2400) as r:
                assert r.status == 200
        finally:
            stream.close()
        print(f"uploaded {fn} ({sizes[fn]/1e9:.2f} GB) in {time.time()-t0:.0f}s")
        return fn

    with ThreadPoolExecutor(max_workers=6) as ex:
        list(ex.map(put, files))
    print(f"uploaded all {len(files)} files in one batch; "
          f"run with --validate to finish.")


if __name__ == "__main__":
    main()
