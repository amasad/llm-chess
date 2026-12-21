"""Restore a mirrored RAWLIT-FP checkpoint from Object Storage to local disk
(for re-seeding a fresh box on resume, or for inspection).

    PYTHONPATH=chess-trainer python chess-trainer/gpu_box/pull_ckpt.py \
        rawlitfp/fp_control/ckpt_step600 [dest_dir]

Verifies every file's sha256 against the git-tracked manifest
(chess-trainer/gpu_weights.json) -- a silently truncated 16GB pull must fail
loud, not train.
"""
from __future__ import annotations

import hashlib
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from chess_trainer import object_store  # noqa: E402

REPO = os.path.join(os.path.dirname(__file__), "..")


def _sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    entry_key = sys.argv[1]
    man = json.load(open(os.path.join(REPO, "gpu_weights.json")))
    if entry_key not in man:
        raise SystemExit(f"{entry_key} not in gpu_weights.json; have: "
                         f"{sorted(man)[:10]}")
    e = man[entry_key]
    dest = sys.argv[2] if len(sys.argv) > 2 else os.path.join(
        REPO, "artifacts", "gpu_relay", e["arm"], e["ckpt"])
    os.makedirs(dest, exist_ok=True)
    for fn, want in e["files"].items():
        path = os.path.join(dest, fn)
        if os.path.exists(path) and _sha256(path) == want:
            print(f"  {fn}: already present, sha OK")
            continue
        key = e["prefix"] + fn
        print(f"  pulling {fn} ...", flush=True)
        if not object_store.download_file(key, path):
            raise SystemExit(f"download FAILED for {key}")
        got = _sha256(path)
        if got != want:
            raise SystemExit(f"sha mismatch for {fn}: {got[:16]} != "
                             f"{want[:16]} -- refusing")
        print(f"  {fn}: pulled, sha OK")
    # cursor rides the manifest too, in case the file copy is ever lost
    cur_path = os.path.join(dest, "cursor.json")
    if not os.path.exists(cur_path):
        json.dump(e["cursor"], open(cur_path, "w"), indent=1)
    print(f"restored {entry_key} -> {dest}")


if __name__ == "__main__":
    main()
