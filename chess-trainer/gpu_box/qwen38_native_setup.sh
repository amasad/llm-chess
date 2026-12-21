#!/usr/bin/env bash
# Isolated, no-training setup for the exact Qwen 3.8-27B native-interface smoke.
set -euo pipefail

ROOT=${ROOT:?set unique run root}
SRC=${SRC:?set uploaded source root}
VENV="$ROOT/venv"
MODEL_DIR="$ROOT/model"
HF_HOME="$ROOT/hf-cache"
MODEL_ID=Qwen/Qwen3.8-27B
MODEL_REVISION=1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0
TRANSFORMERS_REVISION=2e97985096c1952ef4ab6218148e425f212eaab6

umask 077
mkdir -p "$ROOT" "$MODEL_DIR" "$HF_HOME"
python3 -m venv --system-site-packages "$VENV"
"$VENV/bin/pip" install --upgrade pip
"$VENV/bin/pip" install --upgrade \
  "git+https://github.com/huggingface/transformers.git@${TRANSFORMERS_REVISION}" \
  accelerate huggingface_hub hf_transfer "jinja2>=3.1" "pillow>=10" \
  python-chess safetensors sentencepiece

export HF_HUB_ENABLE_HF_TRANSFER=1
export HF_HOME
# Source-bundled, hash-pinned template only: no tokenizer or weights needed.
# set -e makes any import/version/template failure stop before snapshot_download.
PYTHONPATH="$SRC" "$VENV/bin/python" - <<PY
import json
from pathlib import Path
from chess_trainer.qwen38_native_runtime import native_environment_preflight

receipt = native_environment_preflight(
    Path("${SRC}") / "docs/research/qwen38_native/upstream/chat_template.jinja")
path = Path("${ROOT}") / "environment_preflight.json"
path.write_text(json.dumps(receipt, indent=2) + "\n")
print("Native environment preflight passed:", json.dumps(receipt), flush=True)
PY

"$VENV/bin/python" - <<PY
from huggingface_hub import snapshot_download
print(snapshot_download(
    repo_id="${MODEL_ID}",
    revision="${MODEL_REVISION}",
    local_dir="${MODEL_DIR}",
    max_workers=8,
))
PY

PYTHONPATH="$SRC" "$VENV/bin/python" - <<PY
import json
from pathlib import Path
from chess_trainer.qwen38_hf_eval import validate_local_snapshot, validate_transformers_install
from chess_trainer.qwen38_native_runtime import validate_interface_snapshot
import transformers

root = Path("${SRC}")
model = Path("${MODEL_DIR}")
validate_transformers_install(transformers)
original = validate_local_snapshot(
    model, root / "docs/research/qwen38_hf_provenance.json")
interface = validate_interface_snapshot(
    model, root / "docs/research/qwen38_native/interface_manifest.json")
receipt = {
    "model_id": "${MODEL_ID}",
    "model_revision": "${MODEL_REVISION}",
    "transformers_revision": "${TRANSFORMERS_REVISION}",
    "environment_preflight": json.loads(
        (Path("${ROOT}") / "environment_preflight.json").read_text()),
    "original": original,
    "interface": interface,
}
path = Path("${ROOT}") / "setup_receipt.json"
path.write_text(json.dumps(receipt, indent=2) + "\n")
print(json.dumps(receipt, indent=2))
PY