#!/usr/bin/env bash
# Reproducible, no-training setup for the exact Qwen 3.8-27B Hugging Face audit.
# Run on a Lambda Labs GH200 with the preinstalled CUDA/PyTorch stack.
set -euo pipefail

VENV=${VENV:-/home/ubuntu/qwen38-venv}
MODEL_DIR=${MODEL_DIR:-/home/ubuntu/models/Qwen3.8-27B}
MODEL_ID=Qwen/Qwen3.8-27B
MODEL_REVISION=1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0
TRANSFORMERS_REVISION=2e97985096c1952ef4ab6218148e425f212eaab6
PROVENANCE_MANIFEST=${PROVENANCE_MANIFEST:-/home/ubuntu/qwen38-work/qwen38_hf_provenance.json}
PROVENANCE_MANIFEST_SHA256=ce57239aeaad343f86f9e2acc630833b0c57f87031cb228117e284ce6381b631

python3 -m venv --system-site-packages "$VENV"
"$VENV/bin/pip" install --upgrade pip
"$VENV/bin/pip" install --upgrade \
  "git+https://github.com/huggingface/transformers.git@${TRANSFORMERS_REVISION}" \
  accelerate \
  huggingface_hub \
  hf_transfer \
  "pillow>=10" \
  python-chess \
  safetensors \
  sentencepiece

mkdir -p "$MODEL_DIR"
export HF_HUB_ENABLE_HF_TRANSFER=1
export HF_HOME=/home/ubuntu/.cache/huggingface
"$VENV/bin/python" - <<PY
from huggingface_hub import snapshot_download

path = snapshot_download(
    repo_id="${MODEL_ID}",
    revision="${MODEL_REVISION}",
    local_dir="${MODEL_DIR}",
    max_workers=8,
)
print("MODEL_SNAPSHOT_READY", path)
PY

"$VENV/bin/python" - <<PY
import hashlib
import json
from pathlib import Path
from transformers import AutoConfig, AutoTokenizer

model_dir = Path("${MODEL_DIR}")
manifest_path = Path("${PROVENANCE_MANIFEST}")
def sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()

digest = sha256(manifest_path)
assert digest == "${PROVENANCE_MANIFEST_SHA256}", digest
manifest = json.loads(manifest_path.read_text())
assert manifest["model_id"] == "${MODEL_ID}"
assert manifest["requested_revision"] == "${MODEL_REVISION}"
assert manifest["huggingface_api_revision"] == "${MODEL_REVISION}"
assert manifest["all_files_match"] is True
assert manifest["all_weight_shards_present"] is True
for entry in manifest["files_verified"]:
    path = model_dir / entry["path"]
    assert path.is_file(), path
    assert path.stat().st_size == entry["size_bytes"], path
    assert sha256(path) == entry["expected_sha256"], path
config = AutoConfig.from_pretrained(model_dir, trust_remote_code=False)
tokenizer = AutoTokenizer.from_pretrained(model_dir, trust_remote_code=False)
assert config._name_or_path == str(model_dir)
assert tokenizer.vocab_size > 0
print(json.dumps({
    "model_id": "${MODEL_ID}",
    "model_revision": "${MODEL_REVISION}",
    "transformers_revision": "${TRANSFORMERS_REVISION}",
    "model_type": config.model_type,
    "architectures": config.architectures,
    "tokenizer_class": type(tokenizer).__name__,
    "vocab_size": tokenizer.vocab_size,
    "verified_files": len(manifest["files_verified"]),
}, indent=2))
PY