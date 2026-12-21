#!/usr/bin/env bash
# Runs ON the rented Lambda box (Lambda Stack image: drivers+CUDA+torch preinstalled).
# Idempotent. Usage: bash bootstrap.sh
set -euo pipefail
mkdir -p ~/data ~/out ~/gpu_box
python3 -c "import torch; print('torch', torch.__version__, 'cuda', torch.cuda.is_available(), torch.cuda.device_count(), 'GPUs')"
REQ="$(cd "$(dirname "$0")" && pwd)/requirements-fullweight2m.txt"
test -f "$REQ"
python3 -m pip install --disable-pip-version-check --no-input --upgrade -r "$REQ"
python3 - <<'PY'
from PIL import Image
from transformers.models.qwen3.modeling_qwen3 import Qwen3DecoderLayer
import huggingface_hub, safetensors, tokenizers, transformers
assert hasattr(Image, "Resampling"), "Pillow must expose Image.Resampling"
assert transformers.__version__ == "5.13.1"
assert tokenizers.__version__ == "0.22.2"
assert safetensors.__version__ == "0.8.0"
assert huggingface_hub.__version__ == "1.23.0"
print("pinned runtime OK", transformers.__version__, tokenizers.__version__,
      safetensors.__version__, huggingface_hub.__version__, "qwen3 OK")
PY
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader | sort | uniq -c
echo "bootstrap OK"
