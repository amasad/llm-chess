#!/usr/bin/env bash
# Runs only on the separately approved A10, never in the Replit workspace.
set -euo pipefail
cd /home/ubuntu/native-ceiling
command -v nvidia-smi >/dev/null
sudo systemctl is-active --quiet lambda-selfterm
# Exact interpreter/tooling; this virtual environment is on the remote GPU host.
python3 -m pip install --user 'uv==0.8.22'
UV="$HOME/.local/bin/uv"
"$UV" python install 3.12.12
"$UV" venv --python 3.12.12 "$HOME/ceiling-python"
PY="$HOME/ceiling-python/bin/python"
python3 - <<'PY' > /home/ubuntu/ceiling-requirements.txt
import json
p=json.load(open("docs/research/chess_native_reference/270m_gpu_preflight.json"))
for group in ("packages","cuda_runtime_packages"):
    for name,version in p["runtime"][group].items():
        print(f"{name}=={version}")
print("chess==1.11.2")
print("grain==0.2.18")
print("apache-beam==2.76.0")
print("jaxtyping==0.3.11")
print("scipy==1.18.1")
PY
"$UV" pip install --python "$PY" -r /home/ubuntu/ceiling-requirements.txt
export PYTHONPATH=/home/ubuntu/native-ceiling
export JAX_PLATFORMS=cuda
"$PY" -u - <<'PY'
import json
from pathlib import Path
from chess_trainer.chess_native_reference_assets import materialize_upstream,acquire_checkpoint
from chess_trainer.chess_native_270m_gpu import _require_gpu,runtime_fingerprint
print("Verifying GPU/runtime before inference",flush=True)
actual=runtime_fingerprint(_require_gpu())
expected=json.load(open("docs/research/chess_native_reference/270m_gpu_preflight.json"))["runtime"]
for field in ("packages","cuda_runtime_packages","nvidia_smi"):
    if actual[field] != expected[field]:
        raise RuntimeError(f"Approved GPU runtime differs in {field}: {actual[field]}")
Path("runtime.actual.json").write_text(json.dumps(actual,indent=2))
print("Acquiring verified source/checkpoint",flush=True)
materialize_upstream(Path("/home/ubuntu/native-assets/searchless_chess"))
acquire_checkpoint("270M",Path("/home/ubuntu/native-assets"),timeout=120)
print("All native asset hashes verified",flush=True)
PY
"$PY" -u -m chess_trainer.chess_native_ceiling_policy gate \
  --source /home/ubuntu/native-assets/searchless_chess \
  --checkpoint /home/ubuntu/native-assets/270M/6400000 \
  --cpu-reference /home/ubuntu/native-ceiling/cpu_reference.json \
  --output /home/ubuntu/native-ceiling/gpu_gate.json
echo "NATIVE_CEILING_POLICY_GATE_PASSED"
exec "$PY" -u -m chess_trainer.chess_native_ceiling_policy serve \
  --source /home/ubuntu/native-assets/searchless_chess \
  --checkpoint /home/ubuntu/native-assets/270M/6400000 \
  --gate-report /home/ubuntu/native-ceiling/gpu_gate.json --port 8765