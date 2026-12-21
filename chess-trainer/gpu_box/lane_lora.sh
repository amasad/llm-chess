#!/usr/bin/env bash
# LoRA-128 lane (task #563 step 2), runs ON the box under nohup: rank-128
# adapters on every linear projection incl. lm_head, base frozen, LR 2e-4,
# everything else identical to lane_control.sh (fp_control). Prereg:
# docs/research/RAWLIT_FP_PREREG.md step-2 amendment (2026-08-11).
set -euo pipefail
cd ~/gpu_box
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

RESUME=""
LAST=$(ls -d ~/out/fp_lora128/ckpt_step* 2>/dev/null | sort -t p -k3 -n | tail -1 || true)
if [ -n "$LAST" ] && [ -f "$LAST/DONE" ]; then
  RESUME="--resume-from $LAST"
  echo "[lane] resuming from $LAST"
fi

NPROC=$(nvidia-smi -L | wc -l)
torchrun --nproc_per_node="$NPROC" train_fp.py \
  --data ~/data/rawlit_dataset_s1000000.jsonl \
  --expect-sha 7a76b3a3abd888674e26db842ceba03563bf748353f0189e9994db8b43386e03 \
  --init Qwen/Qwen3-8B --out ~/out/fp_lora128 $RESUME \
  --lora-rank 128 \
  --lr 2e-4 --global-batch 128 --micro-batch 16 --max-len 2048 \
  --save-every 1200

FINAL=$(ls -d ~/out/fp_lora128/ckpt_step* | sort -t p -k3 -n | tail -1)
echo "[lane] final adapter: $FINAL"
python3 merge_peft.py --ckpt "$FINAL" --base Qwen/Qwen3-8B --out ~/out/fp_lora128_merged
echo "[lane] LORA LANE COMPLETE"
