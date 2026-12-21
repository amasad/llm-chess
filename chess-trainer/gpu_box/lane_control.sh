#!/usr/bin/env bash
# Control lane, runs ON the box under nohup: fp_control terse SFT from the
# fresh base. Prereg: docs/research/RAWLIT_FP_PREREG.md.
set -euo pipefail
cd ~/gpu_box
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

torchrun --nproc_per_node=8 train_fp.py \
  --data ~/data/rawlit_dataset_s1000000.jsonl \
  --expect-sha 7a76b3a3abd888674e26db842ceba03563bf748353f0189e9994db8b43386e03 \
  --init Qwen/Qwen3-8B --out ~/out/fp_control \
  --lr 2e-5 --global-batch 128 --micro-batch 16 --max-len 2048 \
  --save-every 1200

echo "[lane] CONTROL LANE COMPLETE"
