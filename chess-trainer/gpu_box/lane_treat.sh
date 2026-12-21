#!/usr/bin/env bash
# Treatment lane, runs ON the box under nohup (box-side nohup persists):
#   full-param raw stage -> stage characterization (NLL + probe gen) ->
#   fp_treat terse SFT warm-started from the stage final (weights only).
# Prereg: docs/research/RAWLIT_FP_PREREG.md. All artifacts under ~/out/.
set -euo pipefail
cd ~/gpu_box
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

STAGE_SHA=$(sha256sum ~/data/rawlit_stage_s123679.jsonl | cut -d' ' -f1)
echo "[lane] stage corpus sha $STAGE_SHA"

torchrun --nproc_per_node=8 train_fp.py \
  --data ~/data/rawlit_stage_s123679.jsonl \
  --init Qwen/Qwen3-8B --out ~/out/fp_rawstage \
  --lr 2e-5 --global-batch 128 --micro-batch 8 --max-len 2048 \
  --save-every 400

FINAL=$(ls -d ~/out/fp_rawstage/ckpt_step* | sort -t p -k3 -n | tail -1)
echo "[lane] stage final: $FINAL"

# descriptive characterization only (prereg: never game-benched)
python3 nll.py --model Qwen/Qwen3-8B  --rows ~/data/rawlit_stage_heldout_s2000.jsonl --sample 512 --seed 522 --out ~/out/nll_base.json
python3 nll.py --model "$FINAL"       --rows ~/data/rawlit_stage_heldout_s2000.jsonl --sample 512 --seed 522 --out ~/out/nll_rawstage.json
python3 generate.py --model Qwen/Qwen3-8B --prompts ~/data/probe_prompts.jsonl --out ~/out/probe_gen_base.jsonl --max-new 16
python3 generate.py --model "$FINAL"      --prompts ~/data/probe_prompts.jsonl --out ~/out/probe_gen_rawstage.jsonl --max-new 16

torchrun --nproc_per_node=8 train_fp.py \
  --data ~/data/rawlit_dataset_s1000000.jsonl \
  --expect-sha 7a76b3a3abd888674e26db842ceba03563bf748353f0189e9994db8b43386e03 \
  --init Qwen/Qwen3-8B --resume-from "$FINAL" --out ~/out/fp_treat \
  --lr 2e-5 --global-batch 128 --micro-batch 16 --max-len 2048 \
  --save-every 1200

echo "[lane] TREAT LANE COMPLETE"
