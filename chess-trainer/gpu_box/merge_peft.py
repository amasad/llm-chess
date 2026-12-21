"""Merge a train_fp.py --lora-rank adapter checkpoint into full bf16 (ON box).

Mirrors the training-side wrapping exactly (same LoraConfig, same strict=False
load of the FSDP-full-state adapter tensors), then peft merge_and_unload and
a plain HF save_pretrained in bf16 -- the same artifact shape fw_upload.py
expects from a full-param checkpoint.

    python3 merge_peft.py --ckpt ~/out/fp_lora128/ckpt_stepN \
        --base Qwen/Qwen3-8B --out ~/out/fp_lora128_merged
"""
from __future__ import annotations

import argparse
import json

import torch


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--base", default="")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    meta = json.load(open(f"{args.ckpt}/adapter_meta.json"))
    base = args.base or meta["base"]
    rank = meta["lora_rank"]

    from peft import LoraConfig, get_peft_model
    from safetensors.torch import load_file
    from transformers import AutoModelForCausalLM, AutoTokenizer

    print(f"[merge] loading base {base} (fp32)", flush=True)
    model = AutoModelForCausalLM.from_pretrained(base,
                                                 torch_dtype=torch.float32)
    target = sorted({
        name.rsplit(".", 1)[-1]
        for name, mod in model.named_modules()
        if isinstance(mod, torch.nn.Linear)
    })
    model = get_peft_model(model, LoraConfig(
        r=rank, lora_alpha=meta["lora_alpha"], lora_dropout=0.0,
        bias="none", task_type="CAUSAL_LM", target_modules=target))
    sd = load_file(f"{args.ckpt}/adapter_model.safetensors")
    missing, unexpected = model.load_state_dict(sd, strict=False)
    assert not unexpected, f"unexpected adapter keys: {unexpected[:5]}"
    loaded = {k for k in sd}
    lora_params = {n for n, _ in model.named_parameters() if "lora_" in n}
    absent = lora_params - loaded
    assert not absent, f"adapter file missing {len(absent)} lora tensors: " \
                       f"{sorted(absent)[:3]}"
    print(f"[merge] loaded {len(sd)} adapter tensors; merging", flush=True)
    merged = model.merge_and_unload()
    merged = merged.to(torch.bfloat16)
    merged.save_pretrained(args.out, safe_serialization=True)
    AutoTokenizer.from_pretrained(base).save_pretrained(args.out)
    print(f"[merge] wrote {args.out}", flush=True)


if __name__ == "__main__":
    main()
