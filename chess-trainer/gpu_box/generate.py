"""Greedy batch generation for probe prompts (runs ON the box, single GPU).

    python3 generate.py --model <dir> --prompts probe.jsonl --out gen.jsonl \
        --max-new 16

Input rows: {"id": ..., "prompt": ...}. Output rows: {"id", "text"}.
Grading (legality etc.) happens back in the workspace with the existing
harness -- the box only produces raw continuations.
"""
from __future__ import annotations

import argparse
import json

import torch


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--prompts", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-new", type=int, default=16)
    ap.add_argument("--batch", type=int, default=32)
    args = ap.parse_args()

    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(args.model, padding_side="left")
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        args.model, torch_dtype=torch.bfloat16, device_map="cuda:0")
    model.eval()

    rows = [json.loads(ln) for ln in open(args.prompts) if ln.strip()]
    with open(args.out, "w") as f, torch.no_grad():
        for lo in range(0, len(rows), args.batch):
            chunk = rows[lo:lo + args.batch]
            enc = tok([r["prompt"] for r in chunk], return_tensors="pt",
                      padding=True).to("cuda:0")
            gen = model.generate(**enc, max_new_tokens=args.max_new,
                                 do_sample=False,
                                 pad_token_id=tok.pad_token_id)
            for r, g in zip(chunk, gen):
                text = tok.decode(g[enc["input_ids"].shape[1]:],
                                  skip_special_tokens=True)
                f.write(json.dumps({"id": r["id"], "text": text}) + "\n")
            print(f"{min(lo + args.batch, len(rows))}/{len(rows)}", flush=True)


if __name__ == "__main__":
    main()
