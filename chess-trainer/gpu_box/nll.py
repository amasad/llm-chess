"""Held-out mean-NLL scorer (runs ON the box, single GPU).

    python3 nll.py --model Qwen/Qwen3-8B --rows heldout.jsonl --sample 512 --seed 522

Teacher-forced mean NLL per completion token -- same math as the workspace
`rawlit_run._mean_nll`, so full-param stage ppl is directly comparable to the
#522 LoRA stage's 20.97 -> 9.44. Deterministic subsample: seeded shuffle of
row indices, first --sample rows.
"""
from __future__ import annotations

import argparse
import json
import math
import random

import torch


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--rows", required=True)
    ap.add_argument("--sample", type=int, default=512)
    ap.add_argument("--seed", type=int, default=522)
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(
        args.model, torch_dtype=torch.bfloat16, device_map="cuda:0")
    model.eval()

    rows = [json.loads(ln) for ln in open(args.rows) if ln.strip()]
    idx = list(range(len(rows)))
    random.Random(args.seed).shuffle(idx)
    rows = [rows[i] for i in idx[: args.sample]]

    total_nll, total_toks = 0.0, 0
    with torch.no_grad():
        for r in rows:
            p = tok.encode(r["prompt"], add_special_tokens=False)
            c = tok.encode(r["completion"], add_special_tokens=False)
            ids = torch.tensor([(p + c)[:4096]], device="cuda:0")
            logits = model(ids).logits[0]
            lp = torch.log_softmax(logits.float(), dim=-1)
            span = range(max(len(p), 1), ids.shape[1])
            for t in span:
                total_nll -= lp[t - 1, ids[0, t]].item()
                total_toks += 1
    mean_nll = total_nll / total_toks
    out = {"model": args.model, "rows_scored": len(rows),
           "completion_tokens": total_toks,
           "mean_nll": round(mean_nll, 4), "ppl": round(math.exp(mean_nll), 4)}
    print(json.dumps(out))
    if args.out:
        json.dump(out, open(args.out, "w"), indent=1)


if __name__ == "__main__":
    main()
