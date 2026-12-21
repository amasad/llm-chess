"""Replay the October holdout with actual replacement rows, not a shortcut."""
import json
from pathlib import Path
import sys

import numpy as np
import torch

import qwen_edit_trace as trace
from qwen_edit_model import load, sha


@torch.inference_mode()
def main(patch, tokens, first):
    inputs = {"qwen_edit_local.json": patch, "october.json": tokens, "qwen_edit_fit.json": first}
    if any(sha(name) != value for name, value in inputs.items()):
        raise ValueError("wrong data or weights")
    local = json.loads(Path("qwen_edit_local.json").read_text())
    initial = json.loads(Path("qwen_edit_fit.json").read_text())
    if local["jobs"] != tokens or local["arms"] != ["original", "edit", "shuffled", "random"]:
        raise ValueError("different protocol")
    jobs = json.loads(Path("october.json").read_text())
    w = load()
    head = w["lm_head"]
    old = head[19860].clone()
    weights = [old, *local["rows"], initial["rows"][0]]
    out = {}
    for mode, sample in (("october", jobs), ("live", None), ("parity", None)):
        if sample is not None:
            # The projection is untied; the prompt and completion states
            # are identical across all interventions.
            ys = []
            for start in range(0, len(sample), 12):
                ys.append(trace.batch(w, sample[start:start+12]).cpu())
                if not start % 120:
                    print("captured", start, flush=True)
            hidden = torch.cat(ys).cuda()
        else:
            with np.load(mode+".npz", allow_pickle=False) as f:
                if sha("offers.json") != json.loads(str(f["lineage"]))["inputs"]:
                    raise ValueError("changed development tokens")
                hidden = torch.from_numpy(f["h"]).view(torch.bfloat16).cuda()
            sample = json.loads(Path("offers.json").read_text())
            sample = sample[120:269] if mode == "live" else sample[:120]
            inputs[mode] = sha(mode+".npz")
        ids = torch.tensor([t for _, cs in sample for c in cs for t in c], device="cuda")
        if len(ids) != len(hidden):
            raise ValueError("missing tokens")
        scores = []
        for row in weights:
            head[19860].copy_(torch.as_tensor(row, device=head.device, dtype=head.dtype))
            logp = []
            for i in range(0, len(hidden), 512):
                logits = (hidden[i:i+512] @ head.T).float()
                logp.append((logits.gather(1, ids[i:i+512, None]).flatten()-logits.logsumexp(1)).cpu())
            scores.append(torch.cat(logp).numpy())
        head[19860].copy_(old)
        out[mode] = np.stack(scores, 1)
        print("scored", mode, flush=True)
    np.savez("dense.npz", inputs=json.dumps(inputs), script=sha(__file__),
             model=sha("qwen_edit_model.py"), trace=sha("qwen_edit_trace.py"), **out)
    print("verified dense", sha("dense.npz"))


if __name__ == "__main__":
    main(*sys.argv[1:])
