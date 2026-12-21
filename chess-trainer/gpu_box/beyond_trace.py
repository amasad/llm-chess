"""Isolated replay. Return projections and sufficient statistics, not secrets.

The pawn afterstates have nine or seven tokens. The ordinary boards instead
use the champion's real history and every legal UCI branch. We only need the
last boundary of a branch to evaluate the two-row readout.
"""
import json
from pathlib import Path
import sys
import numpy as np
import torch
from qwen_edit_model import load, forward, sha
from qwen_edit_trace import batch, save


def chess_batch(w, jobs):
    h = batch(w, jobs)
    tails = [c for _, cs in jobs for c in cs]
    idx = np.cumsum([len(c) for c in tails])-1
    target = torch.tensor([t for c in tails for t in c], device=h.device)
    log = []
    for i in range(0, len(h), 512):
        logits = (h[i:i+512]@w["lm_head"].T).float()
        log.append(logits.gather(1, target[i:i+512, None]).flatten()-logits.logsumexp(1))
    log = torch.cat(log).cpu().numpy().astype("f8")
    return h[idx], np.add.reduceat(log, np.r_[0, idx[:-1]+1])


@torch.inference_mode()
def run(mode, filename, digest):
    if sha(filename) != digest:
        raise ValueError("wrong input")
    w = load()
    meta = dict(script=sha(__file__), model=sha("qwen_edit_model.py"), branches=sha("qwen_edit_trace.py"),
                inputs=digest, gpu=torch.cuda.get_device_name(), torch=str(torch.__version__))
    out = {"head": w["lm_head"][[3164, 4038]].float().cpu().numpy()}
    x, scores = [], []
    if mode in ("locked", "single"):
        with np.load(filename, allow_pickle=False) as archive:
            jobs = torch.tensor(archive["ids"], device="cuda")
        for i in range(0, len(jobs), 1024):
            h = forward(w, jobs[i:i+1024], torch.arange(jobs.size(1), device="cuda")[None])
            x.append(h[:, -1].contiguous().view(torch.uint16).cpu().numpy())
    else:
        jobs = json.loads(Path(filename).read_text())
        for i in range(0, len(jobs), 12):
            h, logp = chess_batch(w, jobs[i:i+12])
            scores.append(logp)
            x.append(h.contiguous().view(torch.uint16).cpu().numpy())
            if not i % 240:
                print("captured", mode, i, flush=True)
        out["scores"] = np.concatenate(scores)
    out["h"] = np.concatenate(x)
    save(mode+"_trace", out, meta)


if __name__ == "__main__":
    run(*sys.argv[1:])
