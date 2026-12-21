"""Capture all five scoring boundaries, sharing a prompt between candidates.

Each candidate has its own causal branch: its first token is predicted
from the last prompt state. It can attend to the full prompt but never to
another move. Compare a small batch against ordinary independent sequences.
Nothing here reads a chess label or chooses a move.
"""
import json
import sys
from pathlib import Path

import numpy as np
import torch

from qwen_edit_model import SHA, forward, load, sha

ENDS = "944b2a7a0876fe13f66257ec198f6b0f9bc5c837de9d8a03c7a94a95e26a9797"


def tree(prompt, completions):
    ids = list(prompt)
    positions = list(range(len(ids)))
    ancestors = []
    predict = []
    for c in completions:
        idx = [len(prompt)-1] + list(range(len(ids), len(ids)+len(c)-1))
        predict.extend(idx)
        ancestors.extend([idx[1:i+1] for i in range(1, len(idx))])
        ids.extend(c[:-1])
        positions.extend(range(len(prompt), len(prompt)+len(c)-1))
    mask = np.zeros((len(ids), len(ids)), dtype=bool)
    n = len(prompt)
    mask[:, :n] = True
    mask[:n, :n] = np.tri(n, dtype=bool)
    for i, prev in enumerate(ancestors, start=n):
        mask[i, prev] = True
    return ids, positions, mask, predict


def batch(w, rows):
    trees = [tree(p, tails) for p, tails in rows]
    size = (max(len(t[0]) for t in trees)+15)//16*16
    ids = np.zeros((len(rows), size), dtype=np.int64)
    pos = np.zeros_like(ids)
    allowed = np.zeros((len(rows), 1, size, size), dtype=bool)
    idx = []
    for i, (tokens, positions, mask, predict) in enumerate(trees):
        n = len(tokens)
        ids[i, :n], pos[i, :n] = tokens, positions
        allowed[i, 0, :n, :n] = mask
        allowed[i, 0, n:, 0] = True
        idx.extend([j+size*i for j in predict])
    x = forward(w, torch.from_numpy(ids).cuda(), torch.from_numpy(pos).cuda(),
                torch.from_numpy(allowed).cuda())
    return x.flatten(0, 1)[idx]


def trace(w, rows):
    hs, info = [], []
    for start in range(0, len(rows), 12):
        jobs = rows[start:start+12]
        y = batch(w, jobs)
        # Independent check: no tree mask, one contiguous prompt+move.
        if start == 0:
            p, cs = jobs[0]
            ids = torch.tensor([p+cs[0][:-1]], device="cuda")
            ref = forward(w, ids, torch.arange(ids.size(1), device="cuda")[None])
            sim = torch.nn.functional.cosine_similarity(ref[0, len(p)-1:].float(), y[:len(cs[0])].float())
            print("independent vs batched cosine", sim.tolist(), flush=True)
            if not (sim > .97).all():
                raise ValueError("mask or position drift")
        labels = torch.tensor([t for _, cs in jobs for c in cs for t in c], device="cuda")
        if len(labels) != len(y):
            raise ValueError("token span mismatch")
        hs.append(y.view(torch.uint16).cpu().numpy())
        for i in range(0, len(y), 512):
            logits = (y[i:i+512] @ w["lm_head"].T).float()
            chosen = logits.gather(1, labels[i:i+512, None]).squeeze(1)
            z = logits.logsumexp(1)
            info.append(torch.stack((chosen-z, z, logits[:, 19860]), 1).cpu().numpy())
        if not start % 240:
            print("captured", start, flush=True)
    return dict(h=np.concatenate(hs), log=np.concatenate(info))


def save(name, data, lineage):
    path = Path(name+".npz")
    np.savez(name+".building.npz", **data, lineage=json.dumps(lineage, sort_keys=True))
    Path(name+".building.npz").replace(path)
    print("sealed", name, sha(path), flush=True)


@torch.inference_mode()
def run(mode, expected):
    name = "ends.json" if mode == "ends" else "offers.json"
    if sha(name) != expected or (name == "ends.json" and expected != ENDS):
        raise ValueError("input changed")
    w = load()
    lineage = dict(files=SHA, inputs=expected, source=sha(__file__), model=sha("qwen_edit_model.py"),
                   torch=str(torch.__version__), gpu=torch.cuda.get_device_name(), mode=mode)
    data = json.loads(Path(name).read_text())
    if mode == "ends":
        x = torch.tensor(data, device="cuda")
        h = []
        for i in range(0, len(x), 1024):
            part = forward(w, x[i:i+1024], torch.arange(7, device="cuda")[None])
            h.append(part[:, -1].contiguous().view(torch.uint16).cpu().numpy())
        save("ends", dict(h=np.concatenate(h), head=w["lm_head"][[3164, 4038]].float().cpu().numpy()), lineage)
    else:
        lo, hi = {"parity": (0, 120), "live": (120, 269), "fit": (269, 2829)}[mode]
        obs = trace(w, data[lo:hi])
        obs["head"] = w["lm_head"][19860].float().cpu().numpy()
        save(mode, obs, lineage)


if __name__ == "__main__":
    run(*sys.argv[1:])
