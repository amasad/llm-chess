"""Apply the replacement to the real dense output matrix and re-score.

Independent of the CPU partition shortcut. Use the original saved BF16
states, including *every* prefix, and perform full-width products. This
only needs the base's fifth shard and the effective output adapter.
"""
import json
from pathlib import Path
import sys

import numpy as np
import torch

from qwen_edit_model import check, sha, tensors


def head():
    base = "model-00005-of-00005.safetensors"
    adapter = "adapter_model.safetensors"
    check(base)
    check(adapter)
    check("adapter_config.json")
    spec = json.loads(Path("adapter_config.json").read_text())
    ratio = spec["lora_alpha"] / spec["r"]
    name = "model.unembed_tokens"
    a, b = [t.cuda() for k, t in tensors(adapter, "F32", "base_model.model.")
            if k in (name+".lora_A.weight", name+".lora_B.weight")]
    w = dict(tensors(base, "BF16"))["lm_head.weight"].cuda()
    if a.shape != (128, 4096) or b.shape != (151936, 128):
        raise ValueError("unexpected head")
    for i in range(0, len(b), 8192):
        sl = slice(i, i+8192)
        w[sl].copy_(torch.addmm(w[sl].float(), b[sl], a, alpha=ratio))
    return w


@torch.inference_mode()
def main(fit_hash):
    if sha("qwen_edit_fit.json") != fit_hash:
        raise ValueError("wrong row")
    doc = json.loads(Path("qwen_edit_fit.json").read_text())
    jobs = json.loads(Path("offers.json").read_text())
    torch.backends.cuda.matmul.allow_tf32 = False
    w = head()
    original = w[19860].clone()
    values = {}
    for mode, lo, hi in (("live", 120, 269), ("parity", 0, 120)):
        path = mode+".npz"
        with np.load(path, allow_pickle=False) as f:
            if (json.loads(str(f["lineage"]))["inputs"] != sha("offers.json") or
                    not np.array_equal(original.float().cpu().numpy(), f["head"])):
                raise ValueError("wrong state trace")
            h = torch.from_numpy(f["h"]).view(torch.bfloat16).cuda()
        targets = [t for _, cs in jobs[lo:hi] for c in cs for t in c]
        ids = torch.tensor(targets, device="cuda")
        for row, weights in zip(doc["arms"], [original, *doc["rows"]]):
            w[19860].copy_(torch.as_tensor(weights, dtype=w.dtype, device=w.device))
            out = []
            for i in range(0, len(h), 512):
                logits = (h[i:i+512] @ w.T).float()
                out.append((logits.gather(1, ids[i:i+512, None]).flatten()-logits.logsumexp(1)).cpu())
            values[mode+"_"+row] = torch.cat(out).numpy()
        w[19860].copy_(original)
        values[mode+"_source"] = sha(path)
    np.savez("projected.npz", **values, patch=fit_hash, script=sha(__file__))
    print("sealed full-width replay", sha("projected.npz"))


if __name__ == "__main__":
    main(*sys.argv[1:])
