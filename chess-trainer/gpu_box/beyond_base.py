"""Paired rook activation probe: omit every LoRA update in the base arm."""
import torch
import json
import numpy as np
from pathlib import Path

from qwen_edit_model import SHA, SHARDS, check, forward, load, sha, tensors
from qwen_edit_trace import ENDS, save


def base():
    for name in SHARDS:
        check(name)
    check("config.json")
    torch.backends.cuda.matmul.allow_tf32 = False
    weights = {k.removesuffix(".weight"): v.cuda()
               for path in SHARDS for k, v in tensors(path, "BF16")}
    if len(weights) != 399:
        raise ValueError("missing base weights")
    return weights


@torch.inference_mode()
def capture(w, ids):
    chunks = []
    for start in range(0, len(ids), 1024):
        h = forward(w, ids[start:start+1024], torch.arange(ids.size(1), device="cuda")[None])
        chunks.append(h[:, -1].contiguous().view(torch.uint16).cpu().numpy())
    return np.concatenate(chunks)


if __name__ == "__main__":
    if sha("ends.json") != ENDS:
        raise ValueError("different inputs")
    ids = torch.tensor(json.loads(Path("ends.json").read_text())[28056:], device="cuda")
    states = {"base": capture(base(), ids), "champion": capture(load(), ids)}
    save("twin", states, dict(inputs=ENDS, files=SHA, code=sha(__file__),
                              gpu=torch.cuda.get_device_name(), model=sha("qwen_edit_model.py")))
