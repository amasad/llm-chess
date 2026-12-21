"""Apply the identical relative-coordinate instrument to both Qwen copies."""
import sys
import numpy as np
import torch
from beyond_base import base, capture, load, sha, save


if __name__ == "__main__":
    digest = sha("relative.npz")
    if digest != sys.argv[1]:
        raise ValueError("wrong relative catalog")
    with np.load("relative.npz", allow_pickle=False) as f:
        ids = torch.tensor(f["ids"], device="cuda")
    states = {"base": capture(base(), ids), "champion": capture(load(), ids)}
    save("relative_trace", states,
         dict(inputs=digest, model=sha("qwen_edit_model.py"), torch=str(torch.__version__),
              base=sha("beyond_base.py"), code=sha(__file__), gpu=torch.cuda.get_device_name()))
