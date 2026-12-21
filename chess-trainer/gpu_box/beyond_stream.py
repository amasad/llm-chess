"""Read batches of token IDs; never receive the referee or future moves."""
import sys
import json
import numpy as np
import torch
from beyond_trace import chess_batch, load, sha


@torch.inference_mode()
def serve(expected):
    if sha("field_patch.npz") != expected:
        raise ValueError("wrong projection")
    w = load()
    with np.load("field_patch.npz", allow_pickle=False) as f:
        np.testing.assert_array_equal(f["head"], w["lm_head"][[3164, 4038]].float().cpu().numpy())
        # Use CPU for the new two-row projection, as in the static study.
        rows = f["weights"][0]
    print(json.dumps({"ready": expected, "source": sha(__file__), "trace": sha("beyond_trace.py"),
                      "model": sha("qwen_edit_model.py"), "branches": sha("qwen_edit_trace.py")}), flush=True)
    for line in sys.stdin:
        jobs = json.loads(line)
        result = []
        for offset in range(0, len(jobs), 12):
            chunk = jobs[offset:offset+12]
            h, logp = chess_batch(w, chunk)
            z = torch.from_numpy(h.float().cpu().numpy()@rows.T).bfloat16().float().numpy()
            pairs = np.column_stack([logp, z[:, 0]-z[:, 1]])
            result.extend(a.tolist() for a in np.split(pairs, np.cumsum([len(cs) for _, cs in chunk])[:-1]))
        print(json.dumps(result, allow_nan=False), flush=True)


if __name__ == "__main__":
    serve(sys.argv[1])
