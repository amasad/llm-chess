"""No absolute file name in the prompt. This deliberately creates aliases."""
import json
from pathlib import Path
import random
import chess
import numpy as np
from . import beyond_graph as graph, beyond_evidence as ev
from .beyond_data import WORK, ROOT, END, q, tokenizer, tables, position

PLAN = ROOT/"QWEN_RELATIVE.md"
SAMPLE = ROOT/"beyond_relative_starts.json"
INPUT = WORK/"relative.npz"


def offsets(xyz):
    k, w, p = xyz.T
    return np.column_stack((k % 8-p % 8, k//8-p//8, w % 8-p % 8, w//8-p//8, p//8+1))


def records():
    old = {graph.key(chess.Board(r["fen"])) for r in json.loads(END.read_text())["starts"]}
    candidates = {1: [], 3: []}
    rng = random.Random(784226)
    with tables() as tb:
        for t in graph.build(np.load(ev.verify("locked", "locked.npz"))["xyz"],
                             graph.build(np.load(ev.verify("single", "single.npz"))["xyz"])).roots:
            if t in old or t[2] % 8 not in candidates:
                continue
            b = position(*t, True, True)
            if not b.is_valid() or b.is_check():
                continue
            dtz = tb.probe_dtz(b)
            if 7 <= dtz <= 99:
                candidates[t[2] % 8].append((t, dtz))
    starts = []
    for bucket in candidates.values():
        for t, d in rng.sample(sorted(bucket), 128):
            f = rng.choice((0, 7))
            b = position(*(i^f for i in t), True, True)
            starts.append(dict(fen=b.fen(), dtz=d))
    return starts


def run():
    xyz = np.load(ev.verify("locked", "locked.npz"))["xyz"]
    features = offsets(xyz)
    catalog, mapping = np.unique(np.vstack([features, features*[-1, 1, -1, 1, 1]]),
                                 axis=0, return_inverse=True)
    tok = tokenizer()
    prompts = [f"P {x:+} {y:+} {u:+} {v:+} {r}" for x, y, u, v, r in catalog]
    tokens = np.array([t.ids for t in tok.encode_batch(prompts)], dtype="i4")
    if tokens.shape[1] != 11 or len(np.unique(tokens, axis=0)) != len(tokens):
        raise ValueError("ambiguous tokenization")
    idx = mapping.reshape(2, len(xyz))
    np.savez(INPUT, ids=tokens, relative=catalog, idx=idx)
    print("encoded", tokens.shape, q.digest(INPUT), flush=True)
    q.seal(SAMPLE, dict(starts=records(), tokens=len(tokens), input=q.digest(INPUT),
                        plan=q.digest(PLAN), source=q.digest(Path(__file__))))


if __name__ == "__main__":
    run()
