"""Test January head assignments on new cases, always moving our queen."""
from contextlib import ExitStack
from pathlib import Path
import json
import sys

import torch
import numpy as np

from repair_run import lineage, save, sha, rates, load
from repair_model import projection, edit, paired, ordinary, inputs

HEADS = {"P":[26,7], "B":[26,6], "N":[26,20], "R":[27,16]}


def matched(w):
    taken = list(HEADS.values())
    chosen = {}
    for piece, (layer, head) in HEADS.items():
        norms = projection(w,layer).float().view(4096,32,128).square().sum((0,2)).sqrt()
        order = (norms-norms[head]).abs().argsort().tolist()
        choice = next([layer,h] for h in order if [layer,h] not in taken)
        taken.append(choice)
        chosen[piece] = choice
    return chosen


@torch.inference_mode()
def main(expected):
    if sha("repair_queens.json") != expected:
        raise ValueError("manifest changed")
    meta = json.loads(Path("repair_queens.json").read_text())
    if sha("queen.json") != meta["inputs"] or sha("repair_inputs.json") != meta["source"]:
        raise ValueError("incorrect evidence")
    w = load()
    sham = matched(w)
    rows = json.loads(Path("queen.json").read_text())
    out = {}
    for name, loc in {"native":None, **HEADS, "unrelated":[26,30]}.items():
        out[name] = paired(w, rows, swap=loc, check=loc is None)["lp"]
        print(name, rates(out[name]), flush=True)
    for name, heads in (("joint",HEADS), ("control",sham)):
        with ExitStack() as stack:
            for loc in heads.values():
                stack.enter_context(edit(w,loc,2.))
            out[name] = paired(w,rows)["lp"]
            print(name, rates(out[name]), flush=True)
            for key in ("flags","08"):
                out[name+"_"+key] = ordinary(w,inputs(key))
    save("selectivity",out,dict(**lineage("selectivity"), heads=HEADS, control=sham,
                               manifest=expected, selectivity=sha(__file__)))


if __name__ == "__main__":
    main(sys.argv[1])
