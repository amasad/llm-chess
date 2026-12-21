"""Isolated discovery -> freeze -> evaluation. No hosted calls or writes."""
import json
import sys
from pathlib import Path

import numpy as np
import torch

from beyond_base import base
from qwen_edit_model import SHA, load, sha
from qwen_edit_trace import save
from repair_model import paired, ordinary, inputs, edit, projection, DEPTHS


def margins(lp):
    sign = np.array([1., -1.])
    return np.diff(lp.astype("f8").sum(-1), axis=1).reshape(-1, 2)*sign


def rates(lp):
    x = margins(lp)
    half = lambda t: (t > 0) + .5*(t == 0)
    return [float(half(x).prod(-1).mean()), float(half(x.mean(-1)).mean())]


def localize(w, direct):
    pair = direct.reshape(-1, 2, 36, 32).mean(1)
    def best(matrix):
        return [int(i) for i in np.unravel_index(matrix.argmax(), matrix.shape)]
    target = best(pair.mean(0))
    layer, head = target
    rng = np.random.default_rng(712541)
    signs = rng.choice([-1, 1], len(pair))
    null = (pair*signs[:, None, None]).mean(0)
    null[layer, head] = -np.inf
    shuffled = best(null)
    norms = projection(w, layer).float().view(4096, 32, 128).square().sum((0, 2)).sqrt()
    delta = (norms - norms[head]).abs()
    delta[head] = torch.inf
    if shuffled[0] == layer:
        delta[shuffled[1]] = torch.inf
    return dict(target=target, norm=[layer, int(delta.argmin())], shuffled=shuffled,
                norms=norms.cpu().tolist())


def lineage(stage):
    return dict(files=SHA, inputs=sha("repair_inputs.json"), depths=DEPTHS,
                sources={k:sha(k) for k in ["repair_model.py","qwen_edit_model.py",
                          "qwen_edit_trace.py","beyond_base.py","repair_run.py"]},
                torch=str(torch.__version__), gpu=torch.cuda.get_device_name(), stage=stage)


def discover(w):
    out = paired(w, inputs("01"), trace=True, check=True)
    picked = localize(w, out["direct"])
    print("discovery", picked["target"], rates(out["lp"]), flush=True)
    dev = inputs("02")
    scores = {}
    for gain in [1., 1.5, 2., 3.]:
        with edit(w, picked["target"], gain):
            lp = paired(w, dev)["lp"]
        out["gain"+str(gain)] = lp
        scores[gain] = rates(lp)
        print(gain, scores[gain], flush=True)
    picked["gain"] = max([1.5, 2., 3.], key=lambda g: (*scores[g], -g))
    picked["inputs"] = sha("repair_inputs.json")
    picked["source"] = sha(__file__)
    save("discovery", out, lineage("discovery"))
    picked["discovery"] = sha("discovery.npz")
    with open("selection.json", "x") as f:
        json.dump(picked, f, sort_keys=True)
    print("fixed", picked["gain"], sha("selection.json"), flush=True)


def test(w, stage):
    pick = json.loads(Path("selection.json").read_text())
    if (pick["inputs"] != sha("repair_inputs.json") or pick["source"] != sha(__file__)
            or pick["discovery"] != sha("discovery.npz")):
        raise ValueError("not the fixed experiment")
    out = {}
    if stage == "base":
        tasks = [("base", None, 1.)]
    elif stage == "causal":
        tasks = [("swap", None, 1.), ("sham", None, 1.), ("ablate", pick["target"], 0.)]
    elif stage == "fixed":
        tasks = [("native", None, 1.)] + [(k, pick[k], pick["gain"])
                                         for k in ("target", "norm", "shuffled")]
    else:
        raise ValueError("unknown stage")
    for arm, loc, gain in tasks:
        with edit(w, loc, gain):
            if arm == "native":
                out["check"] = ordinary(w, inputs("check"))
            sections = ["03", "04t"]
            if arm == "base":
                sections = ["01"] + sections
            if arm in ("native", "target", "base"):
                sections += ["03t", "04"]
            for key in sections:
                swap = {"swap": pick["target"], "sham": pick["norm"]}.get(arm)
                result = paired(w, inputs(key), trace=arm in ("native", "base")
                                and key in ("01", "03", "04t"), swap=swap,
                                check=key == "03" and arm in ("base", "native"))
                out.update({arm+"_"+key+"_"+k:v for k,v in result.items()})
                print(arm, key, rates(result["lp"]), flush=True)
            if stage == "fixed":
                for key in ("flags", "08"):
                    out[arm+"_"+key] = ordinary(w, inputs(key))
    save(stage, out, dict(**lineage(stage), selection=sha("selection.json")))


@torch.inference_mode()
def main(stage):
    w = base() if stage == "base" else load()
    if stage == "discovery":
        discover(w)
    else:
        test(w, stage)


if __name__ == "__main__":
    main(sys.argv[1])
