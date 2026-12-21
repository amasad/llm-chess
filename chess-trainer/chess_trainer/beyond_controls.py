"""Disentangle chess LoRA, general representation, features and search.

Single head in each arm. Matched targets, coverage, ridge shrinkage and
minimax. Also test a feature-free deterministic tie-breaker; many draws
under *all* ties can mask a better policy with any consistent tie break.
"""
import json
from pathlib import Path
import numpy as np

from . import beyond_depth as depth, beyond_evidence as ev
from .beyond_data import ROOT, q, RunStatus
from .qwen_edit_coverage import fit_mask, PACK, rep
from .inkling_end_board import REPS
from .inkling_end_search import graph, backup
from .inkling_end_confirm import guaranteed

REPORT = ROOT/"beyond_controls.json"


def simple():
    # One binary feature per piece and square. Then add directional offsets
    # between each pair, without interactions involving all three pieces.
    points = REPS.astype(int)
    basic = np.eye(64, dtype="f4")[points].reshape(len(points), -1)
    pair = [basic]
    for i, j in ((0, 1), (0, 2), (1, 2)):
        a, b = points[:, [i, j]].T
        dx = a % 8-b % 8
        dy = a//8-b//8
        pair.append(np.eye(225, dtype="f4")[(dx+7)*15+dy+7])
    return basic, np.column_stack(pair)


def matched():
    path = ev.verify("twin", "twin.npz")
    with np.load(path) as f:
        meta = json.loads(str(f["lineage"]))
        if (meta["inputs"] != q.ENDS or meta["code"] != q.digest(q.GPU/"beyond_base.py")
                or meta["model"] != q.SOURCE["qwen_edit_model.py"]):
            raise ValueError("not a matched pair")
        for name in ("base", "champion"):
            h = (f[name].astype("<u4") << 16).view("<f4")
            if h.shape != (len(REPS), 4096) or not np.isfinite(h).all():
                raise ValueError("incomplete replay")
            yield name, h
    basic, pair = simple()
    yield "squares", basic
    yield "pair", pair


def run(writer):
    d = np.array(rep.checked(rep.LABELS, rep.TEACHER_SHA)["R"])
    g = graph("R")
    starts = json.loads(PACK.read_text())["rows"]
    roots = np.array([r["index"] for r in starts])
    fit, _ = fit_mask(g, roots, d)
    y = -np.log(2+d[fit])
    values = {}
    for name, h in matched():
        rows = ev.ridge(h[fit], y[:, None], .001)
        values[name] = ev.project(h, rows)[:, 0]
    rng = np.random.default_rng(90256)
    # Compare draw-avoiding geometry/native to the same rule with exact
    # ties broken consistently by a tiny untrained position perturbation.
    original = depth.scoring()
    jitter = rng.permutation(len(d))/len(d)
    values.update(random=jitter, geometry_jitter=original["geometry"]+jitter*1e-6,
                  native_jitter=original["native"]+jitter*1e-6)
    result = {}
    for j, (name, z) in enumerate(values.items()):
        record = {}
        for ply in (5, 7, 9, 13, 17, 19):
            v = backup(g, z, ply//2)
            bound = guaranteed(g, v)
            record[str(ply)] = dict(sample=int((bound[roots] > 0).sum()),
                                    certified=int((bound > 0).sum()))
        result[name] = record
        print(name, [r["certified"] for r in record.values()], flush=True)
        writer.update(step=j+1, phase=name, force=True)
    q.seal(REPORT, dict(depth=result, trace=q.digest(ev.receipt("twin")),
                        source=q.digest(Path(__file__)), starts=q.digest(PACK)))


if __name__ == "__main__":
    writer = RunStatus("beyond-controls", kind="bench", total_steps=7, phase="matched fits")
    try:
        run(writer)
        writer.finish(note="controls archived")
    except Exception as exc:
        writer.fail(str(exc))
        raise
