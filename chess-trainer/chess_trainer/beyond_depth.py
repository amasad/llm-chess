"""Count mate certificates, not sampled games, as lookahead increases.

Count the entire population of winning long rook starts as well as the
256 reserved starts. Population boards are not all held out. Each step
uses only the graph and fixed evaluation scores, never teacher distance.
"""
import json
from pathlib import Path
import numpy as np

from . import beyond_rook as rook, beyond_evidence as ev
from .beyond_data import ROOT, WORK, q
from .inkling_end_board import REPS
from .inkling_end_search import graph
from .inkling_end_play import geometry
from .inkling_end_confirm import guaranteed

REPORT = ROOT/"beyond_depth.json"


def scoring():
    h, old = q.read("ends")
    h = h[len(REPS):]
    meta = json.loads(rook.RESULT.read_text())
    if (meta["weights"] != q.digest(ev.verify("rook", rook.HEADS.name)) or
            meta["starts"] != q.digest(rook.prior.PACK)):
        raise ValueError("different experiment")
    with np.load(rook.HEADS) as f:
        z = np.zeros((len(h), 3))
        for i, (head, shift) in enumerate(zip(f["rows"], f["offsets"], strict=True)):
            mask = f["folds"] == i
            z[mask] = ev.project(h, head)[mask]+shift
    reference = np.array(json.loads(rook.prior.PATCH.read_text())["rows"], dtype="f4")
    return dict(cross=z[:, 0], shuffle=z[:, 1], noise=z[:, 2],
                native=ev.project(h, old)[:, 0], geometry=geometry(), constant=np.zeros(len(h)),
                prior=ev.project(h, reference)[:, 0])


def sweep(g, leaf, roots, population, until=19):
    v = leaf.astype("f8")
    out = {}
    for ply in range(1, until+1, 2):
        if ply > 1:
            white = np.append(v, -100.)[g.white].max(1)
            v = np.append(white, -100.)[g.black].min(1)
        v[g.stale] = -100.
        v[g.mate] = 100+ply//2
        bound = guaranteed(g, v)
        out[str(ply)] = dict(sample=int((bound[roots]>0).sum()),
                             population=int((bound[population]>0).sum()),
                             proof=q.screen.sha(bound.tobytes()))
    return out


def run():
    g = graph("R")
    rep = rook.prior.rep
    d = np.array(rep.checked(rep.LABELS, rep.TEACHER_SHA)["R"])
    population = rook.prior.test.long_starts(g, d)
    roots = [r["index"] for r in json.loads(rook.prior.PACK.read_text())["rows"]]
    if not population[roots].all():
        raise ValueError("wrong population")
    results = {}
    expected = json.loads(rook.RESULT.read_text())["certified"]
    for name, values in scoring().items():
        summary = sweep(g, values, roots, population)
        if summary["5"]["sample"] != expected.get(name, 52):
            raise ValueError("did not reproduce five ply: "+name)
        results[name] = summary
        print(name, [row["sample"] for row in summary.values()], flush=True)
    q.seal(REPORT, dict(results=results, population=int(population.sum()), source=q.digest(Path(__file__)),
                        parent=q.digest(rook.RESULT)))


if __name__ == "__main__":
    run()
