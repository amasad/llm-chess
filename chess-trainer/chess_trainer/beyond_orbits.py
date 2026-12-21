"""Exploratory exhaustive out-of-fold test on blocked pawns.

A physical file holdout doesn't exclude a *description* after translating
the coordinates. Hash both orientations together. Each scoring head has
seen neither orientation of the relative input being scored, even several
moves down the tree. This is cross-fitting, not a single deployable model.
"""
import json
from pathlib import Path
import chess
import numpy as np

from . import beyond_evidence as ev, beyond_relative as rel
from .beyond_data import ROOT, WORK, q, tables, position, RunStatus

REPORT = ROOT/"beyond_orbits.json"
POLICY = WORK/"orbit_heads.npz"
DEPTHS = (3, 5, 7, 9, 11)


def folds(idx):
    """An orbit contains an input, its reflection, and all translations."""
    canonical = idx.min(0)
    _, inverse = np.unique(canonical, return_inverse=True)
    labels = np.random.default_rng(79981).permutation(int(inverse.max())+1) % 5
    return labels[inverse]


def estimate(idx, mask, h, target, params, name):
    fold = folds(idx)
    values = np.empty((idx.shape[1], 2 if name == "champion" else 1))
    for i in range(5):
        train, test = mask & (fold != i), fold == i
        if np.intersect1d(idx[:, train], idx[:, test]).size:
            raise ValueError("an alias crosses folds")
        rows, z = rel.learn(h, idx, train, target, shuffled=name == "champion")
        # Recenter using that fold's training points only. A common offset
        # doesn't change the ranking, a different offset per fold can.
        values[test] = (z[:, test]-z[:, train].mean(1, keepdims=True)+target[train].mean()).T
        params[name+str(i)] = rows
    return values.T


def population(g):
    eligible, files = [], []
    with tables() as tb:
        for (k, w, p), i in g.roots.items():
            if not p % 2:
                continue
            b = position(k, w, p, True, chess.WHITE)
            if not b.is_valid():
                raise ValueError("illegal root")
            # Match the original sampling frame: White may not be left
            # in check in the initial Black-to-move enumeration.
            if not b.is_check() and 7 <= tb.probe_dtz(b) <= 99:
                eligible.append(i)
                files.append(p % 8)
    return np.array(eligible), np.asarray(files)


def run(writer):
    with np.load(ev.verify("relative", rel.INPUT.name)) as f:
        catalog, idx = f["relative"], f["idx"]
    with np.load(ev.verify("locked", "locked.npz")) as f:
        xyz, d = f["xyz"], f["d"]
    _, target = rel.fit.targets(d)
    params, leaves = {}, {}
    mask = xyz[:, 2] % 8 == 2
    with np.load(ev.verify("relative", "relative_trace.npz")) as f:
        for j, name in enumerate(("base", "champion", "locations")):
            x = rel.locations(catalog) if name == "locations" else (
                f[name].astype("<u4") << 16).view("<f4")
            out = estimate(idx, mask, x, target, params, name)
            leaves[name] = out[0]
            if name == "champion":
                leaves["shuffle"] = out[1]
            del x
            writer.update(step=j+1, phase="scored "+name, force=True)
    leaves["geometry"] = rel.fit.geometry(xyz)
    leaves["constant"] = np.zeros(len(xyz))
    sg = rel.graph.build(np.load(ev.verify("single", "single.npz"))["xyz"])
    g = rel.graph.build(xyz, sg)
    roots, files = population(g)
    if [int((files == f).sum()) for f in (1, 3)] != json.loads(rel.fit.END.read_text())["available"]:
        raise ValueError("population mismatch")
    with np.load(ev.verify("policy", rel.fit.SCORES.name)) as f:
        sv, qv = f["single"], f["queen"]
    _, qb = rel.chain.backward(rel.queen_graph("Q"), qv, np.array([], int))
    _, sb = rel.chain.backward(sg, sv, qb)
    transition = 65+np.clip(sv[:len(sg.index)], -15, 15)
    stats = {}
    for j, (arm, leaf) in enumerate(leaves.items()):
        results = {}
        for ply in DEPTHS:
            v = g.backup(leaf, transition, ply//2)
            w, _ = rel.chain.backward(g, v, sb)
            ok = w[roots] < rel.chain.INF
            results[str(ply)] = dict(wins=int(ok.sum()), b=int(ok[files == 1].sum()),
                                     d=int(ok[files == 3].sum()))
            params[arm+"_proof_"+str(ply)] = w[roots]
        stats[arm] = results
        print(arm, [r["wins"] for r in results.values()], flush=True)
        writer.update(step=j+4, phase=arm, force=True)
    np.savez(POLICY, **params, fold=folds(idx), roots=roots, **{"leaf_"+k:v for k,v in leaves.items()})
    ev.mirror("orbits", [POLICY.name])
    q.seal(REPORT, dict(results=stats, n=len(roots), folds=5, fit=int(mask.sum()),
                        policy=q.digest(POLICY), source=q.digest(Path(__file__)),
                        relative=q.digest(rel.RESULT), finish=q.digest(rel.fit.SCORES)))


if __name__ == "__main__":
    writer = RunStatus("beyond-orbits", kind="bench", total_steps=9, phase="translation folds")
    try:
        run(writer)
        writer.finish(note="out-of-fold proofs archived")
    except Exception as exc:
        writer.fail(str(exc))
        raise
