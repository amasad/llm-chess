"""Cross-fit an isolated two-row rook evaluator; no leaf uses its own label.

This is not one deployable patch. Each equivalence class of boards is
permanently assigned to one of five heads. The hash depends on coordinates,
never a tablebase field. No head gets the immediate successors of the 256
evaluation starts. A different head may have seen a deep search leaf, so
the stronger global disjointness claim would be incorrect.
"""
import json
from pathlib import Path
import numpy as np

from . import qwen_edit_coverage as prior, beyond_evidence as ev
from .beyond_data import ROOT, WORK, q, RunStatus
from .inkling_end_board import REPS
from .inkling_end_search import graph, backup
from .inkling_end_play import defender, comparison, play, geometry
from .inkling_end_confirm import guaranteed

RESULT = ROOT/"beyond_rook.json"
PATH = WORK/"crossfit.json"
HEADS = WORK/"cross_heads.npz"


def partition(n):
    return np.random.default_rng(863197).permutation(n) % 5


def cross(h, old, d, fit):
    rng = np.random.default_rng(19928)
    folds = partition(len(d))
    # Controls: same hidden features with scrambled distances and a
    # norm-matched perturbation. Center across the fit set in each fold
    # so that fold-specific intercepts do not dominate legal comparisons.
    z = np.zeros((len(h), 3))
    heads, counts, shifts = [], [], []
    for f in range(5):
        test = folds == f
        train = fit & ~test
        counts.append(int(train.sum()))
        y = -np.log(2+d[train])
        edit, shuffled = ev.ridge(h[train], np.column_stack((y, rng.permutation(y))), .001)
        noise = rng.normal(size=old.shape)
        random = q.bf16(old+noise*np.linalg.norm(edit-old)/np.linalg.norm(noise))
        rows = np.stack([edit, shuffled, random])
        projection = ev.project(h, rows)
        shift = 2*y.mean()-projection[train].mean(0, dtype="f8")
        z[test] = projection[test]+shift
        heads.append(rows)
        shifts.append(shift)
    return z.T, dict(rows=np.stack(heads), offsets=np.stack(shifts), folds=folds), counts


def run(writer):
    q.validate_inputs()
    spec = json.loads(prior.PATCH.read_text())
    if spec["starts"] != q.digest(prior.PACK):
        raise ValueError("different starts")
    records = json.loads(prior.PACK.read_text())["rows"]
    roots = np.array([r["index"] for r in records])
    g = graph("R")
    h, old = q.read("ends")
    h = h[len(REPS):]
    d = np.asarray(prior.rep.checked(prior.rep.LABELS, prior.rep.TEACHER_SHA)["R"])
    fit, stats = prior.fit_mask(g, roots, d)
    if stats != spec["coverage"]:
        raise ValueError("different exclusion mask")
    writer.update(step=1, phase="five disjoint scoring folds", force=True)
    (edit, sham, noise), arrays, counts = cross(h, old, d, fit)
    np.savez(HEADS, **arrays)
    values = {"cross": edit, "shuffle": sham, "noise": noise,
              "native": ev.project(h, old)[:, 0], "geometry": geometry(),
              "constant": np.zeros(len(h))}
    policy = {k: backup(g, v, 2) for k, v in values.items()}
    policy["direct"] = edit
    proof = {k: guaranteed(g, v)[roots] for k, v in policy.items()}
    out = dict(fit=counts, certified={k: int((v>0).sum()) for k, v in proof.items()},
               root_optimal={k: prior.direct_hits(records, v, d) for k, v in values.items()})
    evidence = {}
    with prior.rep.tables() as tb:
        for i, mode in enumerate(("primary", "alternate")):
            reply = defender(tb, last_tie=not i)
            games, wins = {}, {}
            for name, v in policy.items():
                games[name] = [play("R", r["fen"], v, reply) for r in records]
                wins[name] = np.array([r["end"] == "checkmate" for r in games[name]])
                for r, line, bound in zip(records, games[name], proof[name], strict=True):
                    b = prior.rep.transcript(r, line)
                    if bound and (not b.is_checkmate() or b.ply() > 2*int(bound)-1):
                        raise ValueError("invalid proof")
            evidence[mode] = games
            out[mode] = dict(mates={k:int(v.sum()) for k,v in wins.items()},
                             paired={k:comparison(wins["cross"], v) for k, v in wins.items() if k!="cross"})
            print(mode, out[mode]["mates"], out["certified"], flush=True)
            writer.update(step=i+2, phase=mode, force=True)
    q.seal(PATH, evidence)
    ev.mirror("rook", [PATH.name, HEADS.name])
    q.seal(RESULT, dict(**out, starts=q.digest(prior.PACK), weights=q.digest(HEADS),
                        transcript=q.digest(PATH), source=q.digest(Path(__file__)),
                        trace=q.digest(q.data.WORK/"ends.npz")))


if __name__ == "__main__":
    rs = RunStatus("beyond-rook", kind="bench", total_steps=3, phase="replay")
    try:
        run(rs)
        rs.finish(note="cross-fit outcomes archived")
    except Exception as exc:
        rs.fail(str(exc))
        raise
