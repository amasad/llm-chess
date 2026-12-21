"""Fit separate specialist projections. Labels leave the code at this boundary."""
from pathlib import Path
import json
import chess
import numpy as np

from . import beyond_evidence as ev, beyond_graph as graph, qwen_edit_endgames as rep
from .beyond_data import ROOT, WORK, END, q, RunStatus
from .inkling_end_progress import solve
from .inkling_end_search import graph as queen_graph, backup

ROWS = WORK/"pawn_rows.npz"
SCORES = WORK/"pawn_scores.npz"
SUMMARY = ROOT/"beyond_coverage.json"
CONTROL = ("native", "constant", "geometry", "noise", "shuffle")
EDITS = ("outcome", "progress", "holdout")
ARMS = CONTROL+EDITS


def targets(d):
    result = np.sign(d).astype("f8")
    progress = result.copy()
    progress[d > 0] += np.log(22/(2+d[d > 0].astype("f8")))
    return result, progress


def geometry(xyz):
    def distance(a, b):
        return np.maximum(abs(a % 8-b % 8), abs(a//8-b//8))
    k, w, p = xyz.T
    return distance(k, p)-distance(w, p+8)


def centered(z):
    z = z.astype("f8")
    return z-z.mean()


def queen():
    h, old = q.read("ends")
    d = rep.checked(rep.LABELS, rep.TEACHER_SHA)["Q"]
    rows = solve(h[:len(d)], old, d, 17127)[-1]
    v = ev.project(h[:len(d)], rows)[:, 0]
    g = queen_graph("Q")
    promotion = np.full(len(d), 80.)
    promotion[(g.black == len(d)).any(1)] = -100.
    promotion[g.stale] = -100.
    promotion[g.mate] = 110.
    return rows, backup(g, v, 2), promotion, old


def finisher(promotion, original):
    h, old, xyz, d = ev.check("single")
    np.testing.assert_array_equal(old, original)
    single = graph.build(xyz)
    rows = ev.ridge(h, targets(d)[1][:, None], .001)
    leaf = centered(ev.project(h, rows)[:, 0]) + xyz[:, 2]//8
    return single, rows, single.backup(leaf, promotion, 3)


def cohort(g, xyz, starts):
    roots = [g.roots[graph.key(chess.Board(r["fen"]))] for r in starts]
    if len(set(roots)) != 256:
        raise ValueError("symmetric roots")
    direct = g.leaves(roots, 0)
    deep = g.leaves(roots, 2)
    if direct.max() >= len(xyz):
        raise ValueError("immediate capture at root")
    # DTZ >=7 constrains optimal play, not branches where Black errs.
    # Those captures exit the blockade and are scored by the common finisher.
    transitions = int((deep >= len(xyz)).sum())
    deep = deep[deep < len(xyz)]
    wide = np.ones(len(xyz), bool)
    wide[direct] = False
    holdout = xyz[:, 2] % 2 == 0
    if holdout[direct].any() or holdout[deep].any():
        raise ValueError("file overlap")
    return wide, holdout, dict(direct=len(direct), deep=len(deep), wide=int(wide.sum()),
                               outside=int(holdout.sum()), wide_overlap=int(wide[deep].sum()),
                               outside_overlap=int(holdout[deep].sum()), transitions=transitions)


def edits(h, old, d, wide, holdout):
    rng = np.random.default_rng(1485321)
    out, progress = targets(d)
    multi = np.column_stack([out[wide], progress[wide], rng.permutation(progress[wide])])
    outcome, edit, shuffle = ev.ridge(h[wide], multi, .001)
    transfer, = ev.ridge(h[holdout], progress[holdout, None], .001)
    noise = rng.normal(size=old.shape)
    scale = np.linalg.norm(edit-old)/np.linalg.norm(noise)
    random = q.bf16(old+noise*scale)
    np.testing.assert_allclose(np.linalg.norm(random-old), np.linalg.norm(edit-old), rtol=.002)
    rows = dict(native=old, outcome=outcome, progress=edit, shuffle=shuffle,
                noise=random, holdout=transfer)
    values = ev.project(h, np.stack(list(rows.values())))
    return rows, {arm: centered(z) for arm, z in zip(rows, values.T, strict=True)}


def run(writer):
    starts = json.loads(END.read_text())["starts"]
    qw, qv, promote, old = queen()
    writer.update(step=1, phase="pawn finisher", force=True)
    single, sw, sv = finisher(promote, old)
    h, head, xyz, d = ev.check("locked")
    np.testing.assert_array_equal(old, head)
    g = graph.build(xyz, single)
    wide, holdout, coverage = cohort(g, xyz, starts)
    writer.update(step=2, phase="blockade readouts", force=True)
    rows, v = edits(h, old, d, wide, holdout)
    v.update(constant=np.zeros(len(d)), geometry=geometry(xyz))
    transition = 65+np.clip(sv[:len(single.index)], -15, 15)
    values = {a: g.backup(v[a], transition, 2) for a in ARMS}
    np.savez(ROWS, queen=qw, single=sw, **rows)
    np.savez(SCORES, queen=qv, single=sv, **values)
    ev.mirror("policy", [ROWS.name, SCORES.name])
    out = dict(starts=q.digest(END), coverage=coverage, rows=q.digest(ROWS),
               values=q.digest(SCORES), inputs=[q.digest(ev.receipt(m)) for m in ("single", "locked")],
               rules=q.digest(ev.RULES), code=[q.digest(Path(m)) for m in
                    (__file__, graph.__file__, ev.__file__)])
    q.seal(SUMMARY, out)
    print(coverage)


if __name__ == "__main__":
    writer = RunStatus("beyond-fit-pawns", kind="bench", total_steps=3, phase="queen")
    try:
        run(writer)
        writer.finish(step=3, note="policy sealed")
    except Exception as e:
        writer.fail(str(e))
        raise
