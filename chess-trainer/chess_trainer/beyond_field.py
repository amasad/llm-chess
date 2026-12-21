"""A separate evaluation head on real move completions, not pawn diagrams."""
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import sys

import numpy as np

from . import beyond_evidence as ev
from .beyond_data import WORK, ROOT, BOARDS, board, engine, observe, s, q, RunStatus
from .inkling_end_play import comparison

LABELS = WORK/"labels.json"
PATCH = WORK/"field_patch.npz"
REPORT = ROOT/"beyond_field.json"
TEST = WORK/"decisions.json"
ARMS = ("original", "material", "shuffle", "edit", "strong")


def top(b, scores):
    legal = sorted(m.uci() for m in b.legal_moves)
    if len(legal) != len(scores):
        raise ValueError("incomplete legal set")
    keep = set(s.allowed(b))
    return sorted([j for j, u in enumerate(legal) if u in keep], key=lambda j: -scores[j])[:3]


def shortlist(rows, scores):
    groups = []
    offset = 0
    for r in rows:
        b = board(r)
        legal = sorted(m.uci() for m in b.legal_moves)
        keep = top(b, scores[offset:offset+len(legal)])
        groups.append([dict(uci=legal[j], idx=j+offset, logp=float(scores[j+offset])) for j in keep])
        offset += len(legal)
    if offset != len(scores):
        raise ValueError("candidate count")
    return groups


def evaluate(batch):
    with engine() as sf:
        for r, group in batch:
            b = board(r)
            color = b.turn
            for cand in group:
                b.push_uci(cand["uci"])
                cand["after"] = observe(sf, b, color)
                b.pop()


def label(rows, groups, writer):
    batch = list(zip(rows, groups, strict=True))
    with ThreadPoolExecutor(6) as pool:
        for offset in range(0, len(rows), 384):
            part = batch[offset:offset+384]
            list(pool.map(evaluate, [part[i::6] for i in range(6)]))
            writer.update(step=offset+len(part), phase="cold referee", force=True)


def centered(h, groups):
    rng = np.random.default_rng(53411)
    x, y = [], []
    for group in groups:
        a = h[[r["idx"] for r in group]].astype("f8")
        cp = np.array([r["after"]["cp"] for r in group])
        t = np.clip((cp-cp.max())/200, -2, 0)
        t -= t.mean()
        y.append(np.stack((t, rng.permutation(t)), 1))
        x.append(a-a.mean(0))
    return np.concatenate(x), np.concatenate(y)


def train(writer):
    h, old, rows, scores = ev.check("06")
    groups = shortlist(rows, scores)
    if LABELS.exists():
        saved = json.loads(LABELS.read_text())
        if saved["inputs"] != q.digest(ev.receipt("06")) or groups != [
                [{k: v for k, v in c.items() if k != "after"} for c in g] for g in saved["labels"]]:
            raise ValueError("fit evidence mismatch")
        groups = saved["labels"]
    else:
        label(rows, groups, writer)
        q.seal(LABELS, dict(inputs=q.digest(ev.receipt("06")), labels=groups))
    x, y = centered(h, groups)
    weights = ev.ridge(x, y, 1, center=False)
    print("fit", x.shape, np.linalg.norm(weights-old, axis=(1, 2)))
    if PATCH.exists():
        with np.load(PATCH) as f:
            np.testing.assert_array_equal(f["head"], old)
            np.testing.assert_array_equal(f["weights"], weights)
    else:
        np.savez(PATCH, weights=weights, head=old, source=q.digest(LABELS), rules=q.digest(ev.RULES))
    ev.mirror("fit", [LABELS.name, PATCH.name])


def choices(b, group, h, weights):
    uci = [r["uci"] for r in group]
    safe = next((j for j, u in enumerate(uci) if not s.capture(b, b.parse_uci(u))), 0)
    scores = np.array([r["logp"] for r in group])
    edit, shuffle = ev.project(h[[r["idx"] for r in group]], weights).T
    return dict(zip(ARMS, [0, safe, int(np.argmax(scores+shuffle)), int(np.argmax(scores+edit)),
                           int(np.argmax(scores+3*edit))], strict=True))


def metrics(rows, decisions):
    cp = np.array([[g["options"][g["choices"][a]]["after"]["cp"] for g in decisions] for a in ARMS])
    root = np.array([r["root"]["cp"] for r in rows])
    retained = cp >= 200
    errors = root-cp >= 300
    summary = {a: dict(changed=sum(r["choices"][a] != 0 for r in decisions),
                       retained=int(retained[j].sum()), severe=int(errors[j].sum()),
                       nonpositive=int((cp[j] <= 0).sum()), mean_cp=round(float(cp[j].mean()), 2))
               for j, a in enumerate(ARMS)}
    paired = {a: comparison(retained[3], retained[j]) for j, a in enumerate(ARMS[:3])}
    passed = all(r["p"] < .05/3 and r["gained"] > r["lost"] for r in paired.values())
    return dict(summary=summary, paired=paired, passed=bool(passed and errors[3].sum() <= errors[0].sum()))


def test(writer):
    h, old, rows, scores = ev.check("09")
    groups = shortlist(rows, scores)
    with np.load(ev.verify("fit", PATCH.name)) as f:
        if f["rules"] != q.digest(ev.RULES) or f["source"] != q.digest(ev.verify("fit", LABELS.name)):
            raise ValueError("wrong targets")
        np.testing.assert_array_equal(old, f["head"])
        weights = f["weights"]
    decisions = [dict(options=g, choices=choices(board(r), g, h, weights))
                 for r, g in zip(rows, groups, strict=True)]
    label(rows, groups, writer)
    q.seal(TEST, dict(boards=q.digest(BOARDS), fit=q.digest(PATCH), decisions=decisions))
    ev.mirror("test", [TEST.name])
    result = metrics(rows, decisions)
    q.seal(REPORT, dict(source=q.digest(Path(__file__)), rules=q.digest(ev.RULES),
                        test=q.digest(TEST), trace=q.digest(ev.receipt("09")), **result))
    print(result)


if __name__ == "__main__":
    mode = sys.argv[1]
    writer = RunStatus("beyond-"+mode, kind="bench", phase="ordinary positions")
    try:
        {"pref": train, "measure": test}[mode](writer)
        writer.finish(note="sealed and archived")
    except Exception as exc:
        writer.fail(str(exc))
        raise
