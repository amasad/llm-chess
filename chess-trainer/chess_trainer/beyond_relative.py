"""Evaluate a translation-aware blockade readout on new physical starts."""
from pathlib import Path
import json
import chess
import numpy as np

from . import (beyond_graph as graph, beyond_evidence as ev, beyond_fit as fit,
               beyond_games as games, beyond_chain as chain)
from .beyond_relative_data import SAMPLE, PLAN, INPUT
from .beyond_data import ROOT, WORK, tables, q, RunStatus
from .inkling_end_play import comparison
from .inkling_end_search import graph as queen_graph

RESULT = ROOT/"beyond_transfer.json"
WEIGHTS = WORK/"transfer_heads.npz"
GAMES = WORK/"transfer_games.json"
CONTROLS = ("holdout", "geometry", "base", "locations", "shuffle")


def locations(catalog):
    # Compare to a model that sees the same offsets and supplied pawn rank
    # but is linear in 3 displacement tables rather than Qwen features.
    x, y, u, v, r = catalog.T
    table = np.eye(225, dtype="f4")
    return np.column_stack([table[(i+7)*15+j+7] for i, j in
                           [(x, y), (u, v), (x-u, y-v)]]+[np.eye(8, dtype="f4")[r]])


def learn(h, idx, mask, target, shuffled=False):
    indices = idx[:, mask].ravel()
    t = target[mask]
    y = np.column_stack((t, np.random.default_rng(4331).permutation(t))) if shuffled else t[:, None]
    rows = ev.ridge(h[indices], np.vstack((y, y)), .001)
    scored = ev.project(h, rows)
    z = scored[idx].mean(0, dtype="f8")
    return rows, (z-z.mean(0)).T


def estimate(xyz, d, roots, g, writer):
    sample = json.loads(SAMPLE.read_text())
    source = ev.verify("relative", INPUT.name)
    if sample["input"] != q.digest(source) or sample["plan"] != q.digest(PLAN):
        raise ValueError("source changed")
    with np.load(source) as f:
        catalog, idx = f["relative"], f["idx"]
    _, target = fit.targets(d)
    mask = xyz[:, 2] % 8 == 2
    wide = xyz[:, 2] % 2 == 0
    direct, deep = g.leaves(roots, 0), g.leaves(roots, 2)
    deep = deep[deep < len(xyz)]
    if wide[deep].any() or wide[direct].any():
        raise ValueError("physical overlap")
    # Extra stress test: translation can map a new board to a training
    # string. Exclude every first, third and fifth-ply blockade input in
    # both orientations, and compare with equally many random examples.
    all_seen = np.unique(np.r_[direct, g.leaves(roots, 1), deep])
    forbidden = np.unique(idx[:, all_seen[all_seen < len(xyz)]])
    strict = mask & ~np.isin(idx, forbidden).any(0)
    same_size = np.zeros_like(mask)
    same_size[np.random.default_rng(3921).choice(np.flatnonzero(mask), int(strict.sum()),
                                                 replace=False)] = True
    info = {}
    for name, train in (("central", mask), ("wide", wide), ("strict", strict), ("size", same_size)):
        train_ids = np.unique(idx[:, train])
        info[name] = dict(fit=int(train.sum()), encoded=len(train_ids), direct=len(direct),
                          direct_common=int(np.isin(idx[0, direct], train_ids).sum()),
                          deep=len(deep), deep_common=int(np.isin(idx[0, deep], train_ids).sum()))
    weights, values = {}, {}
    with np.load(ev.verify("relative", "relative_trace.npz")) as states:
        meta = json.loads(str(states["lineage"]))
        if (meta["inputs"] != sample["input"] or meta["model"] != q.SOURCE["qwen_edit_model.py"]
                or meta["base"] != q.digest(q.GPU/"beyond_base.py")
                or meta["code"] != q.digest(q.GPU/"beyond_relative.py")):
            raise ValueError("unexpected trace")
        for i, kind in enumerate(("champion", "base", "locations")):
            h = locations(catalog) if kind == "locations" else (
                states[kind].astype("<u4") << 16).view("<f4")
            if len(h) != len(catalog) or not np.isfinite(h).all():
                raise ValueError("invalid features")
            weights[kind], scores = learn(h, idx, mask, target, shuffled=kind == "champion")
            values[kind] = scores[0]
            if kind == "champion":
                values["shuffle"] = scores[1]
                weights["wide"], (values["wide"],) = learn(h, idx, wide, target)
                weights["strict"], (values["strict"],) = learn(h, idx, strict, target)
                weights["size"], (values["size"],) = learn(h, idx, same_size, target)
            elif kind == "locations":
                weights["strict_rule"], (values["strict_rule"],) = learn(h, idx, strict, target)
            writer.update(step=i+1, phase="relative fit", force=True)
    np.savez(WEIGHTS, **weights)
    print("overlap", info, flush=True)
    return values, info


def evaluate(writer):
    sg = graph.build(np.load(ev.verify("single", "single.npz"))["xyz"])
    with np.load(ev.verify("locked", "locked.npz")) as locked:
        xyz, d = locked["xyz"], locked["d"]
    g = graph.build(xyz, sg)
    starts = json.loads(SAMPLE.read_text())["starts"]
    roots = [g.roots[graph.key(chess.Board(r["fen"]))] for r in starts]
    if len(set(roots)) != 256:
        raise ValueError("duplicate openings")
    leaves, overlap = estimate(xyz, d, roots, g, writer)
    with np.load(ev.verify("policy", fit.SCORES.name)) as f:
        single, queen = f["single"], f["queen"]
        policies = {a: f[a] for a in ("holdout", "geometry")}
    transition = 65+np.clip(single[:len(sg.index)], -15, 15)
    policies.update({a: g.backup(v, transition, 2) for a, v in leaves.items()})
    finish = graph.policy(sg, None, single)
    _, qb = chain.backward(queen_graph("Q"), queen, np.array([], int))
    _, sb = chain.backward(sg, single, qb)
    result, records = {}, {}
    proof = {a: chain.backward(g, v, sb)[0][roots] for a, v in policies.items()}
    with tables() as tb:
        for r in starts:
            if tb.probe_dtz(chess.Board(r["fen"])) != r["dtz"] or r["dtz"] < 7:
                raise ValueError("invalid starting distance")
        for j, mode in enumerate(("primary", "alternate")):
            reply = games.defense(tb, last=not j)
            summary, lines, wins = {}, {}, {}
            for arm, v in policies.items():
                lead = graph.policy(g, sg, v)
                lines[arm] = [games.play(r["fen"], lead, finish, queen, reply, tb) for r in starts]
                wins[arm], summary[arm] = games.stats(lines[arm])
                for line, turns in zip(lines[arm], proof[arm], strict=True):
                    if turns < chain.INF and (line["end"] != "checkmate" or
                                              len(line["moves"].split()) > 2*turns-1):
                        raise ValueError("mate proof contradicted")
                print(mode, arm, summary[arm]["mates"], flush=True)
            paired = {c: comparison(wins["champion"], wins[c]) for c in CONTROLS}
            passed = all(x["p"] < .01 and x["pp"] >= 10 for x in paired.values())
            result[mode] = dict(summary=summary, paired=paired, passed=passed)
            records[mode] = lines
            writer.update(step=4+j, phase=mode, force=True)
    q.seal(GAMES, records)
    ev.mirror("transfer", [GAMES.name, WEIGHTS.name])
    q.seal(RESULT, dict(**result, overlap=overlap, guaranteed={a:int((p < chain.INF).sum())
                        for a,p in proof.items()}, source=q.digest(Path(__file__)), starts=q.digest(SAMPLE),
                        weights=q.digest(WEIGHTS), games=q.digest(GAMES), traces=q.digest(ev.receipt("relative"))))


if __name__ == "__main__":
    writer = RunStatus("beyond-transfer", kind="bench", total_steps=5, phase="freeze")
    try:
        evaluate(writer)
        writer.finish(note="comparison archived")
    except Exception as exc:
        writer.fail(str(exc))
        raise
