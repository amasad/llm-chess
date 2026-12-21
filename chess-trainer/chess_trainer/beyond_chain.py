"""Compose worst-case proofs across all three material configurations.

Unlike the capture-only certificate this never accepts a tablebase win as
success. It requires a finite route to real mate through the actual common
finishers, under every tied choice and legal reply. 50 White moves fit in
the 100-ply episode limit. A strictly descending bound excludes repeats.
"""
import json
from pathlib import Path
import chess
import numpy as np

from . import beyond_evidence as ev, beyond_graph as graph, beyond_fit as fit
from .beyond_data import ROOT, q, END
from .inkling_end_search import graph as queen_graph

REPORT = ROOT/"beyond_chain.json"
INF = 1000


def backward(g, v, transition, limit=50):
    """A White ply consumes one unit. Black chooses the slowest defense."""
    scores = np.append(v, -500.)[g.white]
    active = scores == scores.max(1, keepdims=True)
    b = np.full(len(g.black), INF, dtype=int)
    b[g.mate] = 0
    for _ in range(limit):
        costs = np.r_[b, transition, INF][g.white]
        w = 1 + np.where(active, costs, 0).max(1)
        w[w > limit] = INF
        new = np.append(w, INF)[g.black].max(1)
        new[g.mate] = 0
        if np.array_equal(new, b):
            break
        b = new
    return w, b


def run():
    starts = json.loads(END.read_text())["starts"]
    sg = graph.build(np.load(ev.verify("single", "single.npz"))["xyz"])
    lg = graph.build(np.load(ev.verify("locked", "locked.npz"))["xyz"], sg)
    roots = [lg.roots[graph.key(chess.Board(r["fen"]))] for r in starts]
    qg = queen_graph("Q")
    summary = {}
    with np.load(ev.verify("policy", fit.SCORES.name)) as scores:
        _, qb = backward(qg, scores["queen"], np.array([], int))
        _, sb = backward(sg, scores["single"], qb)
        summary.update(queen=int((qb < INF).sum()), single=int((sb < INF).sum()))
        for arm in fit.ARMS:
            w, _ = backward(lg, scores[arm], sb)
            w = w[roots]
            summary[arm] = dict(n=int((w < INF).sum()), turns=np.where(w == INF, 0, w).tolist())
    print({k:v if isinstance(v, int) else v["n"] for k, v in summary.items()})
    q.seal(REPORT, dict(results=summary, policy=q.digest(fit.SCORES), starts=q.digest(END),
                        source=q.digest(Path(__file__))))


if __name__ == "__main__":
    run()
