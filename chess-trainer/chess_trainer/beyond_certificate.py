"""Independently verify rook certificates without the graph used in search.

The certificate is a rank for each White-to-move state. At every positive
rank, all tied choices must either deliver mate or force a strictly smaller
positive rank *whatever Black plays*. We enumerate the real legal moves
again and check that implication, instead of trusting a replay or a count.
"""
from pathlib import Path
import json
import chess
import numpy as np

from . import beyond_depth as depth, beyond_rook as rook, beyond_evidence as ev
from .beyond_data import ROOT, q, WORK
from .inkling_end_board import board, REPS, canonical
from .inkling_end_search import backup, graph
from .inkling_end_confirm import guaranteed

REPORT = ROOT/"beyond_certificate.json"
EVIDENCE = WORK/"rook_proof.npz"


def legal_positions():
    # Do not depend on INDEX, the transition graph, or the teacher distances.
    from functools import lru_cache
    labels = {tuple(map(int, xyz)): i for i, xyz in enumerate(REPS)}
    lookup = lru_cache(maxsize=None)(canonical)

    def classify(b):
        return labels[lookup(b.king(False), b.king(True), chess.msb(b.rooks))]

    white, black, mate, long, win = {}, {}, set(), set(), set()
    with rook.prior.rep.tables() as tb:
        for i, t in enumerate(REPS):
            b = board("R", t)
            if b.is_checkmate():
                mate.add(i)
            responses = []
            for m in b.legal_moves:
                b.push(m)
                responses.append(classify(b) if b.rooks else -1)
                b.pop()
            black[i] = responses
            b.turn = True
            if not b.is_valid():
                continue
            children = []
            for m in b.legal_moves:
                b.push(m)
                children.append(classify(b))
                b.pop()
            white[i] = np.array(children, dtype=int)
            dtz = tb.probe_dtz(b)
            if dtz > 0:
                win.add(i)
            if dtz >= 25:
                long.add(i)
    return white, black, mate, long, win


def check(evidence, v, ranks):
    white, black, mate, long, win = evidence
    valid = set(map(int, np.flatnonzero(ranks)))
    if not valid <= win:
        raise ValueError("claimed non-win")
    edges, choices = 0, 0
    for i in valid:
        moves = white[i]
        top = moves[v[moves] == v[moves].max()]
        if not len(top):
            raise ValueError("no move")
        for j in top:
            choices += 1
            if j in mate:
                continue
            replies = black[j]
            if not replies or any(r < 0 or not 0 < ranks[r] < ranks[i] for r in replies):
                raise ValueError("stalemate, capture, missing proof or cycle")
            edges += len(replies)
    return dict(certified=len(valid), wins=len(win), long_certified=len(valid & long),
                long=len(long), max_plies=2*int(ranks.max())-1, choices=choices, replies=edges)


def run():
    study = json.loads(depth.REPORT.read_text())
    scoring = depth.scoring()
    g = graph("R")
    records = legal_positions()
    payload, result = {}, {}
    for arm in ("cross", "prior"):
        v = backup(g, scoring[arm], 9)
        ranks = guaranteed(g, v)
        frozen = study["results"][arm]["19"]
        if q.screen.sha(ranks.tobytes()) != frozen["proof"]:
            raise ValueError("certificate changed")
        result[arm] = check(records, v, ranks)
        if result[arm]["long_certified"] != frozen["population"]:
            raise ValueError("wrong count")
        payload[arm+"_score"], payload[arm+"_rank"] = v, ranks
        print(arm, result[arm], flush=True)
    np.savez(EVIDENCE, **payload)
    ev.mirror("proof", [EVIDENCE.name])
    q.seal(REPORT, dict(results=result, source=q.digest(Path(__file__)),
                        depth=q.digest(depth.REPORT), evidence=q.digest(EVIDENCE)))


if __name__ == "__main__":
    run()
