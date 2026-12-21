"""Same-piece progress readout with all direct successor labels withheld.

We can test whether a row learned from a broad range of distances is more
useful than the short-range row, without using a single root move's
resulting position for fitting. This does not exclude search leaves.
"""
import json
from pathlib import Path
import random

import chess
import numpy as np

from . import qwen_edit_rook as test, qwen_edit_endgames as rep, qwen_edit_readout as q
from .inkling_end_board import ROOT, REPS, INDEX, SYMMETRIES, board
from .inkling_end_play import attacker, position, comparison, geometry, play, defender
from .inkling_end_search import graph, backup

SPEC = ROOT / "QWEN_EDIT_COVERAGE.md"
PACK = ROOT / "qwen_edit_coverage_starts.json"
PATCH = ROOT / "qwen_edit_coverage_rows.json"
RESULT = ROOT / "qwen_edit_coverage_games.json"


def select(eligible, tb):
    used = test.used_positions()
    last = json.loads(test.RESULT.read_text())
    rows = rep.checked(test.PACK, last["starts"])["rows"]
    for games in last["games"].values():
        for r, line in zip(rows, games, strict=True):
            b = chess.Board(r["fen"])
            for u in line["moves"].split():
                if b.turn:
                    used.add(int(INDEX[b.king(0), b.king(1), chess.msb(b.rooks)]))
                b.push_uci(u)
    available = sorted(set(map(int, np.flatnonzero(eligible)))-used)
    if len(available) != 907:
        raise ValueError("eligibility changed")
    rng = random.Random(925611)
    records = []
    for i in rng.sample(available, 256):
        orient = rng.choice(SYMMETRIES)
        b = board("R", [orient[s] for s in REPS[i]], chess.WHITE)
        d = tb.probe_dtz(b)
        if d < 25 or not b.is_valid():
            raise ValueError("wrong starting distance")
        records.append(dict(index=i, fen=b.fen(), dtz=d))
    return records


def fit_mask(g, roots, d):
    """Count distinct leaves rather than counting repeated transpositions."""
    successors = np.unique(g.white[roots])
    if len(d) in successors:
        raise ValueError("invalid start")
    keep = d > 0
    keep[successors] = False
    leaves = successors
    for _ in range(2):
        children = np.unique(g.black[leaves])
        leaves = np.unique(g.white[children[children < len(d)]])
        leaves = leaves[leaves < len(d)]
    return keep, dict(successors=len(successors), fit=int(keep.sum()), leaves=len(leaves),
                      fitted_leaves=int(keep[leaves].sum()), direct_overlap=int(keep[successors].sum()))


def direct_hits(starts, v, d):
    correct = 0
    for row in starts:
        b = chess.Board(row["fen"])
        b.push_uci(attacker(b, "R", v))
        if d[position(b, "R")] == row["dtz"]-1:
            correct += 1
    return correct


def run():
    q.parity()
    prev = json.loads(test.RESULT.read_text())
    prior = rep.checked(test.PATCH, prev["patch"])
    original = rep.checked(rep.RESULT, prior["original"])
    if q.digest(q.data.WORK/"ends.npz") != original["trace"]:
        raise ValueError("changed Qwen trace")
    states, old = q.read("ends")
    rook = np.split(states, 2)[1]
    d = np.asarray(rep.checked(rep.LABELS, rep.TEACHER_SHA)["R"])
    g = graph("R")
    with rep.tables() as tb:
        starts = select(test.long_starts(g, d), tb)
        q.seal(PACK, dict(rows=starts, previous=q.digest(test.RESULT), spec=q.digest(SPEC)))
        roots = np.array([r["index"] for r in starts])
        keep, coverage = fit_mask(g, roots, d)
        changes = rep.experiment.solve(rook, old, np.where(keep, d, -1), 92128)
        q.seal(PATCH, dict(rows=changes[-1].tolist(), coverage=coverage,
                           starts=q.digest(PACK), source=q.digest(Path(__file__))))
        print("frozen", coverage, flush=True)
        leaves = test.values(rook, changes, g)
        queen = rep.checked(rep.PATCH, original["patch"])["R"]
        for name, rows in (("queen", queen), ("short", prior["rows"])):
            pair = q.bf16(rook@np.array(rows, dtype="f4").T)
            leaves[name] = pair[:, 0]-pair[:, 1]
        leaves.update(geometry=geometry(), constant=np.zeros(len(d)))
        policy = {k: backup(g, v, 2) for k, v in leaves.items()}
        policy["direct"] = leaves["edit"]
        hits = {k: direct_hits(starts, v, d) for k, v in leaves.items()}
        print("root matches", hits, flush=True)
        games, proofs, mates = {}, {}, {}
        defend = defender(tb, last_tie=True)
        for k, v in policy.items():
            lines = [play("R", r["fen"], v, defend) for r in starts]
            games[k] = lines
            bound = rep.conf.guaranteed(g, v)
            proofs[k] = dict(n=int((bound[roots] > 0).sum()), turns=bound[roots].tolist(),
                             sha=q.screen.sha(bound.tobytes()))
            for r, line in zip(starts, lines, strict=True):
                b = rep.transcript(r, line)
                limit = int(bound[r["index"]])
                if limit and (not b.is_checkmate() or b.ply() > 2*limit-1):
                    raise ValueError("contradiction between game and proof")
            mates[k] = sum(line["end"] == "checkmate" for line in lines)
            print(k, mates[k], proofs[k]["n"], flush=True)
    wins = {k: np.array([r["end"] == "checkmate" for r in lines]) for k, lines in games.items()}
    versus = {k: comparison(wins["edit"], wins[k]) for k in leaves if k != "edit"}
    passed = len(versus) == 11 and all(c["pp"] >= 10 and c["p"] < .05/11 and
                                       proofs["edit"]["n"] > proofs[k]["n"] for k, c in versus.items())
    q.seal(RESULT, dict(passed=passed, patch=q.digest(PATCH), root_hits=hits, mates=mates,
                        versus=versus, proofs=proofs, games=games))
    print("passed:", passed)


if __name__ == "__main__":
    run()
