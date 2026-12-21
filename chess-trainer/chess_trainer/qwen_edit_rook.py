"""Transfer across pieces versus transferring from short to long mates.

Only a matched two-row output projection changes. Search, orientation,
tie-breaking, opponent and starting positions are fixed across arms.
All labels and outcome proofs are confined to fitting or evaluation.
"""
import json
from pathlib import Path
import random

import chess
import numpy as np

from . import qwen_edit_endgames as rep, qwen_edit_readout as q
from .inkling_end_board import INDEX, REPS, SYMMETRIES, board, ROOT
from .inkling_end_play import comparison, defender, geometry, play
from .inkling_end_confirm import guaranteed
from .inkling_end_progress import ARMS, SHAMS, visited
from .inkling_end_search import graph, backup

SPEC = ROOT / "QWEN_EDIT_ROOK.md"
PATCH = ROOT / "qwen_edit_rook_rows.json"
PACK = ROOT / "qwen_edit_rook_starts.json"
RESULT = ROOT / "qwen_edit_rook_games.json"


def solve(states, old, d):
    """The teacher gives only positive, short, nonterminal mate distances."""
    rng = np.random.default_rng(87217)
    keep = (d > 0) & (d <= 16)
    y = -np.log(d[keep]+2)
    y -= y.mean()
    x = states[keep].astype("f8")
    x -= x.mean(0)
    gram = x.T@x
    gram.flat[::len(gram)+1] += np.trace(gram)/len(gram)
    targets = np.column_stack([y]+[rng.permutation(y) for _ in range(3)])
    w = np.linalg.solve(gram, x.T@targets).T
    edit, *perms = q.bf16(np.stack([w, -w], 1))
    norm = np.linalg.norm(edit-old)
    noise = rng.normal(size=(3, *old.shape))
    randoms = q.bf16(old+noise*(norm/np.linalg.norm(noise, axis=(1, 2), keepdims=True)))
    np.testing.assert_allclose(np.linalg.norm(randoms-old, axis=(1, 2)), norm, rtol=.002)
    return np.stack([old, *randoms, *perms, edit])


def used_positions():
    """Exclude prior start boards *and* subsequent decision boards."""
    seen = visited("R")
    for path in (rep.conf.GAMES, rep.RESULT):
        data = json.loads(path.read_text())
        rows = rep.checked(rep.experiment.PACK, rep.STARTS)["R"]
        for games in data["domains"]["R"]["games"].values():
            for r, line in zip(rows, games, strict=True):
                b = chess.Board(r["fen"])
                for u in line["moves"].split():
                    if b.turn:
                        seen.add(int(INDEX[b.king(0), b.king(1), chess.msb(b.rooks)]))
                    b.push_uci(u)
    return seen


def long_starts(g, d):
    """Include only legal attacker-to-move wins requiring at least 25 plies."""
    length = 1 + np.append(np.where(d < 0, 100, d), 100)[g.white].min(1)
    return (length >= 25) & (length <= 33)


def sample(tb, eligible):
    rng = random.Random(863120)
    available = sorted(set(map(int, np.flatnonzero(eligible)))-used_positions())
    records = []
    for i in rng.sample(available, 512):
        orient = rng.choice(SYMMETRIES)
        b = board("R", [orient[s] for s in REPS[i]], chess.WHITE)
        dtz = tb.probe_dtz(b)
        if dtz < 25 or not b.is_valid() or INDEX[b.king(0), b.king(1), chess.msb(b.rooks)] != i:
            raise ValueError("short, invalid or duplicate start")
        records.append(dict(fen=b.fen(), dtz=dtz, index=i))
    return dict(available=len(available), rows=records)


def values(states, changes, g):
    projected = q.bf16(states@changes.reshape(-1, 4096).T)
    diff = projected[:, ::2]-projected[:, 1::2]
    return dict(zip(ARMS, diff.T, strict=True))


def report(games, proofs, arm):
    wins = {name: np.array([r["end"] == "checkmate" for r in lines]) for name, lines in games.items()}
    controls = ["native", "constant", "geometry", *[arm+"_"+k for k in SHAMS]]
    versus = {name: comparison(wins[arm], wins[name]) for name in controls}
    passed = all(c["pp"] >= 10 and c["p"] < .05/18 and
                 proofs[arm]["long"] > proofs[k]["long"] for k, c in versus.items())
    return dict(versus=versus, passed=passed)


def run():
    q.parity()
    data = json.loads(rep.RESULT.read_text())
    if (data["trace"] != q.digest(q.data.WORK / "ends.npz") or
            data["patch"] != q.digest(rep.PATCH)):
        raise ValueError("changed reference evidence")
    h, old = q.read("ends")
    queen, rook = np.split(h, 2)
    teacher = rep.checked(rep.LABELS, rep.TEACHER_SHA)
    d = np.asarray(teacher["R"])
    short = solve(rook, old, d)
    transfer = rep.experiment.solve(queen, old, teacher["Q"], 17127)
    np.testing.assert_array_equal(transfer[-1], json.loads(rep.PATCH.read_text())["R"])
    q.seal(PATCH, dict(rows=short[-1].tolist(), labels=int(((d > 0) & (d <= 16)).sum()),
                       original=q.digest(rep.RESULT), plan=q.digest(SPEC),
                       source=q.digest(Path(__file__))))
    g = graph("R")
    eligible = long_starts(g, d)
    with rep.tables() as tb:
        starts = sample(tb, eligible)
        q.seal(PACK, starts)
        print("starts", starts["available"], "long", int(eligible.sum()), flush=True)
        defend = defender(tb, last_tie=True)
        controls = {"geometry": geometry(), "constant": np.zeros(len(eligible))}
        policies = {name: backup(g, v, 2) for name, v in controls.items()}
        for arm, changes in (("queen", transfer), ("short", short)):
            v = values(rook, changes, g)
            if arm == "short":
                policies["direct"] = v["edit"]
            policies["native"] = backup(g, v["native"], 2)
            policies[arm] = backup(g, v["edit"], 2)
            policies.update({arm+"_"+k: backup(g, v[k], 2) for k in SHAMS})
        games, proofs, mates = {}, {}, {}
        for name, v in policies.items():
            games[name] = [play("R", r["fen"], v, defend) for r in starts["rows"]]
            for r, line in zip(starts["rows"], games[name], strict=True):
                rep.transcript(r, line)
            mates[name] = sum(line["end"] == "checkmate" for line in games[name])
            bound = guaranteed(g, v)
            proofs[name] = dict(long=int((bound[eligible] > 0).sum()),
                                sample=sum(int(bound[r["index"]] > 0) for r in starts["rows"]),
                                sha=q.screen.sha(bound.tobytes()))
            if any(bound[r["index"]] and (line["end"] != "checkmate" or
                   len(line["moves"].split()) > 2*int(bound[r["index"]])-1)
                   for r, line in zip(starts["rows"], games[name], strict=True)):
                raise ValueError("game contradicts proof")
            print(name, mates[name], proofs[name]["long"], flush=True)
    verdict = {a: report(games, proofs, a) for a in ("queen", "short")}
    q.seal(RESULT, dict(starts=q.digest(PACK), patch=q.digest(PATCH), eligible=int(eligible.sum()),
                        mates=mates, proofs=proofs, verdict=verdict, games=games))
    print({arm: v["passed"] for arm, v in verdict.items()})


if __name__ == "__main__":
    run()
