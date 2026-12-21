"""Measure both paired play and an all-replies capture guarantee."""
from collections import Counter
from functools import lru_cache
from pathlib import Path
import json
import sys
import chess
import numpy as np

from . import beyond_graph as graph, beyond_evidence as ev
from .beyond_data import WORK, ROOT, END, q, RunStatus, tables
from .beyond_fit import ARMS, CONTROL, EDITS, SCORES, SUMMARY
from .inkling_end_play import attacker, comparison

RESULT = ROOT/"beyond_games.json"


def defense(tb, last):
    @lru_cache(maxsize=90000)
    def pick(fen):
        b = chess.Board(fen+" b - - 0 1")
        values = {}
        for u in sorted((m.uci() for m in b.legal_moves), reverse=last):
            zero = b.is_zeroing(b.parse_uci(u))
            b.push_uci(u)
            d = tb.probe_dtz(b)
            wdl = -tb.probe_wdl(b)
            distance = 1 if zero else abs(d)+1
            values[u] = (wdl, -wdl*distance)
            b.pop()
        return max(values, key=values.get)
    return pick


def end(b):
    outcome = b.outcome()
    if outcome:
        if outcome.winner == chess.BLACK:
            return "lost"
        return outcome.termination.name.lower()
    if b.occupied_co[chess.WHITE] == b.kings & b.occupied_co[chess.WHITE]:
        return "pawn_lost"
    if b.is_repetition(3):
        return "repeated"
    if len(b.move_stack) >= 100:
        return "open"
    return None


def play(fen, lead, finish, queen, reply, tb):
    b = chess.Board(fen)
    capture = promotion = None
    while not (reason := end(b)):
        if not b.turn:
            u = reply(b.board_fen())
        elif b.queens:
            u = attacker(b, "Q", queen)
        elif b.pawns.bit_count() == 1:
            u = finish(b.board_fen())
        else:
            u = lead(b.board_fen())
        m = b.parse_uci(u)
        takes = b.turn and b.is_capture(m)
        b.push(m)
        if takes:
            capture = -tb.probe_wdl(b)
        if m.promotion:
            promotion = -tb.probe_wdl(b)
    return dict(moves=" ".join(m.uci() for m in b.move_stack), end=reason,
                capture=capture, promotion=promotion)


def stats(games):
    wins = np.array([g["end"] == "checkmate" for g in games])
    return wins, dict(mates=int(wins.sum()), captures=sum(r["capture"] is not None for r in games),
                      won_capture=sum(r["capture"] == 2 for r in games),
                      won_promotion=sum(r["promotion"] == 2 for r in games),
                      outcomes=dict(Counter(r["end"] for r in games)))


def compete(starts, single, locked, values, d, writer):
    roots = [locked.roots[graph.key(chess.Board(r["fen"]))] for r in starts]
    finish = graph.policy(single, None, values["single"])
    queen = values["queen"]
    certified, result = {}, {}
    with tables() as tb:
        for r in starts:
            b = chess.Board(r["fen"])
            if not b.is_valid() or tb.probe_dtz(b) != r["dtz"] or r["dtz"] < 7:
                raise ValueError("incorrect start")
        for last, name in ((True, "primary"), (False, "alternate")):
            reply = defense(tb, last)
            summary, records, wins = {}, {}, {}
            for j, arm in enumerate(ARMS):
                v = values[arm]
                if last:
                    proof = locked.forced(v, d > 0)[roots]
                    certified[arm] = np.flatnonzero(proof).tolist()
                lead = graph.policy(locked, single, v)
                records[arm] = [play(r["fen"], lead, finish, queen, reply, tb) for r in starts]
                wins[arm], summary[arm] = stats(records[arm])
                if any(records[arm][i]["capture"] != 2 for i in certified[arm]):
                    raise ValueError("sample refutes capture proof")
                print(name, arm, summary[arm], "proof", len(certified[arm]), flush=True)
                writer.update(step=j+1+(0 if last else len(ARMS)), phase=name, force=True)
            tests = {a: {c: comparison(wins[a], wins[c]) for c in CONTROL} for a in EDITS}
            passed = [a for a in EDITS if all(v["pp"] >= 10 and v["p"] < .05/15 for v in tests[a].values())]
            result[name] = dict(summary=summary, tests=tests, passed=passed)
            path = WORK/("games_"+name+".json")
            q.seal(path, records)
            ev.mirror(name, [path.name])
            result[name]["sha"] = q.digest(path)
    return dict(**result, certified=certified)


def run(writer):
    spec = json.loads(SUMMARY.read_text())
    if (spec["starts"] != q.digest(END) or spec["rules"] != q.digest(ev.RULES) or
            spec["code"][1] != q.digest(Path(graph.__file__))):
        raise ValueError("inconsistent fit")
    single = np.load(ev.verify("single", "single.npz"))
    sg = graph.build(single["xyz"])
    lg = graph.build(np.load(ev.verify("locked", "locked.npz"))["xyz"], sg)
    path = ev.verify("policy", SCORES.name)
    if q.digest(path) != spec["values"]:
        raise ValueError("wrong policy")
    with np.load(path) as policy:
        result = compete(json.loads(END.read_text())["starts"], sg, lg, policy, single["d"], writer)
    q.seal(RESULT, dict(fit=q.digest(SUMMARY), source=q.digest(Path(__file__)), **result))
    print("passed:", result["primary"]["passed"])


if __name__ == "__main__":
    writer = RunStatus("beyond-games", kind="bench", total_steps=2*len(ARMS), phase="legal graph")
    try:
        run(writer)
        writer.finish(note="both defenses sealed")
    except Exception as exc:
        writer.fail(str(exc))
        raise
