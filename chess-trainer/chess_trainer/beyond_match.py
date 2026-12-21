"""Two-arm play with the actual reconstructed model, not a Stockfish proxy.

The GPU sees only the legal completions and ordinary playing prompts. Both
arms use exactly the same measured log probabilities until they diverge.
Keep every batch for independent replay. The frozen September choices start
the games; subsequent branches are scored on demand.
"""
import json
from pathlib import Path
from contextlib import ExitStack
from concurrent.futures import ThreadPoolExecutor
import sys
import subprocess

import chess
import chess.engine
import numpy as np

from . import beyond_evidence as ev, beyond_field as field
from .beyond_data import (BOARDS, WORK, ROOT, board, engine, history, jobs, tokenizer,
                          observe, q, RunStatus, dumps_safe)
from .inkling_end_play import comparison

OUTPUT = ROOT/"beyond_match.json"
TRACE = WORK/"branches.json"
ARMS = ("original", "edit")
N = 64
LIMIT = 48


def terminal(b, color, ply):
    result = b.outcome()
    if result:
        if result.winner is None:
            return "draw"
        return "win" if result.winner == color else "loss"
    if b.is_repetition(3):
        return "repetition"
    if ply >= LIMIT:
        return "open"


def reply(sf, b):
    return sf.play(b, chess.engine.Limit(nodes=1000), game=object()).move.uci()


def pick(b, scores, arm):
    legal = sorted(m.uci() for m in b.legal_moves)
    a = np.asarray(scores, "f8")
    if a.shape != (len(legal), 2) or not np.isfinite(a).all() or (a[:, 0] > .001).any():
        raise ValueError("invalid scores")
    keep = field.top(b, a[:, 0])
    idx = max(keep, key=lambda j: a[j, 0]+(arm == "edit")*a[j, 1])
    return legal[idx]


def start():
    fixed = json.loads(ev.verify("test", field.TEST.name).read_text())
    if fixed["boards"] != q.digest(BOARDS) or fixed["fit"] != q.digest(ev.verify("fit", field.PATCH.name)):
        raise ValueError("wrong test")
    rows = json.loads(BOARDS.read_text())["packs"]["09"]["rows"][:N]
    records = {}
    for arm in ARMS:
        for i, row in enumerate(rows):
            b = board(row)
            decision = fixed["decisions"][i]
            first = decision["options"][decision["choices"][arm]]["uci"]
            records[arm, i] = dict(board=b, color=b.turn, first=first)
    return records


def play(score, sf, writer=None, replay=None):
    games = start()
    logs = []
    unique = 0
    # A SimpleEngine cancels the preceding search if called concurrently.
    # One independent engine per worker, always cold for the next game.
    with ExitStack() as stack, ThreadPoolExecutor(6) as pool:
        engines = [sf]+[stack.enter_context(engine()) for _ in range(5)]
        for ply in range(LIMIT+1):
            active = {}
            for key, rec in games.items():
                b = rec["board"]
                if "end" in rec:
                    continue
                reason = terminal(b, rec["color"], ply)
                if reason:
                    rec["end"] = reason
                    rec["moves"] = " ".join(m.uci() for m in b.move_stack[-ply:])
                    continue
                active[history(b)] = b
            if not active:
                break
            if ply == 0:
                for rec in games.values():
                    rec["board"].push_uci(rec["first"])
                continue
            if ply % 2:
                positions = list(active.values())
                answers = [None]*len(active)
                def evaluate(i):
                    for j in range(i, len(positions), len(engines)):
                        answers[j] = reply(engines[i], positions[j])
                list(pool.map(evaluate, range(len(engines))))
            else:
                answers = score(list(active.values()))
                unique += len(active)
                if writer:
                    writer.update(step=ply, phase="paired play", force=True)
            responses = dict(zip(active, answers, strict=True))
            logs.append(answers)
            for (arm, i), rec in games.items():
                if "end" in rec:
                    continue
                b = rec["board"]
                a = responses[history(b)]
                u = a if ply % 2 else pick(b, a, arm)
                b.push_uci(u)
            if replay is not None and answers != replay[ply-1]:
                raise ValueError("reply changed")
            if ply % 10 == 0:
                print("ply", ply, "unique decisions", unique, flush=True)
    for rec in games.values():
        b = rec.pop("board")
        rec["final"] = observe(sf, b, rec["color"])
        rec["fen"] = b.fen()
    records = {arm: [games[arm, i] for i in range(N)] for arm in ARMS}
    return logs, records


def describe(records):
    summary = {}
    wins = []
    for arm in ARMS:
        lines = records[arm]
        wins.append(np.array([r["end"] == "win" for r in lines]))
        summary[arm] = {k: sum(r["end"] == k for r in lines)
                        for k in ("win", "loss", "draw", "repetition", "open")}
        summary[arm]["open_200"] = sum(r["end"] == "open" and r["final"]["cp"] >= 200 for r in lines)
    return dict(summary=summary, paired=comparison(wins[1], wins[0]),
                diverged=sum(x["moves"] != y["moves"] for x, y in zip(*records.values(), strict=True)))


def run(writer, cmd):
    q.validate_inputs()
    tok = tokenizer()
    saved = None
    if cmd:
        child = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)
        meta = json.loads(child.stdout.readline())
    else:
        data = json.loads(ev.verify("match", TRACE.name).read_text())
        saved, meta = data["batches"], data["metadata"]
        it = iter(saved[1::2])
    required = dict(ready=q.digest(ev.verify("fit", field.PATCH.name)),
                    source=q.digest(q.GPU/"beyond_stream.py"), trace=q.digest(ev.SCRIPT),
                    model=q.SOURCE["qwen_edit_model.py"], branches=q.SOURCE["qwen_edit_trace.py"])
    if meta != required:
        raise ValueError("unexpected GPU or projection")

    def score(boards):
        if saved is not None:
            return next(it)
        print(dumps_safe([jobs(tok, b) for b in boards], separators=(",", ":")),
              file=child.stdin, flush=True)
        return json.loads(child.stdout.readline())

    with engine() as sf:
        logs, records = play(score, sf, writer, saved)
    if cmd:
        child.stdin.close()
        if child.wait(timeout=30):
            raise RuntimeError("remote scoring failed")
    q.seal(TRACE, dict(metadata=meta, batches=logs))
    ev.mirror("match", [TRACE.name])
    stat = describe(records)
    q.seal(OUTPUT, dict(results=records, **stat, source=q.digest(Path(__file__)),
                        trace=q.digest(TRACE), test=q.digest(field.TEST)))
    print(stat)


if __name__ == "__main__":
    writer = RunStatus("beyond-match", kind="bench", total_steps=LIMIT, phase="loading")
    try:
        run(writer, sys.argv[1:])
        writer.finish(step=LIMIT, note="games archived")
    except Exception as e:
        writer.fail(str(e))
        raise
