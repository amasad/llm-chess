"""Score the same legal set under each output row; never select by label."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import shutil

import chess
import chess.engine
import numpy as np

from . import qwen_edit_readout as q, qwen_edit_screen as s
from .qwen_edit_audit import ENGINE, observe

CHOICES = s.ROOT / "qwen_edit_choices.json"
FIT = s.ROOT / "qwen_edit_fit.json"
ARMS = (*q.ARMS, "rule")


def replay(rows, bundle, weights):
    predictions = q.scores(bundle, weights)
    records = []
    for i, (row, vector) in enumerate(zip(rows, predictions, strict=True)):
        b = s.gate.board_from_history(row["history"].split())
        moves = sorted(m.uci() for m in b.legal_moves)
        if vector.shape != (len(moves), len(q.ARMS)) or not np.isfinite(vector).all():
            raise ValueError("misaligned legal set")
        idx = [moves.index(u) for u in s.allowed(b)]
        flags = {u for u in moves if s.capture(b, b.parse_uci(u))}
        chosen = {k: moves[max(idx, key=lambda j: vector[j, a])]
                  for a, k in enumerate(q.ARMS)}
        safe = [j for j in idx if moves[j] not in flags]
        chosen["rule"] = moves[max(safe or idx, key=lambda j: vector[j, 0])]
        picks = sorted(set(chosen.values()))
        losses = {}
        if "moves" in row:
            best = max(row["moves"].values())
            losses = {u: best-row["moves"][u] for u in picks}
        records.append(dict(row=i, choices=chosen, flagged=sorted(flags.intersection(picks)),
                            selected_scores={u: vector[moves.index(u)].tolist() for u in picks},
                            loss=losses, observations={}))
    return records


def rescore(jobs):
    if q.digest(Path(shutil.which("stockfish"))) != ENGINE:
        raise ValueError("teacher changed")
    with chess.engine.SimpleEngine.popen_uci(shutil.which("stockfish")) as engine:
        engine.configure({"Threads": 1, "Hash": 16})
        for row, record in jobs:
            b = s.gate.board_from_history(row["history"].split())
            color = b.turn
            for u in sorted(set(record["choices"].values())):
                b.push_uci(u)
                obs = row["after"] if u == row["played"] else observe(engine, b, color)
                record["observations"][u] = obs
                b.pop()


def losses(rows, records):
    for row, r in zip(rows, records, strict=True):
        if set(r["choices"].values()) != set(r["observations"]):
            raise ValueError("missing adjudication")
        for move, obs in r["observations"].items():
            b = s.gate.board_from_history(row["history"].split())
            b.push_uci(move)
            for u in obs["pv"].split():
                b.push_uci(u)
            if (not -1000 <= obs["cp"] <= 1000 or
                    (move == row["played"] and obs != row["after"])):
                raise ValueError("inconsistent referee")
            r["loss"][move] = max(0, row["before"]["cp"]-obs["cp"])


def summarize(rows, records):
    summary = {}
    for arm in ARMS:
        total = dict(n=len(rows), changed=0, flagged=0, better=0, worse=0, severe=0,
                     rescued=0, created=0, close=0)
        for row, r in zip(rows, records, strict=True):
            base, new = r["choices"]["original"], r["choices"][arm]
            orig, loss = r["loss"][base], r["loss"][new]
            total["changed"] += int(base != new)
            total["flagged"] += int(new in r["flagged"])
            total["better"] += int(loss < orig)
            total["worse"] += int(loss > orig)
            total["severe"] += int(loss >= 300)
            total["rescued"] += int(loss < 300 <= orig)
            total["created"] += int(orig < 300 <= loss)
            total["close"] += int(loss <= 50)
            if "played" in row:
                for k, event in (("same_as_live", new == row["played"]),
                                 ("best", new == row["before"]["pv"].split()[0]),
                                 ("spoiled_offer", row["before"]["cp"]-row["after"]["cp"] <= 50
                                  and loss >= 300)):
                    total[k] = total.get(k, 0) + int(event)
        total["net"] = total["rescued"]-total["created"]
        summary[arm] = total
    return summary


def run():
    q.parity()
    _, challenge, ordinary = q.data.saved_boards()
    weights, summary = q.fit()
    frozen = json.loads(FIT.read_text())
    if (not np.array_equal(weights, frozen["rows"]) or frozen["summary"] != summary
            or frozen["trace"] != q.digest(q.data.WORK / "fit.npz")
            or frozen["offers"] != q.digest(q.data.PACK)):
        raise ValueError("changed fit")
    control = replay(ordinary, q.read("parity"), weights)
    live = replay(challenge, q.read("live"), weights)
    if CHOICES.exists():
        for r, prev in zip(live, json.loads(CHOICES.read_text())["live"], strict=True):
            r["observations"] = prev["observations"]
    else:
        jobs = list(zip(challenge, live, strict=True))
        with ThreadPoolExecutor(5) as pool:
            list(pool.map(rescore, (jobs[i::5] for i in range(5))))
    losses(challenge, live)
    general = summarize(ordinary, control)
    selected = summarize(challenge, live)
    advance = (selected["edit"]["net"] >= 15 and
               selected["edit"]["net"] > max(selected[k]["net"] for k in ("random", "shuffled"))
               and general["edit"]["created"] <= 2 and selected["edit"]["spoiled_offer"] <= 2)
    verdict = dict(ordinary=general, flagged=selected, advance=advance)
    print(json.dumps(verdict, indent=1))
    q.seal(CHOICES, dict(summary=verdict, live=live, ordinary=control,
                         live_trace=q.digest(q.data.WORK / "live.npz"), fit=q.digest(FIT),
                         parity=q.digest(q.PARITY), source=q.digest(Path(__file__)),
                         readout=q.digest(Path(q.__file__))))


if __name__ == "__main__":
    run()
