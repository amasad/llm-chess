"""Measure once with Stockfish, then verify from the saved chess evidence.

Use --measure only on the original local log. The default is a read-only
audit: no new engine analysis and no dependency on the private game log.
"""
from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import shutil

import chess
import chess.engine

from . import qwen_edit_screen as screen
from .pointer_file import dumps_safe, write_json_atomic

ENGINE = "c6e9c394649d11d8ce72789b423d9d8768f4ad1473f334283c1d4de329a31603"
NODES = 40_000


def observe(engine, board, color):
    """Each finite search starts cold. A checkmate on the board is exact."""
    if board.is_game_over():
        outcome = board.outcome()
        score = 0 if outcome.winner is None else (1000 if outcome.winner == color else -1000)
        return dict(cp=score, mate=0 if score else None, pv="", nodes=0)
    info = engine.analyse(board, chess.engine.Limit(nodes=NODES), game=object())
    score = info["score"].pov(color)
    return dict(cp=max(-1000, min(1000, score.score(mate_score=10000))), mate=score.mate(),
                pv=" ".join(m.uci() for m in info["pv"][:5]), nodes=info["nodes"])


def probe(rows):
    path = shutil.which("stockfish")
    if not path or screen.sha(Path(path).read_bytes()) != ENGINE:
        raise ValueError("Stockfish binary mismatch")
    with chess.engine.SimpleEngine.popen_uci(path) as engine:
        engine.configure({"Threads": 1, "Hash": 16})
        for row in rows:
            b = screen.gate.board_from_history(row["history"].split())
            us = b.turn
            row["before"] = observe(engine, b, us)
            b.push_uci(row["played"])
            row["after"] = observe(engine, b, us)
            b.push_uci(row["witness"])
            row["taken"] = observe(engine, b, us)


def validate(rows):
    unique = set()
    for r in rows:
        b = screen.gate.board_from_history(r["history"].split())
        fp = screen.gate.position_fingerprint(b.fen())
        if len(b.move_stack) < 12 or fp in unique or r["played"] not in screen.allowed(b):
            raise ValueError("ineligible decision")
        unique.add(fp)
        if screen.capture(b, b.parse_uci(r["played"])) != (r["material"], r["witness"]):
            raise ValueError("not a legal short material loss")
        for name, u in (("before", None), ("after", r["played"]), ("taken", r["witness"])):
            if u:
                b.push_uci(u)
            if name == "after" and r["reply"]:
                b.parse_uci(r["reply"])
            obs = r[name]
            if (not -1000 <= obs["cp"] <= 1000 or obs["nodes"] < 0 or
                    bool(obs["pv"]) == b.is_game_over() or
                    (obs["mate"] and obs["cp"] != (1000 if obs["mate"] > 0 else -1000))):
                raise ValueError("bad evaluation")
            branch = b.copy()
            for move in obs["pv"].split():
                branch.push_uci(move)


def counts(rows):
    def loss(r, key):
        return r["before"]["cp"] - r[key]["cp"]

    severe = [r for r in rows if loss(r, "taken") >= 300]
    return dict(n=len(rows), played_severe=sum(loss(r, "after") >= 300 for r in rows),
                witness_severe=len(severe), both=sum(loss(r, "after") >= 300 for r in severe),
                within_50=sum(loss(r, "after") <= 50 for r in rows),
                witness_played=sum(r["reply"] == r["witness"] for r in rows),
                severe_witness_played=sum(r["reply"] == r["witness"] for r in severe),
                severe_outcomes=dict(Counter(r["outcome"] for r in severe)),
                outcomes=dict(Counter(r["outcome"] for r in rows)))


def summarize(rows):
    primary = counts([r for r in rows if 100 <= r["before"]["cp"] <= 900])
    n = primary["witness_severe"]
    return dict(all_flags=counts(rows), advantageous=primary,
                advance=n >= 20 and 2*n >= primary["n"])


def run(measure=False):
    dest = screen.RECEIPT
    if measure and dest.exists():
        raise FileExistsError("refusing to replace an existing receipt")
    _, baseline = screen.verify_parent()
    pack = screen.gate.load_pack()
    controls = screen.controls()
    source = dict(checkpoint=screen.CHAMPION, sampler_sha=screen.SAMPLER_SHA, log=screen.LOG_SHA,
                  files=screen.INPUTS, engine=ENGINE, nodes=NODES, chess=chess.__version__,
                  screen=screen.sha(Path(screen.__file__).read_bytes()),
                  audit=screen.sha(Path(__file__).read_bytes()))
    if measure:
        population, rows = screen.sample_log(pack)
        with ThreadPoolExecutor(5) as pool:
            list(pool.map(probe, (rows[i::5] for i in range(5))))
    else:
        saved = json.loads(dest.read_text())
        population, rows = saved["population"], saved["decisions"]
    validate(rows)
    if len(rows) != population["counts"]["selected"]:
        raise ValueError("incomplete observations")
    results = dict(discovery=screen.discovery(pack, baseline),
                   controls=screen.control_totals(controls), **summarize(rows))
    doc = dict(source=source, population=population, results=results,
               decisions=rows, comparator=controls)
    if measure:
        write_json_atomic(str(dest), doc)
    elif saved != doc:
        raise ValueError("changed source or inconsistent results")
    print(dumps_safe(dict(population=population, results=results), indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--measure", action="store_true")
    run(parser.parse_args().measure)
