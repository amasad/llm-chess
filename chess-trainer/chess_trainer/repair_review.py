"""Check every single-head policy flip with ten times the referee budget.

Do not change the threshold, edit or decision populations. On boards where
both policies made the same choice the paired difference is exactly zero,
so a repeat search there cannot affect the paired gain/loss count.
"""
from concurrent.futures import ThreadPoolExecutor
import json
import sys

import chess.engine

from .repair_evidence import ROOT, q, d
from .run_status import RunStatus


def score(sf, b, us):
    if b.is_game_over():
        return d.observe(sf,b,us)
    info = sf.analyse(b,chess.engine.Limit(nodes=400_000),game=object())
    cp = info["score"].pov(us).score(mate_score=10000)
    return dict(cp=max(-1000,min(1000,cp)),nodes=info["nodes"],
                pv=" ".join(m.uci() for m in info["pv"][:8]))


def review(rows):
    with d.engine() as sf:
        for r in rows:
            b = d.board(r)
            if b.fen() != r["fen"]:
                raise ValueError("different board")
            us = b.turn
            r["root"] = score(sf,b,us)
            for k in ("native","target"):
                b.push_uci(r[k])
                r[k+"_review"] = score(sf,b,us)
                b.pop()
    return len(rows)


def run(joint=False):
    src = ROOT/("repair_joint.json" if joint else "repair_transfer.json")
    t = json.loads(src.read_text())
    rows = [dict(section=k, **r) for k in ("flags","08") for r in t[k+"_flips"]]
    rs = RunStatus("qwen_repair_deeper"+("_joint" if joint else ""),kind="eval",total_steps=len(rows))
    try:
        count = 0
        with ThreadPoolExecutor(6) as pool:
            for n in pool.map(review, [rows[i:i+5] for i in range(0,len(rows),5)]):
                count += n
                rs.update(step=count,phase="400k")
        stats = {}
        for sec in ("flags","08"):
            pairs = [(r["root"]["cp"]-r["native_review"]["cp"],r["root"]["cp"]-r["target_review"]["cp"])
                     for r in rows if r["section"]==sec]
            stats[sec] = dict(n=len(pairs), fixed=sum(a>=300>b for a,b in pairs),
                              induced=sum(a<300<=b for a,b in pairs),
                              better100=sum(a-b>=100 for a,b in pairs),
                              worse100=sum(b-a>=100 for a,b in pairs),
                              mean_delta_all=sum(a-b for a,b in pairs)/t[sec]["native"]["all"]["n"])
        print(stats)
        dest = "repair_joint_review.json" if joint else "repair_review.json"
        q.seal(ROOT/dest,dict(source=q.digest(src),engine=d.ENGINE,stats=stats,rows=rows))
        rs.finish(note="all policy flips judged again")
    except BaseException as exc:
        rs.fail(str(exc))
        raise


if __name__ == "__main__":
    run("joint" in sys.argv[1:])
