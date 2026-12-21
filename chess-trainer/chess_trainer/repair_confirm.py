"""Post-hoc check: in the queen assay did material safety buy better moves?

Judge both continuations of all 960 boards. This is a new metric on the
same fixed 480 cases, not an independent second trial of the edit.
"""
from concurrent.futures import ThreadPoolExecutor
import json

import numpy as np

from .repair_selectivity import MANIFEST, ROOT, WORK, load, q, margins
from .repair_analysis import compare, hit
from .repair_data import boards, d
from .run_status import RunStatus


def score(rows):
    with d.engine() as sf:
        for r in rows:
            scores = []
            for i, b in enumerate(boards(r)):
                us = b.turn
                values = []
                for u in (r["moves"][i], r["moves"][1-i]):
                    b.push_uci(u)
                    values.append(d.observe(sf,b,us)["cp"])
                    b.pop()
                scores.append(values)
            r["cp"] = scores
    return len(rows)


def summarize(rows):
    tr = load("selectivity")
    delta = np.diff(np.array([r["cp"] for r in rows]),axis=2).squeeze(-1)
    clear = (delta>=100).all(-1)
    contrary = delta < -100
    data = dict(both_clear=int(clear.sum()), contrary=int(contrary.sum()),
                better=int((delta>100).sum()), stats={}, cp=[])
    m = {k:margins(tr[k]).sum(2) for k in ("native","joint","control")}
    for k,x in m.items():
        data["stats"][k] = dict(clear_correct=float(hit(x[clear]).prod(1).sum()),
                                better_offers=float(hit(-x[contrary]).sum()),
                                mean_loss=float((np.maximum(0,delta)-hit(x)*delta).mean()))
    data["clear_comparison"] = compare(m["joint"][clear],m["native"][clear])
    change = (hit(m["joint"])-hit(m["native"]))*delta
    data["gain100"] = int((change>=100).sum())
    data["loss100"] = int((change<=-100).sum())
    data["cp"] = [r["cp"] for r in rows]
    data["engine"] = d.ENGINE
    data["manifest"] = q.digest(MANIFEST)
    data["trace"] = q.digest(WORK/"selectivity.npz")
    q.seal(ROOT/"repair_confirm.json", data)
    print({k:v for k,v in data.items() if k!="cp"})


def main():
    src = WORK/"queen_rows.json"
    if q.digest(src) != json.loads(MANIFEST.read_text())["cases"]:
        raise ValueError("wrong queen positions")
    rows = json.loads(src.read_text())
    rs = RunStatus("qwen_repair_queen_referee",kind="eval",total_steps=len(rows))
    try:
        at = 0
        with ThreadPoolExecutor(6) as pool:
            for n in pool.map(score,[rows[i:i+10] for i in range(0,len(rows),10)]):
                at += n
                rs.update(step=at, phase="queen choices")
        summarize(rows)
        rs.finish(note="both queen moves on both boards, cold 40k nodes")
    except BaseException as exc:
        rs.fail(str(exc))
        raise


if __name__ == "__main__":
    main()
