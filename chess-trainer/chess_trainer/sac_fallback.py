"""Post-hoc: a missed mate in two need not cost the win.

Evaluate only the replacement moves when an edit passes up an immediate
forced finish that the original actually chose. This conditional analysis
diagnoses regressions. It is not an estimate of overall playing strength.
"""
from concurrent.futures import ThreadPoolExecutor

from .sac_audit import ARMS, CHOICES, EVAL, ROOT, d, read_json, board, evaluate, q, panels


def grade(job):
    i, r, moves, nodes = job
    b = board(r, True)
    choices = {}
    with d.engine() as sf:
        for u in moves:
            z = b.copy()
            z.push_uci(u)
            choices[u] = evaluate(sf, z, b.turn, nodes)
    return dict(i=i, moves=choices)


def run(nodes=40000):
    if nodes not in (40000,500000):
        raise ValueError("unknown search budget")
    rows = panels()["test"]
    picks = read_json(CHOICES)["legal"][::2]
    ev = read_json(EVAL)
    if ev["choices"] != q.digest(CHOICES):
        raise ValueError("choice mismatch")
    proofs = [r["proofs"] for r in ev["rows"] if "proofs" in r]
    jobs = []
    for i, (r, p, proof) in enumerate(zip(rows, picks, proofs, strict=True)):
        if proof[p["original"]]:
            others = sorted({u for u in p.values() if not proof[u]})
            if others:
                jobs.append((i,r,others,nodes))
    with ThreadPoolExecutor(6) as pool:
        results = list(pool.map(grade, jobs))
    counts = {}
    for arm in ARMS[1:]:
        records = []
        for result in results:
            i = result["i"]
            move = picks[i][arm]
            if move in result["moves"]:
                records.append(result["moves"][move])
        counts[arm] = dict(
            missed=len(records),
            still_mating=sum((r["mate"] or 0)>0 for r in records),
            ahead_300=sum(r["cp"]>=300 for r in records),
            below_100=sum(r["cp"]<100 for r in records),
            behind_300=sum(r["cp"]<=-300 for r in records),
        )
    print(counts)
    path=ROOT/("sac_fallback.json" if nodes==40000 else "sac_deep.json")
    q.seal(path, dict(engine=d.ENGINE, evidence=q.digest(EVAL),counts=counts, rows=results))


if __name__=="__main__":
    run()
    run(500000)
