"""Reconstruct complete rankings from raw token log probabilities.

The puzzle solution is one legal move; it never enters a test prompt.
Following the line during the puzzle test is not required and is not
claimed. An independent cold search separately grades each actual choice.
"""
import json
import sys

import numpy as np
from scipy.stats import binomtest

from .transfer_cases import NAMES, HOME, ROOT, start, classify, legal, q, d, read, key, batches
from .transfer_match import freeze, previous
from .transfer_driver import validate
from .sac_screen import evaluate

ARMS=("original","D","M","E","X")
RESULT=ROOT/"transfer_tactics.json"


def validate_rows():
    tok=d.tokenizer()
    data=read("cases.json")
    seen,lines,games=set(),set(),set()
    for section,rows in data.items():
        for r,x in zip(rows,read(section+".json"),strict=True):
            b=start(r)
            line=tuple(r["line"])
            if key(b) in seen or line in lines or r["game"] in games:
                raise ValueError("leaking cases")
            seen.add(key(b))
            lines.add(line)
            games.add(r["game"])
            if classify(b,line)!=r["family"] or r["cp"][0]-r["cp"][1]<100 or r["cp"][0]<100:
                raise ValueError("ineligible case")
            job=legal(tok,b)
            job["correct"]=sorted(m.uci() for m in b.legal_moves).index(line[0])
            if job!=x or x["correct"] not in x["keep"]:
                raise ValueError("candidate or prompt mismatch")
        if any(sum(r["family"]==k for r in rows)!=(128 if section=="fit" else 256) for k in NAMES):
            raise ValueError("unbalanced data")
    return data


def decode():
    stamp=freeze()
    parity=validate(stamp)
    rows=read("test.json")
    jobs=[r["job"] for r in rows]
    choices=[{} for _ in rows]
    ranks=[{} for _ in rows]
    with np.load(HOME/"motifs.npz",allow_pickle=False) as f:
        if not (np.linalg.matrix_rank(f["step"],tol=1e-5)==4).all():
            raise ValueError("wrong protected rank")
        for arm in ARMS:
            vectors=previous.prev.vectors(f[arm],jobs)
            for i,(r,x) in enumerate(zip(rows,vectors,strict=True)):
                candidates=sorted(r["keep"],key=x.__getitem__,reverse=True)
                choices[i][arm]=candidates[0]
                ranks[i][arm]=candidates.index(r["correct"])+1
    decisions=[]
    for case,c,rank in zip(read("cases.json")["test"],choices,ranks,strict=True):
        ucis=sorted(m.uci() for m in start(case).legal_moves)
        decisions.append(dict(id=case["id"],rank=rank,picks={k:ucis[v] for k,v in c.items()}))
    return dict(manifest=stamp,trace=q.digest(HOME/"motifs.npz"),parity=parity,rows=decisions)


def grade_chunk(jobs):
    out=[]
    with d.engine() as sf:
        for case,decision in jobs:
            b=start(case)
            us=b.turn
            scores={}
            for u in sorted(set(decision["picks"].values())|{case["line"][0]}):
                b.push_uci(u)
                scores[u]=evaluate(sf,b,us,40000)
                b.pop()
            out.append(dict(id=case["id"],scores=scores))
    return out


def grade():
    rows=validate_rows()["test"]
    record=decode()
    q.seal(HOME/"choices.json",record)
    data=batches(list(zip(rows,record["rows"],strict=True)),10,grade_chunk,"motif_ref")
    q.seal(HOME/"grade.json",dict(inputs=q.digest(HOME/"choices.json"),engine=d.ENGINE,rows=data))


def compare(x,y):
    gain=int((x&~y).sum())
    loss=int((~x&y).sum())
    return dict(gain=gain,loss=loss,p=float(binomtest(gain,gain+loss).pvalue) if gain+loss else 1.)


def summarize():
    record=decode()
    ref=read("grade.json")
    if (record!=read("choices.json") or ref["inputs"]!=q.digest(HOME/"choices.json")
            or ref["engine"]!=d.ENGINE):
        raise ValueError("unbound evaluation")
    rows=read("cases.json")["test"]
    costs=[]
    for r,c,g in zip(rows,record["rows"],ref["rows"],strict=True):
        if r["id"]!=g["id"] or set(g["scores"])!=set(c["picks"].values())|{r["line"][0]}:
            raise ValueError("incomplete grades")
        best=g["scores"][r["line"][0]]["cp"]
        costs.append({k:best-g["scores"][m]["cp"] for k,m in c["picks"].items()})
    result=dict(inputs=record["manifest"],trace=record["trace"],parity=record["parity"],
                grades=q.digest(HOME/"grade.json"),sections={})
    for family in (*NAMES,"all"):
        select=np.array([family=="all" or r["family"]==family for r in rows])
        by_arm={}
        matched={}
        for arm in ARMS:
            ranks=np.array([r["rank"][arm] for r in record["rows"]])[select]
            cp=np.array([c[arm] for c in costs])[select]
            matched[arm]=ranks==1
            by_arm[arm]=dict(correct=int((ranks==1).sum()),top3=int((ranks<=3).sum()),
                             severe=int((cp>=300).sum()),mean_gap=float(cp.mean()))
        comparisons={}
        for arm,refs in (("D",("original","M")),("E",("D","X"))):
            pair={k:compare(matched[arm],matched[k]) for k in refs}
            passed=all(x["gain"]>x["loss"] and x["p"]<.025 for x in pair.values())
            comparisons[arm]=dict(against=pair,passed=passed)
        result["sections"][family]=dict(n=int(select.sum()),arms=by_arm,comparisons=comparisons)
        print(family,[v["correct"] for v in by_arm.values()],comparisons,flush=True)
    q.seal(RESULT,result)


if __name__=="__main__":
    if "grade" in sys.argv[1:]:
        grade()
    summarize()
