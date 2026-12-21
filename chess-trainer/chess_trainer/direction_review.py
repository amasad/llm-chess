"""Post-hoc diagnostics, separate from the primary gate.

Is the change discriminating or is the model just playing more checks?
Compare the offered move to its strongest legal rival on *each* board.
Also examine ordinary play and check what happens after the newly
missed or newly found forced finishes. No model call or reselection.
"""
import json
import sys

import numpy as np

from . import direction_audit as a
from .direction_cases import ROOT, WORK, read, board, q, d
from .direction_results import RESULT, ARMS
from .sac_screen import evaluate

REVIEW=ROOT/"direction_review.json"


def rival(lp,rows):
    scores=a.prev.vectors(lp,[x["job"] for x in rows])
    result=[]
    for row,x in zip(rows,scores,strict=True):
        target=row["pair"][0]
        other=max((i for i in row["keep"] if i!=target),key=x.__getitem__)
        result.append(x[target]-x[other])
    return np.asarray(result).reshape(-1,2)


def signal(t,rows=None,arms=ARMS):
    if rows is None:
        rows=read("test.json")
    base=rival(t["original_test"],rows)
    rng=np.random.default_rng(3371)
    ids=rng.integers(len(base),size=(4000,len(base)))
    answer={}
    for arm in arms:
        v=rival(t[arm+"_test"],rows)-base
        diff=v[:,0]-v[:,1]
        answer[arm]=dict(winning_shift=float(v[:,0].mean()),losing_shift=float(v[:,1].mean()),
                         increased_separation=int((diff>0).sum()),difference=float(diff.mean()),
                         ci=np.percentile(diff[ids].mean(1),[2.5,97.5]).tolist())
    return answer


def analyze_chunk(chunk):
    out=[]
    with d.engine() as sf:
        for i,r,pick,arm in chunk:
            b=board(r,True)
            us=b.turn
            b.push_uci(pick)
            out.append(dict(index=i,arm=arm,move=pick,value=evaluate(sf,b,us,500000)))
    return out


def review_composition():
    """When an arm switches into or out of an offer, inspect its alternative.

    In particular, declining a bad sacrifice by playing another losing move
    isn't a repair. Search both played choices on the nonmating boards.
    This is a check on the labels, not a way to revise the original gates.
    """
    from . import balance_audit as second
    record=json.loads(second.RESULT.read_text())
    if (record["graded"]!=q.digest(WORK/"b_graded.json") or
            read("b_graded.json")["choices"]!=q.digest(WORK/"b_choices.json")):
        raise ValueError("unbound substitution evidence")
    picks=read("b_choices.json")["test"]
    rows=read("b_tactics.json")["test"]
    jobs=[]
    for kind,arm in (("found","original"),("missed","edit")):
        for i in record["switches"][kind]["indices"]:
            jobs.append((i,rows[i],picks[2*i][arm],arm))
    switched=[]
    for i,row in enumerate(rows):
        p=picks[2*i+1]
        if (p["original"]==row["offer"])!=(p["edit"]==row["offer"]):
            switched.append((i,row,p))
    records=a.cases.batches(jobs,3,analyze_chunk,"balance_deep") if jobs else []
    traps=a.cases.batches(switched,2,trap_chunk,"balance_traps") if switched else []
    out=dict(results=q.digest(second.RESULT),replacements=records,traps=traps)
    for kind,arm in (("found","original"),("missed","edit")):
        scores=[v["value"]["cp"] for v in records if v["arm"]==arm]
        out[kind]=dict(n=len(scores),below100=sum(x<100 for x in scores),
                       behind300=sum(x<=-300 for x in scores),ahead300=sum(x>=300 for x in scores))
    # D was frozen before either test. Audit its new wins independently,
    # reusing the same Stockfish result when the alternatives are identical.
    previous={r["index"]:r for r in records if r["arm"]=="original"}
    additional=[]
    found=[]
    for i,row in enumerate(rows):
        p=picks[2*i]
        if p["first"]==row["offer"] and p["original"]!=row["offer"]:
            found.append(i)
            if i not in previous:
                additional.append((i,row,p["original"],"original"))
    if additional:
        previous.update({r["index"]:r for r in
                         a.cases.batches(additional,2,analyze_chunk,"replication_deep")})
    out["first_found"]=[previous[i] for i in found]
    q.seal(ROOT/"balance_review.json",out)
    print(out["found"],out["missed"],[(r["index"],r["gain"]) for r in traps])


def trap_chunk(chunk):
    out=[]
    with d.engine() as sf:
        for i,row,p in chunk:
            entry=dict(index=i,offered_by="edit" if p["edit"]==row["offer"] else "original")
            for arm in ("edit","original"):
                b=board(row,False)
                us=b.turn
                b.push_uci(p[arm])
                entry[arm]=evaluate(sf,b,us,500000)
            entry["gain"]=entry["edit"]["cp"]-entry["original"]["cp"]
            out.append(entry)
    return out


def review():
    report=json.loads(RESULT.read_text())
    if (report["graded"]!=q.digest(WORK/"graded.json") or report["trace"]!=q.digest(WORK/"heldout.npz")
            or read("graded.json")["choices"]!=q.digest(WORK/"choices.json")):
        raise ValueError("wrong original evaluation")
    picks=read("choices.json")
    packs=a.inputs()
    answer=dict(results=q.digest(RESULT),signal=signal(a.trace("heldout")))
    # These counts examine all positions; the denominator does not depend
    # on how often the arm happened to expose a piece.
    ordinary=list(map(d.board,packs["ordinary"]))
    answer["ordinary"]={}
    for arm in ARMS:
        moves=[b.parse_uci(p[arm]) for b,p in zip(ordinary,picks["ordinary"],strict=True)]
        answer["ordinary"][arm]=dict(
            checks=sum(b.gives_check(m) for b,m in zip(ordinary,moves)),
            captures=sum(b.is_capture(m) for b,m in zip(ordinary,moves)),
            exposures=sum(bool(a.old.s.capture(b,m)) for b,m in zip(ordinary,moves)))
    jobs=[]
    for k,arm in (("found","original"),("missed","edit")):
        for i in report["switches"][k]["indices"]:
            jobs.append((i,packs["test"][i],picks["test"][2*i][arm],arm))
    answer["replacements"]=a.cases.batches(jobs,3,analyze_chunk,"deep") if jobs else []
    for label,arm in (("found","original"),("missed","edit")):
        values=[r["value"]["cp"] for r in answer["replacements"] if r["arm"]==arm]
        answer[label]=dict(n=len(values),below100=sum(x<100 for x in values),
                           behind300=sum(x<=-300 for x in values),ahead300=sum(x>=300 for x in values))
    q.seal(REVIEW,answer)
    print({k:v for k,v in answer.items() if k!="replacements"})


if __name__=="__main__":
    review_composition() if sys.argv[1:]==["balance"] else review()
