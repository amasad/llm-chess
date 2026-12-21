"""Check what transfers to new source games vs unrelated coordinate motifs.

The first test suggested a dependence on literal line overlap. Before
opening the second test, split on the 512 gradient examples only. As a
separate diagnostic group a back-rank pattern by the file, not the whole
move sequence. This is not a new selection rule or promotion test.
"""
from collections import Counter
import json

import numpy as np

from . import balance_audit as b
from .direction_results import signature, policy, RESULT, ROOT, WORK, q, read

LINES=ROOT/"direction_lines.json"


def central(row):
    offer,_,mate=signature(row)
    return offer[2:] in {"e8","d8","e1","d1"} and mate[2:]==offer[2:]


def panel(rows,picks,arm):
    one=np.array([p[arm]==r["offer"] for p,r in zip(picks[::2],rows,strict=True)])
    two=np.array([p[arm]==r["offer"] for p,r in zip(picks[1::2],rows,strict=True)])
    return {"good":one,"bad":two,"both":one&~two}


def probe(rows,picks,arms,fit):
    overlap=np.array([signature(r) in fit for r in rows])
    center=np.array([central(r) for r in rows])
    data={k:panel(rows,picks,k) for k in arms}
    results={}
    for label,mask in (("seen",overlap),("new",~overlap),("central",center),
                       ("elsewhere",~center),("new_central",~overlap&center),
                       ("seen_elsewhere",overlap&~center)):
        if not mask.any():
            continue
        counts={k:{s:int(x[mask].sum()) for s,x in col.items()} for k,col in data.items()}
        changes={k:policy(col["both"][mask],data["original"]["both"][mask])
                 for k,col in data.items() if k!="original"}
        results[label]=dict(n=int(mask.sum()),counts=counts,effects=changes)
    return results


def analyze():
    fit=Counter(map(signature,read("tactics.json")["fit"]))
    results={}
    for label,prefix,path,arms in (("direction","",RESULT,("original","edit","sham")),
            ("balance","b_",b.RESULT,b.ARMS)):
        graded=read(prefix+"graded.json")
        if (graded["choices"]!=q.digest(WORK/(prefix+"choices.json")) or
                q.digest(WORK/(prefix+"graded.json"))!=json.loads(path.read_text())["graded"]):
            raise ValueError("policy evidence changed")
        result=probe(read(prefix+"tactics.json")["test"],read(prefix+"choices.json")["test"],arms,fit)
        results[label]=dict(results=q.digest(path),sections=result)
        for k,v in result.items():
            print(label,k,v["n"],{name:x["both"] for name,x in v["counts"].items()})
    q.seal(LINES,results)


if __name__=="__main__":
    analyze()
