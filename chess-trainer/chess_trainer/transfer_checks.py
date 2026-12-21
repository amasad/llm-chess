"""Mechanism diagnostic, not a candidate chosen for play.

Can a uniform bonus on moves giving check reproduce the improvement? Fix
the number of new checks to the observed increase *without* reading any
target label. Only positions with an eligible checking rival can switch.
Then apply the very same threshold to two existing ordinary-game panels.
"""
import json
import math
import sys

import numpy as np

from .transfer_cases import ROOT, HOME, read, dc, q, d, NAMES, start
from .transfer_match import previous
from .transfer_tactics import compare, RESULT
from . import balance_audit
from .sac_screen import evaluate

CONTROL=ROOT/"transfer_checks.json"


def rival(b,keep,scores):
    moves=sorted(b.legal_moves,key=lambda m:m.uci())
    if len(moves)!=len(scores):
        raise ValueError("not all moves scored")
    current=max(keep,key=scores.__getitem__)
    checking=[i for i in keep if b.gives_check(moves[i])]
    if not checking or current in checking:
        return moves[current].uci(),None,math.inf
    alt=max(checking,key=scores.__getitem__)
    return moves[current].uci(),moves[alt].uci(),float(scores[current]-scores[alt])


def threshold(gaps,n):
    ordered=sorted(gaps)
    if n<=0 or n>=len(gaps) or ordered[n-1]>=ordered[n] or not math.isfinite(ordered[n]):
        raise ValueError("no exact check-rate match")
    return .5*(ordered[n-1]+ordered[n])


def vectors(t,arm,rows):
    return previous.prev.vectors(t[arm],[r["job"] for r in rows])


def ordinary(bonus):
    # Get the fixed D policy, not the combined D+C, in both old studies.
    records=[]
    for prefix,name,key in (("","edit","games.json"),("b_","first","b_games.json")):
        t=balance_audit.trace("confirm") if prefix else previous.trace("heldout")
        pos=dc.read(key)["ordinary"]
        decisions=dc.read(prefix+"choices.json")["ordinary"]
        rows=dc.read(prefix+"ordinary.json")
        lp=vectors(t,name+"_ordinary",rows)
        for i,(r,c,x,s) in enumerate(zip(pos,decisions,rows,lp,strict=True)):
            b=d.board(r)
            u,v,gap=rival(b,x["keep"],s)
            if u!=c[name]:
                raise ValueError("wrong archived arm")
            if gap<bonus:
                records.append(dict(panel=prefix or "first",index=i,history=r["history"],
                                    original=u,check=v))
    return records


def regrade(items):
    out=[]
    with d.engine() as sf:
        for row in items:
            b=d.board(row)
            us=b.turn
            info={}
            for k in ("original","check"):
                b.push_uci(row[k])
                info[k]=evaluate(sf,b,us,40000)
                b.pop()
            out.append(dict(**row,scores=info,delta=info["check"]["cp"]-info["original"]["cp"]))
    return out


def control(collect):
    report=json.loads(RESULT.read_text())
    if (report["trace"]!=q.digest(HOME/"motifs.npz") or
            read("grade.json")["inputs"]!=q.digest(HOME/"choices.json")):
        raise ValueError("puzzle score mismatch")
    jobs=read("test.json")
    with np.load(HOME/"motifs.npz",allow_pickle=False) as f:
        score=vectors(f,"D",jobs)
    cases=read("cases.json")["test"]
    decisions=read("choices.json")["rows"]
    excess=0
    switching=[]
    for r,c,j,s in zip(cases,decisions,jobs,score,strict=True):
        b=start(r)
        u,v,gap=rival(b,j["keep"],s)
        if u!=c["picks"]["D"]:
            raise ValueError("wrong starting choice")
        excess+=int(b.gives_check(b.parse_uci(c["picks"]["E"])))-int(b.gives_check(b.parse_uci(u)))
        switching.append((u,v,gap))
    bonus=threshold([g for _,_,g in switching],excess)
    simple=[v if g<bonus else u for u,v,g in switching]
    changed=[i for i,(u,v,g) in enumerate(switching) if g<bonus]
    if len(changed)!=excess:
        raise ValueError("control moved a different number of checks")
    test=lambda k:np.array([c["picks"][k]==r["line"][0] for c,r in zip(decisions,cases,strict=True)])
    native,extension=test("D"),test("E")
    matched=np.array([m==r["line"][0] for m,r in zip(simple,cases,strict=True)])
    gain=extension&~native
    case_counts={}
    for name in (*NAMES,"all"):
        mask=np.array([name=="all" or r["family"]==name for r in cases])
        case_counts[name]=dict(n=int(mask.sum()),matched=int(matched[mask].sum()),
                               extension=int(extension[mask].sum()),D=int(native[mask].sum()),
                               identical_gains=int((gain&matched&mask).sum()))
    if collect:
        items=ordinary(bonus)
        records=regrade(items)
    else:
        records=json.loads(CONTROL.read_text())["ordinary"]
        if ordinary(bonus)!=[{k:v for k,v in r.items() if k not in ("scores","delta")} for r in records]:
            raise ValueError("different ordinary choices")
    out=dict(results=q.digest(RESULT),extra_checks=excess,bonus=bonus,counts=case_counts,
             extension_vs_simple=compare(extension,matched),ordinary=records,
             switches=[dict(i=i,uci=simple[i]) for i in changed])
    q.seal(CONTROL,out)
    print(case_counts,"extension vs simple",out["extension_vs_simple"])
    print("bonus",bonus,"checks",excess,"ordinary deltas",[r["delta"] for r in records])


if __name__=="__main__":
    control(sys.argv[1:]==["grade"])
