"""Reconstruct policy choices from sealed scores; no paid calls.

Verify the direction chosen on development data *without* trusting the
GPU's summary. Keep reference measurements separate from aggregation.
"""
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import sys

import numpy as np

from . import direction_cases as cases, direction_data as data
from . import repair_evidence as prev, qwen_edit_archive as archive
from .direction_data import WORK,ROOT,PACK,read,q,old,d,board,evaluate
from .sac_audit import force
from .sac_results import margins,success

ARMS=("original","safety","edit","sham")
LOCK=ROOT/"direction_lock.json"
RECEIPT=ROOT/"direction_archive.json"
TRACES=("direction_model","direction_run","sac_model","repair_model","qwen_edit_model","qwen_edit_trace")


def inputs():
    q.validate_inputs()
    doc=json.loads(PACK.read_text())
    if doc["plan"]!=q.digest(data.PLAN) or doc["engine"]!=d.ENGINE:
        raise ValueError("protocol or referee changed")
    for name,h in doc["scripts"].items():
        if q.digest(Path(__file__).parent/name)!=h:
            raise ValueError("changed input script "+name)
    for name,h in doc["reference"].items():
        if q.digest(WORK/name)!=h:
            raise ValueError("wrong case file "+name)
    for name,h in doc["inputs"].items():
        if q.digest(WORK/(name+".json"))!=h:
            raise ValueError("wrong tensor set "+name)
    packs={**read("games.json"),**read("tactics.json")}
    if doc["counts"]!={k:len(v) for k,v in packs.items()}:
        raise ValueError("incomplete study")
    data.check_split(packs)
    return packs


def trace(name):
    with np.load(WORK/(name+".npz"),allow_pickle=False) as f:
        meta=json.loads(str(f["lineage"]))
        expected={k+".py":q.digest(q.GPU/(k+".py")) for k in TRACES}
        if (meta["manifest"]!=q.digest(PACK) or meta["sources"]!=expected or
                meta["stage"]!=("fit" if name=="fitted" else "confirm")):
            raise ValueError("trace identity mismatch")
        if name=="heldout" and meta["lock"]!=q.digest(WORK/"lock.json"):
            raise ValueError("not the frozen fit")
        arrays={k:f[k] for k in f.files if k!="lineage"}
    if not all(np.isfinite(v).all() for v in arrays.values()):
        raise ValueError("nonfinite trace")
    return arrays


def picks(lp,rows):
    scores=prev.vectors(lp,[r["job"] for r in rows])
    return [max(r["keep"],key=v.__getitem__) for r,v in zip(rows,scores,strict=True)]


def verify_fit():
    lock=read("lock.json")
    if (lock!=json.loads(LOCK.read_text()) or lock["manifest"]!=q.digest(PACK)
            or lock["fitted"]!=q.digest(WORK/"fitted.npz")):
        raise ValueError("wrong fit")
    fit=trace("fitted")
    rows=read("dev.json")
    axes={label:fit[label+"_left"]@fit[label+"_right"].transpose(0,2,1)
          for label in ("contrast","protected","legal","residual")}
    results=lock["results"]
    names=["original"]+[k+str(j) for k in axes for j in range(2 if k=="residual" else 3)]
    if list(results)!=names:
        raise ValueError("unexpected candidate list")
    def delta(name):
        step=axes[name[:-1]]*(.02,.075,.20)[int(name[-1])]
        return step+delta(lock["first"]) if name.startswith("residual") else step
    def rank(name):
        r=results[name]
        return r["utility"],r["both"],-r["rel"]
    if lock["first"]!=max(names[1:10],key=rank) or lock["choice"]!=max(names[1:],key=rank):
        raise ValueError("incorrect selection")
    for name,r in results.items():
        p=picks(fit[name+"_legal"],rows)
        chosen=np.array([x==y["pair"][0] for x,y in zip(p,rows,strict=True)]).reshape(-1,2)
        g,b=map(int,chosen.sum(0))
        both=int((chosen[:,0]&~chosen[:,1]).sum())
        quiet=success(margins(fit[name+"_safe"])).sum()
        if (g,b,both,quiet,g-1.5*b+.5*quiet)!=(r["good"],r["bad"],r["both"],r["safe"],r["utility"]):
            raise ValueError("validation replay disagrees: "+name)
        size=np.linalg.norm(delta(name)) if name!="original" else 0.
        if abs(size-r["rel"])>1e-5:
            raise ValueError("invalid edit radius")
    estimate=lock["parent_norm"]*delta(lock["choice"])
    if np.linalg.norm(estimate-fit["delta"])>1e-4*np.linalg.norm(estimate):
        raise ValueError("winner not reconstructed from factors")
    for a,b in zip(fit["delta"],fit["sham"],strict=True):
        if not np.array_equal(np.sort(a,axis=1),np.sort(b,axis=1)):
            raise ValueError("sham is not matched")
    return lock


def collect():
    packs=inputs()
    winner=verify_fit()
    held=trace("heldout")
    tok=d.tokenizer()
    decisions=dict(lock=q.digest(LOCK),scores=q.digest(WORK/"heldout.npz"),
                   parity=prev.parity(held),winner=winner["choice"])
    for name in ("test","ordinary"):
        rows=read(name+".json")
        picked={k:picks(held[k+"_"+name],rows) for k in ARMS}
        rendered=[]
        for r in packs[name]:
            for b in data.rows(name,r):
                idx=len(rendered)
                if data.legal(tok,b,r if name=="test" else None)!=rows[idx]:
                    raise ValueError("prompt, moves or guard changed")
                ordered=sorted(m.uci() for m in b.legal_moves)
                rendered.append({k:ordered[v[idx]] for k,v in picked.items()})
        if len(rendered)!=len(rows):
            raise ValueError("wrong number of positions")
        decisions[name]=rendered
    q.seal(WORK/"choices.json",decisions)
    print("verified",decisions["winner"],decisions["parity"],flush=True)


def judge_batch(tasks):
    results=[]
    with d.engine() as sf:
        for name,i,b,pick in tasks:
            us=b.turn
            proof={}
            scores={}
            for u in sorted(set(pick.values())):
                if name=="test" and i%2==0:
                    proof[u]=force(b,u)
                    if proof[u]:
                        continue
                b.push_uci(u)
                scores[u]=evaluate(sf,b,us,40000)
                b.pop()
            results.append(dict(section=name,index=i,scores=scores,proof=proof))
    return results


def judge():
    packs=inputs()
    picks=read("choices.json")
    if picks["scores"]!=q.digest(WORK/"heldout.npz") or picks["lock"]!=q.digest(LOCK):
        raise ValueError("stale policy choices")
    jobs=[]
    for name in ("test","ordinary"):
        positions=(b for r in packs[name] for b in data.rows(name,r))
        for i,(b,p) in enumerate(zip(positions,picks[name],strict=True)):
            jobs.append((name,i,b,p))
    ref=cases.batches(jobs,12,judge_batch,"referee")
    q.seal(WORK/"graded.json",dict(rows=ref,engine=d.ENGINE,choices=q.digest(WORK/"choices.json")))


def mirror(mode):
    doc=json.loads(PACK.read_text())
    names=["extra.zst","lock.json","fitted.npz","heldout.npz","choices.json","graded.json",
           *doc["reference"],*(k+".json" for k in doc["inputs"])]
    keys=["direction/"+k for k in names]
    WORK.mkdir(parents=True,exist_ok=True)
    refs=json.loads(RECEIPT.read_text()) if mode=="pull" else {}
    with ThreadPoolExecutor(3) as t:
        results=list(t.map(lambda k:archive.transfer(mode,k,refs),keys))
    if q.digest(WORK/"extra.zst")!=doc["source"]:
        raise ValueError("wrong puzzle continuation")
    q.seal(RECEIPT,dict(zip(keys,results,strict=True)))


if __name__=="__main__":
    for mode in sys.argv[1:]:
        if mode in ("pull","save"):
            mirror(mode)
        else:
            {"collect":collect,"judge":judge,"verify":verify_fit}[mode]()
