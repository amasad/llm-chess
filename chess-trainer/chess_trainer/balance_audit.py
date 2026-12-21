"""Second study: validate a composition, reconstruct decisions and grade it."""
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import sys

import numpy as np

from . import balance_cases as b, direction_audit as a
from .balance_cases import WORK,ROOT,SPEC,PLAN,dc,dd,read,d,q
from .direction_results import margins, success

LOCK=ROOT/"balance_lock.json"
RESULT=ROOT/"balance_results.json"
ARCHIVE=ROOT/"balance_archive.json"
ARMS=("original","first","edit","sham")
RECIPES={"C":(1,0),"2C":(2,0),"P":(0,1),"2P":(0,2),"half":(.5,.5),"both":(1,1)}


def inputs():
    q.validate_inputs()
    spec=json.loads(SPEC.read_text())
    if (spec["parent"]!=q.digest(dd.PACK) or spec["plan"]!=q.digest(PLAN)
            or spec["program"]!=q.digest(Path(b.__file__)) or spec["fit"]!=q.digest(WORK/"fitted.npz")
            or spec["lock"]!=q.digest(WORK/"lock.json")):
        raise ValueError("composition inputs changed")
    for k,h in {**spec["cases"],**spec["inputs"]}.items():
        if q.digest(WORK/(k+".json"))!=h:
            raise ValueError("changed cases "+k)
    packs={**read("b_tactics.json"),**read("b_games.json")}
    dd.check_split(packs)
    first={**read("tactics.json"),**read("games.json")}
    prior_ids={r.get("i",r.get("game")) for records in first.values() for r in records}
    if any(r.get("i",r.get("game")) in prior_ids for rows in packs.values() for r in rows):
        raise ValueError("reused first-study game")
    if read("b_roots.json")["engine"]!=d.ENGINE or spec["counts"]!={k:len(v) for k,v in packs.items()}:
        raise ValueError("engine or panel size changed")
    return packs


def trace(stage):
    path=WORK/("b_fitted.npz" if stage=="fit" else "b_heldout.npz")
    with np.load(path,allow_pickle=False) as f:
        meta=json.loads(str(f["lineage"]))
        if (meta["manifest"]!=q.digest(SPEC) or meta["stage"]!=stage or
                meta["sources"]!={k+".py":q.digest(q.GPU/(k+".py")) for k in (*a.TRACES,"balance_run")}):
            raise ValueError("balance trace mismatch")
        if stage=="confirm" and meta["lock"]!=q.digest(WORK/"b_lock.json"):
            raise ValueError("not the selected composition")
        tr={k:f[k] for k in f.files if k!="lineage"}
    if not all(np.isfinite(v).all() for v in tr.values()):
        raise ValueError("nonfinite score")
    return tr


def verify():
    inputs()
    locked=read("b_lock.json")
    if (locked!=json.loads(LOCK.read_text()) or locked["manifest"]!=q.digest(SPEC)
            or locked["fitted"]!=q.digest(WORK/"b_fitted.npz")):
        raise ValueError("composition selection mismatch")
    t=trace("fit")
    dev=read("b_dev.json")
    results=locked["results"]
    for name in ("original","first",*RECIPES):
        selected=a.picks(t[name+"_legal"],dev)
        z=np.array([m==row["pair"][0] for m,row in zip(selected,dev,strict=True)]).reshape(-1,2)
        g,l=z.sum(0)
        both=(z[:,0]&~z[:,1]).sum()
        safety=success(margins(t[name+"_safe"])).sum()
        r=results[name]
        if (g,l,both,safety)!=(r["good"],r["bad"],r["both"],r["safe"]):
            raise ValueError("wrong selection counts")
        if r["utility"]!=rank(r,results["original"])[0]:
            raise ValueError("wrong selection utility")
    name=max(RECIPES,key=lambda k:rank(results[k],results["original"]))
    if name!=locked["choice"]:
        raise ValueError("selected candidate does not win")
    first=a.trace("fitted")
    delta=first["delta"].copy()
    norm=read("lock.json")["parent_norm"]
    for key,amp,radius in zip(("contrast","protected"),RECIPES[name],(.02,.075),strict=True):
        delta+=(first[key+"_left"]@first[key+"_right"].transpose(0,2,1))*(norm*amp*radius)
    if np.linalg.norm(delta-t["delta"])>1e-4*np.linalg.norm(delta):
        raise ValueError("cannot reproduce the composition")
    if not np.array_equal(np.sort(t["delta"],axis=-1),np.sort(t["sham"],axis=-1)):
        raise ValueError("different control magnitudes")
    print("reconstructed",name,flush=True)
    return name


def rank(r,ref):
    u=r["both"]-2*max(0,r["bad"]-ref["bad"])-max(0,ref["safe"]-r["safe"])
    return u,-r["bad"],r["safe"],-r["rel"]


def collect():
    packs=inputs()
    t=trace("confirm")
    tok=d.tokenizer()
    out=dict(trace=q.digest(WORK/"b_heldout.npz"),choice=verify(),parity=a.prev.parity(t))
    for name in ("test","ordinary"):
        rows=read("b_"+name+".json")
        selected={k:a.picks(t[k+"_"+name],rows) for k in ARMS}
        decisions=[]
        for row in packs[name]:
            for pos in dd.rows(name,row):
                i=len(decisions)
                if dd.legal(tok,pos,row if name=="test" else None)!=rows[i]:
                    raise ValueError("wrong move list")
                moves=sorted(m.uci() for m in pos.legal_moves)
                decisions.append({k:moves[v[i]] for k,v in selected.items()})
        if len(decisions)!=len(rows):
            raise ValueError("missing game")
        out[name]=decisions
    q.seal(WORK/"b_choices.json",out)
    print("verified",out["parity"])


def judge():
    picks=read("b_choices.json")
    if picks["trace"]!=q.digest(WORK/"b_heldout.npz") or picks["choice"]!=read("b_lock.json")["choice"]:
        raise ValueError("stale decisions")
    packs=inputs()
    jobs=[]
    for name in ("test","ordinary"):
        positions=(pos for row in packs[name] for pos in dd.rows(name,row))
        for i,(pos,p) in enumerate(zip(positions,picks[name],strict=True)):
            jobs.append((name,i,pos,p))
    records=dc.batches(jobs,14,a.judge_batch,"balance_ref")
    q.seal(WORK/"b_graded.json",dict(choices=q.digest(WORK/"b_choices.json"),rows=records,engine=d.ENGINE))


def mirror(mode):
    doc=json.loads(SPEC.read_text())
    names=["more.zst","b_lock.json","b_fitted.npz","b_heldout.npz","b_choices.json","b_graded.json",
           *(k+".json" for k in doc["cases"]),*(k+".json" for k in doc["inputs"] if k!="check")]
    keys=["direction/"+k for k in names]
    refs=json.loads(ARCHIVE.read_text()) if mode=="pull" else {}
    with ThreadPoolExecutor(3) as t:
        results=list(t.map(lambda k:a.archive.transfer(mode,k,refs),keys))
    if q.digest(WORK/"more.zst")!=doc["source"]:
        raise ValueError("wrong raw source")
    q.seal(ARCHIVE,dict(zip(keys,results,strict=True)))


if __name__=="__main__":
    for arg in sys.argv[1:]:
        if arg in ("save","pull"):
            mirror(arg)
        else:
            {"verify":verify,"collect":collect,"judge":judge}[arg]()
