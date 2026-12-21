"""Verify input lineage and collect the real policy choices on all boards."""
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import sys

import chess
import numpy as np

from . import sac_data as data, qwen_edit_archive as archive, repair_evidence as prev
from .sac_pairs import WORK,ROOT,d,q,s,mates,RunStatus
from .sac_screen import board,evaluate

ARMS=("original","safety","combined","control")
CHOICES=WORK/"decisions.json"
EVAL=WORK/"judged.json"
ARCHIVE=ROOT/"sac_archive.json"


def read_json(path):
    return json.loads(path.read_text())


def panels():
    q.validate_inputs()
    doc=read_json(data.PACK)
    if (doc["panels"]!=q.digest(WORK/"panels.json") or doc["protocol"]!=q.digest(data.PLAN)
            or doc["engine"]!=d.ENGINE):
        raise ValueError("different protocol")
    for name,digest in doc["code"].items():
        if q.digest(Path(__file__).parent/name)!=digest:
            raise ValueError("changed generator "+name)
    for name,digest in doc["inputs"].items():
        if q.digest(WORK/(name+".json"))!=digest:
            raise ValueError("changed input "+name)
    rows=read_json(WORK/"panels.json")
    if doc["counts"]!={k:len(v) for k,v in rows.items()}:
        raise ValueError("invalid count")
    ids=[r["game"] for k in ("fit","dev","test") for r in rows[k]]
    if len(ids)!=len(set(ids)):
        raise ValueError("puzzle game repeated")
    return rows


def trace(name):
    with np.load(WORK/(name+".npz"),allow_pickle=False) as z:
        info=json.loads(str(z["lineage"]))
        required={"sac_run.py","sac_model.py","repair_model.py","qwen_edit_model.py",
                  "qwen_edit_trace.py","repair_selectivity.py","repair_run.py","beyond_base.py"}
        if (info["inputs"]!=q.digest(data.PACK) or info["stage"]!=name or
                set(info["sources"])!=required or
                any(q.digest(q.GPU/f)!=v for f,v in info["sources"].items())):
            raise ValueError("trace mismatch "+name)
        if name!="localize" and info["selection"]!=q.digest(WORK/"locked.json"):
            raise ValueError("selection mismatch")
        arr={k:z[k] for k in z.files if k!="lineage"}
    if not all(np.isfinite(v).all() for v in arr.values()):
        raise ValueError("nonfinite scores")
    return arr


def root(packs,section,index):
    if section=="ordinary":
        return d.board(packs[section][index])
    return board(packs["test"][index//2],index%2==0)


def collect():
    groups=panels()
    tr=trace("play")
    if q.digest(WORK/"check.json")!=q.digest(prev.WORK/"check.json"):
        raise ValueError("parity pack changed")
    result=dict(trace=q.digest(WORK/"play.npz"),parity=prev.parity(tr),panels=q.digest(data.PACK))
    print(result["parity"],flush=True)
    tok=d.tokenizer()
    for name in ("ordinary","legal"):
        jobs=read_json(WORK/(name+".json"))
        values={k:prev.vectors(tr[k+"_"+name],jobs) for k in ARMS}
        records=[]
        for i,job in enumerate(jobs):
            b=root(groups,name,i)
            if d.jobs(tok,b)!=job:
                raise ValueError("legal token or history mismatch")
            legal=sorted(m.uci() for m in b.legal_moves)
            allowed=s.allowed(b)
            picks={}
            for arm,x in values.items():
                scores=dict(zip(legal,x[i],strict=True))
                picks[arm]=prev.best(allowed,scores)
            records.append(picks)
        result[name]=records
    q.seal(CHOICES,result)


def force(b,u):
    """Any winning continuation, not just the puzzle author's first move."""
    z=b.copy(stack=False)
    z.push_uci(u)
    if z.is_checkmate():
        return {"immediate":u}
    replies=list(z.legal_moves)
    if not replies:
        return {}
    proof={}
    for reply in replies:
        z.push(reply)
        finish=mates(z)
        if not finish:
            return {}
        proof[reply.uci()]=finish
        z.pop()
    return proof


def roots():
    """Freeze the reference value before learning which moves got picked."""
    groups=panels()
    rows=groups["ordinary"]
    rs=RunStatus("qwen_sac_roots",kind="eval",total_steps=len(rows))
    def batch(part):
        with d.engine() as sf:
            values=[]
            for row in part:
                b=d.board(row)
                values.append(evaluate(sf,b,b.turn,40000))
        return values
    try:
        values=[]
        with ThreadPoolExecutor(7) as t:
            for part in t.map(batch,[rows[i:i+16] for i in range(0,len(rows),16)]):
                values.extend(part)
                rs.update(step=len(values),phase="ordinary roots")
        q.seal(WORK/"roots.json",dict(values=values,panels=q.digest(data.PACK),engine=d.ENGINE))
        rs.finish(note="ordinary game roots at 40k nodes")
    except BaseException as exc:
        rs.fail(str(exc))
        raise


def part(jobs):
    with d.engine() as sf:
        for b,r in jobs:
            color=b.turn
            if r["name"]=="legal" and r["i"]%2==0:
                r["proofs"]={u:force(b,u) for u in r["moves"]}
                continue
            r["scores"]={}
            for u in r["moves"]:
                b.push_uci(u)
                r["scores"][u]=evaluate(sf,b,color,40000)
                b.pop()
    return len(jobs)


def judge():
    groups=panels()
    roots=read_json(WORK/"roots.json")
    if roots["panels"]!=q.digest(data.PACK) or roots["engine"]!=d.ENGINE:
        raise ValueError("root evaluations mismatch")
    out=read_json(CHOICES)
    if out["trace"]!=q.digest(WORK/"play.npz") or out["panels"]!=q.digest(data.PACK):
        raise ValueError("choices stale")
    jobs=[]
    for name in ("legal","ordinary"):
        for i,r in enumerate(out[name]):
            b=root(groups,name,i)
            record=dict(name=name,i=i,moves=sorted(set(r.values())))
            if name=="ordinary":
                record["root"]=roots["values"][i]
            jobs.append((b,record))
    rs=RunStatus("qwen_sac_referee",kind="eval",total_steps=len(jobs))
    try:
        at=0
        with ThreadPoolExecutor(7) as pool:
            for n in pool.map(part,[jobs[i:i+12] for i in range(0,len(jobs),12)]):
                at+=n
                rs.update(step=at,phase="cold legal replay")
        q.seal(EVAL,dict(choices=q.digest(CHOICES),engine=d.ENGINE,
                         roots=q.digest(WORK/"roots.json"),rows=[r for b,r in jobs]))
        rs.finish(note="mate proofs and all unique choices scored")
    except BaseException as exc:
        rs.fail(str(exc))
        raise


def mirror(mode):
    if mode not in ("save","pull"):
        raise ValueError("unknown mode")
    items=["puzzles.zst","panels.json","locked.json","localize.npz","tactics.npz","play.npz",
           "decisions.json","judged.json","roots.json","pool.json","screen.json","field.json"]
    items+=[k+".json" for k in read_json(data.PACK)["inputs"]]
    names=["sac/"+n for n in items]
    refs=read_json(ARCHIVE) if mode=="pull" else {}
    WORK.mkdir(parents=True,exist_ok=True)
    with ThreadPoolExecutor(3) as t:
        saved=list(t.map(lambda k:archive.transfer(mode,k,refs),names))
    spec=read_json(data.PACK)
    for name,key in (("puzzles.zst","source"),("pool.json","pool"),("screen.json","screen")):
        if q.digest(WORK/name)!=spec[key]:
            raise ValueError("wrong archived "+key)
    q.seal(ARCHIVE,dict(zip(names,saved,strict=True)))


if __name__=="__main__":
    for arg in sys.argv[1:]:
        if arg=="roots":
            roots()
        elif arg=="collect":
            collect()
        elif arg=="judge":
            judge()
        else:
            mirror(arg)
