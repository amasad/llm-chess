"""Composition of saved matrix factors, with no new gradient measurements."""
import json
import sys
from pathlib import Path

import numpy as np
import torch

from direction_run import (jobs, validate, sha, save, SHA, load, SOURCES, ordinary,
                           paired, applied, weights, gather, permute)

MIXES={"C":(1,0),"2C":(2,0),"P":(0,1),"2P":(0,2),"half":(.5,.5),"both":(1,1)}


def compose(spec):
    if sha("fitted.npz")!=spec["fit"] or sha("lock.json")!=spec["lock"]:
        raise ValueError("wrong fitted edits")
    lock=json.loads(Path("lock.json").read_text())
    with np.load("fitted.npz",allow_pickle=False) as f:
        def axis(key):
            l,r=(torch.from_numpy(f[key+"_"+part]).cuda() for part in ("left","right"))
            return (l@r.mT)*lock["parent_norm"]
        return torch.from_numpy(f["delta"]).cuda(),.02*axis("contrast"),.075*axis("protected")


def best(results):
    orig=results["original"]
    def key(k):
        r=results[k]
        u=r["both"]-2*max(0,r["bad"]-orig["bad"])-max(0,orig["safe"]-r["safe"])
        return u,-r["bad"],r["safe"],-r["rel"]
    return max(MIXES,key=key)


@torch.no_grad()
def main(mode,stamp,locked=None):
    if sha("balance_inputs.json")!=stamp:
        raise ValueError("wrong input manifest")
    spec=json.loads(Path("balance_inputs.json").read_text())
    sources={k:sha(k) for k in (*SOURCES,"balance_run.py")}
    meta=dict(manifest=stamp,sources=sources,stage=mode,files=SHA,gpu=torch.cuda.get_device_name(),
              torch=str(torch.__version__))
    w=load()
    D,C,P=compose(spec)
    def delta(key):
        c,p=MIXES[key]
        return D+c*C+p*P
    data={}
    if mode=="fit":
        if Path("b_lock.json").exists():
            raise ValueError("selection already made")
        dev,safe=[jobs(spec,k) for k in ("b_dev","b_safe_dev")]
        norm=gather(weights(w)).norm()
        results={}
        for k in ["original","first",*MIXES]:
            update=None if k=="original" else D if k=="first" else delta(k)
            results[k]=validate(w,update,norm,dev,safe,k,data)
            # validate also prints the first study's metric for comparison.
            r=results[k]
            r["direction_utility"]=r.pop("utility")
            orig=results["original"]
            r["utility"]=r["both"]-2*max(0,r["bad"]-orig["bad"])-max(0,orig["safe"]-r["safe"])
        winner=best(results)
        z=delta(winner)
        data.update(delta=z.cpu().numpy(),sham=permute(z).cpu().numpy())
        save("b_fitted",data,meta)
        with open("b_lock.json","x") as f:
            json.dump(dict(manifest=stamp,choice=winner,results=results,fitted=sha("b_fitted.npz")),f)
        print("locked",winner,flush=True)
    elif mode=="confirm":
        if sha("b_lock.json")!=locked:
            raise ValueError("selection mismatch")
        choice=json.loads(Path("b_lock.json").read_text())
        if choice["manifest"]!=stamp or choice["fitted"]!=sha("b_fitted.npz"):
            raise ValueError("device study changed")
        with np.load("b_fitted.npz",allow_pickle=False) as f:
            assert json.loads(str(f["lineage"]))["sources"]==sources
            z=torch.from_numpy(f["delta"]).cuda()
            sham=torch.from_numpy(f["sham"]).cuda()
            assert torch.equal(sham,permute(z)) and torch.equal(z,delta(best(choice["results"])))
        meta["lock"]=locked
        data["check"]=ordinary(w,jobs(spec,"check"))
        safe=jobs(spec,"b_safe_test")
        panels={k:[r["job"] for r in jobs(spec,"b_"+k)] for k in ("test","ordinary")}
        for name,change in (("original",None),("first",D),("edit",z),("sham",sham)):
            with applied(w,change):
                data[name+"_safe"]=paired(w,safe,check=name=="original")["lp"]
                for k,v in panels.items():
                    data[name+"_"+k]=ordinary(w,v)
            print("confirmed",name,flush=True)
        save("b_heldout",data,meta)
    else:
        raise ValueError(mode)


if __name__=="__main__":
    main(*sys.argv[1:])
