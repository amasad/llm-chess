"""Two isolated entrypoints: fit and seal, then replay on unseen inputs."""
from pathlib import Path
import json
import sys

import numpy as np
import torch

from qwen_edit_model import load,sha,SHA
from qwen_edit_trace import save
from repair_model import ordinary
from sac_model import paired
from direction_model import HEADS,applied,covariance,directions,gather,weights,permute

SOURCES=("qwen_edit_model.py","qwen_edit_trace.py","repair_model.py",
         "sac_model.py","direction_model.py","direction_run.py")
RADII=(.02,.075,.20)


def jobs(spec,k):
    file=Path(k+".json")
    if sha(file)!=spec["inputs"][k]:
        raise ValueError("wrong data: "+k)
    return json.loads(file.read_text())


def choose(scores,rows):
    picks=[]
    i=0
    for r in rows:
        vals=[]
        for c in r["job"][1]:
            vals.append(float(scores[i:i+len(c)].sum(dtype="f8")))
            i+=len(c)
        picks.append(max(r["keep"],key=vals.__getitem__)==r["pair"][0])
    assert i==len(scores)
    return np.array(picks).reshape(-1,2)


@torch.no_grad()
def validate(w,delta,norm,dev,safe_dev,name,data):
    with applied(w,delta):
        lp=ordinary(w,[v["job"] for v in dev])
        quiet=paired(w,safe_dev)["lp"]
    data[name+"_legal"]=lp
    data[name+"_safe"]=quiet
    x=choose(lp,dev)
    margins=(quiet[:,0].astype("f8")-quiet[:,1]).sum(1).reshape(-1,2)*[1,-1]
    correct=(margins>0)+.5*(margins==0)
    good,bad=map(int,x.sum(0))
    safe=float(correct.prod(1).sum())
    both=int((x[:,0]&~x[:,1]).sum())
    rel=float(delta.norm()/norm) if delta is not None else 0.
    result=dict(good=good,bad=bad,both=both,safe=safe,rel=rel,
                utility=good-1.5*bad+.5*safe)
    print(name,result,flush=True)
    return result


def select(results):
    def key(k):
        r=results[k]
        return (r["utility"],r["both"],-r["rel"])
    return max((k for k in results if k!="original"),key=key)


def fit(w,spec,meta):
    if Path("lock.json").exists():
        raise ValueError("don't reselect")
    fit,safe_fit,dev,safe_dev=[jobs(spec,k) for k in ("fit","safe_fit","dev","safe_dev")]
    cov=covariance(w,jobs(spec,"anchor"))
    norm=gather(weights(w)).norm()
    data={"moment":cov.cpu().numpy()}
    results={"original":validate(w,None,norm,dev,safe_dev,"original",data)}
    axes=directions(w,fit,safe_fit,cov)
    trials={}
    for label,step in axes.items():
        for i,r in enumerate(RADII):
            name=label+str(i)
            trials[name]=step*(r*norm)
            results[name]=validate(w,trials[name],norm,dev,safe_dev,name,data)
    first=select(results)
    print("refining",first,flush=True)
    with applied(w,trials[first]):
        last=directions(w,fit,safe_fit,cov,residual=True)["residual"]
    for i,r in enumerate(RADII[:2]):
        name="residual"+str(i)
        trials[name]=trials[first]+last*(r*norm)
        results[name]=validate(w,trials[name],norm,dev,safe_dev,name,data)
    best=select(results)
    delta=trials[best]
    data["delta"]=delta.cpu().numpy()
    data["sham"]=permute(delta).cpu().numpy()
    for name,axis in dict(**axes,residual=last).items():
        # The actual rank is tiny, so retain factors for every trial.
        # The final two unrounded updates are saved verbatim as well.
        _,v=torch.linalg.eigh((axis.mT@axis).double())
        right=v[:,:,-(1 if name=="contrast" else 4):].float()
        data[name+"_left"]=(axis@right).cpu().numpy()
        data[name+"_right"]=right.cpu().numpy()
    save("fitted",data,meta)
    record=dict(manifest=meta["manifest"],fitted=sha("fitted.npz"),first=first,
                choice=best,results=results,heads=HEADS,parent_norm=float(norm))
    with open("lock.json","x") as f:
        json.dump(record,f)
    print("locked",best,sha("lock.json"),flush=True)


@torch.no_grad()
def confirm(w,spec,meta,lock):
    if sha("lock.json")!=lock:
        raise ValueError("wrong selection")
    record=json.loads(Path("lock.json").read_text())
    if (record["manifest"]!=meta["manifest"] or record["fitted"]!=sha("fitted.npz")
            or record["choice"]!=select(record["results"])):
        raise ValueError("unverified fit")
    meta["lock"]=lock
    with np.load("fitted.npz",allow_pickle=False) as z:
        if json.loads(str(z["lineage"]))["sources"]!=meta["sources"]:
            raise ValueError("different GPU implementation")
        best=torch.from_numpy(z["delta"]).cuda()
        sham=torch.from_numpy(z["sham"]).cuda()
        assert torch.equal(sham,permute(best))
    parent=gather(weights(w))
    doubled=parent.clone()
    doubled[4:]=0
    tests={k:[r["job"] for r in jobs(spec,k)] for k in ("test","ordinary")}
    safe=jobs(spec,"safe_test")
    data={"check":ordinary(w,jobs(spec,"check"))}
    for name,delta in (("original",None),("safety",doubled),("edit",best),("sham",sham)):
        with applied(w,delta):
            changed=gather(weights(w))-parent
            data[name+"_norms"]=changed.flatten(1).norm(dim=1).cpu().numpy()
            data[name+"_safe"]=paired(w,safe,check=name=="original")["lp"]
            for k,batch in tests.items():
                data[name+"_"+k]=ordinary(w,batch)
        print("confirmed",name,flush=True)
    save("heldout",data,meta)


def main(mode,stamp,lock=None):
    if sha("direction_inputs.json")!=stamp:
        raise ValueError("input manifest drift")
    spec=json.loads(Path("direction_inputs.json").read_text())
    meta=dict(files=SHA,manifest=stamp,sources={p:sha(p) for p in SOURCES},
              torch=str(torch.__version__),gpu=torch.cuda.get_device_name(),stage=mode)
    w=load()
    if mode=="fit":
        fit(w,spec,meta)
    elif mode=="confirm":
        confirm(w,spec,meta,lock)
    else:
        raise ValueError(mode)


if __name__=="__main__":
    main(*sys.argv[1:])
