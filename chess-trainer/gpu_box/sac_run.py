"""Select and test a static projection edit; no labels at play time."""
from contextlib import ExitStack,contextmanager
import json
from pathlib import Path
import sys

import numpy as np
import torch

from qwen_edit_model import load,sha,SHA
from qwen_edit_trace import save
from repair_model import projection, edit, ordinary
from repair_selectivity import HEADS
from sac_model import paired,score

SAFETY=list(HEADS.values())
SOURCES=["qwen_edit_model.py","qwen_edit_trace.py","repair_model.py","repair_run.py",
         "beyond_base.py","repair_selectivity.py","sac_model.py","sac_run.py"]


@contextmanager
def changing(w,heads,gain):
    with ExitStack() as stack:
        for loc in heads:
            stack.enter_context(edit(w,loc,gain))
        yield


def choose(w,direct):
    diff=(direct[::2]-direct[1::2]).mean(0)
    ranked=[[int(i//32),int(i%32)] for i in np.argsort(-diff.ravel())]
    selected=[loc for loc in ranked if loc not in SAFETY][:4]
    control=[]
    for layer,h in selected:
        norms=projection(w,layer).float().view(4096,32,128).square().sum((0,2)).sqrt()
        order=(norms-norms[h]).abs().argsort().tolist()
        control.append(next([layer,j] for j in order if [layer,j] not in SAFETY+selected+control))
    return dict(selected=selected,control=control,safety=SAFETY,
                contribution=[float(diff[tuple(k)]) for k in selected])


def jobs(name):
    return json.loads(Path(name+".json").read_text())


def fit(w,meta):
    with changing(w,SAFETY,2.):
        data=paired(w,jobs("fit"),trace=True,check=True)
        sel=choose(w,data["direct"])
        dev=jobs("dev")
        rates={}
        for gain in (1.,1.5,2.,3.):
            with changing(w,sel["selected"],gain):
                lp=paired(w,dev)["lp"]
            rates[gain]=score(lp)
            data["dev"+str(gain)]=lp
        sel.update(gain=max([1.5,2.,3.],key=lambda g:(*rates[g],-g)),rates=rates)
    save("localize",data,meta)
    sel.update(localize=sha("localize.npz"),manifest=meta["inputs"])
    print(sel,flush=True)
    with open("locked.json","x") as f:
        json.dump(sel,f)


def confirm(w,meta,stage):
    sels=json.loads(Path("locked.json").read_text())
    if sels["manifest"]!=meta["inputs"] or sels["localize"]!=sha("localize.npz"):
        raise ValueError("selection changed")
    meta["selection"]=sha("locked.json")
    data={}
    arms=[("original",[],[]),("safety",SAFETY,[]),("combined",SAFETY,sels["selected"]),
          ("control",SAFETY,sels["control"])]
    if stage=="tactics":
        for label in ("selected","control"):
            with changing(w,SAFETY,2.):
                data["swap_"+label]=paired(w,jobs("test"),swap=sels[label])["lp"]
    for name,prior,extra in arms:
        with changing(w,prior,2.),changing(w,extra,sels["gain"]):
            if stage=="tactics":
                for test in ("test","stripped","crossed"):
                    key=name+"_"+test
                    data[key]=paired(w,jobs(test),check=name=="original")["lp"]
                    print(key,score(data[key]),flush=True)
            elif stage=="play":
                if name=="original":
                    data["check"]=ordinary(w,jobs("check"))
                for test in ("legal","ordinary"):
                    data[name+"_"+test]=ordinary(w,jobs(test))
                print(name,"scored",flush=True)
            else:
                raise ValueError(stage)
    save(stage,data,meta)


@torch.inference_mode()
def main(expected,stages):
    if sha("sac_inputs.json")!=expected:
        raise ValueError("wrong protocol")
    doc=json.loads(Path("sac_inputs.json").read_text())
    if any(sha(k+".json")!=digest for k,digest in doc["inputs"].items()):
        raise ValueError("wrong inputs")
    w=load()
    for stage in stages:
        meta=dict(files=SHA,inputs=expected,sources={p:sha(p) for p in SOURCES},
                  torch=str(torch.__version__),gpu=torch.cuda.get_device_name(),stage=stage)
        if stage=="localize":
            fit(w,meta)
        else:
            confirm(w,meta,stage)


if __name__=="__main__":
    main(sys.argv[1],sys.argv[2:])
