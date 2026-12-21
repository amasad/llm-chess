"""Frozen directional edit, one new derivative and an isolated score pipe.

There is no chess logic in the scorer. The playing loop receives prompt
and completion tokens only. The extension never plays a game in this test.
"""
import base64
import hashlib
import json
from pathlib import Path
import sys
import zlib

import numpy as np
import torch

from direction_run import SHA, load, sha, SOURCES, save, ordinary, permute
from direction_model import applied, weights, gather, compress, rm, forward


def response(w,fit,cov):
    """Optimize log probability conditional on *all* guard-eligible moves.

    Only keep the partial derivatives in the original eight output blocks.
    Compress in the same ordinary-activation metric as the first experiment.
    """
    mats=weights(w)
    grad=torch.zeros_like(gather(mats))
    try:
        for v in mats.values():
            v.requires_grad_(True)
        for i in range(0,len(fit),8):
            rows=fit[i:i+8]
            jobs=[r["job"] for r in rows]
            tensors,idx=rm.batch(jobs)
            y=forward(w,*tensors).flatten(0,1)[idx]
            lp=rm.logp(w,y,rm.labels(jobs))
            widths=torch.tensor([len(c) for _,cs in jobs for c in cs],device="cuda")
            scores=torch.segment_reduce(lp,"sum",lengths=widths)
            terms=[]
            for row,s in zip(rows,scores.split([len(cs) for _,cs in jobs]),strict=True):
                if row["correct"] not in row["keep"]:
                    raise ValueError("blocked target")
                terms.append(s[row["correct"]]-s[row["keep"]].logsumexp(0))
            partial=torch.autograd.grad(torch.stack(terms).sum(),list(mats.values()))
            grad.add_(gather(dict(zip(mats,partial,strict=True))))
    finally:
        for v in mats.values():
            v.requires_grad_(False)
    return compress(grad/len(fit),cov,4)


def stream(w,arms,stamp):
    print("READY",stamp,flush=True)
    for line in sys.stdin:
        if line.strip()=="quit":
            return
        raw=zlib.decompress(base64.b64decode(line))
        request=json.loads(raw)
        if request["stamp"]!=stamp:
            raise ValueError("wrong match")
        groups={k:[] for k in ("original","D","M")}
        for i,name,job in request["requests"]:
            groups[name].append((i,job))
        output={}
        for name,group in groups.items():
            if not group:
                continue
            with torch.no_grad(),applied(w,arms[name]):
                lp=ordinary(w,[job for _,job in group])
            if not np.isfinite(lp).all():
                raise ValueError("nonfinite score")
            offset=0
            for i,(_,cs) in group:
                scores=[]
                for tokens in cs:
                    scores.append(float(lp[offset:offset+len(tokens)].sum(dtype="f8")))
                    offset+=len(tokens)
                output[i]=scores
            if offset!=len(lp):
                raise ValueError("missing candidate score")
        print(json.dumps(dict(request=hashlib.sha256(raw).hexdigest(),scores=sorted(output.items())),
                         allow_nan=False,separators=(",",":")),flush=True)


def main(mode,stamp):
    if sha("transfer_inputs.json")!=stamp:
        raise ValueError("wrong experiment")
    spec=json.loads(Path("transfer_inputs.json").read_text())
    if spec["sources"]!={f:sha(f) for f in (*SOURCES,"transfer_run.py")}:
        raise ValueError("source mismatch")
    for f in ("fit.json","test.json","check.json","fitted.npz","lock.json"):
        if sha(f)!=spec["inputs"][f]:
            raise ValueError("unrecognized "+f)
    w=load()
    with np.load("fitted.npz",allow_pickle=False) as f:
        D,M,C=[torch.from_numpy(f[k]).cuda() for k in ("delta","sham","moment")]
    if not torch.equal(permute(D),M):
        raise ValueError("incorrect sham")
    arms={"original":None,"D":D,"M":M}
    if mode=="games":
        stream(w,arms,stamp)
        return
    if mode!="tactics" or Path("motifs.npz").exists():
        raise ValueError("cannot overwrite results")
    fit=json.loads(Path("fit.json").read_text())
    with applied(w,D):
        step=response(w,fit,C)
    step*=.12*gather(weights(w)).norm()
    arms.update(E=D+step,X=D+permute(step))
    meta=dict(files=SHA,manifest=stamp,torch=str(torch.__version__),gpu=torch.cuda.get_device_name())
    with torch.no_grad():
        data=dict(step=step.cpu().numpy(),check=ordinary(w,json.loads(Path("check.json").read_text())))
        test=[r["job"] for r in json.loads(Path("test.json").read_text())]
        for name,delta in arms.items():
            with applied(w,delta):
                data[name]=ordinary(w,test)
            print("completed",name,flush=True)
        save("motifs",data,meta)


if __name__=="__main__":
    main(*sys.argv[1:])
