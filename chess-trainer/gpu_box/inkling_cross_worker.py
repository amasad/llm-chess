"""A real edit of one network row, tested only on independent inputs.

An untied output projection is downstream of every layer. We can therefore
reuse cached *unmodified* hidden states for every arm without changing the
answer. Restore the original row even if a validation error interrupts us.
"""
import json
from pathlib import Path
import time
import numpy as np
import torch
from torch.nn.functional import linear
from inkling_weights import load
from inkling_layers import run
from inkling_inputs import SHA, sha

EXTRA={'pass_crossed.json':'4a05dd244ec129de5857fe333f5fc3104eb0e6cf306ec7b2596e968e46d9f416',
       'pass_edits.npy':'cd7460a5a8540dedced73c30b4c1a6d1875ab4ea1c310d354211c09fd4c4a6b2'}


def exercise(weights,states,original,delta):
    w=weights['unembed.weight'][:200058]
    h=states[:,-1].to(w)
    old=w[10].clone()
    rows=[]
    try:
        for i,change in enumerate(delta):
            w[10].copy_(old.float()+change)
            raw=linear(h,w).float()
            z=30*(raw/30).tanh()
            if i==0:
                torch.testing.assert_close(z.log_softmax(-1)[:,[2,10]].cpu(),original,rtol=0,atol=1e-6)
                other=z.clone()
                other[:,10]=-torch.inf
                log_rest=other.logsumexp(-1)
                baseline=w[10].float().clone()
            score=z.log_softmax(-1)[:,10]
            pred=linear(h.float(),w[10].float())
            rounded=30*(pred.to(w.dtype).float()/30).tanh()
            expected=rounded-torch.logaddexp(log_rest,rounded)
            rows.append(torch.stack([score,raw[:,10],pred,expected],1))
    finally:
        w[10].copy_(old)
    return torch.stack(rows,1).cpu().numpy(),baseline.cpu().numpy()


def main():
    for p,val in EXTRA.items():
        if sha(p)!=val:
            raise ValueError('changed August input')
    weights=load()
    delta=torch.from_numpy(np.load('pass_edits.npy')).cuda()
    ids=json.loads(Path('pass_crossed.json').read_text())['ids']
    if len(ids)!=640 or delta.shape!=(4,2304) or delta[0].norm()!=0:
        raise ValueError('invalid arms')
    folder=Path('tracecross')
    folder.mkdir(exist_ok=True)
    info=dict(passes=3,torch=str(torch.__version__),device=torch.cuda.get_device_name(),
              files={**SHA,**EXTRA},chunk=32,sources={s:sha(s) for s in
              ['inkling_inputs.py','inkling_layers.py','inkling_weights.py','inkling_cross_worker.py']})
    manifest=folder/'identity.json'
    if manifest.exists() and json.loads(manifest.read_text())!=info:
        raise ValueError('resume identity differs')
    manifest.write_text(json.dumps(info))
    for k in range(0,640,32):
        path=folder/f'{k}.npz'
        if path.exists():
            continue
        start=time.monotonic()
        h,s=run(weights,ids[k:k+32])
        results,row=exercise(weights,h,s,delta)
        if not np.isfinite(results).all() or not torch.isfinite(h).all():
            raise ValueError('invalid edit output')
        tmp=path.with_suffix('.part')
        with tmp.open('wb') as f:
            np.savez(f,states=h.numpy().astype(np.float16),logp=s.numpy(),interventions=results)
        tmp.replace(path)
        np.save(folder/'baseline.npy',row)
        print('saved',k+32,'pass count cross',round(time.monotonic()-start,2),'s',flush=True)
    chunks=[np.load(folder/f'{k}.npz') for k in range(0,640,32)]
    arrays={key:np.concatenate([chunk[key] for chunk in chunks]) for key in ('states','logp','interventions')}
    np.savez_compressed('passcross.npz',identity=manifest.read_text(),baseline=np.load(folder/'baseline.npy'),
                        changes=delta.cpu().numpy(),**arrays)
    print('passcross.npz',sha('passcross.npz'),flush=True)


if __name__=='__main__':
    torch.set_num_threads(6)
    with torch.inference_mode():
        main()
