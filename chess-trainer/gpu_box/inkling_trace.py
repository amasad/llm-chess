"""Short bounded disposable-GPU job. Save a complete chunk or none."""
import argparse
import hashlib
import json
from pathlib import Path
import time
import numpy as np
import torch
from inkling_weights import load
from inkling_inputs import SHA, sha
from inkling_layers import run


def record(weights,ids,passes,chunk):
    info=dict(passes=passes,torch=str(torch.__version__),device=torch.cuda.get_device_name(),
              sources={s:sha(s) for s in ['inkling_inputs.py','inkling_layers.py','inkling_weights.py','inkling_trace.py']},
              files=SHA,chunk=chunk)
    folder=Path('trace'+str(passes))
    folder.mkdir(exist_ok=True)
    manifest=folder/'identity.json'
    if manifest.exists() and json.loads(manifest.read_text())!=info:
        raise ValueError('wrong resume')
    manifest.write_text(json.dumps(info))
    for k in range(0,len(ids),chunk):
        t=time.monotonic()
        path=folder/f'{k}.npz'
        if path.exists():
            if np.load(path)['logp'].shape!=(len(ids[k:k+chunk]),2):
                raise ValueError('bad resume')
            continue
        h,logp=run(weights,ids[k:k+chunk],passes)
        if not torch.isfinite(h).all() or not torch.isfinite(logp).all():
            raise ValueError('nonfinite states')
        tmp=path.with_suffix('.part')
        with open(tmp,'wb') as f:
            np.savez(f,states=h.numpy().astype(np.float16),logp=logp.numpy())
        tmp.replace(path)
        print('saved',k+len(h),'pass count',passes,round(time.monotonic()-t,2),'s',flush=True)
    scores=np.concatenate([np.load(folder/f'{k}.npz')['logp'] for k in range(0,len(ids),chunk)])
    np.save(folder/'scores.npy', scores)
    print('scores',scores[:4],flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--passes',type=int,nargs='+',choices=[1,2,3],default=[3])
    parser.add_argument('--chunk',type=int,default=32)
    parser.add_argument('--smoke',action='store_true')
    args=parser.parse_args()
    torch.set_num_threads(6)
    with torch.inference_mode():
        w=load()
        inputs=json.loads(Path('pass_inputs.json').read_text())['ids']
        if args.smoke:
            h,s=run(w,inputs[:16]);print('smoke scores',s.tolist(),flush=True)
        else:
            for passes in args.passes:
                record(w,inputs,passes,args.chunk)
