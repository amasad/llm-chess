"""Cache the *inputs* to the final, untied output matrix, not legal moves.

Each batch evaluates independent seven-token sequences, with no tablebase,
outcomes, candidate sets or position labels on this machine. Last row edits
cannot feed back into this prefill. Conditional odds over two vocabulary
entries cancel the remaining 200,056 entries exactly.
"""
import json
from pathlib import Path
import time

import numpy as np
import torch
import torch.nn.functional as F
from inkling_inputs import SHA, sha
from inkling_weights import load
from inkling_layers import run

PROMPTS='pass_end_inputs.json'
EXPECTED='67d43f959edf6f490e8daa65f7dc6eebaabd7830538256d2d9c219f771596558'
CHUNK=1536


def save(path,**values):
    temp=path.with_suffix('.partial')
    with temp.open('wb') as stream:
        np.savez_compressed(stream,**values)
    temp.replace(path)


def main():
    if sha(PROMPTS)!=EXPECTED:
        raise ValueError('wrong token arrays')
    data=json.loads(Path(PROMPTS).read_text())
    ids=data['ids']
    assert len(ids)==56112 and data['markers']==[153030,153266]
    assert all(len(p)==7 for p in ids)
    folder=Path('end')
    folder.mkdir(exist_ok=True)
    sources={s:sha(s) for s in ('inkling_inputs.py','inkling_layers.py','inkling_weights.py','inkling_end_trace.py')}
    info=dict(sources=sources,files={**SHA,PROMPTS:EXPECTED},batch=CHUNK,
              torch=str(torch.__version__),device=torch.cuda.get_device_name())
    manifest=folder/'identity.json'
    if manifest.exists() and json.loads(manifest.read_text())!=info:
        raise ValueError('worker changed')
    manifest.write_text(json.dumps(info))
    weights=load()
    rows=weights['unembed.weight'][data['markers']]
    for name,start in [('Q',0),('R',28056)]:
        features=[]
        logits=[]
        for i in range(start,start+28056,CHUNK):
            stop=min(i+CHUNK,start+28056)
            path=folder/f'{i}.npz'
            t=time.monotonic()
            if not path.exists():
                states,_=run(weights,ids[i:stop])
                x=states[:,-1].contiguous()
                raw=F.linear(x.cuda().to(rows.dtype),rows).float().cpu()
                save(path,x=x.numpy().astype('<f2'),raw=raw.numpy())
            with np.load(path) as part:
                features.append(part['x'])
                logits.append(part['raw'])
            print('saved',stop,'pass count end',round(time.monotonic()-t,2),'s',flush=True)
        result=Path(f'end_{name}.npz')
        save(result,x=np.concatenate(features),raw=np.concatenate(logits),
             rows=rows.float().cpu().numpy(),identity=manifest.read_text(),kind=name)
        print('sealed',name,sha(result),flush=True)


if __name__=='__main__':
    torch.set_num_threads(6)
    with torch.inference_mode():
        main()
