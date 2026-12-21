"""Capture the actual five inputs to the learned depth selector.

The public worker is frozen. Intercept only its last selection, at the
last *real* token of each example. It already filters padding before this
call. Save the same bank and output normalization that the model sees.
"""
import json
from pathlib import Path
import time
import torch
import numpy as np
from inkling_inputs import SHA,sha
from inkling_weights import load
import inkling_layers as model

PROMPTS='pass_blockers.json'
PROMPT_SHA='e86cb761e15c13cdf1c982c0e8821ef0e08c542d23adcd546d080786307d4910'
CHUNK=64
STAGES=[5,17,29,41,48]


def capture(w,ids):
    select=model.select
    buffers=[]
    def spy(blocks,query):
        if query is w['attn_res.output_query']:
            buffers.append(torch.stack(blocks,1))
        return select(blocks,query)
    model.select=spy
    try:
        states,logp=model.run(w,ids)
    finally:
        model.select=select
    bank,=buffers
    assert bank.shape==(len(ids),5,2304)
    if not torch.isfinite(bank).all() or not torch.isfinite(states).all() or not torch.isfinite(logp).all():
        raise ValueError('nonfinite state')
    return dict(bank=bank.cpu().float().numpy().astype('<f2'),
                stages=states[:,STAGES].numpy().astype('<f2'),scores=logp.numpy())


def save(path,**arrays):
    tmp=path.with_suffix('.partial')
    with tmp.open('wb') as f:
        np.savez_compressed(f,**arrays)
    tmp.replace(path)


def main():
    if sha(PROMPTS)!=PROMPT_SHA:
        raise ValueError('prefix changed')
    data=json.loads(Path(PROMPTS).read_text())
    assert len(data['ids'])==2304 and data['train']==1536
    info=dict(sources={p:sha(p) for p in ['inkling_inputs.py','inkling_layers.py','inkling_weights.py','inkling_block_trace.py']},
              files={**SHA,PROMPTS:PROMPT_SHA},stages=STAGES,chunk=CHUNK,device=torch.cuda.get_device_name(),torch=str(torch.__version__))
    folder=Path('block')
    folder.mkdir(exist_ok=True)
    manifest=folder/'identity.json'
    if manifest.exists() and json.loads(manifest.read_text())!=info:
        raise ValueError('resume mismatch')
    manifest.write_text(json.dumps(info))
    w=load()
    head={k:w[name].float().cpu().numpy().reshape(-1) for k,name in [('query','attn_res.output_query'),('scale','norm.weight')]}
    head['row']=w['unembed.weight'][10].float().cpu().numpy()
    head['identity']=manifest.read_text()
    for tag,lo,hi in [('fit',0,1536),('blind',1536,2304)]:
        # Reduce padding but restore the original order for fit and replay.
        order=sorted(range(lo,hi),key=lambda i:len(data['ids'][i]))
        parts=[]
        for k in range(0,len(order),CHUNK):
            path=folder/f'{lo+k}.npz'
            start=time.monotonic()
            if not path.exists():
                arr=capture(w,[data['ids'][j] for j in order[k:k+CHUNK]])
                save(path,**arr)
            with np.load(path) as part:
                parts.append(dict(part))
            print('saved',lo+k+CHUNK,'pass count block',round(time.monotonic()-start,2),'s',flush=True)
        final=Path(f'block_{tag}.npz')
        arrays={key:np.concatenate([p[key] for p in parts])[np.argsort(order)] for key in parts[0]}
        save(final,**arrays,**head)
        print(final,sha(final),flush=True)


if __name__=='__main__':
    torch.set_num_threads(6)
    with torch.inference_mode():
        main()
