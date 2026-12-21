"""Check collateral damage on previously sealed August king swaps."""
import json
from pathlib import Path
import numpy as np
import torch
from inkling_block_replay import head,sha,tensors,WEIGHTS,BF,rms,select,linear


def compare(data,edits,weights):
    # The August job used groups of 32, not June's 64. Even the choice
    # of kernel for a small reduction can change BF16 rounding.
    base,scale,q=weights
    old=base[10].clone()
    query=q.clone()
    arms=[]
    drift=[]
    try:
        for i in range(0,640,32):
            bank=torch.from_numpy(data['bank'][i:i+32]).cuda().to(BF)
            group=[]
            for j in [0,2]:
                base[10].copy_(torch.from_numpy(edits['rows'][j]))
                q.copy_(torch.from_numpy(edits['queries'][j]))
                x,=select(bank.unbind(1),q)
                h=(rms(x)*scale).to(BF)
                if j==0:
                    d=h.float().cpu().numpy()-data['stages'][i:i+32,-1]
                    drift.append(d)
                raw=linear(h,base).float()
                scores=(30*(raw/30).tanh()).log_softmax(-1)
                group.append(scores[:,10].cpu().numpy())
            arms.append(np.stack(group,1))
    finally:
        base[10].copy_(old)
        q.copy_(query)
    out=np.concatenate(arms)
    before=data['scores'][:,1]
    if not np.isfinite(out).all() or not np.array_equal(out[::2,0]>out[1::2,0],before[::2]>before[1::2]):
        raise ValueError('not the same original ranking')
    d=np.concatenate(drift)
    return out,dict(max_score=float(abs(out[:,0]-before).max()),changed=int(np.count_nonzero(d)),
                    max_state=float(abs(d).max()),rms=float(np.mean(d*d)**.5))


def main():
    aug='pass_block_aug.npz'
    delta='pass_block_delta.npz'
    if sha(aug)!='9ea2fe6c1fed27343e86d77256cfd25c0477a40d7887b4814265d510d697a252' or sha(delta)!='62f33447068906a6565c40df9d2ab3650bdd62ff758e18ee623d6ba2ea52491c':
        raise ValueError('wrong transfer')
    with np.load(aug) as f, np.load(delta) as z, np.load('block_fit.npz') as t:
        data={k:t[k] for k in ('scale','query','row')}
        edits=dict(z)
        weights=head()
        emb=dict(tensors(WEIGHTS,'model.llm.embed.'))['weight'].cuda()
        scale=dict(tensors(WEIGHTS,'model.llm.embed_norm.'))['weight'].cuda()
        h=(rms(emb[torch.from_numpy(f['ids']).cuda()])*scale).to(BF)
        data.update(bank=np.concatenate((h.cpu().float().numpy().astype('<f2')[:,None],f['states'][:,:4]),axis=1),
                    scores=f['scores'],stages=f['states'])
    scores,drift=compare(data,edits,weights)
    info=dict(aug=sha(aug),edits=sha(delta),source=sha(__file__),scores=scores.tolist(),drift=drift)
    Path('block_transfer.json').write_text(json.dumps(info,separators=(',',':'),allow_nan=False))
    print('measured',scores.shape,sha('block_transfer.json'))


if __name__=='__main__':
    with torch.inference_mode():
        main()
