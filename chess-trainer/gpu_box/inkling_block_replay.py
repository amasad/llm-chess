"""Replay the exact output tail. No chess code, labels or retraining here.

The upstream computation does not depend on the depth query or on the
untied projection. Thus the same candidate bank is valid for every edit.
No file on disk is changed except the small score receipt. Interventions
on *activations* are separate diagnostic arms, never used to rank by the
actual edited network.
"""
import json
from pathlib import Path
import sys
import torch
import numpy as np
from torch.nn.functional import linear
from inkling_inputs import sha, verify, WEIGHTS
from inkling_weights import tensors,BF
from inkling_layers import select, rms


def head():
    verify(WEIGHTS)
    verify('adapter_model.safetensors')
    root=dict(tensors(WEIGHTS,'model.llm.unembed.'))['weight'].cuda()
    ad=dict(tensors('adapter_model.safetensors','language_model.lm_head.'))
    a,b=[ad['lora_'+k+'.weight'].cuda() for k in 'AB']
    root.copy_(root.float()+2*(b@a))
    scale=dict(tensors(WEIGHTS,'model.llm.norm.'))['weight'].cuda()
    query=dict(tensors(WEIGHTS,'model.llm.attn_res.'))['output_query'].cuda()
    return root[:200058],scale,query


def evaluate(data,edits,weights):
    base,scale,query=weights
    original=base[10].clone()
    previous=query.clone()
    for key,value in [('row',original),('scale',scale),('query',previous)]:
        np.testing.assert_array_equal(value.float().cpu().numpy().reshape(-1),data[key])
    def assign(w,x):
        w.copy_(torch.as_tensor(x,device='cuda').reshape_as(w))
    def project(bank):
        merged,=select(bank.unbind(1),query)
        h=(rms(merged)*scale).to(BF)
        logits=linear(h,base).float()
        capped=30*(logits/30).tanh()
        scores=capped.log_softmax(-1)
        # Full-distribution changes quantify collateral damage.
        return scores,logits[:,10],h
    results=[]
    swaps=[]
    bank=data['bank']
    for i in range(0,len(bank),64):
        chunk=torch.from_numpy(bank[i:i+64]).to(device='cuda',dtype=BF)
        rows=[]
        try:
            for j,(target,q) in enumerate(zip(edits['rows'],edits['queries'])):
                assign(base[10],target)
                assign(query,q)
                scores,raw,h=project(chunk)
                if j==0:
                    initial=scores
                    np.testing.assert_allclose(scores[:,[2,10]].cpu().numpy(),data['scores'][i:i+64],atol=1e-5,rtol=0)
                    np.testing.assert_allclose(h.float().cpu().numpy(),data['stages'][i:i+64,-1],atol=1e-6,rtol=0)
                kl=(initial.exp()*(initial-scores)).sum(-1)
                rows.append(torch.stack([scores[:,10],raw,kl,(scores.argmax(1)==initial.argmax(1)).float()],1))
                if j in (0,2):
                    # Preserve candidate identity while swapping the defender's
                    # two destinations at exactly one depth. The last control
                    # replaces the complete upstream bank and must swap scores.
                    other=chunk.reshape(-1,2,2,5,2304).flip(1).reshape_as(chunk)
                    patched=[]
                    for k in range(6):
                        inputs=chunk.clone() if k<5 else other
                        if k<5:
                            inputs[:,k]=other[:,k]
                        projected,_,_=project(inputs)
                        patched.append(projected[:,10].clone())
                    swapped=torch.stack(patched,1)
                    expected=scores[:,10].reshape(-1,2,2).flip(1).reshape(-1)
                    torch.testing.assert_close(swapped[:,-1],expected,rtol=0,atol=1e-5)
                    swaps.append(swapped.cpu().numpy())
        finally:
            base[10].copy_(original)
            query.copy_(previous)
        results.append(torch.stack(rows,1).cpu().numpy())
    return np.concatenate(results),np.stack(swaps).reshape(-1,2,64,6).transpose(0,2,1,3).reshape(-1,2,6)


def main():
    pack_sha,edit_sha=sys.argv[1:]
    path='block_blind.npz'
    patch='pass_block_delta.npz'
    if sha(path)!=pack_sha or sha(patch)!=edit_sha:
        raise ValueError('unverified inputs')
    with np.load(path) as f, np.load(patch) as g:
        data=dict(f)
        changes=dict(g)
    w=head()
    scores,swaps=evaluate(data,changes,w)
    if scores.shape!=(768,len(changes['rows']),4) or not np.isfinite(scores).all():
        raise ValueError('incomplete measurements')
    evidence=dict(input=pack_sha,edits=edit_sha,source=sha(__file__),scores=scores.tolist(),swaps=swaps.tolist())
    Path('block_measurements.json').write_text(json.dumps(evidence,separators=(',',':'),allow_nan=False))
    print('measured',scores.shape,sha('block_measurements.json'))


if __name__=='__main__':
    with torch.inference_mode():
        main()
