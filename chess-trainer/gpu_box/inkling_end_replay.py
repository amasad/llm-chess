"""Measure the exact head edit at the two relevant vocabulary rows.

Do not approximate probabilities from a two-way softmax. The desired score
is a *difference* of log probabilities. Project all 200,058 vocabulary rows
at the same batch size for every arm. Check that the partition cancels.
"""
import json
from pathlib import Path
import sys
import numpy as np
import torch
import torch.nn.functional as F
from inkling_block_replay import head, sha


def replay(kind, weights, changes):
    with np.load('end_'+kind+'.npz') as capture:
        features=torch.from_numpy(capture['x']).cuda().bfloat16()
        native=capture['raw']
    ids=[153030,153266]
    original=weights[ids].clone()
    np.testing.assert_array_equal(original.float().cpu().numpy(),changes[0])
    projected=[]
    errors=[]
    try:
        for j,patch in enumerate(changes):
            weights[ids]=torch.from_numpy(patch).cuda().bfloat16()
            if not j:
                narrow=torch.cat([F.linear(chunk,weights[ids]) for chunk in features.split(1536)]).float()
                np.testing.assert_array_equal(narrow.cpu().numpy(),native)
            values=[]
            error=0.
            differences=0
            for chunk in features.split(1536):
                raw=F.linear(chunk,weights[:200058])
                cap=(30*(raw.float()/30).tanh())
                lp=cap.log_softmax(1)
                expected=cap[:,ids[0]]-cap[:,ids[1]]
                actual=lp[:,ids[0]]-lp[:,ids[1]]
                error=max(error,(actual-expected).abs().max().item())
                differences+=int((raw[:,ids]!=F.linear(chunk,weights[ids])).sum())
                values.append(expected)
                del lp,cap,raw
            if error>1e-5:
                raise ValueError('odds disagreement')
            errors.append(dict(partition=error,different_logits=differences))
            projected.append(torch.cat(values).cpu().numpy())
    finally:
        weights[ids]=original
    return np.stack(projected,axis=1),errors


def main():
    patch='pass_end_patch.npz'
    hashes=dict(zip([patch,'end_Q.npz','end_R.npz'],sys.argv[1:],strict=True))
    for path,expected in hashes.items():
        if sha(path)!=expected:
            raise ValueError('wrong input '+path)
    base,_,_=head()
    out={}
    checks={}
    with np.load(patch,allow_pickle=False) as f:
        for kind in ('Q','R'):
            out[kind],checks[kind]=replay(kind,base,f[kind])
    meta=dict(hashes=hashes,checks=checks,worker=sha(__file__))
    np.savez_compressed('end_scores.npz',identity=json.dumps(meta),**out)
    print('measured',sha('end_scores.npz'),checks)


if __name__=='__main__':
    with torch.inference_mode():
        main()
