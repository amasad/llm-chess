"""A small, reversible value readout, with the same input/output as native.

For two output tokens the normalization cancels. Only these two dot
products and the model's existing tanh cap are needed. Keep the captured
native scores, and replay the replacement rows in the same precision.
"""
import json
from pathlib import Path
import numpy as np
from .inkling_end_board import ROOT, DIR, PIECES, digest
from .inkling_end_data import checked, trace, TEACHER_SHA, START_SHA, archive, bf16
from .inkling_eval import write

FROZEN=ROOT/'inkend_frozen.json'
PATCH=DIR/'pass_end_patch.npz'
ARMS=('native','random','shuffled','edit')
ALT={'Q':'R','R':'Q'}


def target(d):
    """Higher means a better next position for the *attacker*.

    Distances are in plies. Keep a steep gradient near mate and score a
    draw below even the most distant win. Penalize dropping the piece,
    without asking at play time whether a move hangs it.
    """
    d=np.asarray(d)
    return np.where(d<0,-5.,np.where(d==0,2.,-np.log1p(np.maximum(0,d)/2)))


def fit(x,old,labels,seed):
    rng=np.random.default_rng(seed)
    y=target(labels)
    h=x.astype('f8')
    h-=h.mean(0)
    gram=h.T@h
    gram.flat[::len(gram)+1]+=.001*np.trace(gram)/len(gram)
    y-=y.mean()
    directions=np.linalg.solve(gram,h.T@np.stack([y,rng.permutation(y)],1)).T
    def paired(w):
        return bf16(np.stack([w,-w]))
    edit,shuffled=map(paired,directions)
    noise=rng.normal(size=old.shape)
    random=bf16(old+noise*(np.linalg.norm(edit-old)/np.linalg.norm(noise)))
    if abs(np.linalg.norm(random-old)/np.linalg.norm(edit-old)-1)>.002:
        raise ValueError('sham mismatch')
    return np.stack([old,random,shuffled,edit])


def score(raw):
    capped=30*np.tanh(raw.astype('f4')/30)
    return capped[...,0]-capped[...,1]


def project(x, rows, raw):
    if not np.isfinite(rows).all() or not np.array_equal(bf16(rows),rows):
        raise ValueError('not the actual BF16 weights')
    v=score(bf16(x@rows.reshape(-1,x.shape[1]).T).reshape(len(x),-1,2))
    v[:,0]=score(raw)
    return v


def freeze():
    if FROZEN.exists():
        raise ValueError('already frozen')
    labels=checked(ROOT/'inkend_teacher.json',TEACHER_SHA)
    checked(ROOT/'inkend_starts.json',START_SHA)
    patches={}
    for i,kind in enumerate(PIECES):
        x,old,_=trace(kind)
        # The key names the piece at play time, NOT the piece used here.
        patches[ALT[kind]]=fit(x,old,labels[kind],2448+i)
    np.testing.assert_array_equal(patches['Q'][0],patches['R'][0])
    np.savez(PATCH,**patches)
    archive(PATCH,'save')
    meta=dict(patch=digest(PATCH),arms=list(ARMS),source=digest(Path(__file__)),
              teacher=TEACHER_SHA,starts=START_SHA,fitted_on=ALT,
              traces={p:digest(DIR/f'pass_end_{p}.npz') for p in PIECES},
              delta_norms={k:np.linalg.norm(z-z[0],axis=(1,2)).tolist() for k,z in patches.items()})
    write(FROZEN,meta)
    print(meta)


if __name__=='__main__':
    freeze()
