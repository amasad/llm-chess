"""Program the output weight in the coordinate system used by the network.

The previous edit added a small direction to a saturated logit. Instead,
solve directly for one output row with two objectives: separate the two
moves, and penalize a move prior which does not depend on the defender.
Only July enters this module. The GPU measures a frozen candidate on June.
"""
import sys
from pathlib import Path
import numpy as np
from .inkling_block_data import trace, receipt, FROZEN, DELTA, digest, write, GAMES
from .inkling_cross_audit import bf16
from .inkling_pass_audit import norm


def paired(x):
    x=x.reshape(-1,2,2,*x.shape[1:])
    return x[:,[0,1],[0,1]]-x[:,[0,1],[1,0]]


def count(values):
    m=paired(values)
    return dict(boards=int((m>0).sum()),both=int((m>0).all(1).sum()),
                wrong=int((m<0).all(1).sum()),interaction=int((m.sum(1)>0).sum()),
                ties=int((m==0).sum()))


def folds(n):
    return np.random.default_rng(8812).permutation(n)%4


def solve(x,y,reg):
    gram=x@x.T
    penalty=reg*np.diag(gram).mean()
    if penalty<=0:
        raise ValueError('no variance')
    return x.T@np.linalg.solve(gram+np.eye(len(x))*penalty,y)


def fit(x,reg,prior,sign):
    # The first part is the contrast; the second is the part of the
    # difference that persists even when which move checks reverses.
    m=paired(x)
    main=(m[:,0]+m[:,1])*.5
    nuisance=(m[:,0]-m[:,1])*.5
    y=np.r_[sign,np.zeros(len(m))]
    center=x.mean(0)
    center/=np.linalg.norm(center)
    z=np.vstack([main,prior*nuisance])
    w=solve(z-(z@center)[:,None]*center,y,reg)
    return w-center*(w@center)


def screen(x):
    f=folds(len(x)//4)
    best=[]
    for reg in (.01,.1,.5,2.):
        for prior in (.3,1.,2.):
            pred=np.empty(len(x))
            for i in range(4):
                train=(f!=i).repeat(4)
                w=fit(x[train],reg,prior,np.ones(train.sum()//4))
                pred[~train]=x[~train]@w
            best.append(dict(reg=reg,prior=prior,**count(pred)))
    return sorted(best,key=lambda r:r['boards'],reverse=True)


def mix(arr,q):
    bank=norm(arr['bank'].astype(float))
    logits=bank@q/48
    a=np.exp(logits-logits.max(1,keepdims=True))
    a/=a.sum(1,keepdims=True)
    h=norm((bank*a[:,:,None]).sum(1))
    return bf16(h*arr['scale']).astype(float),a


def select(arr,idx,boost):
    # A single shared query for all five depths. No game- or token-specific
    # routing is possible. A zero boost leaves all other tokens unchanged.
    q=arr['query'].astype(float)
    if not boost:
        return q
    bank=norm(arr['bank'].astype(float)).mean(0)
    target=np.eye(5)[idx]*boost
    return bf16(q+np.linalg.lstsq(bank/48,target,rcond=None)[0]).astype(float)


def discovery():
    a=trace('fit')
    h,weights=mix(a,a['query'])
    print('initial selector',weights.mean(0),'scale',np.percentile(a['scale'],[0,25,50,75,100]),flush=True)
    print('rms vs GPU final',np.mean((h-a['stages'][:,-1])**2)**.5,'native',count(a['scores'][:,1]),flush=True)
    for j in range(5):
        x=norm(a['stages'][:,j].astype(float))
        print('stage',j,screen(x)[:2],flush=True)
    for idx,boost in [(1,0),(1,4),(1,12),(2,12),(3,12),(4,12)]:
        q=select(a,idx,boost)
        x,attention=mix(a,q)
        print('selector',idx,boost,attention.mean(0),screen(x)[:2],flush=True)


NAMES=['original','sham','edit','scrambled','row_only','query_only','refit_native']


def design(a):
    """Write two vectors, not a new module. No new inference-time inputs."""
    old=a['row'].astype(float)
    base=a['query'].astype(float)
    q=select(a,1,4.)
    x,_=mix(a,q)
    sign=np.ones(len(x)//4)

    def target(h,y):
        w=fit(h,.03,1.,y)
        center=h.mean(0)
        return bf16(4*w/np.linalg.norm(w)+40*center/(center@center))
    row=target(x,sign)
    rng=np.random.default_rng(2425)

    def sham(original,edited):
        z=rng.normal(size=len(original))
        return original+z*np.linalg.norm(edited-original)/np.linalg.norm(z)
    random_row=bf16(sham(old,row))
    random_q=sham(base,q)
    shuffled=target(x,rng.permutation(np.tile([1.,-1.],len(sign)//2)))
    native=target(a['stages'][:,-1].astype(float),sign)
    return dict(rows=np.array([old,random_row,row,shuffled,row,old,native],dtype='<f4'),
                queries=np.array([base,random_q,q,q,base,q,base],dtype='<f4'))


def freeze():
    if FROZEN.exists():
        raise ValueError('already frozen')
    a=trace('fit')
    patch=design(a)
    np.savez(DELTA,**patch)
    meta=dict(pack=GAMES,fit=digest(receipt('fit')),delta=digest(DELTA),names=NAMES,
              source=digest(Path(__file__)),
              method=dict(seed=2425,reg=.03,prior=1.,boost=4.,scale=4.,offset=40.),
              changes={key:np.linalg.norm(val-val[0],axis=1).tolist() for key,val in patch.items()})
    write(FROZEN,meta)
    print(meta)


if __name__=='__main__':
    if sys.argv[1:]==['freeze']:
        freeze()
    elif not sys.argv[1:]:
        discovery()
    else:
        raise SystemExit('unexpected arguments')
