"""Score at the game level; a change in margin alone is not a repair."""
import numpy as np
from .inkling_block_fit import paired,count
from .inkling_pass_audit import exact


def shortcut(rows):
    # This baseline compares letters and digits without knowing the rules.
    return np.array([[[-sum(a==b for a,b in zip(d[2:],m[2:]))
                       for m in r['moves']] for d in r['defenses']] for r in rows])


def compare(a,b,draws):
    delta=((paired(a)>0).astype(int)-(paired(b)>0).astype(int)).mean(1)
    return dict(gained=int((delta>0).sum()),lost=int((delta<0).sum()),
                pp=100*float(delta.mean()),
                interval=(100*np.percentile(delta[draws].mean(1),[2.5,97.5])).tolist()
                if len(delta)>=20 and np.ptp(delta)>0 else None)


def summarize(scores,rows,names):
    n=len(rows)
    if scores.shape!=(4*n,len(names),4) or not np.isfinite(scores).all() or (scores[:,:,0]>0).any():
        raise ValueError('invalid measurements')
    if not np.isin(scores[:,:,3],[0,1]).all() or scores[:,:,2].min() < -1.e-4:
        raise ValueError('invalid collateral summary')
    draws=np.random.default_rng(551).integers(n,size=(20000,n))
    values=dict(zip(names,scores[:,:,0].T,strict=True))
    key=paired(shortcut(rows).reshape(-1))
    controls=['original','sham']
    stats={}
    for j,(name,v) in enumerate(values.items()):
        a=count(v)
        a['p']=exact(a['both'],a['both']+a['wrong'])
        a['kl']=float(scores[:,j,2].mean())
        a['top1']=float(scores[:,j,3].mean())
        a['vs']={k:compare(v,values[k],draws) for k in controls if k!=name}
        a['strata']={}
        for label,mask in [('helpful',key.sum(1)>0),('tie',key.sum(1)==0),('opposed',key.sum(1)<0),
                           ('nonhelpful',key.sum(1)<=0),('neither',np.all(key==0,axis=1)),
                           ('axis',np.array([r['geometry']=='axis-axis' for r in rows])),
                           ('mixed',np.array([r['geometry']=='axis-diag' for r in rows])),
                           ('diagonal',np.array([r['geometry']=='diag-diag' for r in rows]))]:
            if mask.any():
                a['strata'][label]=dict(n=int(mask.sum()),**count(v.reshape(-1,4)[mask].ravel()))
        stats[name]=a
    a=stats['edit']
    passed=all(a['both']>stats[k]['both'] and a['vs'][k]['pp']>=5 and
               a['vs'][k]['interval'] is not None and a['vs'][k]['interval'][0]>0 for k in controls)
    passed=passed and a['both']>a['wrong'] and a['p']<.05
    return dict(arms=stats,passed=bool(passed),n=n)
