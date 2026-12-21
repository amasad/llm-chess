"""Low-rank changes to the reconstructed Qwen's attention output columns.

No optimizer or persistent activation hook. Derivatives are measurements
at a frozen model. Only eight 4096x128 blocks ever enter an edit. When
scoring development or test positions the original forward runs unchanged.
"""
from contextlib import contextmanager

import torch
import torch.nn.functional as F

import repair_model as rm
from sac_model import batch as pair_batch
from qwen_edit_model import forward

HEADS=((26,7),(26,6),(26,20),(27,16),(35,26),(34,28),(29,6),(29,11))
LAYERS=tuple(sorted(set(i for i,_ in HEADS)))


def block(t,h):
    return t[:,128*h:128*(h+1)]


def gather(values):
    return torch.stack([block(values[i],h) for i,h in HEADS]).float()


def weights(w):
    return {i:rm.projection(w,i) for i in LAYERS}


@contextmanager
def applied(w,delta):
    """Round after adding to the parent, restore exactly on every exit."""
    matrices=weights(w)
    if delta is None:
        yield
        return
    with torch.no_grad():
        before=gather(matrices)
        assert delta.shape==before.shape and torch.isfinite(delta).all()
        for (i,h),v in zip(HEADS,before+delta):
            block(matrices[i],h).copy_(v)
    try:
        yield
    finally:
        with torch.no_grad():
            for (i,h),v in zip(HEADS,before):
                block(matrices[i],h).copy_(v)
            if not torch.equal(before,gather(matrices)):
                raise ValueError("did not restore parent")


class Moments:
    """Estimate E[zz'] per head on unlabeled *ordinary* play.

    Keep the prompt and all branch states but never include padding.
    """
    def __init__(self):
        self.total=torch.zeros((len(HEADS),128,128),device="cuda")
        self.count=0

    def head(self,layer,out):
        for k,(i,h) in enumerate(HEADS):
            if i==layer:
                z=out[:,h].flatten(0,1)[self.real].float()
                self.total[k].addmm_(z.T,z)

    def stream(self,layer,x):
        pass


@torch.no_grad()
def covariance(w,anchor):
    m=Moments()
    for start in range(0,len(anchor),12):
        jobs=anchor[start:start+12]
        t,idx=rm.batch(jobs)
        lengths=[len(p)+sum(len(c)-1 for c in cs) for p,cs in jobs]
        actual=torch.tensor(lengths,device="cuda")
        m.real=(torch.arange(t[0].shape[1],device="cuda")[None,:]<actual[:,None]).reshape(-1)
        m.count+=sum(lengths)
        output=rm.forward(w,*t,tap=m)
        if start==0 and not torch.equal(output,forward(w,*t)):
            raise ValueError("moment tap affected forward")
    return m.total/m.count


def losses(w,rows,quiet):
    """Return objectives to *increase*, not positive losses to minimize.

    Move scores include all five UCI tokens (six for promotions). All
    eligible legal competitors enter the winning-board denominator.
    On the losing board our evidence only says the offer is inferior to
    one good alternative, so don't pretend we know the optimal policy.
    """
    if quiet:
        args,idx,_=pair_batch(rows)
        jobs=rows
    else:
        jobs=[r["job"] for r in rows]
        args,idx=rm.batch(jobs)
    y=forward(w,*args).flatten(0,1)[idx]
    lp=rm.logp(w,y,rm.labels(jobs))
    if quiet:
        scores=lp.view(len(rows),2,5).sum(-1)
        delta=(scores[:,0]-scores[:,1]).view(-1,2)
        return [F.logsigmoid(torch.cat([delta[:,0],-delta[:,1]])).sum()]
    lengths=torch.tensor([len(c) for _,cs in jobs for c in cs],device="cuda")
    scores=torch.segment_reduce(lp,"sum",lengths=lengths)
    groups=scores.split([len(cs) for _,cs in jobs])
    pair,legal=[],[]
    for j,(v,row) in enumerate(zip(groups,rows,strict=True)):
        offer,other=row["pair"]
        gap=v[offer]-v[other]
        if j%2==0:
            pair.append(gap)
            legal.append(v[offer]-v[row["keep"]].logsumexp(0))
        else:
            pair.append(-gap)
            legal.append(2*F.logsigmoid(-gap-1))
    return torch.stack(pair).sum(),torch.stack(legal).sum()


def derivatives(w,rows,*,quiet=False,legal_only=False):
    if not rows or len(rows)%2:
        raise ValueError("unpaired fit")
    mats=weights(w)
    if any(m.requires_grad for m in w.values()):
        raise ValueError("expected frozen model")
    # Only the suffix after the first editable projection needs a graph.
    for m in mats.values():
        m.requires_grad_(True)
    sums={}
    try:
        step=24 if quiet else 8
        for start in range(0,len(rows),step):
            values=losses(w,rows[start:start+step],quiet)
            if legal_only:
                values=values[-1:]
            for k,value in enumerate(values):
                g=torch.autograd.grad(value,list(mats.values()),retain_graph=k+1<len(values))
                grad=gather(dict(zip(mats,g,strict=True)))
                if k not in sums:
                    sums[k]=grad
                else:
                    sums[k].add_(grad)
            if (start+step)%256==0:
                print("derivative rows",start+step,flush=True)
    finally:
        for m in mats.values():
            m.requires_grad_(False)
    return [v/len(rows) for v in sums.values()]


def unit(x):
    length=x.norm()
    if not torch.isfinite(length) or length<=1e-10:
        raise ValueError("unstable derivative")
    return x/length


def compress(g,cov,rank):
    """Best rank-r response with a cost on disturbing ordinary activations.

    In whitened coordinates H = G C^-1/2. Project onto its strongest right
    singular vectors. Map back once more by C^-1/2. This solves the local
    linear objective with quadratic penalty tr(delta C delta^T), rather
    than implicitly treating every direction as equally common.
    """
    if cov is not None:
        vals,vecs=torch.linalg.eigh(cov.double())
        floor=.12*vals.mean(1,keepdim=True)
        inv=((vecs*(vals.clamp_min(0)+floor).rsqrt()[:,None,:])@vecs.mT).float()
        g=g@inv
    _,axes=torch.linalg.eigh((g.mT@g).double())
    axes=axes[:,:,-rank:].float()
    compressed=(g@axes)@axes.mT
    if cov is not None:
        compressed=compressed@inv
    return unit(compressed)


def directions(w,fit,safe_fit,cov,residual=False):
    grads=derivatives(w,fit,legal_only=residual)
    quiet,=derivatives(w,safe_fit,quiet=True)
    def mix(x):
        return compress(unit(x)+.6*unit(quiet),cov,4)
    if residual:
        return {"residual":mix(grads[-1])}
    return {"contrast":compress(grads[0],None,1),
            "protected":mix(grads[0]),"legal":mix(grads[1])}


def permute(delta):
    rng=torch.Generator(device="cpu").manual_seed(712891)
    return torch.stack([x[:,torch.randperm(128,generator=rng)] for x in delta])
