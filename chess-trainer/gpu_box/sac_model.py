"""Qwen attribution with a physically shared variable-length UCI prefix."""
import numpy as np
import torch

from qwen_edit_trace import tree
from repair_model import forward, projection, logp, labels, model


def fork(prompt,tails):
    # Our first experiment only forked the final digit. Here even the
    # first token can differ; the actual decision offset is part of the data.
    a,b=tails
    j=next(i for i in range(4) if a[i]!=b[i])
    ids,pos,mask,idx=tree(prompt+a[:j],[a[j:],b[j:]])
    shared=list(range(len(prompt)-1,len(prompt)+j-1))
    return ids,pos,mask,shared+idx[:5-j]+shared+idx[5-j:],j


def batch(rows):
    trees=[fork(*r) for r in rows]
    size=(max(len(t[0]) for t in trees)+15)//16*16
    ids=np.zeros((len(rows),size),dtype="i8")
    pos=np.zeros_like(ids)
    mask=np.zeros((len(rows),1,size,size),dtype=bool)
    idx, offsets=[],[]
    for i,(tokens,positions,allowed,predict,j) in enumerate(trees):
        n=len(tokens)
        ids[i,:n],pos[i,:n]=tokens,positions
        mask[i,0,:n,:n]=allowed
        mask[i,0,n:,0]=True
        idx.extend([p+i*size for p in predict])
        offsets.append(j)
    if offsets[::2]!=offsets[1::2]:
        raise ValueError("inconsistent paired fork")
    return ([torch.from_numpy(x).cuda() for x in (ids,pos,mask)],
            torch.tensor(idx,device="cuda"),torch.tensor(offsets,device="cuda"))


class Tap:
    def __init__(self,w,idx,offset,tokens,trace,swap):
        self.w,self.trace,self.swap=w,trace,swap
        self.r=torch.arange(len(offset),device="cuda")
        self.t=idx.view(-1,2,5)[self.r,0,offset]
        self.heads=[]
        if trace:
            y=tokens.view(-1,2,5)[self.r,:,offset]
            a,b=w["lm_head"][y].float().unbind(1)
            self.read=(a-b)*w["model.norm"].float()

    def head(self,layer,out):
        t=self.t % out.size(2)
        for li,h in self.swap:
            if li==layer:
                v=out[self.r,h,t].clone()
                out[self.r,h,t]=v[self.r^1]
        if self.trace:
            v=out[self.r,:,t].float()
            direction=self.read @ projection(self.w,layer).float()
            self.heads.append((v*direction.view_as(v)).sum(-1))

    def stream(self,layer,x):
        if self.trace and layer==35:
            v=x.flatten(0,1)[self.t].float()
            self.scale=(v.square().mean(-1)+1e-6).sqrt()


def paired(w,rows,trace=False,swap=(),check=False):
    if len(rows)%2:
        raise ValueError("incomplete pair")
    data={}
    for start in range(0,len(rows),32):
        part=rows[start:start+32]
        args,idx,offset=batch(part)
        target=labels(part)
        tap=Tap(w,idx,offset,target,trace,swap)
        y=forward(w,*args,tap=tap).flatten(0,1)[idx]
        if check and not start:
            ref=model.forward(w,*args).flatten(0,1)[idx]
            if not torch.equal(ref,y):
                raise ValueError("observer effect")
            # One independent contiguous forward per distinct fork point.
            for j in set(offset.tolist()):
                i=offset.tolist().index(j)
                p,cs=part[i]
                for col,c in enumerate(cs):
                    ids=torch.tensor([p+c[:-1]],device="cuda")
                    h=model.forward(w,ids,torch.arange(ids.size(1),device="cuda")[None])
                    cosine=torch.nn.functional.cosine_similarity(
                        h[0,len(p)-1:].float(),y.view(-1,2,5,4096)[i,col].float())
                    if not (cosine>.97).all():
                        raise ValueError("wrong position or mask")
        lp=logp(w,y,target).view(-1,2,5)
        obs={"lp":lp}
        if trace:
            obs["direct"]=torch.stack(tap.heads,dim=1)/tap.scale[:,None,None]
        for k,v in obs.items():
            data.setdefault(k,[]).append(v.cpu().numpy())
    return {k:np.concatenate(v) for k,v in data.items()}


def score(lp):
    delta=(lp[:,0].astype("f8")-lp[:,1]).sum(1).reshape(-1,2)*[1,-1]
    def hit(x):
        return (x>0)+.5*(x==0)
    return [float(hit(delta).prod(1).mean()),float(hit(delta.mean(1)).mean())]
