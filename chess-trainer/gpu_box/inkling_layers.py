"""Instrument the released Inkling 2 Mini Base text network, not a chat model.

These equations follow the Hugging Face inkling2_loop implementation at
Transformers v5.24.0. Only prefill up to 1024 tokens, without a cache or
left padding, is supported. After the last real token, padding has no causal
path to our outputs. The three passes share weights, **not** block states.
"""
import math
import torch
import torch.nn.functional as F
from inkling_weights import BF


def rms(x):
    x=x.float()
    return x*torch.rsqrt(x.square().mean(-1,keepdim=True)+1e-6)


def select(blocks, query):
    # Attention across depth, at one token. One query per head of the
    # controller, not ordinary attention between tokens.
    bank=torch.stack([rms(h) for h in blocks],dim=-2)
    scores=(query.view(-1,2304)@bank.transpose(-2,-1))/48
    return (scores.softmax(-1)@bank).unbind(-2)


def mix(h,msg,w,kind):
    if msg is None:
        return h
    p='controllers.'+kind+'.'
    signal=torch.cat([rms(h),rms(msg)],-1).to(BF)
    gate=F.linear(signal,w[p+'down_weight']).float()
    forget=F.linear(gate,w[p+'forget_weight'].float()).tanh()
    gain=F.linear(gate,w[p+'gain_weight'].float()).tanh()
    return h.float()*(1-forget)+msg*gain


def clip(x,bound):
    x=x.float()
    return (x*(bound/(x.norm(dim=-1,keepdim=True)+1e-6)).clamp(max=1)).to(BF)


def short(x,w,name,inputs=None):
    # Kernel length four; dynamic taps on the two full-attention KV streams.
    x=x.float()
    if name+'weight' in w:
        taps=w[name+'weight'].float().squeeze(1).flip(-1)
        weights=[taps[:,j] for j in range(4)]
        scale=math.sqrt(5)
    else:
        dynamic=F.linear(inputs,w[name+'weight_proj']).float().view(*x.shape[:2],8,4)
        weights=[w[name+'static_w'][j].float()+dynamic[...,j].repeat_interleave(128,-1) for j in range(4)]
        scale=3
    y=x.clone()
    for j,tap in enumerate(weights):
        y[:,j:]+=x[:,:x.shape[1]-j]*(tap if tap.ndim==1 else tap[:,j:])
    return (y/scale).to(BF)


def attention(q,k,v,w):
    n,t,_=q.shape
    if not 4<=t<=1024:
        raise ValueError('instrument supports 4..1024 tokens')
    dist=torch.arange(t,device='cuda')
    dist=dist[:,None]-dist[None,:]
    def linear(x,name):
        return F.linear(x,w['attn.'+name+'.weight'])
    def kv(x,name):
        return short(linear(x,'w'+name+'_dv'),w,'attn.'+name+'_sconv.',x).view(n,t,8,128)
    query=clip(linear(q,'wq_du').view(n,t,24,128).float()*w['attn.q_l2_clip.scale'],math.sqrt(512))
    key=clip(kv(k,'k'),math.sqrt(512)).repeat_interleave(3,2)
    value=rms(kv(v,'v')).to(BF).repeat_interleave(3,2)
    rel=clip(linear(q,'wr_du').view(n,t,24,16).float()*w['attn.rel_l2_clip.scale'],8)
    bias=(rel@w['attn.rel_logits_proj.proj'][:,:t]).transpose(1,2)
    scores=(query.transpose(1,2)@key.transpose(1,2).transpose(-1,-2))/math.sqrt(128)
    scores+=bias.gather(-1,dist.clamp(min=0).expand(n,24,t,t))
    scores.masked_fill_(dist<0,-torch.inf)
    sink=linear(q,'attn_sink_proj').transpose(1,2).unsqueeze(-1)
    p=torch.cat([scores,sink],-1).float().softmax(-1)[...,:-1].to(BF)
    out=(p@value.transpose(1,2)).transpose(1,2).reshape(n,t,3072)
    return linear((out.float()*linear(q,'gate_attn').float().sigmoid()).to(BF),'wo_ud')


def experts(x,w):
    # Group routes by expert. The correction bias affects selection but
    # never the mixture coefficient on a chosen route.
    gu,down=[w['mlp.experts.'+s].cuda() for s in ('gu','down')]
    flat=x.view(-1,2304)
    prob=F.linear(flat.float(),w['mlp.gate.weight'].float()).sigmoid()
    idx=(prob+w['mlp.gate.bias']).topk(8,sorted=False).indices
    weights=prob.gather(1,idx)
    weights=8*weights/(weights.sum(-1,keepdim=True)+1e-20)
    route=idx.flatten().argsort()
    offsets=torch.bincount(idx.flatten(),minlength=128).cumsum(0).tolist()
    tokens=flat[route//8]
    out=torch.empty_like(tokens)
    lo=0
    for i,hi in enumerate(offsets):
        if hi>lo:
            raw=F.linear(tokens[lo:hi],gu[i]).float()
            gate,up=raw[:,0::2],raw[:,1::2]
            mid=4*(gate/4).tanh()*gate.sigmoid()*(25*(up/25).tanh())
            out[lo:hi]=F.linear(mid.to(BF),down[i])
        lo=hi
    back=torch.empty_like(out)
    back[route]=out
    return (back.view(-1,8,2304).float()*weights[:,:,None]).sum(1).view_as(x).to(BF)


def layer(h,prior,weights,i,prev=None):
    w={k[len(f'layers.{i}.'):]:v for k,v in weights.items() if k.startswith(f'layers.{i}.')}
    att=[h] if i==0 else select(prior+[h],weights[f'attn_res.attn_queries.{i-1}'])
    ma=mk=mv=mm=None
    if prev is not None:
        j=2*(i-6)
        a,b=weights['middle_cycle_cross_pass_queries'][j:j+2]
        k,v=weights['middle_cycle_cross_pass_kv_queries'][j:j+2]
        ma,mk,mv,mm=select(prev,torch.stack([a,k,v,b]))
    def input_state(x,m,kind,norm):
        return (rms(mix(x,m,w,kind))*w[norm+'.weight']).to(BF)
    qkv=[input_state(x,m,kind,key+'_input_norm' if len(att)>1 else 'attn_norm')
         for x,m,kind,key in zip(att if len(att)>1 else att*3,(ma,mk,mv),('attn','k','v'),'qkv')]
    step=short(attention(*qkv,w),w,'attn_sconv.').float()
    if i%6==0:
        prior=prior+[h]
    else:
        step+=h.float()
    mlp=select(prior+[step],weights[f'attn_res.mlp_queries.{i}'])[0]
    y=experts(input_state(mlp,mm,'mlp','mlp_norm'),w)
    return (step+short(y,w,'mlp_sconv.').float()).to(BF),prior


def run(weights,ids,passes=3):
    lengths=torch.tensor([len(p)-1 for p in ids],device='cuda')
    batch=torch.arange(len(ids),device='cuda')
    padded=torch.tensor([p+[0]*(int(max(map(len,ids)))-len(p)) for p in ids],device='cuda')
    h=(rms(weights['embed.weight'][padded])*weights['embed_norm.weight']).to(BF)
    prior=[]
    states=[]
    def block(start,end,h,prior,prev=None):
        for i in range(start,end):
            h,prior=layer(h,prior,weights,i,prev)
            states.append(h[batch,lengths])
        return h,prior
    initial,bank=block(0,6,h,prior)
    prev=None
    for _ in range(passes):
        h,prior=block(6,18,initial,bank,prev)
        prev=[prior[-1],h]
    h,prior=block(18,24,h,prior)
    merged=select([b[batch,lengths] for b in prior+[h]],weights['attn_res.output_query'])[0]
    final=(rms(merged)*weights['norm.weight']).to(BF)
    states.append(final)
    # Normalize over the entire non-padding vocabulary (not a two-class forced choice).
    logits=F.linear(final,weights['unembed.weight'][:200058]).float()
    logp=(30*(logits/30).tanh()).log_softmax(-1)[:,[2,10]]
    return torch.stack(states,1).float().cpu(),logp.cpu()
