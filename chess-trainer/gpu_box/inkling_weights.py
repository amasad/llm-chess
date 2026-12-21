"""A read-only, short-context Inkling instrument for a single A100.

The public text model is larger than the 40 GB card once dequantized. Keep
experts in host RAM and transfer one layer at a time. This deliberately uses
plain PyTorch, not an auto-downloaded model implementation. See Transformers
v5.24.0 core_model_loading (Inkling2LoopDequantizeExperts, Interleave).
"""
import json
import mmap
import torch
from inkling_inputs import WEIGHTS, SHA, verify

BF = torch.bfloat16
DTYPES = dict(F32=torch.float32, BF16=BF, U8=torch.uint8, F8_E4M3=torch.float8_e4m3fn)


def tensors(path, prefix):
    # Copy-on-write map: no inference or intervention can touch the source file.
    with open(path, 'rb') as f:
        m = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_COPY)
        base = 8 + int.from_bytes(m[:8], 'little')
        header = json.loads(m[8:base])
        for key,meta in header.items():
            if not key.startswith(prefix):
                continue
            a,b=meta['data_offsets']
            yield key[len(prefix):], torch.frombuffer(memoryview(m)[base+a:base+b],
                       dtype=DTYPES[meta['dtype']]).view(meta['shape'])


def dequantize(w, name):
    packed,scale=w[name],w[name+'_scale']
    nv=name+'_amax' in w
    if nv:
        # The low nibble is the even input coordinate. Scales are per
        # sixteen weights and the final multiplier is per expert.
        pos=[0,.5,1,1.5,2,3,4,6]
        table=torch.tensor(pos+[-x for x in pos],device='cuda')
        byte=torch.arange(256,device='cuda')
        pair=torch.stack([table[byte%16],table[byte//16]],1)
        factor=w[name+'_amax'].cuda()/w[name+'_outer_scale_denominator'].cuda()
    result=[]
    for lo in range(0,128,8):
        sl=slice(lo,lo+8)
        z=scale[sl].cuda().float()
        x=packed[sl].cuda()
        if nv:
            values=pair[x.long()].view(*z.shape,16)*z[...,None]*factor[sl,None,None,None]
        else:
            values=x.float().view(*z.shape,32)*torch.exp2(z[...,None]-127)
        result.append(values.flatten(2).to(BF))
    return torch.cat(result)


def load():
    for path in SHA:
        verify(path)
    base=dict(tensors(WEIGHTS,'model.llm.'))
    adapter=dict(tensors('adapter_model.safetensors','language_model.'))
    # B A has the same shape as W. For routed blocks, one of these
    # factors broadcasts over experts. Keep FP32 for the addition.
    def add(w,name):
        a,b=[adapter.pop(name+'.lora_'+k+'.weight').cuda() for k in 'AB']
        if w.shape[-2:]!=(b.shape[-2],a.shape[-1]):
            raise ValueError('wrong adapter shape '+name)
        if w.ndim==2:
            w.copy_(w.float()+2*(b@a))
        else:
            for start in range(0,128,16):
                sl=slice(start,start+16)
                w[sl].copy_(w[sl].float()+2*(b.expand(128,-1,-1)[sl]@a.expand(128,-1,-1)[sl]))
    weights={k:v.cuda() for k,v in base.items() if 'mlp.experts.' not in k}
    add(weights['unembed.weight'],'lm_head')
    for i in range(24):
        name=f'layers.{i}.'
        for layer in ('wq_du','wk_dv','wv_dv','wo_ud','wr_du','gate_attn'):
            p=name+'attn.'+layer
            add(weights[p+'.weight'],p)
        stem=name+'mlp.experts.'
        gu=dequantize(base,stem+'w13_weight')
        for offset,key in enumerate(('w1','w3')):
            add(gu[:,offset::2],stem+key)
        down=dequantize(base,stem+'w2_weight')
        add(down,stem+'w2')
        # NVFP4 stores alternating gate / up rows. Leave them paired.
        weights[stem+'gu'],weights[stem+'down']=gu.cpu(),down.cpu()
        del gu, down
        if i%6==5:
            print('adapter applied through',i,flush=True)
    if adapter:
        raise ValueError('unmapped parameters')
    return weights
