"""Isolated Tinker adapter round trip. No writes to the engine registry."""
import json, os, hashlib, httpx, tinker
from .inkling_eval import ROOT,DIR,MODEL,tokenizer,rank,write,digest,board,HOLD
from . import object_store

SHA='3a7942aff9bdaf88dae6621177314d5c2a9723aa854c92b5277b0acaab037752'
CFG='57d0cf5c97642f8604766f3940adb82fa90441abbb6f622ef770d37dbcf9420c'
WEIGHTS='adapter_model.safetensors'
CONFIG='adapter_config.json'
PARENT=json.loads((ROOT/'inkling_extension.json').read_text())
EXPORT=DIR/'export'/(PARENT['state'].split('/')[2]+'_weights_ink-100000')
KEY=f'chess-trainer/inkling/adapters/{SHA}'


def verify():
    for name,sha in [(CONFIG,CFG),(WEIGHTS,SHA)]:
        p=EXPORT/name
        if not p.exists():
            EXPORT.mkdir(exist_ok=True,parents=True)
            if not object_store.download_file(KEY+'/'+name,str(p)):raise RuntimeError('missing export')
        if digest(p)!=sha:raise ValueError('wrong export')


def upload(rc,folder,name):
    dest=DIR/f'{name}_external.json'
    sha=digest(folder/WEIGHTS)
    if dest.exists():
        d=json.loads(dest.read_text())
        if d['sha']!=sha:raise ValueError('different adapter')
        return d['path']
    request=rc.external_weights_upload_start(MODEL,tinker.types.LoraConfig(rank=16)).result(timeout=60)
    if set(request.urls)!={WEIGHTS}:raise ValueError('unexpected file contract')
    for filename,url in request.urls.items():
        path=folder/filename
        print('sending',filename,flush=True)
        try:
            url.upload(str(path))
        except Exception:
            raise RuntimeError('upload transport error') from None
    path=rc.external_weights_upload_finish(request.upload_id).result(timeout=180).tinker_path
    write(dest,dict(sha=sha,path=path))
    rc.set_checkpoint_ttl_from_tinker_path(path,86400).result(timeout=40)
    return path


def sampler(service,path):
    trainer=service.create_training_client_from_state(path).result(timeout=120)
    return trainer.save_weights_and_get_sampling_client().result(timeout=120)


def roundtrip():
    verify()
    for name in (CONFIG,WEIGHTS):
        if not object_store.exists(KEY+'/'+name) and not object_store.upload_file(str(EXPORT/name),KEY+'/'+name):
            raise ValueError('backup failed')
    print('verified and backed up',flush=True)
    path=upload(tinker.RestClient(),EXPORT,'unchanged')
    service=tinker.ServiceClient()
    client=sampler(service,path)
    tok=tokenizer()
    original=service.create_sampling_client(model_path=PARENT['path']).result(timeout=90)
    rows=list(map(json.loads,HOLD.read_text().splitlines()))[:16]
    results=[]
    for c in (original,client):
        results.append([d for i in range(0,16,4) for d in rank(c,tok,[board(r) for r in rows[i:i+4]],'edit-parity')])
    delta=max(abs(a['scores'][m]-b['scores'][m]) for a,b in zip(*results) for m in a['scores'])
    flips=sum(a['pick']!=b['pick'] for a,b in zip(*results))
    write(ROOT/'inkedit_parity.json',dict(sha=SHA,parent=PARENT['path'],results=results,delta=delta,flips=flips,passed=not flips and delta<=.1))
    print('max delta',delta,'flips',flips)

if __name__=='__main__':
    roundtrip()
