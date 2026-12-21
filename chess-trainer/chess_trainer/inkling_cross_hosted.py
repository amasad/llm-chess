"""Confirm the unedited marker behavior on the hosted sampler as well.

No labels are used at inference: exactly the 640 previously frozen prompts.
The separate GPU allocation stays in the budget even after early teardown.
"""
import json
import sys
import numpy as np
import tinker
from .inkling_check_swap import MARKERS, META, PARENT, MODEL, submit, collect
from .inkling_eval import ROOT, DIR, digest, BOOK, reserve, write
from .inkling_crossed import CROSS_SHA, SEQ_SHA, fresh, GROUPS
from .inkling_cross_audit import score
from .run_status import RunStatus

DEST=ROOT/'inkpass_cross_hosted.json'
IDENTITY=dict(META,pack=CROSS_SHA,inputs=SEQ_SHA)


def evaluate(rs):
    path=DIR/'pass_crossed.json'
    if digest(path)!=SEQ_SHA or tinker.__version__!=META['sdk']:
        raise ValueError('changed inputs')
    raw=json.loads(path.read_text())
    if raw['pack']!=CROSS_SHA or len(raw['ids'])!=640:
        raise ValueError('wrong pack')
    doc=json.loads(DEST.read_text()) if DEST.exists() else dict(identity=IDENTITY,scores=[])
    if doc['identity']!=IDENTITY:
        raise ValueError('cannot reuse different experiment')
    scores=doc['scores']
    if len(scores)==640:
        return
    svc=tinker.ServiceClient()
    client=svc.create_sampling_client(model_path=PARENT['path']).result(timeout=90)
    if client.get_base_model()!=MODEL:
        raise ValueError('wrong base')
    while len(scores)<640:
        i=len(scores)
        ids=[p+[198] for p in raw['ids'][i:i+(64 if i else 1)]]
        # Permit at most $0.10 total for this comparison, including any
        # interrupted attempts. Keep the existing $84 token guard as well.
        name='inkpass-confirm'
        reserved=sum(r[2] for r in json.loads(BOOK.read_text()) if r[0]==name)
        tokens=sum(len(p)+5 for p in ids)
        host=json.loads((ROOT/'inkpass_host.json').read_text())
        if reserved+tokens*.15>100000 or 2*(host['token_reservations_usd']+.10)+host['exposure_usd']+15>100:
            raise RuntimeError('confirmation budget')
        reserve(name,tokens,.15)
        pending=[submit(client,p,MARKERS) for p in ids]
        scores.extend([collect(f,len(p),MARKERS)[-2:] for p,f in zip(ids,pending,strict=True)])
        write(DEST,doc)
        rs.update(step=len(scores),phase='unchanged sampler')


def audit():
    _,cats=fresh()
    if digest(DEST)!='e5c24b5e2598130b2de30235f5417978fa82d99a7fade548bf30a3603ae28b85':
        raise ValueError('unexpected August hosted scores')
    doc=json.loads(DEST.read_text())
    values=np.asarray(doc['scores'])
    if doc['identity']!=IDENTITY or values.shape!=(640,2) or not np.isfinite(values).all():
        raise ValueError('incomplete scores')
    result={}
    for i,marker in enumerate(('#','+')):
        v=values[:,i].reshape(160,2,2)
        result[marker]=score(v[:,[0,1],[0,1]]-v[:,[0,1],[1,0]],cats,False)
    return result


if __name__=='__main__':
    if sys.argv[1:]==['evaluate']:
        rs=RunStatus('inkpassconfirm',kind='bench',total_steps=640,phase='one prefix')
        try:
            evaluate(rs)
            audit()
            rs.finish(step=640,note='Hosted confirmation sealed')
        except Exception as exc:
            rs.fail(type(exc).__name__)
            raise
    for marker,s in audit().items():
        print(marker, [s[g]['positive'] for g in GROUPS],s['all'],s['misleading'])
