"""Confirm or refute the discovery on a month held out in its entirety."""
import json
import numpy as np
from .inkling_crossed import CROSS_SHA, SEQ_SHA, GROUPS, fresh, edits
from .inkling_eval import DIR, ROOT, digest, write
from .inkling_pass_audit import (
    N, STAGES, GPU, MANIFEST, validate_archive, fixtures,
    read, norm, interaction, dual, exact, check_result,
)

EVIDENCE=ROOT/'inkpass_cross_evidence.json'
REPORT=ROOT/'inkpass_cross_results.json'
PATH=DIR/'passcross.npz'
EDITS_SHA='cd7460a5a8540dedced73c30b4c1a6d1875ab4ea1c310d354211c09fd4c4a6b2'


def payload():
    h,s,identity=validate_archive(PATH,3)
    original=json.loads(MANIFEST.read_text())['3']['identity']
    want={**original['files'],'pass_edits.npy':EDITS_SHA,'pass_crossed.json':SEQ_SHA}
    if identity['files']!=want or any(identity['sources'][name]!=original['sources'][name]
                 for name in ['inkling_inputs.py','inkling_layers.py','inkling_weights.py']):
        raise ValueError('core replay changed')
    with np.load(PATH) as cap:
        w,arms,out=cap['baseline'],cap['changes'],cap['interventions']
    if out.shape!=(640,4,4) or not np.isfinite(out).all() or not np.array_equal(out[:,0,0],s.reshape(-1,2)[:,1]):
        raise ValueError('bad intervention outputs')
    np.testing.assert_allclose(arms,edits(),rtol=1e-5,atol=1e-7)
    # The instrument returns [actual logp, actual logit, analytic dot product,
    # predicted logp]. Recompute dots from saved activations and rounded rows.
    rounded=bf16(w+arms)
    expected=h[:,:,:,-1].reshape(640,-1).astype(float)@rounded.astype(float).T
    np.testing.assert_allclose(expected,out[:,:,2],atol=.001)
    if np.max(np.abs(out[:,:,0]-out[:,:,3]))>.15:
        raise ValueError('analytical prediction failed')
    info=dict(identity=identity,pack=CROSS_SHA,logp=s.tolist(),interventions=out.tolist())
    return h,s,out,w,rounded,info


def bf16(x):
    """Round to nearest, ties to even, then expand to float32 again."""
    a=np.asarray(x,dtype='<f4').view('<u4')
    return ((a+0x7fff+((a>>16)&1))&0xffff0000).view('<f4')


def score(margins,groups,with_margins=True):
    def summary(a):
        both=int((a>0).all(1).sum())
        wrong=int((a<0).all(1).sum())
        return dict(n=len(a),both=both,wrong=wrong,boards=int((a>0).sum()),
                    positive=int((a.sum(1)>0).sum()),ties=int((a==0).sum()),
                    reversal_p=exact(both,both+wrong))
    stats={'all':summary(margins)}
    for g in GROUPS:
        stats[g]=summary(margins[groups==g])
    for tag,sign in [('misleading','-'),('helpful','+')]:
        stats[tag]=summary(margins[np.char.endswith(groups,sign)])
    if with_margins:
        stats['margins']=margins.tolist()
    return stats


def learn(train,held,groups):
    # Keep the *original* 80-game fit unchanged. Use no labels from the new month.
    d=interaction(norm(train[:N].astype(float)))
    test=norm(held.astype(float))
    m=test[:,[0,1],[0,1]]-test[:,[0,1],[1,0]]
    values=dual(d,m.reshape(-1,m.shape[-1])).sum(1).reshape(-1,2)
    return score(values,groups)


def coordinate_test(train,held,old,new):
    """Fit each direction on the same first 80; never mix months."""
    from .inkling_pass_audit import coordinates
    old_y,new_y=coordinates(old),coordinates(new)
    controls={}
    for feature,labels in old_y.items():
        def contrasts(h):
            x=norm(h.astype(float))
            if feature.startswith('kings'):
                return (x[:,0]-x[:,1]).mean(1)
            return (x[:,:,0]-x[:,:,1]).mean(1)
        fit=labels[:N]!=0
        evaluate=new_y[feature]!=0
        values=dual(contrasts(train[:N])[fit],contrasts(held)[evaluate])@labels[:N][fit]
        controls[feature]=[int((values*new_y[feature][evaluate]>0).sum()),len(values)]
    return controls


def analyze():
    rows,groups=fresh()
    h,s,out,w,rounded,info=payload()
    manifest=json.loads(EVIDENCE.read_text())
    if manifest['sha']!=digest(PATH) or any(manifest[k]!=v for k,v in info.items()):
        raise ValueError('mismatched capture')
    original,_=read(3)
    old,_=fixtures()
    result=dict(evidence=digest(EVIDENCE),discovery=digest(MANIFEST),layers={},arms={})
    for j in STAGES:
        result['layers'][str(j)]=learn(original[:,:,:,j],h[:,:,:,j],groups)
        result['layers'][str(j)]['coordinates']=coordinate_test(original[:,:,:,j],h[:,:,:,j],old,rows)
    for i,name in enumerate(('original','plain','corrected','sham')):
        vals=out[:,i,0].reshape(-1,2,2).astype(float)
        margins=vals[:,[0,1],[0,1]]-vals[:,[0,1],[1,0]]
        arm=score(margins,groups,False)
        arm['dot_rms']=float(np.mean((out[:,i,0]-out[:,i,3])**2)**.5)
        arm['norm']=float(np.linalg.norm(rounded[i]-w))
        arm['entries']=int(np.count_nonzero(rounded[i]!=w))
        result['arms'][name]=arm
    corrected=result['arms']['corrected']
    above=corrected['misleading']
    result['advance']=bool(above['both']>above['wrong'] and above['reversal_p']<.05 and all(
        corrected['all'][metric]>result['arms'][name]['all'][metric]
        for metric in ('both','boards') for name in ('original','sham')))
    return result


def archive():
    from . import object_store
    if EVIDENCE.exists():
        raise ValueError('evidence already sealed')
    *_,info=payload()
    if info['identity']['sources']['inkling_cross_worker.py']!=digest(GPU/'inkling_cross_worker.py'):
        raise ValueError('changed worker')
    sha=digest(PATH)
    key='chess-trainer/inkling/trace/'+sha+'.npz'
    if not object_store.exists(key) and not object_store.upload_file(str(PATH),key):
        raise RuntimeError('archive failed')
    if not object_store.exists(key):
        raise RuntimeError('archive not visible')
    write(EVIDENCE,dict(sha=sha,key=key,**info))
    print('archived',sha)


def main(args):
    if args==['archive']:
        return archive()
    if args==['pull']:
        from . import object_store
        read(3,True)
        if not PATH.exists():
            entry=json.loads(EVIDENCE.read_text())
            tmp=PATH.with_suffix('.partial')
            if not object_store.download_file(entry['key'],str(tmp)) or digest(tmp)!=entry['sha']:
                raise ValueError('wrong archive')
            tmp.replace(PATH)
    result=analyze()
    for name,s in {**result['layers'],**result['arms']}.items():
        print(name,'positives by stratum', [s[g]['positive'] for g in GROUPS],
              'total',s['all'],'misleading',s['misleading'],'RMS',s.get('dot_rms'))
    print('advance',result['advance'])
    if args==['save']:
        if REPORT.exists():
            raise ValueError('results already sealed')
        write(REPORT,result)
    elif REPORT.exists():
        check_result(result,json.loads(REPORT.read_text()))
