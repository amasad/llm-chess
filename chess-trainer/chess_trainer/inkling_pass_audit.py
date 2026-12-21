"""Analyze the counterfactual, not just the model's favorite move.

All fitting is confined to the first half of the swap pack. The held-out
unit is a whole game, never an individual board or a marker. No network
access by default, and no provider training calls in any mode.
"""
import json
import math
from pathlib import Path
import sys
import numpy as np
import chess
from .inkling_check_swap import SWAP, SWAP_SHA, DEST, COUNT, validate, META
from .inkling_eval import ROOT, DIR, digest, write

STAGES = [5,17,29,41,48]
N = COUNT//2
REFERENCE = '028f447026c5cf9dcd51c6c6dd5f1c7098c188bb2387b55351e9e6ecaf2af4bc'
MANIFEST=ROOT/'inkpass_evidence.json'
REPORT=ROOT/'inkpass_results.json'
GPU=Path(__file__).resolve().parents[1]/'gpu_box'


def fixtures():
    if digest(SWAP)!=SWAP_SHA or digest(DEST)!=REFERENCE:
        raise ValueError('pack or hosted scores changed')
    doc=json.loads(DEST.read_text())
    rows=json.loads(SWAP.read_text())
    if doc['identity']!=META or len({r['history'] for r in rows})!=COUNT:
        raise ValueError('unverified references')
    for row in rows:
        validate(row)
    return rows,np.array(doc['scores'])


def coordinates(rows):
    # The pair orientation is arbitrary. Keep that same orientation when
    # fitting on king differences and when predicting their signs.
    labels={}
    for key in ('kings','moves'):
        for axis,fn in (('file',chess.square_file),('rank',chess.square_rank)):
            xy=np.array([[fn(chess.Move.from_uci(u).to_square) for u in r[key]] for r in rows])
            labels[key+'_'+axis]=np.sign(xy[:,0]-xy[:,1])
    return labels


def norm(h):
    return h/np.sqrt(np.mean(h*h,axis=-1,keepdims=True)+1e-6)


def interaction(h):
    # Axis 1 is the defending king, axis 2 is the attacking move. A
    # feature that depends on only one of the two is eliminated exactly.
    return (h[:,0,0]-h[:,0,1])-(h[:,1,0]-h[:,1,1])


def exact(k,n):
    return min(1.,2*sum(math.comb(n,j) for j in range(min(k,n-k)+1))/2**n)


def dual(train,test):
    gram=train@train.T
    if np.trace(gram)<=0:
        raise ValueError('no contrast to decode')
    return np.linalg.solve(gram+np.eye(len(train))*np.diag(gram).mean(),train@test.T).T


def control(x,y):
    a=(np.arange(len(x))<N)&(y!=0)
    b=(np.arange(len(x))>=N)&(y!=0)
    margins=(dual(x[a],x[b])@y[a])*y[b]
    return [int((margins>0).sum()),len(margins)]


def readout(h,labels):
    # Fit a probe by linear ridge regression in the small game-by-game
    # Gram matrix. Random signs test the same probe, not the test labels.
    h=norm(h.astype(float))
    d=interaction(h)
    coeffs=dual(d[:N],d[N:])
    dots=coeffs.sum(1)
    k=int((dots>0).sum())
    rand=np.random.default_rng(842).choice([-1,1],size=(N,2000))
    null=(coeffs@rand>0).sum(0)
    margins=h[N:,[0,1],[0,1]]-h[N:,[0,1],[1,0]]
    ranks=dual(d[:N],margins.reshape(-1,h.shape[-1])).sum(1).reshape(-1,2)
    np.testing.assert_allclose(dots,ranks.sum(1),atol=1e-9)
    details={name:control((h[:,0]-h[:,1]).mean(1) if name.startswith('kings')
                          else (h[:,:,0]-h[:,:,1]).mean(1),y) for name,y in labels.items()}
    return dict(controls=details,correct=k,ties=int(sum(dots==0)),p=exact(k,len(dots)),
                null95=np.percentile(null,[2.5,97.5]).tolist(),
                both=int((ranks>0).all(1).sum()),wrong_both=int((ranks<0).all(1).sum()),
                boards=int((ranks>0).sum()),margins=ranks.tolist())


def compare(s,hosted):
    if s.shape!=(COUNT,2,2,2) or not np.isfinite(s).all() or s.max()>0:
        raise ValueError('invalid log probabilities')
    result={}
    for i,c in enumerate(('#','+')):
        a,b=s[...,i],hosted[...,i]
        m=a[:,[0,1],[0,1]]-a[:,[0,1],[1,0]]
        n=b[:,[0,1],[0,1]]-b[:,[0,1],[1,0]]
        result[c]=dict(r=float(np.corrcoef(a.ravel(),b.ravel())[0,1]),
                    rms=float(np.mean((a-b)**2)**.5),rank_agreement=int((m*n>0).sum()),
                    sign_agreement=int((m.sum(1)*n.sum(1)>0).sum()),
                    positive=int((m.sum(1)>0).sum()),both=int((m>0).all(1).sum()),
                    wrong=int((m<0).all(1).sum()),correct=int((m>0).sum()),
                    test_positive=int((m[N:].sum(1)>0).sum()))
    result['approximate']=min(result[x]['r'] for x in ('+','#'))>=.90 and result['+']['rank_agreement']>=288
    result['matched_sign']=result['approximate'] and result['+']['sign_agreement']>=144
    return result


def validate_archive(p,passes):
    with np.load(p,allow_pickle=False) as data:
        h,s,identity=data['states'],data['logp'],json.loads(str(data['identity']))
    if identity['passes']!=passes or h.shape!=(640,13+12*passes,2304) or s.shape!=(640,2):
        raise ValueError('invalid dimensions')
    if not np.isfinite(h).all() or not np.isfinite(s).all() or np.max(s)>0:
        raise ValueError('nonfinite measurements')
    return h.reshape(COUNT,2,2,*h.shape[1:]),s.reshape(COUNT,2,2,2),identity


def archive(passes):
    from . import object_store
    path=DIR/f'pass{passes}.npz'
    h,s,identity=validate_archive(path,passes)
    for name in ['inkling_inputs.py','inkling_layers.py','inkling_trace.py','inkling_weights.py']:
        if identity['sources'][name]!=digest(GPU/name):
            raise ValueError('worker source changed')
    if identity['files']['pass_inputs.json']!=digest(DIR/'pass_inputs.json'):
        raise ValueError('unexpected prompts')
    doc=json.loads(MANIFEST.read_text()) if MANIFEST.exists() else {}
    sha=digest(path)
    key='chess-trainer/inkling/trace/'+sha+'.npz'
    if str(passes) in doc and doc[str(passes)]['sha']!=sha:
        raise ValueError('refusing to overwrite previous evidence')
    if not object_store.exists(key) and not object_store.upload_file(str(path),key):
        raise RuntimeError('archive failed')
    if not object_store.exists(key):
        raise RuntimeError('archive not visible')
    lengths=list(map(len,json.loads((DIR/'pass_inputs.json').read_text())['ids']))
    doc[str(passes)]=dict(sha=sha,key=key,identity=identity,logp=s.tolist(),lengths=lengths)
    write(MANIFEST,doc)
    print('archived',passes,sha)


def read(passes,fetch=False):
    path=DIR/f'pass{passes}.npz'
    entry=json.loads(MANIFEST.read_text())[str(passes)]
    if not path.exists() and fetch:
        from . import object_store
        DIR.mkdir(parents=True,exist_ok=True)
        tmp=path.with_suffix('.partial')
        if not object_store.download_file(entry['key'],str(tmp)) or digest(tmp)!=entry['sha']:
            raise RuntimeError('archive download failed')
        tmp.replace(path)
    if digest(path)!=entry['sha']:
        raise ValueError('incorrect evidence')
    h,s,identity=validate_archive(path,passes)
    if identity!=entry['identity'] or not np.array_equal(s,entry['logp']):
        raise ValueError('changed metadata or scores')
    return h,s


def shortcuts(rows):
    # Refer to the positions, not the probe predictions, when grouping.
    # Rank/file matches can be counted from the final two PGN move stems
    # without computing anything about how each piece moves.
    matches=np.array([[[int(k[-1]==m[-1])+int(k[-2]==m[-2]) for m in r['moves']]
                       for k in r['kings']] for r in rows])
    return interaction(matches)


def strata(row,groups):
    margins=np.array(row['margins'])
    row['strata']={}
    for name,ix in groups.items():
        row['strata'][name]=[int((margins[ix].sum(1)>0).sum()),int(ix.sum())]


def analyze(fetch=False):
    rows,hosted=fixtures()
    labels=coordinates(rows)
    h,s=read(3,fetch)
    strength=shortcuts(rows)[N:]
    lengths=np.array(json.loads(MANIFEST.read_text())['3']['lengths']).reshape(COUNT,2,2)[N:]
    groups={'equal':lengths[:,0,0]==lengths[:,1,0],
            'aligned':strength>0,'opposed':strength<0,'tie':strength==0}

    result={'hosted':compare(hosted,hosted),'3':compare(s,hosted),'layers':{}}
    for stage in range(h.shape[-2]):
        row=readout(h[:,:,:,stage,:],labels)
        if stage in STAGES:
            strata(row,groups)
            row['adjusted_p']=min(1.,len(STAGES)*row['p'])
        else:
            row.pop('margins')
        result['layers'][str(stage)]=row
    for i in (1,2):
        if str(i) in json.loads(MANIFEST.read_text()):
            a,b=read(i,fetch)
            # The prefix up to and including the last shared pass should
            # agree when all we changed is the number of loop iterations.
            if not np.array_equal(h[:,:,:,:6+12*i],a[:,:,:,:6+12*i]):
                raise ValueError('bypass changed a shared state')
            result[str(i)]=compare(b,hosted)
            result[str(i)]['final_probe']=readout(a[:,:,:,-1],labels)
    result['evidence']=digest(MANIFEST)
    return result


def display(result):
    for mode in ('hosted','3','2','1'):
        if mode not in result:
            continue
        data=result[mode]
        print(mode,{k:v for k,v in data.items() if k!='final_probe'})
        if 'final_probe' in data:
            print('final', {k:v for k,v in data['final_probe'].items() if k!='margins'})
    print('stage | coordinates (king file/rank, move file/rank) | right | both | wrong both | adjusted p')
    for stage,row in result['layers'].items():
        if int(stage) in STAGES:
            print(stage,*row['controls'].values(),row['correct'],row['both'],row['wrong_both'],row['adjusted_p'],row['strata'])
    print('Exploratory correct by layer: ',[v['correct'] for v in result['layers'].values()])


def check_result(result,saved):
    """Verify the full tree, tolerating only floating point round-off."""
    if isinstance(saved,dict):
        if result.keys()!=saved.keys():
            raise ValueError('report keys changed')
        for k in saved:
            check_result(result[k],saved[k])
    elif isinstance(saved,(float,list)):
        np.testing.assert_allclose(result,saved,atol=1e-9,rtol=1e-9)
    elif result!=saved:
        raise ValueError('derived result changed')


if __name__=='__main__':
    args=sys.argv[1:]
    if args and args[0]=='archive':
        for p in args[1:]:
            archive(int(p))
    elif args in ([],['pull'],['save']):
        result=analyze(args==['pull'])
        display(result)
        if args==['save']:
            if REPORT.exists():
                raise ValueError('refusing to overwrite sealed report')
            write(REPORT,result)
        elif REPORT.exists():
            check_result(result,json.loads(REPORT.read_text()))
    else:
        raise SystemExit('offline audit, pull, save, or archive <pass count>')
