"""Pin model, tokenizer and activations. The CPU replay only needs two rows."""
import json
import sys
from pathlib import Path

import numpy as np
from .inkling_end_board import DIR, ROOT, REPS, PIECES, digest, INPUT
from .inkling_eval import write
from .inkling_cross_audit import bf16

INPUT_SHA='67d43f959edf6f490e8daa65f7dc6eebaabd7830538256d2d9c219f771596558'
START_SHA='85ebd05dd3652e04791cc1bffc81bbe4c146742c85feaae9965a103a5466b464'
TEACHER_SHA='c4426a2037992ffe709bb5657d0405288c016b795ab829374600c0cb0a33b0e9'
GPU=Path(__file__).resolve().parents[1]/'gpu_box'


def checked(path, expected):
    if digest(path)!=expected:
        raise ValueError('changed evidence: '+path.name)
    return json.loads(path.read_text())


def archive(path, mode):
    """Write one digest-addressed blob. Never overwrite a sealed receipt."""
    from . import object_store
    meta=ROOT/('ink'+path.stem.removeprefix('pass_')+'_archive.json')
    if mode=='pull' and not path.exists():
        receipt=json.loads(meta.read_text())
        tmp=path.with_suffix('.partial')
        if not object_store.download_file(receipt['key'],str(tmp)) or digest(tmp)!=receipt['sha']:
            raise ValueError('archive download failed')
        tmp.replace(path)
    sha=digest(path)
    key=f'chess-trainer/inkling/trace/{sha}.npz'
    if mode=='save' and not meta.exists():
        if not object_store.exists(key) and not object_store.upload_file(str(path),key):
            raise ValueError('archive upload failed')
        tmp=path.with_suffix('.verify')
        if not object_store.download_file(key,str(tmp)) or digest(tmp)!=sha:
            raise ValueError('archive readback failed')
        tmp.unlink()
        write(meta,dict(sha=sha,key=key))
    if json.loads(meta.read_text())!=dict(sha=sha,key=key):
        raise ValueError('wrong archive')
    print(path.name,sha,flush=True)


def trace(kind,mode=None):
    if kind not in PIECES:
        raise ValueError('invalid material')
    path=DIR/f'pass_end_{kind}.npz'
    if mode=='pull':
        archive(path,mode)
    with np.load(path,allow_pickle=False) as f:
        info=json.loads(str(f['identity']))
        if str(f['kind'])!=kind:
            raise ValueError('wrong material')
        x,rows,raw=f['x'].astype('f4'),f['rows'],f['raw']
    base=json.loads((ROOT/'inkblock_fit.json').read_text())['identity']
    sources={name:base['sources'][name] for name in ('inkling_inputs.py','inkling_weights.py','inkling_layers.py')}
    sources['inkling_end_trace.py']=digest(GPU/'inkling_end_trace.py')
    files={k:v for k,v in base['files'].items() if k!='pass_blockers.json'}
    if (info['sources']!=sources or info['files']!={**files,INPUT.name:INPUT_SHA} or
            info['batch']!=1536 or x.shape!=(len(REPS),2304) or rows.shape!=(2,2304)
            or raw.shape!=(len(x),2) or not all(np.isfinite(y).all() for y in (x,rows,raw))):
        raise ValueError('incompatible activation archive')
    # Narrow BF16 GPU GEMMs can round partial sums, especially near zero.
    # This is an independent CPU sanity check, not the strict no-op: the
    # GPU worker separately requires byte-exact replay at the same width,
    # then uses the *full* vocabulary width for all actual game scores.
    err=abs(bf16(x@rows.T)-raw)
    if np.max(err)>.15 or np.sqrt(np.mean(err**2))>.03:
        raise ValueError('original projection failed')
    if mode=='save':
        archive(path,mode)
    elif mode is None:
        receipt=json.loads((ROOT/f'inkend_{kind}_archive.json').read_text())
        if digest(path)!=receipt['sha']:
            raise ValueError('changed trace')
    return x,rows,raw


if __name__=='__main__':
    mode,kind=sys.argv[1:]
    if mode not in ('pull','save'):
        raise SystemExit('use save|pull Q|R')
    trace(kind,mode)
