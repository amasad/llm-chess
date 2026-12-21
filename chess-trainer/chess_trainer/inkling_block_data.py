"""Content-addressed blocker evidence. Keep discovery and confirmation separate."""
import json
import sys
from pathlib import Path
import numpy as np
from .inkling_blockers import PACK, INPUTS, DIR, ROOT, digest, write, SPLIT

GAMES='de73ef720f70ac306f023b3b5680b370128bd2cff341c26a5b125b8b7cbf1eeb'
TOKENS='e86cb761e15c13cdf1c982c0e8821ef0e08c542d23adcd546d080786307d4910'
GPU=Path(__file__).resolve().parents[1]/'gpu_box'
FROZEN=ROOT/'inkblock_frozen.json'
DELTA=DIR/'pass_block_delta.npz'


def games(tag):
    if digest(PACK)!=GAMES:
        raise ValueError('changed games')
    month={'fit':'07','blind':'06'}[tag]
    rows=[r for r in json.loads(PACK.read_text()) if r['month']==month]
    if len(rows)!=SPLIT[month] or len({r['game'] for r in rows})!=len(rows):
        raise ValueError('wrong sample size')
    return rows


def receipt(tag):
    return ROOT/f'inkblock_{tag}.json'


def restore_delta():
    """Restore the frozen file by hash; never replace it with a fresh fit."""
    sha=json.loads(FROZEN.read_text())['delta']
    if not DELTA.exists():
        from . import object_store
        tmp=DELTA.with_suffix('.partial')
        if not object_store.download_file(f'chess-trainer/inkling/trace/{sha}.npz',str(tmp)) or digest(tmp)!=sha:
            raise ValueError('bad delta download')
        tmp.replace(DELTA)
    if digest(DELTA)!=sha:
        raise ValueError('delta changed')


def trace(tag,archive=False,pull=False):
    if tag=='blind' and not FROZEN.is_file():
        raise ValueError('freeze the intervention first')
    n=4*len(games(tag))
    path=DIR/f'pass_block_{tag}.npz'
    ptr=receipt(tag)
    if pull and not path.exists():
        from . import object_store
        meta=json.loads(ptr.read_text())
        DIR.mkdir(exist_ok=True,parents=True)
        tmp=path.with_suffix('.partial')
        if not object_store.download_file(meta['key'],str(tmp)) or digest(tmp)!=meta['sha']:
            raise ValueError('bad download')
        tmp.replace(path)
    sha=digest(path)
    with np.load(path,allow_pickle=False) as src:
        info=json.loads(str(src['identity']))
        arrays={k:src[k] for k in src.files if k!='identity'}
    shapes={'scores':(n,2),'bank':(n,5,2304),'stages':(n,5,2304),'query':(2304,),'scale':(2304,),'row':(2304,)}
    for k,shape in shapes.items():
        if arrays[k].shape!=shape or not np.isfinite(arrays[k]).all():
            raise ValueError('bad data: '+k)
    base=json.loads((ROOT/'inkpass_evidence.json').read_text())['3']['identity']
    if info['files']!={**base['files'],INPUTS.name:TOKENS} or info['stages']!=[5,17,29,41,48]:
        raise ValueError('wrong model or inputs')
    if archive and any(digest(GPU/k)!=v for k,v in info['sources'].items()):
        raise ValueError('worker changed')
    if any(info['sources'][k]!=base['sources'][k] for k in ('inkling_inputs.py','inkling_weights.py','inkling_layers.py')):
        raise ValueError('changed forward pass')
    key=f'chess-trainer/inkling/trace/{sha}.npz'
    metadata=dict(sha=sha,key=key,identity=info,pack=GAMES)
    if archive and not ptr.exists():
        from . import object_store
        if not object_store.exists(key) and not object_store.upload_file(str(path),key):
            raise ValueError('archive failed')
        if not object_store.exists(key):
            raise ValueError('missing archive')
        write(ptr,metadata)
    if metadata!=json.loads(ptr.read_text()):
        raise ValueError('evidence mismatch')
    return arrays


if __name__=='__main__':
    if sys.argv[1:]==['pull','delta']:
        restore_delta()
        print('delta verified')
        sys.exit(0)
    mode,tag=sys.argv[1:]
    if mode not in ('archive','pull'):
        raise SystemExit('archive|pull fit|blind')
    arr=trace(tag,mode=='archive',mode=='pull')
    print(tag,arr['scores'].shape,'verified')
