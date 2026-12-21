"""A separate month and a counterbalanced trap for coordinate matching.

The queen stratum is especially useful: an alignment cue is sometimes
right, sometimes wrong, without even changing the identity of the piece.
"""
from collections import Counter
import io
import json
import random
import re
import sys
import chess
import numpy as np
import zstandard
from .inkling_check_swap import construct,validate,key,prompt,tokenizer,SWAP,PACK,boards
from .inkling_pass_audit import shortcuts, read
from .inkling_eval import ROOT, DIR, HOLD, digest, write

AUG='d8e9c900da9dbcd275a84e4fa08097fcca2c164ba183c04f2659929c10c8ab38'
OUT=ROOT/'inkpass_crossed.json'
GROUPS=['R+','N-','Q+','Q-']
PER=40


def group(row):
    b=validate(row)[0]
    letter=b.piece_at(chess.Move.from_uci(row['moves'][0]).from_square).symbol().upper()
    return letter+{-1:'-',0:'0',1:'+'}[int(np.sign(shortcuts([row])[0]))]


def build():
    source=DIR/'pass_aug.zst'
    if digest(source)!=AUG or OUT.exists():
        raise ValueError('wrong source or existing pack')
    seen={key(b) for r in json.loads(SWAP.read_text()) for b in validate(r)}
    seen.update(key(b) for r in json.loads(PACK.read_text()) for b in boards(r))
    for f in [HOLD]+[DIR/(s+'.jsonl') for s in ('pilot','extra','standard','conversion')]:
        with f.open() as stream:
            seen.update(' '.join(json.loads(s)['fen'].split()[:4]) for s in stream)
    rng=random.Random(901357)
    counts=Counter()
    samples=[]
    histories={r['history'] for r in json.loads(SWAP.read_text())}
    with source.open('rb') as data,zstandard.ZstdDecompressor().stream_reader(data) as stream:
        for line in io.TextIOWrapper(stream,errors='replace'):
            if not line.startswith('1. ') or '#' in line:
                continue
            san=re.sub(r'\{[^}]*\}|\d+\.+','',line).split()[:-1]
            candidates=[i for i in range(16,min(80,len(san))) if re.fullmatch('K[a-h][1-8]',san[i])]
            if not candidates:
                continue
            b=chess.Board()
            try:
                for m in san[:rng.choice(candidates)]:
                    b.push_san(m.rstrip('!?'))
            except ValueError:
                continue
            r=construct(b,seen,rng)
            if r is None or r['history'] in histories:
                continue
            g=group(r)
            if g not in GROUPS or counts[g]>=PER:
                continue
            samples.append(r)
            counts[g]+=1
            histories.add(r['history'])
            seen.update(map(key,validate(r)))
            if len(samples)==PER*len(GROUPS):
                break
    print(counts)
    if len(samples)!=PER*len(GROUPS):
        raise ValueError('missing strata')
    rng.shuffle(samples)
    write(OUT,samples)
    tokenize(samples)


def tokenize(samples):
    tok=tokenizer()
    ids=[prompt(tok,b,u,'pgn')[:-1] for r in samples for b in validate(r) for u in r['moves']]
    for seq in ids:
        if not all(tok.encode(tok.decode(seq)+c).ids==seq+[t] for c,t in (('+',10),('#',2))):
            raise ValueError('token seam')
    path=DIR/'pass_crossed.json'
    path.write_text(json.dumps(dict(pack=digest(OUT),ids=ids),separators=(',',':')))
    print('hashes',digest(OUT),digest(path),'prompts',len(ids),'tokens',sum(map(len,ids)))


CROSS_SHA='c4ce712a3cf52f9380162635a22d5f558c6c5cbafc74cf1564141111e6de0307'
SEQ_SHA='4a05dd244ec129de5857fe333f5fc3104eb0e6cf306ec7b2596e968e46d9f416'


def match_counts(rows):
    return np.array([[[int(k[-1]==m[-1])+int(k[-2]==m[-2]) for m in r['moves']]
                      for k in r['kings']] for r in rows])


def unit(x):
    length=np.linalg.norm(x)
    if not np.isfinite(length) or length<1e-10:
        raise ValueError('undefined direction')
    return x/length


def remove(v,u):
    return v-np.expand_dims(v@u,-1)*u


def fit(h,rows):
    # Both moves on the same board, checking minus not checking.
    # Fit in dual form so the only inverse is a 320 x 320 solve.
    def paired(a):
        return a[:,[0,1],[0,1]]-a[:,[0,1],[1,0]]
    x=paired(h).reshape(-1,h.shape[-1])
    c=paired(match_counts(rows)).ravel().astype(float)
    mean=unit(h.mean(axis=(0,1,2)))
    cue=unit(remove(c@x,mean))
    def project(correct):
        z=remove(x,cue) if correct else x
        gram=z@z.T
        w=z.T@np.linalg.solve(gram+np.eye(len(z))*gram.diagonal().mean(),np.ones(len(z)))
        w=remove(w,mean)
        if correct:
            w=remove(w,cue)
        return w/np.sqrt(np.mean((x@w)**2))
    plain,debiased=project(False),project(True)
    random=unit(remove(np.random.default_rng(30418).normal(size=len(mean)),mean))*np.linalg.norm(debiased)
    return np.stack([np.zeros_like(mean),plain,debiased,random]).astype('<f4')


def edits():
    from .inkling_pass_audit import fixtures
    rows,_=fixtures()
    h=read(3)[0][:,:,:,-1].astype(float)
    return fit(h,rows)


def fresh():
    if digest(OUT)!=CROSS_SHA:
        raise ValueError('changed challenge')
    rows=json.loads(OUT.read_text())
    cats=np.array([group(r) for r in rows])
    if Counter(cats)!=Counter({label:PER for label in GROUPS}):
        raise ValueError('unbalanced challenge')
    used=set()
    for r in json.loads(SWAP.read_text())+rows:
        for b in validate(r):
            if key(b) in used:
                raise ValueError('overlapping boards')
            used.add(key(b))
    return rows,cats


if __name__=='__main__':
    args=sys.argv[1:]
    if args==['build']:
        build()
    elif args==['freeze']:
        path=DIR/'pass_edits.npy'
        delta=edits()
        np.save(path,delta)
        print('edits',digest(path),np.linalg.norm(delta,axis=1))
    elif args==['tokenize']:
        tokenize(fresh()[0])
        if digest(DIR/'pass_crossed.json')!=SEQ_SHA:
            raise ValueError('prompt replay failed')
    elif args in ([],['save'],['pull'],['archive']):
        from .inkling_cross_audit import main
        main(args)
    else:
        raise SystemExit('unknown operation')
