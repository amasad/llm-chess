"""Isolate progress between wins from detection of immediate draws.

Fit on one piece only. The two new output rows are the entire learned
intervention. No changes to hidden layers or new model inputs are needed.
"""
import json
import random
from pathlib import Path

import chess
import numpy as np

from . import inkling_end_play as direct
from . import inkling_end_search as search
from .inkling_end_board import ROOT, DIR, INDEX, REPS, SYMMETRIES, PIECES, board, digest
from .inkling_end_data import checked, archive, trace, bf16, TEACHER_SHA
from .inkling_end_fit import score, ALT
from .inkling_end_teacher import LABELS, STARTS, tables

PLAN=ROOT/'INKLING_END_PROGRESS.md'
PACK=ROOT/'inkend_progress_starts.json'
FROZEN=ROOT/'inkend_progress_frozen.json'
PATCH=DIR/'pass_end_progress.npz'
SHAMS=tuple(f'{s}{i+1}' for s in ('random','permuted') for i in range(3))
ARMS=('native',*SHAMS,'edit')
CONTROLS=('native','constant',*SHAMS)


def visited(kind):
    """Exclude every previously recorded decision board, not only starts."""
    used=set()
    for starts,games in [(STARTS,direct.GAMES),(search.PACK,search.GAMES)]:
        pack=json.loads(starts.read_text())[kind]
        data=json.loads(games.read_text())['domains'][kind]['games']
        for lines in data.values():
            for row,line in zip(pack,lines,strict=True):
                b=chess.Board(row['fen'])
                for u in line['moves'].split():
                    if b.turn:
                        used.add(INDEX[b.king(0),b.king(1),chess.msb(b.queens|b.rooks)])
                    b.push_uci(u)
    return used


def sample():
    rng=random.Random(4152028)
    packs={}
    with tables() as tb:
        for kind in PIECES:
            used=visited(kind)
            indices=list(range(len(REPS)))
            rng.shuffle(indices)
            rows=[]
            for i in indices:
                if i in used:
                    continue
                b=board(kind,REPS[i],chess.WHITE)
                if not b.is_valid():
                    continue
                dtz=tb.probe_dtz(b)
                if dtz>=9:
                    t=rng.choice(SYMMETRIES)
                    oriented=board(kind,[t[s] for s in REPS[i]],chess.WHITE)
                    if tb.probe_dtz(oriented)!=dtz:
                        raise ValueError('orientation changed the answer')
                    rows.append(dict(fen=oriented.fen(),dtz=dtz))
                if len(rows)==256:
                    break
            if len(rows)!=256:
                raise ValueError('incomplete pack')
            packs[kind]=rows
    return packs


def solve(x,old,distances,seed):
    rng=np.random.default_rng(seed)
    d=np.asarray(distances)
    keep=d>0
    y=-np.log(d[keep]+2)
    y-=y.mean()
    # All shuffles use exactly the same examples and Gram matrix.
    targets=np.column_stack([y]+[rng.permutation(y) for _ in range(3)])
    a=x[keep].astype('f8')
    a-=a.mean(0)
    gram=a.T@a
    gram.flat[::len(gram)+1]+=.001*np.trace(gram)/len(gram)
    directions=np.linalg.solve(gram,a.T@targets).T
    edit,*shuffles=bf16(np.stack((directions,-directions),axis=1))
    delta=np.linalg.norm(edit-old)
    noise=rng.normal(size=(3,*old.shape))
    randoms=bf16(old+noise*(delta/np.linalg.norm(noise,axis=(1,2),keepdims=True)))
    np.testing.assert_allclose(np.linalg.norm(randoms-old,axis=(1,2)),delta,rtol=.002)
    return np.stack([old,*randoms,*shuffles,edit])


def fit(pull=False):
    labels=checked(LABELS,TEACHER_SHA)
    result={}
    for j,kind in enumerate(PIECES):
        x,head,_=trace(kind,'pull' if pull else None)
        result[ALT[kind]]=solve(x,head,labels[kind],17127+j)
    return result


def identity():
    return dict(protocol=digest(PLAN),source=digest(Path(__file__)),arms=list(ARMS),
                patch=digest(PATCH),starts=digest(PACK),teacher=TEACHER_SHA,
                fitted_on=ALT,previous=[digest(direct.GAMES),digest(search.GAMES)],
                traces={k:json.loads((ROOT/f'inkend_{k}_archive.json').read_text())['sha']
                        for k in PIECES})


def freeze():
    if FROZEN.exists():
        raise ValueError('already frozen; use the verification command')
    search.seal(PACK,sample())
    rows=fit()
    if PATCH.exists():
        with np.load(PATCH) as existing:
            for k,v in rows.items():
                np.testing.assert_array_equal(existing[k],v)
    else:
        np.savez(PATCH,**rows)
    archive(PATCH,'save')
    search.seal(FROZEN,identity())
    print('sealed',digest(FROZEN))


def project(x,rows):
    if not np.isfinite(rows).all() or not np.array_equal(rows,bf16(rows)):
        raise ValueError('bad weight edit')
    logits=bf16(x@rows.reshape(-1,x.shape[1]).T)
    return score(logits.reshape(len(x),len(ARMS),2))


def readouts():
    if identity()!=json.loads(FROZEN.read_text()):
        raise ValueError('evidence changed')
    with np.load(PATCH) as patches:
        for kind in PIECES:
            x,head,_=trace(kind)
            rows=patches[kind]
            np.testing.assert_array_equal(rows[0],head)
            yield kind,dict(zip(ARMS,project(x,rows).T,strict=True),
                            constant=np.zeros(len(x)),geometry=direct.geometry())


if __name__=='__main__':
    freeze()
