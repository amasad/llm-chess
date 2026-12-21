"""Seven-ply endgame experiment. No tablebase queries in the search.

We can run a whole layer of the search tree at once because we know
every possible input. A transposition is shared only within a depth.
There is no fixed point iteration, opening book or mate-distance input.
"""
import json
import random
from dataclasses import dataclass

import chess
import numpy as np

from .inkling_end_board import board, INDEX, REPS, ROOT, PIECES, digest
from .inkling_end_data import checked, START_SHA
from .inkling_end_teacher import STARTS, tables
from .inkling_end_play import (ARMS, FROZEN, SCORES, defender, geometry, projections,
                               play, comparison, summary, write)

PLAN=ROOT/'INKLING_END_SEARCH.md'
PACK=ROOT/'inkend_search_starts.json'
GAMES=ROOT/'inkend_search_games.json'
N=len(REPS)


def new_starts():
    old=checked(STARTS,START_SHA)
    rng=random.Random(4152027)
    packs={}
    with tables() as tb:
        for kind in PIECES:
            used={r['fen'] for r in old[kind]}
            order=list(range(N))
            rng.shuffle(order)
            pack=[]
            for i in order:
                b=board(kind,REPS[i],chess.WHITE)
                if not b.is_valid() or b.fen() in used:
                    continue
                dtz=tb.probe_dtz(b)
                if dtz>7:
                    pack.append(dict(fen=b.fen(),dtz=dtz))
                if len(pack)==256:
                    break
            if len(pack)!=256:
                raise ValueError('not enough starts')
            packs[kind]=pack
    return packs


@dataclass
class Graph:
    white: np.ndarray
    black: np.ndarray
    mate: np.ndarray
    stale: np.ndarray


def graph(kind):
    """Edges are generated from the rules of chess and nothing else.

    Repeating the last legal move for padding cannot change a min or max.
    N is the special draw node (bare kings). An impossible White position
    is never a child, because Black may not leave its king in check.
    """
    def matrix(rows):
        out=np.full((N,max(map(len,rows))),N,dtype=np.int32)
        for i,row in enumerate(rows):
            if row:
                out[i,:len(row)]=row
                out[i,len(row):]=row[-1]
        if out.min()<0:
            raise ValueError('invalid edge')
        return out
    white,black,mate,stale=[],[],[],[]
    for i,t in enumerate(REPS):
        k,w,p=map(int,t)
        b=board(kind,t)
        replies=[N if m.to_square==p else INDEX[m.to_square,w,p] for m in b.legal_moves]
        black.append(replies)
        if not replies:
            (mate if b.is_check() else stale).append(i)
        moves=[]
        if not b.is_check():
            b.turn=chess.WHITE
            for m in b.legal_moves:
                to=m.to_square
                moves.append(INDEX[k,to,p] if m.from_square==w else INDEX[k,w,to])
        white.append(moves)
    return Graph(matrix(white),matrix(black),np.array(mate),np.array(stale))


def backup(g,leaves,rounds=3):
    """Each round adds one Black move and one White move to every root."""
    if leaves.shape[0]!=N or not np.isfinite(leaves).all() or abs(leaves).max()>=90:
        raise ValueError('bad leaf scores')
    v=np.array(leaves,dtype='f8')
    for depth in range(rounds+1):
        if depth:
            w=np.append(v,-100.)[g.white].max(1)
            v=np.append(w,-100.)[g.black].min(1)
        # A terminal closer to the root gets a slightly higher mate score.
        v[g.mate]=100+depth
        v[g.stale]=-100.
    return v


def policies(kind,values):
    g=graph(kind)
    arms=dict(zip(ARMS,values.T,strict=True),constant=np.zeros(N),geometry=geometry())
    return {**{name:backup(g,v) for name,v in arms.items()},'direct':arms['edit']}


def report(games,rows):
    result=summary(games,rows)
    wins={k:np.array([g['end']=='checkmate' for g in lines]) for k,lines in games.items()}
    result['versus']['constant']=comparison(wins['edit'],wins['constant'])
    result['passed']=all(c['pp']>=10 and c['p']<.05/8 for c in result['versus'].values())
    return result


def seal(path,obj):
    if path.exists():
        if json.loads(path.read_text())!=obj:
            raise ValueError(f'changed {path.name}')
    else:
        write(path,obj)


def evaluate():
    starts=new_starts()
    seal(PACK,starts)
    domains={}
    values=projections()
    with tables() as tb:
        defend=defender(tb)
        for kind in PIECES:
            rows=starts[kind]
            games={}
            for name,policy in policies(kind,values[kind]).items():
                lines=[play(kind,r['fen'],policy,defend) for r in rows]
                games[name]=lines
                print(kind,name,sum(g['end']=='checkmate' for g in lines),flush=True)
            result=report(games,rows)
            print(kind,result,flush=True)
            domains[kind]=dict(summary=result,games=games)
    seal(GAMES,dict(protocol=digest(PLAN),starts=digest(PACK),frozen=digest(FROZEN),
                    scores=digest(SCORES),domains=domains))


if __name__=='__main__':
    evaluate()
