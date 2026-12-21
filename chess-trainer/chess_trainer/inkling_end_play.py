"""Play actual games. The attacker sees only options and model outputs.

The score cache contains one network evaluation per possible input, never a
tablebase value. Neither policy uses history for ranking. The referee keeps
history for termination and allows Black to claim a threefold repetition.
"""
from functools import lru_cache
import json

import chess
import numpy as np

from .inkling_end_board import INDEX, REPS, ROOT, PIECES, digest, DIR
from .inkling_end_teacher import tables, STARTS
from .inkling_end_data import checked, START_SHA, GPU
from .inkling_end_fit import FROZEN, PATCH, ARMS, ALT
from .inkling_eval import write
from .inkling_pass_audit import exact

GAMES=ROOT/'inkend_games.json'
SCORES=DIR/'pass_end_scores.npz'
LIMIT=64


def position(b,kind):
    if b.turn or len(b.piece_map())!=3:
        raise ValueError('not a defender-to-move afterstate')
    p,=b.pieces(PIECES[kind],chess.WHITE)
    i=int(INDEX[b.king(chess.BLACK),b.king(chess.WHITE),p])
    if i<0:
        raise ValueError('illegal placement')
    return i


@lru_cache(maxsize=80000)
def options(kind,fen):
    b=chess.Board(fen)
    pairs=[]
    for m in b.legal_moves:
        b.push(m)
        pairs.append((m.uci(),position(b,kind)))
        b.pop()
    return sorted(pairs)


def attacker(b,kind,values):
    if not b.turn:
        raise ValueError('black cannot use the attacker')
    moves=options(kind,b.board_fen()+' w - - 0 1')
    return max(moves,key=lambda entry:values[entry[1]])[0]


def geometry():
    """Simple comparison: drive the king to the edge and bring ours near."""
    k,w,p=REPS.T
    def distance(a,b):
        return np.maximum(abs(a%8-b%8),abs(a//8-b//8))
    edge=np.minimum.reduce([k%8,7-k%8,k//8,7-k//8])
    return -4*edge-distance(k,w)-20*((distance(k,p)==1)&(distance(w,p)>1))


def defender(tb,*,last_tie=False):
    @lru_cache(maxsize=80000)
    def reply(fen):
        b=chess.Board(fen)
        vals={}
        for u in sorted((m.uci() for m in b.legal_moves),reverse=last_tie):
            b.push_uci(u)
            d=tb.probe_dtz(b) if not b.is_insufficient_material() else 0
            vals[u]=1000 if d==0 else d
            b.pop()
        return max(vals,key=vals.get)
    return lambda b:reply(b.board_fen()+' b - - 0 1')


def terminal(b):
    outcome=b.outcome()
    if outcome:
        if outcome.winner==chess.BLACK:
            raise ValueError('lone king won')
        return outcome.termination.name.lower()
    if b.is_repetition(3) or (not b.turn and b.can_claim_threefold_repetition()):
        return 'repetition'
    if len(b.move_stack)>=LIMIT:
        return 'open'
    return None


def play(kind,fen,values,defend):
    b=chess.Board(fen)
    if not b.is_valid() or not b.turn or b.is_game_over():
        raise ValueError('invalid start')
    while (reason:=terminal(b)) is None:
        move=attacker(b,kind,values) if b.turn else defend(b)
        b.push_uci(move)
    return dict(moves=' '.join(m.uci() for m in b.move_stack),end=reason)


def comparison(wins,control):
    gained=int((wins&~control).sum())
    lost=int((~wins&control).sum())
    return dict(gained=gained,lost=lost,pp=100*(gained-lost)/len(wins),
                p=exact(gained,gained+lost))


def summary(games,starts):
    from collections import Counter
    wins={name:np.array([g['end']=='checkmate' for g in lines]) for name,lines in games.items()}
    deep=np.array([row['dtz']>=9 for row in starts])
    versus={name:comparison(wins['edit'],wins[name]) for name in ARMS[:-1]}
    return dict(n=len(deep),long=int(deep.sum()),
                ends={k:dict(Counter(g['end'] for g in lines)) for k,lines in games.items()},
                mates={k:int(v.sum()) for k,v in wins.items()},
                long_mates={k:int(v[deep].sum()) for k,v in wins.items()},
                versus=versus,passed=all(c['pp']>=10 and c['p']<.05/6 for c in versus.values()))


def projections():
    """Load GPU-measured post-softcap odds for every symmetry class."""
    frozen=json.loads(FROZEN.read_text())
    if (frozen['starts']!=START_SHA or frozen['fitted_on']!=ALT or
            frozen['arms']!=list(ARMS)):
        raise ValueError('different experiment')
    expected=json.loads((ROOT/'inkend_scores_archive.json').read_text())['sha']
    if digest(SCORES)!=expected:
        raise ValueError('wrong scores')
    with np.load(SCORES,allow_pickle=False) as archive:
        meta=json.loads(str(archive['identity']))
        hashes={PATCH.name:frozen['patch'],**{f'end_{k}.npz':v for k,v in frozen['traces'].items()}}
        if (meta['worker']!=digest(GPU/'inkling_end_replay.py') or meta['hashes']!=hashes):
            raise ValueError('replay mismatch')
        values={k:archive[k] for k in PIECES}
    for v in values.values():
        if v.shape!=(len(REPS),len(ARMS)) or not np.isfinite(v).all():
            raise ValueError('invalid scores')
    return values


def evaluate():
    starts=checked(STARTS,START_SHA)
    projections_by_kind=projections()
    records={}
    with tables() as tb:
        defend=defender(tb)
        for piece in PIECES:
            values=projections_by_kind[piece]
            policies=dict(zip(ARMS,values.T,strict=True),geometry=geometry())
            result={}
            for name,policy in policies.items():
                result[name]=[play(piece,row['fen'],policy,defend) for row in starts[piece]]
            report=summary(result,starts[piece])
            print(piece,report,flush=True)
            records[piece]=dict(games=result,summary=report)
    return dict(frozen=digest(FROZEN),starts=START_SHA,domains=records)


if __name__=='__main__':
    data=evaluate()
    if GAMES.exists() and data!=json.loads(GAMES.read_text()):
        raise ValueError('played games diverged')
    if not GAMES.exists():
        write(GAMES,data)
    print('verified',digest(GAMES))
