"""Confirm the progress edit in full games and against adversarial defense.

The mate certificates are computed *after* the policy is fixed. Never feed
the result back into play. A best-defense tablebase assumes the attacker
knows how to mate. An opponent trying to trick this particular policy need
not play the move a tablebase would choose.
"""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

from . import inkling_end_progress as experiment
from . import inkling_end_play as direct
from . import inkling_end_search as search
from .inkling_end_board import ROOT, digest
from .inkling_end_data import archive, checked, TEACHER_SHA
from .inkling_end_teacher import tables, LABELS

GAMES=ROOT/'inkend_progress_games.json'
PROOF=ROOT/'inkend_progress_proof.json'


def report(games):
    from collections import Counter
    wins={k:np.array([g['end']=='checkmate' for g in lines]) for k,lines in games.items()}
    if set(wins)!=set(experiment.ARMS)|{'constant','direct','geometry','seven','seven_native'}:
        raise ValueError('incomplete controls')
    if {len(x) for x in wins.values()}!={256}:
        raise ValueError('incomplete arm')
    versus={k:direct.comparison(wins['edit'],wins[k]) for k in experiment.CONTROLS}
    return dict(mates={k:int(v.sum()) for k,v in wins.items()},
                ends={k:dict(Counter(g['end'] for g in lines)) for k,lines in games.items()},
                versus=versus,
                passed=all(c['pp']>=10 and c['p']<.05/16 for c in versus.values()))


def guaranteed(g,values):
    """Worst-case mate time under *any* maximal move and *any* Black reply.

    Start with only the already mated nodes. Each round admits a White node
    if all moves tied for best lead to a certified node. Then admit Black
    nodes only if all replies lead back into the winning set. The padding
    node stays false, so a capture or stalemate never counts. No path in a
    certificate can cycle: its upper bound strictly decreases per full move.
    """
    n=len(values)
    scores=np.append(values,-500.)[g.white]
    active=scores==scores.max(1,keepdims=True)
    black=np.zeros(n+1,dtype=bool)
    white=np.zeros_like(black)
    black[g.mate]=True
    bound=np.zeros(n,dtype=np.uint8)
    for turns in range(1,33):
        white[:-1]=(black[g.white]|~active).all(1)
        bound[white[:-1]&(bound==0)]=turns
        new=white[g.black].all(1)&~black[:-1]
        if not new.any():
            break
        black[:-1]|=new
    return bound


def population(g,kind):
    # Distances select which starts to count, never the policy or its proof.
    # The value +1 accounts for White's first move.
    d=np.array(checked(LABELS,TEACHER_SHA)[kind])
    dtz=1+np.append(np.where(d<0,100,d),100)[g.white].min(1)
    return (dtz>=9)&(dtz<100)


def policy_set(g,arms):
    return {**{k:search.backup(g,v,2) for k,v in arms.items()},
            'direct':arms['edit'],'seven':search.backup(g,arms['edit'],3),
            'seven_native':search.backup(g,arms['native'],3)}


def verify_fit(pull):
    if pull:
        archive(experiment.PATCH,'pull')
    fitted=experiment.fit(pull)
    with np.load(experiment.PATCH) as saved:
        for k,patch in fitted.items():
            np.testing.assert_array_equal(patch,saved[k])
    search.seal(experiment.PACK,experiment.sample())


def run():
    records={}
    counts={}
    starts=json.loads(experiment.PACK.read_text())
    with tables() as tb:
        defend=direct.defender(tb,last_tie=True)
        for kind,arms in experiment.readouts():
            g=search.graph(kind)
            played={}
            eligible=population(g,kind)
            certs={}
            for name,v in policy_set(g,arms).items():
                lines=[direct.play(kind,r['fen'],v,defend) for r in starts[kind]]
                played[name]=lines
                bound=guaranteed(g,v)
                totals=np.bincount(bound[eligible],minlength=33)
                certs[name]=dict(proved=int(totals[1:].sum()),by_turn=totals[1:].tolist(),
                                 digest=hashlib.sha256(bound.tobytes()).hexdigest())
                print(kind,name,'mates',sum(r['end']=='checkmate' for r in lines),
                      'proofs',certs[name]['proved'],'of',eligible.sum(),flush=True)
            counts[kind]=dict(n=int(eligible.sum()),arms=certs)
            records[kind]=dict(games=played,summary=report(played))
            print(kind,records[kind]['summary']['passed'],flush=True)
    meta=dict(frozen=digest(experiment.FROZEN),starts=digest(experiment.PACK),
              sources={p.name:digest(p) for p in (Path(__file__),Path(search.__file__),
                                                   Path(direct.__file__))})
    search.seal(GAMES,dict(**meta,domains=records))
    search.seal(PROOF,dict(**meta,domains=counts))


if __name__=='__main__':
    if '--refit' in sys.argv:
        verify_fit('--pull' in sys.argv)
    run()
