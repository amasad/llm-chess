"""Post-hoc controls for Inkling. No inference, paid APIs, or new edits.

The frozen tests live in inkling_cross_audit. This second look asks two
different questions. What happens when a board-free geometry rule cannot
tell *either* move apart? And can we deliberately read the tempting
coordinate shortcut using the same probe architecture?
"""
import json
import numpy as np
import chess
from .inkling_cross_audit import EVIDENCE, REPORT, PATH, score
from .inkling_crossed import GROUPS, fresh, validate, digest
from .inkling_pass_audit import STAGES, dual, interaction, norm, validate_archive


def blockers(row):
    """Count the nonchecks which would be checks on an otherwise empty board."""
    n=0
    for i,board in enumerate(validate(row)):
        king=board.king(not board.turn)
        for j,u in enumerate(row['moves']):
            move=chess.Move.from_uci(u)
            piece=board.piece_at(move.from_square)
            dest=move.to_square
            board.push(move)
            # Exclude discovered checks: here we want only the attack
            # from the piece that just moved to its destination.
            if (king in board.attacks(dest))!=(i==j):
                raise ValueError('indirect check')
            empty=chess.Board.empty()
            empty.set_piece_at(dest,piece)
            n+=int(i!=j and king in empty.attacks(dest))
            board.pop()
    return n


def choices(out,groups,mask):
    """Compare rankings from the measured row and the full-precision dot."""
    if out.shape!=(640,4,4) or not np.isfinite(out).all():
        raise ValueError('invalid measurements')

    def margins(values):
        a=values.reshape(-1,2,2)
        return a[:,[0,1],[0,1]]-a[:,[0,1],[1,0]]

    original=margins(out[:,0,0])
    results={}
    for i,name in enumerate(('original','plain','corrected','sham')):
        m=margins(out[:,i,0])
        stats=score(m,groups,False)
        results[name]=dict(
            boards=stats['all']['boards'],both=stats['all']['both'],
            fixes=int(((original<0)&(m>0)).sum()),
            losses=int(((original>0)&(m<0)).sum()),
            raw_boards=int((margins(out[:,i,2])>0).sum()),
            blockers=dict(positive=int((m[mask].sum(1)>0).sum()),
                          both=int((m[mask]>0).all(1).sum()),
                          wrong=int((m[mask]<0).all(1).sum())),
            median_abs_shift=float(np.median(abs(out[:,i,0]-out[:,0,0]))))
    return results


def crossfit(states,groups):
    """Hold out 8 complete games per stratum, 5 times; share splits and fits.

    Both labels are contrasts with cells ordered on the checking diagonal.
    The probe cannot see that ordering: it is linear without an intercept,
    so exchanging either axis negates prediction and label together.
    """
    rng=np.random.default_rng(101)
    fold=np.empty(len(groups),int)
    for group in GROUPS:
        idx=np.flatnonzero(groups==group)
        if len(idx)!=40:
            raise ValueError('expected 40 per group')
        fold[rng.permutation(idx)]=np.arange(40)%5
    labels=np.column_stack((np.ones(len(fold)),np.where(np.char.endswith(groups,'+'),1,-1)))
    d=interaction(norm(states.astype(float)))
    hits=np.zeros_like(labels,dtype=bool)
    for k in range(5):
        train=fold!=k
        pred=dual(d[train],d[~train])@labels[train]
        hits[~train]=pred*labels[~train]>0
    return {g:hits[groups==g].sum(0).tolist() for g in GROUPS} | {'all':hits.sum(0).tolist()}


def audit():
    rows,groups=fresh()
    mask=np.array([blockers(row)==2 for row in rows])
    evidence=json.loads(EVIDENCE.read_text())
    report=json.loads(REPORT.read_text())
    if digest(EVIDENCE)!=report['evidence']:
        raise ValueError('evidence changed')
    out=np.array(evidence['interventions'])
    if not np.array_equal(out[:,0,0],np.asarray(evidence['logp']).reshape(-1,2)[:,1]):
        raise ValueError('no-op score mismatch')
    result=choices(out,groups,mask)
    for name,x in result.items():
        for metric in ('boards','both'):
            if x[metric]!=report['arms'][name]['all'][metric]:
                raise ValueError('decision counts disagree')
    return result,mask,groups,evidence


if __name__=='__main__':
    results,mask,groups,evidence=audit()
    print('Two blocked alternatives:',mask.sum())
    print('Median raw logit:',np.median(np.asarray(evidence['interventions'])[:,0,1]))
    print(json.dumps(results,indent=2))
    if digest(PATH)!=evidence['sha']:
        raise ValueError('capture mismatch')
    states,_,_=validate_archive(PATH,3)
    print('Exploratory, 5-fold. Columns: check, alignment')
    for j in STAGES:
        print(j,crossfit(states[:,:,:,j],groups))
