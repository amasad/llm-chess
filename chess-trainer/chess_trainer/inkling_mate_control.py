"""Does the same marker respond to check, even when there is no mate?

Use same-origin same-capture comparisons within each board. A mating
queen capture cannot beat an irrelevant quiet pawn move by default.
Collapse all pair comparisons to a single number per position.
"""
from math import comb

import chess
import numpy as np
from .inkling_mate_choice import load, positions, MATES, MODES, winners


def outcomes(b):
    def label(m):
        if not b.gives_check(m):
            return 0
        return 2 if b.san(m).endswith('#') else 1
    return {m.uci(): (label(m), m.from_square, b.is_capture(m)) for m in b.legal_moves}


def matched(labels, left, right):
    return [(u,v) for u, (kind,*a) in labels.items() if kind == left
            for v, (other,*b) in labels.items() if other == right and a == b]


def per_board(b, uci, trained, base, left, right):
    pairs = matched(outcomes(b), left, right)
    if not pairs:
        return None
    def features(u):
        return np.array([uci[u], *trained[u], *base[u]])
    return np.mean([np.sign(features(u) - features(v)) for u,v in pairs], axis=0)


def control():
    bs, _ = positions()
    uci, trained, base = [load(m)[1]['scores'] for m in MODES]
    for title, region, left, right in [('check',slice(0,MATES),1,0),
                                       ('check, ordinary',slice(MATES,None),1,0),
                                       ('mate',slice(0,MATES),2,1)]:
        values = [per_board(b,u,t,a,left,right) for b,u,t,a in zip(
            bs[region], uci[region], trained[region], base[region], strict=True)]
        values = np.array([v for v in values if v is not None])
        print(title, len(values), 'boards, order UCI, trained stem/#/+, base stem/#/+')
        print('board-mean fraction', ((values.mean(0)+1)/2).round(3))
        print('board-clustered 95% intervals')
        rng = np.random.default_rng(2882)
        boots = values[rng.integers(len(values),size=(10000,len(values)))].mean(1)
        print(np.percentile((boots+1)/2,[2.5,97.5],axis=0).round(3))
        print('boards with majority', (values>0).sum(0), 'ties',(values==0).sum(0))


def summary(bs, uci, scores):
    # Exploratory check-only controls, not additional selection criteria.
    result, reference, same, ranks = [], [], [], []
    for b,u,p in zip(bs,uci,scores,strict=True):
        labels = outcomes(b)
        picks = winners(u,p)
        picks['check'] = max(p, key=lambda m:p[m][2])
        picks['odds'] = max(p, key=lambda m:p[m][1]-p[m][2])
        same.append(picks['check'] == picks['marker'])
        mates = [m for m in labels if labels[m][0]==2]
        checks = sum(kind != 0 for kind,_,_ in labels.values())
        reference.append((len(mates)/len(labels), len(mates)/checks))
        ranks.append(min(sorted(u,key=u.get,reverse=True).index(m)+1 for m in mates))
        result.append([labels[m][0] for m in picks.values()])
    mat = np.array(result)
    h = mat == 2
    print('mate counts / check only',list(picks),h.sum(0),(mat==1).sum(0))
    print('uniform expectations (all, true checks)',np.sum(reference,axis=0),
          'median UCI rank',np.median(ranks),'same marker/check pick',sum(same))
    for col in (0,5):
        a = int(np.sum(h[:,2] & ~h[:,col]))
        b = int(np.sum(~h[:,2] & h[:,col]))
        pv = min(1, 2*sum(comb(a+b,k) for k in range(min(a,b)+1))/2**(a+b))
        print('marker vs',list(picks)[col], 'gained/lost',a,b, 'two-sided exact p', pv)


if __name__ == '__main__':
    control()
    bs,_ = positions()
    uci,trained,base = [load(m)[1]['scores'] for m in MODES]
    for pg in (trained,base):
        summary(bs[:MATES],uci[:MATES],pg[:MATES])
