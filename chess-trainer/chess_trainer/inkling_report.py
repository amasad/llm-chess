"""Offline audit: recompute counts, resample paired positions, replay both colors."""
import json,random
from .inkling_eval import ROOT,HOLD,HOLD_SHA,BOOK,digest,board
from .inkling_games import summary,replay,OPENINGS


def audit(name,path):
    assert digest(HOLD)==HOLD_SHA
    doc=json.loads((ROOT/f'inkling_{name}_scores.json').read_text())
    assert doc['pack']==HOLD_SHA and doc['path']==path
    losses=[]
    legal=[0,0]
    for row,d in zip(map(json.loads,HOLD.read_text().splitlines()),doc['results'],strict=True):
        moves=row['moves']
        assert set(moves)==set(d['scores'])=={m.uci() for m in board(row).legal_moves}
        assert d['pick']==max(d['scores'],key=d['scores'].get)
        losses.append(max(moves.values())-moves[d['pick']])
        for i,text in enumerate(d['texts']):
            legal[i]+=int((text.split() or [''])[0] in moves)
    assert len(losses)==120
    print(name,*legal,losses.count(0),sum(v<=50 for v in losses),sum(v>=100 for v in losses))
    return losses


def delta(a,b):
    rng=random.Random(54)
    diffs=[int(i<=50)-int(j<=50) for i,j in zip(a,b,strict=True)]
    sims=sorted(sum(rng.choices(diffs,k=len(diffs))) for _ in range(5000))
    return tuple(round(100*x/len(diffs),1) for x in (sum(diffs),sims[125],sims[4874]))


def report():
    print('token exposure USD',sum(x[2] for x in json.loads(BOOK.read_text()))/1e6)
    print('arm greedy sampled best close blunders')
    base=audit('base',None)
    path=json.loads((ROOT/'inkling_qwen_scores.json').read_text())['path']
    qwen=audit('qwen',path)
    state=ROOT/'inkling_pilot.json'
    if not state.exists():
        return
    stages=json.loads(state.read_text())['stages']
    extra=ROOT/'inkling_extension.json'
    if extra.exists():
        stages.append(json.loads(extra.read_text()))
    for s in stages:
        if 'metrics' not in s:
            continue
        trained=audit(s['rows'],s['path'])
        print('near-best pp vs base, Qwen (paired bootstrap)',delta(trained,base),delta(trained,qwen))
        for opponent in ('qwen','base'):
            dest=ROOT/f"inkling_{s['rows']}_vs_{opponent}.json"
            if not dest.exists():
                continue
            doc=json.loads(dest.read_text())
            assert doc['identity']['inkling']==s['path']
            if 'summary' not in doc:
                continue
            games=doc['games']
            assert [(g['opening'],g['white']) for g in games]==[(o,c) for o in OPENINGS for c in (True,False)]
            for g in games:
                b=replay(g)
                assert b.is_game_over(claim_draw=True) or b.ply()==120
            assert summary(games)==doc['summary']
            print(opponent,doc['summary'])


if __name__=='__main__':
    report()
