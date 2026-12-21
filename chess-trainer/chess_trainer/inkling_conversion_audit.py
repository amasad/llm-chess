"""No paid calls: replay the four game sets and compare paired win indicators."""
import math,json
from collections import Counter
from .inkling_conversion_games import (ROOT,PACK,MODES,DOC,META,LIMIT,SUFFIX,board,select,replay,
                                       outcome,pick,digest,core,MODEL)
from .inkling_eval import BOOK


def audit(mode):
    rows=json.loads(PACK.read_text())
    doc=json.loads(DOC.read_text())
    assert doc['identity']['design']==digest(META)
    assert digest(PACK)==json.loads(META.read_text())['pack']
    guard=mode=='guard'
    name='parent' if guard else mode
    first=json.loads((ROOT/f'inkconv_{name}_first.json').read_text())
    path=doc['identity']['sampler'] if name=='parent' else doc['arms'][name]['path']
    assert first['model']==path and first['pack']==digest(PACK)
    moves=[]
    held=preserved=best=0
    for r,s in zip(rows,first['scores'],strict=True):
        u=pick(board(r),s,guard)
        moves.append(u)
        v=r['moves'][u]
        held+=v>=300
        preserved+=r['mate'] is not None and v>9900
        best+=v==max(r['moves'].values())
    d=json.loads((ROOT/f'inkconv_{mode}_{SUFFIX}.json').read_text())
    ids=select(rows)
    assert d['signature']==dict(model=path,opponent=MODEL,mode=mode,limit=LIMIT,pack=digest(PACK),ids=ids)
    outcomes=[]
    for i,game in zip(ids,d['games'],strict=True):
        assert game[0]==moves[i]
        b=replay(rows[i],game)
        assert core.settled_outcome(b) or len(game)==LIMIT
        outcomes.append(outcome(b,board(rows[i]).turn))
    assert dict(Counter(outcomes))==d['result']
    assert all(d['games'][j][ply]==u and ply%2==0 and raw!=u for j,ply,raw,u in d['changes'])
    print(mode,'held, mate kept, best',held,preserved,best,d['result'],'changes',len(d['changes']),'games affected',len({r[0] for r in d['changes']}))
    return [x=='win' for x in outcomes]


def paired(a,b):
    plus=sum(x and not y for x,y in zip(a,b,strict=True))
    minus=sum(y and not x for x,y in zip(a,b,strict=True))
    n=plus+minus
    p=min(1,2*sum(math.comb(n,i) for i in range(min(plus,minus)+1))/2**n)
    return plus,minus,p


if __name__=='__main__':
    wins={mode:audit(mode) for mode in MODES}
    for a,b in [('conversion','standard'),('guard','parent'),('standard','parent')]:
        print(a,b,paired(wins[a],wins[b]))
    print('token reservations',sum(x[2] for x in json.loads(BOOK.read_text()))/1e6)
