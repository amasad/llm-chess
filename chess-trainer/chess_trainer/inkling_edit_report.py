"""Independent arithmetic over archived scores; no model calls."""
import json, math
from collections import Counter
from .inkling_surgery import ROOT, MODES, CASES, digest, board, PARENT
from .inkling_eval import BOOK


def summarize(rows,results,base):
    c=Counter()
    for row,res,ref in zip(rows,results,base,strict=True):
        b=board(row)
        assert set(res['scores'])=={m.uci() for m in b.legal_moves}
        assert all(math.isfinite(v) for v in res['scores'].values())
        u=res['pick']
        assert u==max(res['scores'],key=res['scores'].get)
        tag=row['tag']
        c[tag+'_flips']+=int(u!=ref['pick'])
        if tag in ('early','late'):
            if row['good']:
                c[tag+'_good']+=int(u in row['good'])
                c[tag+'_repeat_target']+=int(u in row['repeats'])
            if tag=='late':c['reproduced']+=int(u==row['original'])
        elif tag=='ordinary':
            c['near']+=int(max(row['moves'].values())-row['moves'][u]<=50)
        else:
            c['mate']+=int(row['moves'][u]>9900)
    return dict(c)


def advance(parent,edit,random):
    return (edit['late_good']>=max(parent['late_good'],random['late_good'])+4
            and edit['late_good']-parent['late_good']>edit['early_good']-parent['early_good']
            and edit['near']>=parent['near']-2 and edit['mate']>=parent['mate']-1)


def main():
    rows=json.loads(CASES.read_text())
    stats=[]
    for mode in MODES:
        d=json.loads((ROOT/f'inkedit_{mode}.json').read_text())
        assert d['identity']['pack']==digest(CASES) and d['identity']['parent']==PARENT['path']
        assert d['identity']['mode']==mode
        if mode=='original':base=d['results']
        stats.append(summarize(rows,d['results'],base))
        print(mode,stats[-1])
    print('advance',advance(*stats))
    print('token reservations',sum(x[2] for x in json.loads(BOOK.read_text()))/1e6)

if __name__=='__main__':main()
