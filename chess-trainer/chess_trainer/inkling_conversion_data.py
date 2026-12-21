"""Fresh, length-paired October positions; set aside new games before fitting."""
import json,random,multiprocessing,hashlib
from pathlib import Path
import chess,chess.engine
from . import inkling_data as data
from .inkling_eval import DIR,ROOT,HOLD,core,digest,write,tokenizer
from .inkling_games import replay

SHA='c1fdcfcac0fec8c28b6f85fb07c4a8649002fd9b73982df85f2cc76a89f83fb0'
PACK=ROOT/'inkconv_pack.json'
META=ROOT/'inkconv_design.json'
ARMS=('standard','conversion')
N=10000


def key(fen):
    return ' '.join(fen.split()[:4])


def corrections():
    # Only train on moves played by Inkling from a still-winning position
    # where a better teacher move differs. Never grade on these games.
    for n in (50000,100000):
        games=json.loads((ROOT/f'inkling_{n}_vs_base.json').read_text())['games']
        for g in games:
            if replay(g).outcome(claim_draw=True).termination!=chess.Termination.THREEFOLD_REPETITION:
                continue
            for j in range(len(g['moves'])-1,max(-1,len(g['moves'])-11),-1):
                b=replay(dict(g,moves=g['moves'][:j]))
                if b.turn==g['white']:
                    yield b,g['moves'][j]


def score(job):
    b,kind,played=job
    test=kind=='test'
    cot=kind=='cot'
    infos=data.engine.analyse(b,chess.engine.Limit(nodes=60000 if test or played else 6000),multipv=b.legal_moves.count() if test else (2 if cot else 1),game=object())
    scored=[]
    for info in infos:
        v=info['score'].pov(b.turn)
        scored.append(data.sf.ScoredMove(info['pv'][0],v.score(mate_score=10000),info['pv'][:6],v.mate()))
    s=scored[0]
    r=dict(fen=b.fen(),history=' '.join(m.uci() for m in b.move_stack),cp=s.cp,mate=s.mate,kind=kind,played=played)
    if test:
        r['moves']={m.move.uci():m.cp for m in scored}
        if len(r['moves'])!=b.legal_moves.count():
            raise ValueError('missing score')
    else:
        r['prompt']=core.render_prompt(b,cot=cot,perception=False)
        r['completion']=core.render_cot_completion(*data.synthesize_reasoning(b,scored,random.Random(b.fen()))) if cot else core.render_completion(s.move)
    return r


def build(pool):
    seen={key(json.loads(line)['fen']) for path in (HOLD,DIR/'pilot.jsonl',DIR/'extra.jsonl') for line in path.read_text().splitlines()}
    seen.update(key(r['fen']) for r in data.positions())
    def fresh(b):
        k=key(b.fen())
        if k in seen:return False
        seen.add(k);return True
    fixes=[r for r in pool.map(score,[(b,'repair',u) for b,u in corrections() if fresh(b)]) if r['cp']>=300 and r['played']!=r['completion'].strip()]
    source=(b for _,b in data.games(Path('/tmp/inkoct.zst'),SHA) if fresh(b))
    # Stratify held-out wins: forced mate and nonmate advantage, both colors.
    test=[]
    while len(test)<80:
        for r in pool.map(score,[(next(source),'test',None) for _ in range(100)],chunksize=4):
            if r['cp']<300: continue
            group=(r['mate'] is not None,r['fen'].split()[1])
            if sum((x['mate'] is not None,x['fen'].split()[1])==group for x in test)<20:
                test.append(r)
    write(PACK,test)
    print('test',len(test),'repairs',len(fixes),flush=True)
    # Pair all treatment examples with controls of equal ply where available.
    import collections
    control=collections.defaultdict(list)
    def jobs():
        for i in range(42000):
            yield next(source),('cot' if i<1600 else 'normal'),None
    rows=list(pool.imap(score,jobs(),chunksize=20))
    arms=[rows[:800],rows[800:1600]]
    paired=rows[1600:1600+10400]
    arms[0]+=paired[::2];arms[1]+=paired[1::2]
    rest=rows[12000:]
    wins=fixes.copy()
    for r in rest:
        if r['cp']>=300 and len(wins)<4000:
            wins.append(r)
        else:
            control[len(r['history'].split())].append(r)
    if len(wins)!=4000 or not fixes:raise ValueError('insufficient wins')
    for r in wins:
        ply=len(r['history'].split())
        k=min((j for j in control if control[j]),key=lambda j:abs(j-ply))
        arms[0].append(control[k].pop());arms[1].append(r)
    tok=tokenizer()
    meta=dict(pack=digest(PACK),arms={})
    for name,rows in zip(ARMS,arms):
        random.Random(711).shuffle(rows)
        path=DIR/f'{name}.jsonl'
        path.write_text(''.join(json.dumps(r)+'\n' for r in rows))
        meta['arms'][name]=dict(sha=digest(path),rows=len(rows),wins=sum(r['cp']>=300 for r in rows),mates=sum((r['mate'] or 0)>0 for r in rows),fixes=sum(bool(r['played']) for r in rows),cot=sum(r['kind']=='cot' for r in rows),tokens=sum(len(tok.encode(r['prompt']).ids)+len(tok.encode(r['completion']).ids) for r in rows))
    print(meta)
    write(META,meta)

if __name__=='__main__':
    if META.exists():raise SystemExit('already frozen')
    with multiprocessing.Pool(6,initializer=data.init) as pool:build(pool)
