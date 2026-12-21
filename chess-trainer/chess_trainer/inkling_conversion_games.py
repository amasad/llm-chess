"""Matched winning starts. Keep the pilot's raw legal ranking except in guard arm."""
import json,os,fcntl
from collections import Counter
import tinker
from .inkling_conversion import DOC,META,PACK,ARMS,ROOT,DIR,RunStatus
from .inkling_eval import board,core,write,digest,tokenizer,rank,MODEL
from .evaluate import draw_guard_keep,draw_guard_enabled

EXTEND=os.getenv('INKCONV_EXTEND')=='1'
LIMIT=64 if EXTEND else 32
SUFFIX='extended' if EXTEND else 'games'
MODES=('parent','guard',*ARMS)


def select(rows):
    counts=Counter()
    out=[]
    for i,r in enumerate(rows):
        group=r['mate'] is not None,r['fen'].split()[1]
        if counts[group]<8:
            counts[group]+=1
            out.append(i)
    if len(out)!=32:raise ValueError('unbalanced starts')
    return out


def pick(b,scores,guard):
    if scores.keys()!={m.uci() for m in b.legal_moves}:raise ValueError('missing move')
    raw=max(scores,key=scores.get)
    if not guard:return raw
    moves=list(scores)
    keep=draw_guard_keep(b,moves)
    return max((moves[i] for i in keep),key=scores.get) if keep is not None else raw


def replay(r,moves):
    b=board(r)
    if len(moves)>LIMIT:raise ValueError('too many moves')
    for u in moves:
        if core.settled_outcome(b):raise ValueError('move after termination')
        b.push_uci(u)
    return b


def outcome(b,side):
    end=core.settled_outcome(b)
    if not end:return 'open'
    if end.winner is None:return end.termination.name
    return 'win' if end.winner==side else 'loss'


def run(service,tok,doc,mode,rs):
    path=doc['identity']['sampler'] if mode in ('parent','guard') else doc['arms'][mode]['path']
    dest=ROOT/f'inkconv_{mode}_{SUFFIX}.json'
    rows=json.loads(PACK.read_text())
    ids=select(rows)
    signature=dict(model=path,opponent=MODEL,mode=mode,limit=LIMIT,pack=digest(PACK),ids=ids)
    if signature['pack']!=json.loads(META.read_text())['pack'] or digest(META)!=doc['identity']['design']:
        raise ValueError('protocol mismatch')
    d=json.loads(dest.read_text()) if dest.exists() else dict(signature=signature,games=[[] for _ in ids],changes=[])
    if EXTEND:
        original=json.loads((ROOT/f'inkconv_{mode}_games.json').read_text())
        if original['signature']!=dict(signature,limit=32) or not original.get('result'):
            raise ValueError('incomplete original')
        if not dest.exists():
            d['games']=original['games']
            d['changes']=original['changes']
        elif any(g[:32]!=h for g,h in zip(d['games'],original['games'],strict=True)):
            raise ValueError('prefix mismatch')
    if d['signature']!=signature:raise ValueError('identity')
    if 'result' in d:return d['result']
    games=d['games']
    bs=[replay(rows[i],g) for i,g in zip(ids,games,strict=True)]
    sides=[board(rows[i]).turn for i in ids]
    guard=mode=='guard'
    if guard and not draw_guard_enabled():raise ValueError('guard disabled')
    teacher=service.create_sampling_client(model_path=path).result(timeout=90)
    opponent=service.create_sampling_client(base_model=MODEL).result(timeout=90)
    first=ROOT/f'inkconv_{"parent" if guard else mode}_first.json'
    if not first.exists():
        write(first,dict(model=path,pack=digest(PACK),scores=[]))
    data=json.loads(first.read_text())
    if data['model']!=path or data['pack']!=digest(PACK):raise ValueError('first move identity')
    scores=data['scores']
    while len(scores)<len(rows):
        i=len(scores)
        scores.extend(r['scores'] for r in rank(teacher,tok,[board(x) for x in rows[i:i+8]],mode+'-first'))
        write(first,data)
        rs.update(phase=f'first moves {len(scores)}')
    # Re-use parent and opponent choices on identical full histories only.
    # After the first divergence, score both sides afresh for that game.
    baseline=json.loads((ROOT/f'inkconv_parent_{SUFFIX}.json').read_text()) if guard else None
    for ply in range(LIMIT):
        active=[j for j,b in enumerate(bs) if len(games[j])==ply and not core.settled_outcome(b)]
        if not active:continue
        us=ply%2==0
        need=[]
        choices={}
        for j in active:
            if ply==0:
                choices[j]=scores[ids[j]]
            elif guard and games[j]==baseline['games'][j][:ply] and len(baseline['games'][j])>ply:
                raw=baseline['games'][j][ply]
                candidates=[m.uci() for m in bs[j].legal_moves]
                keep=draw_guard_keep(bs[j],candidates) if us else None
                if keep is None or candidates.index(raw) in keep:
                    choices[j]=raw
                else:need.append(j)
            else:need.append(j)
        for k in range(0,len(need),10):
            batch=need[k:k+10]
            results=rank(teacher if us else opponent,tok,[bs[j] for j in batch],mode+'-game')
            for j,r in zip(batch,results,strict=True):choices[j]=r['scores']
        for j in active:
            c=choices[j]
            if isinstance(c,str):u=c
            else:
                u=pick(bs[j],c,guard and us)
                raw=max(c,key=c.get)
                if u!=raw:d['changes'].append([j,ply,raw,u])
            bs[j].push_uci(u)
            games[j].append(u)
        write(dest,d)
        rs.update(step=ply+1,phase=f'{mode} {len(active)} games')
    d['result']=dict(Counter(outcome(b,s) for b,s in zip(bs,sides)))
    write(dest,d)
    return d['result']


if __name__=='__main__':
    if not os.getenv('LANE_ARM_FILE'):raise SystemExit('explicit arm required')
    with (DIR/'games.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        doc=json.loads(DOC.read_text())
        tok=tokenizer()
        service=tinker.ServiceClient()
        for mode in MODES:
            rs=RunStatus(('inkmore_' if EXTEND else 'inkwin_')+mode,kind='bench',total_steps=LIMIT)
            try:rs.finish(note=str(run(service,tok,doc,mode,rs)))
            except Exception as e:
                rs.fail(str(e)[:250]);raise
