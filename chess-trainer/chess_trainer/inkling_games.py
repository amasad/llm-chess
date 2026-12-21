"""Matched head-to-head games, no random rescue or Stockfish adjudication.
Repeat each opening with colors reversed; report unfinished games separately.
"""
import json, os, fcntl
import chess, tinker
from .inkling_eval import DIR, ROOT, MODEL, QwenTokens, rank, tokenizer, write, digest
from .inkling_train import STATE
from .run_status import RunStatus

OPENINGS=['e4 e5 Nf3 Nc6 Bb5 a6','e4 c5 Nf3 d6 d4 cxd4','d4 d5 c4 e6 Nc3 Nf6',
          'd4 Nf6 c4 g6 Nc3 Bg7','c4 e5 Nc3 Nf6 g3 d5','e4 e6 d4 d5 Nc3 Bb4',
          'e4 c6 d4 d5 Nc3 dxe4','Nf3 d5 g3 Nf6 Bg2 e6','d4 d5 Bf4 Nf6 e3 e6',
          'e4 e5 Nf3 Nc6 Bc4 Bc5']


def replay(game):
    b=chess.Board()
    for san in game['opening'].split():
        b.push_san(san)
    for move in game['moves']:
        if b.is_game_over(claim_draw=True):
            raise ValueError('move after termination')
        b.push_uci(move)
    return b


def summary(games):
    counts=dict(win=0,loss=0,draw=0,unfinished=0)
    for g in games:
        b=replay(g)
        out=b.outcome(claim_draw=True)
        key='unfinished' if not out else ('draw' if out.winner is None else ('win' if out.winner==g['white'] else 'loss'))
        counts[key]+=1
    return counts


def match(service, tok, entry, opponent, rs):
    dest=ROOT/f"inkling_{entry['rows']}_vs_{opponent}.json"
    other=None if opponent=='base' else json.loads((ROOT/'inkling_qwen_scores.json').read_text())['path']
    identity=dict(inkling=entry['path'],opponent=other or MODEL,openings=OPENINGS,max_plies=120)
    data=json.loads(dest.read_text()) if dest.exists() else dict(identity=identity,games=[dict(opening=o,white=c,moves=[]) for o in OPENINGS for c in [True,False]])
    if data['identity']!=identity:
        raise ValueError('match changed')
    games=data['games']
    boards=[replay(g) for g in games]
    clients={True:service.create_sampling_client(model_path=entry['path']).result(timeout=90),
             False:service.create_sampling_client(**({'model_path':other} if other else {'base_model':MODEL})).result(timeout=90)}
    tokens={True:tok,False:QwenTokens(clients[False]) if other else tok}
    while True:
        active=[i for i,b in enumerate(boards) if b.ply()<120 and not b.is_game_over(claim_draw=True)]
        if not active:
            break
        turns={i:boards[i].turn==games[i]["white"] for i in active}
        for us in (True,False):
            ids=[i for i in active if turns[i]==us]
            if not ids:
                continue
            results=rank(clients[us],tokens[us],[boards[i] for i in ids],f'game-{opponent}-{us}')
            for i,r in zip(ids,results,strict=True):
                boards[i].push_uci(r['pick'])
                games[i]['moves'].append(r['pick'])
        write(dest,data)
        rs.update(step=sum(len(g['moves']) for g in games),phase=f'vs {opponent}: {len(active)} active')
    data['summary']=summary(games)
    write(dest,data)
    return data['summary']


if __name__=='__main__':
    if not os.getenv('LANE_ARM_FILE'):
        raise SystemExit('requires explicit lane arm')
    with (DIR/'games.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        doc=json.loads(STATE.read_text())
        base=doc['base']
        eligible=[s for s in doc['stages'] if s['metrics']['close']>base['close'] and s['metrics']['blunders']<base['blunders']]
        if not doc.get('finished') or not eligible:
            raise SystemExit('No qualifying model')
        best=max(eligible,key=lambda s:s['metrics']['close']-s['metrics']['blunders'])
        tok=tokenizer()
        service=tinker.ServiceClient()
        for opponent in ['qwen','base']:
            rs=RunStatus(f"ink{best['rows']}_{opponent}",kind='bench',total_steps=2280)
            try:
                counts=match(service,tok,best,opponent,rs)
                rs.finish(note=str(counts))
            except Exception as e:
                rs.fail(str(e)[:300]);raise
