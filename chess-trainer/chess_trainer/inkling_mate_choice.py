"""All-legal confirmation. No sign of mate is passed into any scorer.

A chess game written in PGN has a natural next-token question: is this
move followed by '#'? Score that token *after each legal move stem*,
including moves that don't even give check. Compare this with the existing
UCI move-ranking rule on the same positions. No playing policy is changed.
"""
import json
import math
import os
import sys

import chess
import numpy as np
import tinker

from .inkling_eval import (MODEL, ROOT, TOKEN_SHA, HOLD, HOLD_SHA, board, digest,
                           rank, reserve, tokenizer, write)
from .inkling_mate_pairs import PACK, boards
from .inkling_mate_readout import (MARKERS, PACK_SHA, PARENT, collect, submit)
from .run_status import RunStatus

MODES = ('uci', 'trained', 'base')
MATES = 128


def positions():
    if digest(PACK) != PACK_SHA or digest(HOLD) != HOLD_SHA:
        raise ValueError('position pack changed')
    rows = json.loads(PACK.read_text())[MATES:]
    test = list(map(json.loads, HOLD.read_text().splitlines()))
    return [boards(x)[0] for x in rows] + [board(x) for x in test], test


def san_inputs(tok, b):
    prefix = b.root().variation_san(b.move_stack)
    if b.turn:
        prefix += f' {b.fullmove_number}.'
    p = tok.encode(prefix).ids
    for m in b.legal_moves:
        stem = prefix + ' ' + b.san(m).rstrip('+#')
        ids = tok.encode(stem).ids
        if (ids[:len(p)] != p or len(ids) <= len(p) or
                tok.encode(stem+'#').ids != ids + [2] or tok.encode(stem+'+').ids != ids + [10]):
            raise ValueError('not comparable token boundaries: '+m.uci())
        yield m.uci(), ids+[198], len(p)


def pgn_scores(client, tok, batch, mode):
    jobs = [list(san_inputs(tok, b)) for b in batch]
    reserve('inkchoice-'+mode, sum(len(p)+5 for j in jobs for _,p,_ in j), .15)
    futures = [[submit(client, p, MARKERS) for _,p,_ in j] for j in jobs]
    rows = []
    for job, group in zip(jobs, futures, strict=True):
        scores = {}
        for (u, ids, n), f in zip(job, group, strict=True):
            result = f.result(timeout=90)
            stem = result.prompt_logprobs[n:-1]
            if len(stem) != len(ids)-1-n or not all(math.isfinite(v) for v in stem):
                raise ValueError('incomplete likelihood')
            tail = collect(f, len(ids), MARKERS)
            scores[u] = [sum(stem), *tail[-2:]]
        rows.append(scores)
    return rows


def identity(mode):
    return dict(model=MODEL, path=None if mode=='base' else PARENT['path'],
                pack=PACK_SHA, ordinary=HOLD_SHA, tokenizer=TOKEN_SHA, mode=mode,
                protocol='all-legal-v1', sdk='0.43.0')


def load(mode):
    dest = ROOT / f'inkchoice_{mode}.json'
    meta = identity(mode)
    data = json.loads(dest.read_text()) if dest.exists() else dict(identity=meta,scores=[])
    if data['identity'] != meta:
        raise ValueError('wrong experiment')
    return dest, data


def run(mode, rs, canary=False):
    tok = tokenizer()
    bs, _ = positions()
    dest, data = load(mode)
    scores = data['scores']
    limit = 1 if canary else len(bs)
    if len(scores) >= limit:
        return
    if tinker.__version__ != data['identity']['sdk']:
        raise ValueError('SDK drift')
    service = tinker.ServiceClient()
    kwargs = dict(base_model=MODEL) if mode == 'base' else dict(model_path=PARENT['path'])
    client = service.create_sampling_client(**kwargs).result(timeout=90)
    if client.get_base_model() != MODEL:
        raise ValueError('wrong model')
    while len(scores) < min(limit, MATES if mode=='uci' else limit):
        i = len(scores)
        batch = bs[i:min(i+5 if i else 1, MATES if mode=='uci' else limit)]
        if mode == 'uci':
            out = [d['scores'] for d in rank(client, tok, batch, 'inkchoice-uci')]
        else:
            out = pgn_scores(client, tok, batch, mode)
        scores.extend(out)
        write(dest, data)
        if rs:
            rs.update(step=len(bs)*MODES.index(mode)+len(scores), phase=mode)
    if mode == 'uci' and not canary:
        # The ordinary UCI run previously scored this same sampler and pack.
        old = ROOT/'inkling_100000_scores.json'
        if digest(old) != 'eed9c7366ef5572aeb63d65cfa5eba2ff97d4db304a8ba3ed1cf9b9ac9399157':
            raise ValueError('ordinary UCI baseline changed')
        original = json.loads(old.read_text())
        if (original['path'] != PARENT['path'] or original['pack'] != HOLD_SHA or
                original['model'] != MODEL or len(scores) != MATES):
            raise ValueError('cannot adopt ordinary scores')
        scores.extend(d['scores'] for d in original['results'])
        write(dest, data)


def winners(uci, pgn):
    plain = max(uci, key=uci.get)
    mark = max(pgn, key=lambda u:pgn[u][1])
    return dict(uci=plain, stem=max(pgn,key=lambda u:pgn[u][0]), marker=mark,
                joint=max(pgn,key=lambda u:pgn[u][0]+pgn[u][1]),
                gated=mark if pgn[mark][1] >= math.log(.5) else plain)


def audit():
    bs, test = positions()
    uci, trained, base = [load(m)[1]['scores'] for m in MODES]
    if any(len(data) != len(bs) for data in (uci,trained,base)):
        raise ValueError('incomplete comparison')
    print('legal moves', sum(map(len,uci[:MATES])), sum(map(len,uci[MATES:])))
    for mode, pgn in [('trained',trained),('base',base)]:
        hits, close, blunders, triggers = [], [], [], []
        for i, (b, u, p) in enumerate(zip(bs, uci, pgn, strict=True)):
            if set(u) != set(p) or set(p) != {m.uci() for m in b.legal_moves}:
                raise ValueError('incomplete legal set')
            vals = np.array(list(p.values()))
            if (vals.shape != (len(p), 3) or not np.isfinite(vals).all() or
                    not np.isfinite(list(u.values())).all() or np.max(vals) > 1e-5):
                raise ValueError('bad score')
            picks = winners(u,p)
            triggers.append(max(v[1] for v in p.values()) >= math.log(.5))
            mates = {m.uci() for m in b.legal_moves if b.gives_check(m) and b.san(m).endswith('#')}
            if i < MATES:
                hits.append([m in mates for m in picks.values()])
            else:
                labels = test[i-MATES]['moves']
                regret = np.array([max(labels.values())-labels[m] for m in picks.values()])
                close.append(regret<=50)
                blunders.append(regret>=100)
        h = np.array(hits)
        print(mode, list(picks),'mate', h.sum(0), 'close', np.sum(close,0),
              'blunder',np.sum(blunders,0), 'trigger',sum(triggers[:MATES]),sum(triggers[MATES:]))
        print('gained vs UCI', (h & ~h[:,0:1]).sum(0), 'lost', (~h & h[:,0:1]).sum(0))


if __name__ == '__main__':
    if sys.argv[1:] == ['canary']:
        for mode in MODES:
            run(mode,None,True)
    elif sys.argv[1:] == ['evaluate'] and os.getenv('LANE_ARM_FILE'):
        rs = RunStatus('inkchoice', kind='bench', total_steps=744, phase='setup')
        try:
            for mode in MODES:
                run(mode,rs)
            audit()
            rs.finish(note='All legal moves scored',step=744)
        except Exception as exc:
            rs.fail(type(exc).__name__)
            raise
    elif not sys.argv[1:]:
        audit()
    else:
        raise SystemExit('specify canary or armed evaluate; no arguments to audit')
