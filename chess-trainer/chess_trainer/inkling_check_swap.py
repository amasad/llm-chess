"""Two possible king moves, two moves by one attacker. Swap which gives check.

Both defenses are constructed in a seeded shuffle, not ordered by
what the human played. Neither game nor model output selects a winner.
"""
import io
import json
import random
import re
import sys
from pathlib import Path

import chess
import numpy as np
import tinker
import zstandard

from .inkling_eval import ROOT, DIR, HOLD, digest, write, MODEL, tokenizer, reserve
from .inkling_mate_pairs import key, SOURCE_SHA, PACK, boards
from .inkling_mate_readout import PARENT, MARKERS, submit, collect, prompt
from .inkling_mate_audit import positive
from .run_status import RunStatus

SWAP = ROOT/'inkcheck_swap.json'
COUNT = 160


def stem(b,m):
    return b.san(m).rstrip('+#')


def validate(row):
    root = chess.Board()
    for u in row['history'].split():
        root.push_uci(u)
    ms = [chess.Move.from_uci(u) for u in row['moves']]
    if ms[0].from_square != ms[1].from_square:
        raise ValueError('attacker changed')
    pair = []
    for i,u in enumerate(row['kings']):
        b = root.copy()
        k = chess.Move.from_uci(u)
        if (k.from_square != root.king(root.turn) or b.is_capture(k) or b.is_castling(k)
                or k not in b.legal_moves or b.gives_check(k)):
            raise ValueError('invalid defense')
        b.push(k)
        if b.is_game_over():
            raise ValueError('terminal position')
        for j,m in enumerate(ms):
            if m not in b.legal_moves or b.is_capture(m) or b.san(m).endswith('#') or b.gives_check(m) != (i==j):
                raise ValueError('check labels incorrect')
        pair.append(b)
    a,b = pair
    if a.fen().split()[1:] != b.fen().split()[1:] or any(stem(a,m)!=stem(b,m) for m in ms):
        raise ValueError('other prompt changes')
    return pair


def construct(b, seen, rng):
    k = b.king(b.turn)
    choices = []
    for w in b.generate_legal_moves(from_mask=chess.BB_SQUARES[k]):
        if b.is_capture(w) or b.is_castling(w) or b.gives_check(w):
            continue
        a = b.copy()
        a.push(w)
        if key(a) not in seen and not a.is_game_over():
            choices.append(a)
    rng.shuffle(choices)
    for i,a in enumerate(choices):
        for c in choices[i+1:]:
            xs, ys = [], []
            for m in a.legal_moves:
                if m.promotion or a.is_castling(m) or a.is_capture(m) or not c.is_legal(m) or c.is_capture(m):
                    continue
                if a.gives_check(m) == c.gives_check(m) or stem(a,m)!=stem(c,m):
                    continue
                if a.san(m).endswith('#') or c.san(m).endswith('#'):
                    continue
                (xs if a.gives_check(m) else ys).append(m)
            options = [(x,y) for x in xs for y in ys if x.from_square==y.from_square]
            if options:
                x,y = rng.choice(options)
                return dict(history=' '.join(m.uci() for m in b.move_stack),
                            kings=[a.peek().uci(),c.peek().uci()],moves=[x.uci(),y.uci()])


def build(path):
    if SWAP.exists() or digest(path) != SOURCE_SHA:
        raise ValueError('existing pack or changed source')
    seen = {key(b) for row in json.loads(PACK.read_text()) for b in boards(row)}
    for file in [HOLD, DIR/'pilot.jsonl',DIR/'extra.jsonl',DIR/'standard.jsonl',DIR/'conversion.jsonl']:
        with file.open() as f:
            seen.update(' '.join(json.loads(line)['fen'].split()[:4]) for line in f)
    rng = random.Random(2413)
    rows = []
    with path.open('rb') as f,zstandard.ZstdDecompressor().stream_reader(f) as stream:
        for line in io.TextIOWrapper(stream,errors='replace'):
            if not line.startswith('1. ') or '#' in line:
                continue
            san = re.sub(r'\{[^}]*\}|\d+\.+', '', line).split()[:-1]
            indices = [i for i in range(16,min(80,len(san))) if re.fullmatch('K[a-h][1-8]',san[i])]
            if not indices:
                continue
            b = chess.Board()
            try:
                for word in san[:rng.choice(indices)]:
                    b.push_san(word.rstrip('!?'))
            except ValueError:
                continue
            row = construct(b,seen,rng)
            if row:
                seen.update(map(key,validate(row)))
                rows.append(row)
            if len(rows)==COUNT:
                break
    if len(rows)!=COUNT:
        raise ValueError('insufficient games')
    write(SWAP,rows)
    print(digest(SWAP))


if __name__ == '__main__' and sys.argv[1:] == ['build']:
    build(Path('/tmp/inksept.zst'))

SWAP_SHA = '231259a0ca299a97c56273fdea5c392ea8d228b84e17f9ce6bb72a18914e41d9'
DEST = ROOT/'inkcheck_scores.json'
META = dict(model=MODEL, sampler=PARENT['path'], pack=SWAP_SHA, markers=MARKERS, sdk='0.43.0')


def evaluate():
    if digest(SWAP)!=SWAP_SHA or tinker.__version__!=META['sdk']:
        raise ValueError('changed pack or SDK')
    rows = json.loads(SWAP.read_text())
    doc = json.loads(DEST.read_text()) if DEST.exists() else dict(identity=META,scores=[])
    if doc['identity'] != META:
        raise ValueError('stale scores')
    scores = doc['scores']
    if len(scores) == COUNT:
        return
    tok = tokenizer()
    svc = tinker.ServiceClient()
    client = svc.create_sampling_client(model_path=META['sampler']).result(timeout=90)
    if client.get_base_model()!=MODEL:
        raise ValueError('wrong sampler')
    while len(scores)<COUNT:
        i = len(scores)
        tokens = [prompt(tok,b,u,'pgn') for r in rows[i:i+(24 if i else 1)]
                  for b in validate(r) for u in r['moves']]
        reserve('inkmate-check-swap', sum(len(p)+5 for p in tokens), .15)
        futures = [submit(client,p,MARKERS) for p in tokens]
        out = [collect(f,len(p),MARKERS)[-2:] for f,p in zip(futures,tokens,strict=True)]
        scores.extend(np.array(out).reshape(-1,2,2,2).tolist())
        write(DEST,doc)
        rs.update(step=len(scores),phase='score check swap')


def audit():
    if digest(SWAP)!=SWAP_SHA:
        raise ValueError('pack changed')
    rows = json.loads(SWAP.read_text())
    if len({r['history'] for r in rows})!=COUNT or len({key(b) for r in rows for b in validate(r)})!=2*COUNT:
        raise ValueError('duplicate board')
    doc = json.loads(DEST.read_text())
    s = np.array(doc['scores'])
    if doc['identity'] != META or s.shape != (COUNT,2,2,2) or not np.isfinite(s).all():
        raise ValueError('wrong scores')
    for i,k in enumerate(('#','+')):
        margins = s[:,[0,1],[0,1],i] - s[:,[0,1],[1,0],i]
        print(k,positive(margins.sum(1)),'correct on both',int((margins>0).all(1).sum()),
              'wrong on both',int((margins<0).all(1).sum()), 'all boards',int((margins>0).sum()))


if __name__=='__main__':
    if sys.argv[1:] == ['evaluate']:
        rs=RunStatus('inkcheckswap',kind='bench',total_steps=COUNT,phase='canary')
        try:
            evaluate()
            audit()
            rs.finish(step=COUNT,note='check swap archived')
        except Exception as exc:
            rs.fail(type(exc).__name__)
            raise
    elif not sys.argv[1:]:
        audit()
