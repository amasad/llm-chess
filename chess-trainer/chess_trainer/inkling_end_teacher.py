"""Teacher-only records and the opponent; never called by the attacker.

In KQK and KRK there are no pawns, and a capture would be a draw. A winning
line thus ends with mate rather than a pawn move or a capture. White always
has an odd distance; a nonmated Black has an even distance. Syzygy reports
-1 for a lost, already mated side, so we explicitly encode that case as 0.
"""
import json
import random
import chess
import chess.syzygy
import numpy as np
from .inkling_end_board import REPS, PIECES, ROOT, DIR, board, digest
from .inkling_eval import write

STARTS=ROOT/'inkend_starts.json'
LABELS=ROOT/'inkend_teacher.json'
TABLES=DIR.parent/'syzygy'
FILES={
    'KQvK.rtbw':'517667dff787162dbb1ed9d5d6484d30ee854e686ee0675c08d99ecf045d2d50',
    'KQvK.rtbz':'71ea9444fa5bd42897d781a0c356975ea6f23e0f65a4254e470897031c161c8c',
    'KRvK.rtbw':'386fbde73308e49a4207836922c68b30b664e83c5a37f7fa37305a15cd16f2f1',
    'KRvK.rtbz':'cab59f42e75c2a25da3939231850a79fa838593fff5c28d7772da92062ed965a',
}


def tables():
    tb=chess.syzygy.Tablebase()
    for name,sha in FILES.items():
        path=TABLES/name
        if digest(path)!=sha or tb.add_file(str(path))!=1:
            raise ValueError('wrong tablebase: '+name)
    return tb


def label(tb, b):
    if not b.is_valid() or b.turn:
        raise ValueError('not a legal afterstate')
    if b.is_checkmate():
        return 0
    if b.is_stalemate():
        return -1
    distance=-tb.probe_dtz(b)
    if distance<0 or distance%2:
        raise ValueError('unexpected DTZ')
    return distance or -1


def starts(tb):
    rng=random.Random(4152026)
    packs={}
    for kind in PIECES:
        rows=[]
        indices=list(range(len(REPS)))
        rng.shuffle(indices)
        for i in indices:
            b=board(kind, REPS[i], chess.WHITE)
            if not b.is_valid():
                continue
            d=tb.probe_dtz(b)
            if d<=1:
                continue
            if d%2!=1:
                raise ValueError('expected odd distance')
            rows.append(dict(fen=b.fen(), dtz=d))
            if len(rows)==256:
                break
        packs[kind]=rows
    return packs


def generate():
    with tables() as tb:
        items=starts(tb)
        if STARTS.exists() and items!=json.loads(STARTS.read_text()):
            raise ValueError('starts changed')
        write(STARTS,items)
        targets={}
        for kind in PIECES:
            labels=[label(tb,board(kind,t)) for t in REPS]
            targets[kind]=labels
            print(kind,len(labels),'mates',labels.count(0),'draws',labels.count(-1),
                  'max DTZ',max(labels),flush=True)
        if LABELS.exists() and targets!=json.loads(LABELS.read_text()):
            raise ValueError('teacher changed')
        write(LABELS,targets)
    print('starts',digest(STARTS),'teacher',digest(LABELS))


if __name__=='__main__':
    generate()
