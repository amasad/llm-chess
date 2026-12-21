"""A finite, exact input domain for an isolated Inkling endgame experiment.

The *defender* moves next. All candidate moves of the strong side are
scored via their resulting boards, never through a best-move table.
Map rotations/reflections of the same board to one representative.
"""
import json
import chess
import numpy as np
from .inkling_eval import ROOT, DIR, digest, tokenizer

INPUT = DIR/'pass_end_inputs.json'
PIECES = {'Q': chess.QUEEN, 'R': chess.ROOK}


def transforms():
    for flip in range(4):
        for transpose in (False, True):
            def symmetry(s):
                x,y = s % 8, s // 8
                if flip & 1:
                    x = 7-x
                if flip & 2:
                    y = 7-y
                if transpose:
                    x,y = y,x
                # Index by file then rank, not rank then file.
                return x*8+y
            yield tuple(map(symmetry, chess.SQUARES))


SYMMETRIES = tuple(transforms())


def canonical(k, w, p):
    """Tuple of defending king, attacking king, major piece, in that order."""
    return min((t[k],t[w],t[p]) for t in SYMMETRIES)


def index_table():
    """Direct index C[k,w,p], using no game-theoretic information."""
    k,w,p = np.indices((64,64,64))
    code = np.full(k.shape, 64**3)
    for s in SYMMETRIES:
        t = np.array(s)
        code = np.minimum(code, t[k]*4096 + t[w]*64 + t[p])
    ok = (np.maximum(abs(k%8-w%8), abs(k//8-w//8))>1) & (p!=k) & (p!=w)
    reps, inv = np.unique(code[ok], return_inverse=True)
    table = np.full(k.shape, -1, dtype=np.int32)
    table[ok] = inv
    return np.column_stack([reps//4096,reps//64%64,reps%64]), table


REPS, INDEX = index_table()


def board(kind, triple, turn=chess.BLACK):
    k,w,p = map(int,triple)
    b = chess.Board.empty()
    for s, piece in [(k,'k'),(w,'K'),(p,kind)]:
        b.set_piece_at(s,chess.Piece.from_symbol(piece))
    b.turn=turn
    return b


def encode():
    tok=tokenizer()
    # Piece, defending king, attacking king, major piece. Same 7 tokens
    # regardless of check, draw, mate or move history.
    ids=[]
    for kind in PIECES:
        prompts=[kind+' '+' '.join(chess.square_name(i) for i in squares) for squares in REPS]
        batch=tok.encode_batch(prompts)
        if any(len(z.ids)!=7 or tok.decode(z.ids)!=s for z,s in zip(batch,prompts)):
            raise ValueError('nonuniform input')
        ids.extend(z.ids for z in batch)
    if len(set(map(tuple,ids)))!=len(ids):
        raise ValueError('duplicate encodings')
    markers=[tok.encode(s).ids for s in (' win',' draw')]
    assert markers==[[153030],[153266]]
    DIR.mkdir(exist_ok=True,parents=True)
    INPUT.write_text(json.dumps(dict(ids=ids,markers=[m[0] for m in markers]),separators=(',',':')))
    print(len(REPS),len(ids),digest(INPUT))


if __name__=='__main__':
    encode()
