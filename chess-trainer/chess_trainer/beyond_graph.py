"""Exact legal graph, approximate values. Edges never use tablebases.

Nodes on opposite plies live in *different* index spaces. A king can be in
check when it's about to move but not after moving. Treating them as one
space silently drops legal evasions.
"""
from dataclasses import dataclass
from functools import lru_cache
import chess
import numpy as np

from .beyond_data import position
from .inkling_end_board import INDEX


def key(b):
    p = chess.msb(b.pawns & b.occupied_co[chess.WHITE])
    flip = 7 if p % 8 >= 4 else 0
    return b.king(False)^flip, b.king(True)^flip, p^flip


def moves(b):
    return sorted((m for m in b.legal_moves if m.promotion in (None, chess.QUEEN)),
                  key=chess.Move.uci)


def pad(edges, default):
    n = max(map(len, edges))
    return np.array([row+[row[-1] if row else default]*(n-len(row)) for row in edges], "i4")


@dataclass
class Graph:
    black: np.ndarray
    white: np.ndarray
    index: dict
    roots: dict
    stale: np.ndarray
    mate: np.ndarray
    locked: bool

    def backup(self, leaf, transition, rounds):
        """Minimax after a White move. Each round adds one reply and one move.

        A transition (White capture or queen promotion) exits this graph.
        Losing the pawn or allowing stalemate scores below any live leaf.
        """
        if (len(leaf) != len(self.black) or not np.isfinite(leaf).all() or
                np.max(np.abs(leaf)) >= 50 or not np.isfinite(transition).all()):
            raise ValueError("bad minimax scale")
        v = np.array(leaf, dtype="f8")
        win = transition > 0
        for depth in range(rounds+1):
            if depth:
                w = np.append(v, -100.)[self.white].max(1)
                v = np.append(w, -100.)[self.black].min(1)
            v[self.stale] = -100.
            v[self.mate] = 120+depth
            v = np.concatenate([v, transition+win*depth])
        return v

    def leaves(self, indices, depth):
        n = len(self.black)
        board = np.asarray(indices)
        for _ in range(depth):
            children = np.unique(self.white[board])
            replies = np.unique(self.black[children[children < n]])
            board = replies[replies < len(self.white)]
        return np.unique(self.white[board])

    def forced(self, scores, capture_won, limit=50):
        """Adjudication only: all tied White choices AND every Black reply.

        Least fixed point, not greatest: cycles never establish progress.
        A capture must leave a won pawn ending, not just win material.
        """
        by_move = np.append(scores, -100.)[self.white]
        top = by_move == by_move.max(1, keepdims=True)
        won = np.zeros(len(self.black), bool)
        for _ in range(limit):
            w = (~top | np.r_[won, capture_won, False][self.white]).all(1)
            nxt = np.append(w, False)[self.black].all(1)
            if np.array_equal(nxt, won):
                break
            won = nxt
        return w


def build(triples, single=None):
    locked = single is not None
    n = len(triples)
    index = {tuple(map(int, xyz)): i for i, xyz in enumerate(triples)}
    roots = {}
    blue, red, stale, mate = [], [], [], []
    for i, (k, w, p) in enumerate(index):
        b = position(k, w, p, locked)
        row = []
        for m in b.legal_moves:
            if m.to_square == p:
                row.append(-1)
            else:
                t = (m.to_square, w, p)
                row.append(roots.setdefault(t, len(roots)))
        blue.append(row)
        if not row:
            (mate if b.is_check() else stale).append(i)
    # Include white-to-move roots even without a legal predecessor.
    for p in sorted({t[2] for t in index}):
        blocked = {p, p+8} if locked else {p}
        for k in chess.SQUARES:
            if k in blocked or chess.BB_PAWN_ATTACKS[1][p] & (1 << k):
                continue
            for w in chess.SQUARES:
                if w not in blocked and chess.square_distance(k, w) > 1:
                    roots.setdefault((k, w, p), len(roots))
    for k, w, p in roots:
        b = position(k, w, p, locked, True)
        row = []
        for m in b.legal_moves:
            to = m.to_square
            if m.promotion:
                if m.promotion == chess.QUEEN:
                    row.append(n+int(INDEX[k, w, to]))
            elif locked and to == p+8:
                row.append(n+single.index[k, to, p])
            else:
                t = (k, to, p) if m.from_square == w else (k, w, to)
                row.append(index[t])
        red.append(row)
    black = pad(blue, -1)
    black[black < 0] = len(roots)
    white = pad(red, n+(len(single.index) if locked else int(INDEX.max())+1))
    return Graph(black, white, index, roots, np.array(stale, int), np.array(mate, int), locked)


def branch(graph, single, b, m):
    """Encode a real move, preserving UCI tie order even on mirrored files."""
    b.push(m)
    try:
        if m.promotion:
            return len(graph.black)+int(INDEX[b.king(False), b.king(True), m.to_square])
        if graph.locked and b.pawns.bit_count() == 1:
            return len(graph.black)+single.index[key(b)]
        return graph.index[key(b)]
    finally:
        b.pop()


def policy(graph, single, v):
    @lru_cache(maxsize=40000)
    def select(fen):
        b = chess.Board(fen+" w - - 0 1")
        return max(moves(b), key=lambda m: v[branch(graph, single, b, m)]).uci()
    return select
