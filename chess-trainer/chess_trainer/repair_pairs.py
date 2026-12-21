"""Legal crossed decisions: two replies of the *same* enemy piece.

From one real prefix choose A/B replies and two moves X/Y of our same
piece. AX and BY hang the moved piece; AY and BX cannot be captured
on the destination. Each board and each candidate occurs once per label.
This is not simply comparing a losing queen move with a good pawn move.
"""
import json
from pathlib import Path
import random
import sys
from itertools import combinations
from collections import Counter

import chess

from . import beyond_data as d
from .beyond_data import q, s, ROOT, RunStatus
from .pointer_file import dumps_safe

WORK = q.data.WORK/"repair"
SHA = {"01": "a03761584d4fccb4de11dcffb7bcbdfaf1c209cc96280459657d4617d0aa30e8",
       "02": "493f851ec75fa27c0ae9aa1904e64541a0a05dd61e8c2bb6c76cf7ef6a87bb6e",
       "03": "8f29c8c88a53ab85ca893a827cbeefa657feffc961367b0f498935772cfff7a6",
       "04": "8c327353c741c1d14b505d9cee29f65710147efbfdfadff4d51774a2665eda6f",
       "08": "e35e203625af153d8a1a1b6ea9de5c33d94aa6ce5682350a8a8fc361676bcb96"}


def status(b, move, attacker):
    """Only the last mover can take a hanging move; no taker for safe."""
    b.push(move)
    try:
        captures = list(b.generate_legal_captures(to_mask=chess.BB_SQUARES[move.to_square]))
    finally:
        b.pop()
    if not captures:
        return 0
    if len(captures) != 1 or captures[0].from_square != attacker:
        return None
    return 1 if s.capture(b, move) else None


def children(root):
    branches = {}
    for reply in root.legal_moves:
        if (reply.promotion or root.is_capture(reply) or root.is_castling(reply)
                or root.gives_check(reply)):
            continue
        b = root.copy(stack=False)
        b.push(reply)
        if b.is_game_over():
            continue
        targets = b.attacks_mask(reply.to_square)
        options = {m for m in b.legal_moves if not b.is_capture(m)
                   and b.piece_type_at(m.from_square) in (2, 3, 4, 5)}
        risky = {m for m in options if chess.BB_SQUARES[m.to_square] & targets
                 and status(b, m, reply.to_square) == 1}
        if risky:
            branches[reply] = b, options, risky
    return branches


def cases(root, rng, rank_only=False):
    branches = children(root)
    pairs = list(combinations(branches, 2))
    rng.shuffle(pairs)
    for a, b in pairs:
        if a.from_square != b.from_square:
            continue
        aa, am, ax = branches[a]
        bb, bm, by = branches[b]
        for x in sorted(ax & bm, key=chess.Move.uci):
            for y in sorted(by & am, key=chess.Move.uci):
                if x == y or x.from_square != y.from_square:
                    continue
                same = x.to_square % 8 == y.to_square % 8
                if rank_only and not same:
                    continue
                if (status(bb, x, b.to_square) != 0 or status(aa, y, a.to_square) != 0
                        or any(z.gives_check(m) for m in (x, y) for z in (aa, bb))):
                    continue
                yield dict(history=d.history(root), replies=[a.uci(), b.uci()],
                           moves=[x.uci(), y.uci()], rank=same,
                           actor=root.piece_at(a.from_square).symbol().upper(),
                           piece=root.piece_at(x.from_square).symbol().upper())


def mine(month, count):
    rng = random.Random(7236+int(month))
    rows = []
    for i, b in d.games(WORK/(month+".zst"), SHA[month]):
        r = next(cases(b, rng, rank_only=True), None)
        if r:
            r["i"] = i
            rows.append(r)
        if i+1 >= count:
            break
    print(month, "scanned", i+1, "found", len(rows), Counter(r["piece"] for r in rows),
          Counter(r["actor"] for r in rows), flush=True)
    (WORK/(month+"_pool.json")).write_text(dumps_safe(rows))


if __name__ == "__main__":
    mine(sys.argv[1], int(sys.argv[2]))
