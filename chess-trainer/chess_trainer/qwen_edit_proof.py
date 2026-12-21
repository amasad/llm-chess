"""Audit the best rook result without the vectorized certificate algorithm.

Start from the stored two output rows and recompute only Qwen's fixed
five-ply policy. The game verifier traverses ordinary python-chess boards.
It asks for every Black move and every top-tied White move. No Syzygy,
teacher labels, vector graph edges or sample defender are used in this
proof walk. State-only memoization is safe here: a repeated position on
the current path refutes the claimed bound and must never be accepted.
"""
from functools import lru_cache
import json
from pathlib import Path

import chess
import numpy as np

from . import qwen_edit_coverage as study, qwen_edit_readout as q
from .inkling_end_play import position
from .inkling_end_search import graph, backup

REPORT = study.ROOT / "qwen_edit_proof.json"


def decisions(b, score):
    moves = {}
    for m in list(b.legal_moves):
        b.push(m)
        try:
            moves[m.uci()] = score[position(b, "R")]
        finally:
            b.pop()
    best = max(moves.values())
    return sorted(m for m, v in moves.items() if v == best)


def verifier(score):
    stack = set()

    @lru_cache(maxsize=None)
    def worst(fen):
        if fen in stack or len(stack) >= 64:
            raise ValueError("cycle or more than 32 attacker moves")
        stack.add(fen)
        try:
            b = chess.Board(fen+" - - 0 1")
            if not b.is_valid() or not b.rooks:
                raise ValueError("invalid position or dropped rook")
            if b.is_checkmate() and not b.turn:
                return 0
            if b.is_game_over():
                raise ValueError("draw or wrong winner")
            moves = decisions(b, score) if b.turn else [m.uci() for m in b.legal_moves]
            worst_case = 0
            for u in moves:
                b.push_uci(u)
                child = b.board_fen()+(" w" if b.turn else " b")
                b.pop()
                worst_case = max(worst_case, worst(child))
            return int(b.turn)+worst_case
        finally:
            stack.remove(fen)
    return worst


def run():
    result = json.loads(study.RESULT.read_text())
    patch = study.rep.checked(study.PATCH, result["patch"])
    starts = study.rep.checked(study.PACK, patch["starts"])["rows"]
    h, _ = q.read("ends")
    logits = q.bf16(np.split(h, 2)[1]@np.array(patch["rows"], dtype="f4").T)
    score = backup(graph("R"), logits[:, 0]-logits[:, 1], 2)
    worst = verifier(score)
    checked, mates = [], 0
    for i, (row, line, bound) in enumerate(zip(starts, result["games"]["edit"],
                                              result["proofs"]["edit"]["turns"], strict=True)):
        b = chess.Board(row["fen"])
        for u in line["moves"].split():
            if study.rep.direct.terminal(b) or (b.turn and decisions(b, score)[0] != u):
                raise ValueError("game does not follow the policy")
            b.push_uci(u)
        if study.rep.direct.terminal(b) != line["end"]:
            raise ValueError("incorrect outcome")
        mates += int(b.is_checkmate())
        if bound:
            actual = worst(chess.Board(row["fen"]).board_fen()+" w")
            if actual != bound:
                raise ValueError("incorrect worst-case turn count")
            checked.append([i, actual])
    if not checked or mates != result["mates"]["edit"] or len(checked) != result["proofs"]["edit"]["n"]:
        raise ValueError("inconsistent score")
    q.seal(REPORT, dict(mates=mates, checked=checked, positions=worst.cache_info().currsize,
                        games=q.digest(study.RESULT), source=q.digest(Path(__file__))))
    print(mates, "mates;", len(checked), "certificates,", worst.cache_info().currsize, "states")


if __name__ == "__main__":
    run()
