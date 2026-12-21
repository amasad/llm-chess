"""When taking a hanging piece is either forced mate or simply good.

Use a Lichess puzzle's last opponent move as a fork in a legal history.
Try other moves by that same opponent, keeping the exact sacrifice AND
the exact capturing reply legal. Never use the puzzle tags as ground truth.
"""
from collections import Counter
import hashlib
import io
import json
import random
import sys

import chess
import zstandard

from .repair_data import d, q, s, ROOT, key
from .run_status import RunStatus
from .pointer_file import dumps_safe

WORK = q.data.WORK/"sac"
SOURCE = "https://database.lichess.org/lichess_db_puzzle.csv.zst"
SHA = "0a2025b97e236be342635cdcda66ce2d23b181cad32e174be334a8482e1fe838"


def mates(b):
    for move in list(b.legal_moves):
        if not b.gives_check(move):
            continue
        b.push(move)
        done = b.is_checkmate()
        b.pop()
        if done:
            return move.uci()
    return None


def witness(b, offer, take):
    """Return the final mating move for *every* reply, or an escape.

    For negative examples require an escape by the *same capture* that
    loses on the real board. Never count an attacked but pinned taker.
    """
    if (offer not in b.legal_moves or b.is_check() or not b.gives_check(offer)
            or b.is_game_over() or b.halfmove_clock>=97):
        return None
    loss = s.capture(b,offer)
    if not loss or loss[1]!=take.uci():
        return None
    p = b.copy(stack=False)
    p.push(offer)
    replies = list(p.legal_moves)
    if take not in replies:
        return None
    proof = {}
    for reply in [take]+[m for m in replies if m!=take]:
        p.push(reply)
        win = mates(p)
        p.pop()
        if not win:
            if reply==take:
                return dict(loss=loss[0], proof={}, replies=len(replies))
            return None
        proof[reply.uci()] = win
    return dict(loss=loss[0], proof=proof, replies=len(replies))


def mine(fen, moves, rng):
    root = chess.Board(fen)
    if not root.is_valid() or root.ply()<12 or root.is_game_over():
        return None
    actual, offer, take = map(chess.Move.from_uci,moves[:3])
    if actual not in root.legal_moves or actual.promotion or offer.promotion or take.promotion:
        return None
    good = root.copy()
    good.push(actual)
    positive = witness(good,offer,take)
    if not positive or not positive["proof"] or mates(good):
        return None
    piece = good.piece_type_at(offer.from_square)
    if piece not in (chess.QUEEN,chess.ROOK,chess.BISHOP,chess.KNIGHT):
        return None
    # The king, taker, offered piece and victim must have the same identities
    # on both boards. Alternative last moves can open an escape or cut a line.
    fixed = {square:good.piece_at(square) for square in
             (offer.from_square, offer.to_square, take.from_square)}
    others = list(root.legal_moves)
    rng.shuffle(others)
    others.sort(key=lambda x:(x.from_square!=actual.from_square,
                              root.is_capture(x)!=root.is_capture(actual)))
    alternatives = []
    for move in others:
        if move == actual or move.promotion:
            continue
        bad = root.copy()
        bad.push(move)
        if any(bad.piece_at(k)!=v for k,v in fixed.items()):
            continue
        negative = witness(bad,offer,take)
        if not negative or negative["proof"] or negative["loss"]!=positive["loss"] or mates(bad):
            continue
        alternatives.append(dict(move=move.uci(), same=move.from_square==actual.from_square,
                                 replies=negative["replies"]))
        if len(alternatives)==3:
            break
    if alternatives:
        return dict(fen=fen, actual=actual.uci(), offer=offer.uci(), take=take.uci(),
                    piece=chess.piece_symbol(piece).upper(), alternatives=alternatives, **positive)


def inputs():
    path=WORK/"puzzles.zst"
    if q.digest(path)!=SHA:
        raise ValueError("wrong puzzle prefix")
    with path.open("rb") as f, zstandard.ZstdDecompressor().stream_reader(f) as stream:
        for line in io.BufferedReader(stream):
            if b"mateIn2" not in line or b"sacrifice" not in line or not line.endswith(b"\n"):
                continue
            k,fen,moves,_,_,_,_,_,url,*_=line.decode().strip().split(",")
            game=hashlib.sha256(url.split("#")[0].encode()).hexdigest()
            yield k,game,fen,moves.split()


def run():
    WORK.mkdir(exist_ok=True)
    rows=[]
    seen=set()
    rng=random.Random(49281)
    for k,game,fen,moves in inputs():
        if game in seen:
            continue
        r=mine(fen,moves,rng)
        if r:
            seen.add(game)
            rows.append(dict(id=k,game=game,**r))
    print("potential cases",len(rows),Counter(x["piece"] for x in rows),
          "same attacker-side piece moved",sum(r["alternatives"][0]["same"] for r in rows))
    q.seal(WORK/"pool.json",rows)


if __name__=="__main__":
    run()
