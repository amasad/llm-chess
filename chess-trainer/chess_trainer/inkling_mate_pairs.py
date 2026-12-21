"""One natural mate and a legal counterfactual, with the same two checks.

The alternative history changes only the defender's last move. A target
formerly ending the game now gives check but can be answered, *without*
allowing immediate capture of the checking move's piece. The second move
is a non-mating check in both positions. No engines or model calls here.
"""
import io
import json
import random
import re
from pathlib import Path

import chess
import zstandard

from .inkling_eval import DIR, ROOT, HOLD, digest, write

SOURCE = 'https://database.lichess.org/standard/lichess_db_standard_rated_2026-09.pgn.zst'
SOURCE_SHA = 'e21f1f2895d3c91d11aa9e58b1377aa69365aa80dedd801307f0f0b03f16a818'
PACK = ROOT/'inkmate_pairs.json'
N = 256


def key(b):
    return ' '.join(b.fen().split()[:4])


def boards(row):
    a = chess.Board()
    for u in row['history'].split():
        a.push_uci(u)
    b = a.copy()
    actual = b.pop()
    alt = chess.Move.from_uci(row['alt'])
    if (actual == alt or b.is_capture(actual) or b.is_capture(alt) or
            b.gives_check(actual) != b.gives_check(alt)):
        raise ValueError('defense mismatch')
    b.push_uci(row['alt'])
    if a.king(not a.turn) != b.king(not b.turn) or a.fen().split()[1:] != b.fen().split()[1:]:
        raise ValueError('changed king, rights or counters')
    if a.is_game_over() or b.is_game_over():
        raise ValueError('terminal before candidate')
    x, y = [chess.Move.from_uci(row[k]) for k in ('target', 'foil')]
    for m in (x, y):
        if m.promotion or not a.is_legal(m) or not b.is_legal(m):
            raise ValueError('candidate not comparable')
    if not (a.san(x).endswith('#') and b.san(x) == a.san(x)[:-1]+'+'
            and a.san(y).endswith('+') and b.san(y) == a.san(y)):
        raise ValueError('incorrect contrast')
    child = b.copy()
    child.push(x)
    if not child.is_check() or child.is_game_over() or any(m.to_square == x.to_square for m in child.legal_moves):
        raise ValueError('invalid reply set')
    return a, b


def counterfactual(a, x, seen, rng):
    # Prefer the same defending piece and the same checking piece where possible.
    # Never choose a case using either model's predictions.
    foils = [m for m in a.legal_moves if not m.promotion and a.gives_check(m) and a.san(m).endswith('+')]
    if not foils or x.promotion or a.is_game_over() or key(a) in seen:
        return None
    b = a.copy()
    last = b.pop()
    if b.is_capture(last) or last.promotion:
        return None
    choices = []
    for w in list(b.legal_moves):
        if w == last or w.promotion or b.is_capture(w) or b.gives_check(w) != b.gives_check(last):
            continue
        b.push(w)
        if (a.king(not a.turn) == b.king(not b.turn) and a.fen().split()[1:] == b.fen().split()[1:]
                and key(b) not in seen and b.is_legal(x) and b.san(x) == a.san(x)[:-1]+'+'):
            b.push(x)
            safe = not b.is_game_over() and not any(m.to_square == x.to_square for m in b.legal_moves)
            b.pop()
            if safe:
                for y in foils:
                    if b.is_legal(y) and a.san(y) == b.san(y):
                        choices.append((w.from_square == last.from_square, y.from_square == x.from_square,
                                        a.is_capture(y) == a.is_capture(x), rng.random(), w, y))
        b.pop()
    if not choices:
        return None
    w, y = max(choices)[-2:]
    return dict(history=' '.join(m.uci() for m in a.move_stack), alt=w.uci(), target=x.uci(), foil=y.uci())


def build(path):
    if PACK.exists() or digest(path) != SOURCE_SHA:
        raise ValueError('existing pack or changed source')
    seen = set()
    for p in (DIR/'pilot.jsonl', DIR/'extra.jsonl', HOLD, DIR/'standard.jsonl', DIR/'conversion.jsonl'):
        with p.open() as f:
            seen.update(' '.join(json.loads(line)['fen'].split()[:4]) for line in f)
    seen.update(' '.join(r['fen'].split()[:4]) for r in json.loads((ROOT/'inkconv_pack.json').read_text()))
    rows, rng = [], random.Random(371)
    with path.open('rb') as f, zstandard.ZstdDecompressor().stream_reader(f) as stream:
        for line in io.TextIOWrapper(stream, errors='replace'):
            if not line.startswith('1. ') or '#' not in line:
                continue
            san = re.sub(r'\{[^}]*\}|\d+\.+', '', line).split()[:-1]
            if not 15 <= len(san) <= 84 or not san[-1].endswith('#'):
                continue
            a = chess.Board()
            try:
                for word in san:
                    a.push_san(word.rstrip('!?'))
            except ValueError:
                continue
            if not a.is_checkmate():
                continue
            x = a.pop()
            row = counterfactual(a, x, seen, rng)
            if row:
                seen.update(map(key, boards(row)))
                rows.append(row)
            if len(rows) == N:
                break
    if len(rows) != N:
        raise ValueError(f'only {len(rows)} valid pairs')
    rng.shuffle(rows)
    write(PACK, rows)
    print('matched games', len(rows), 'hash', digest(PACK))


if __name__ == '__main__':
    import sys
    build(Path(sys.argv[1]))
