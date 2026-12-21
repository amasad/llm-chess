"""Two paths to the same king. Move one defender, not the king.

We start from actual games and branch twice. Both attacking continuations
are legal on both boards. The two checking rays must each have a square
on which the *same* defender can interpose. No model, PGN result or
human choice of continuation is used to decide which games to keep.
"""
import io
import itertools
import json
import random
import re
from collections import Counter, defaultdict
import sys

import chess
import zstandard
from .inkling_eval import DIR, ROOT, HOLD, digest, write, tokenizer
from .inkling_mate_pairs import key

SOURCES = {'07':'78686ccd7323847a9d1640d378659b712f9eaf72e71a01c8eb46c354a464cb88',
           '06':'4ce4f4cb8eac2d940c34f0824a3b8243a0dfe751272d23ee17b69a51b3f306e2'}
PACK = ROOT/'inkblock_games.json'
INPUTS = DIR/'pass_blockers.json'


def stem(b,m):
    return b.san(m).rstrip('+#')


def line(s,t):
    return 'axis' if chess.square_file(s)==chess.square_file(t) or chess.square_rank(s)==chess.square_rank(t) else 'diag'


def validate(r):
    root=chess.Board()
    for u in r['history'].split():
        root.push_uci(u)
    king=root.king(root.turn)
    defenses,moves=[[chess.Move.from_uci(u) for u in r[k]] for k in ('defenses','moves')]
    if root.is_game_over() or len(defenses)!=2 or len(moves)!=2:
        raise ValueError('not a two-way decision')
    for pair in (defenses,moves):
        if pair[0].from_square!=pair[1].from_square or pair[0]==pair[1]:
            raise ValueError('origin changed')
    boards=[]
    for i,d in enumerate(defenses):
        if (d not in root.legal_moves or d.promotion or root.is_capture(d) or
                root.gives_check(d) or root.is_castling(d) or d.from_square==king):
            raise ValueError('invalid defending move')
        b=root.copy()
        b.push(d)
        if b.is_game_over() or b.king(not b.turn)!=king:
            raise ValueError('changed king')
        for j,m in enumerate(moves):
            if (m not in b.legal_moves or b.is_capture(m) or m.promotion or
                    b.piece_type_at(m.from_square) not in (chess.QUEEN,chess.ROOK,chess.BISHOP)):
                raise ValueError('invalid checking candidate')
            b.push(m)
            obstacles=chess.between(m.to_square,king)&b.occupied
            expected=0 if i==j else chess.BB_SQUARES[d.to_square]
            if (obstacles!=expected or b.is_check()!=(i==j) or b.is_game_over() or
                    b.checkers_mask()!=(chess.BB_SQUARES[m.to_square] if i==j else 0)):
                raise ValueError('not a single blocker reversal')
            b.pop()
        boards.append(b)
    a,b=boards
    if a.fen().split()[1:]!=b.fen().split()[1:] or any(stem(a,m)!=stem(b,m) for m in moves):
        raise ValueError('metadata or candidate notation changed')
    return boards


def geometry(r,king):
    return '-'.join(sorted(line(chess.parse_square(u[2:]),king) for u in r['moves']))


def rays(s,p,occ):
    # python-chess sliding attack tables include the first occupied square.
    a=0
    if p!=chess.BISHOP:
        a|=chess.BB_FILE_ATTACKS[s][occ&chess.BB_FILE_MASKS[s]]
        a|=chess.BB_RANK_ATTACKS[s][occ&chess.BB_RANK_MASKS[s]]
    if p!=chess.ROOK:
        a|=chess.BB_DIAG_ATTACKS[s][occ&chess.BB_DIAG_MASKS[s]]
    return a


def find(b,rng):
    k=b.king(b.turn)
    attackers=(b.queens|b.rooks|b.bishops)&b.occupied_co[not b.turn]
    # Temporarily lift a possible defender. A destination for a sliding
    # check must be visible from both the attacker and the defending king.
    by_src=defaultdict(list)
    for u in b.generate_legal_moves(from_mask=~(b.kings|b.pawns),to_mask=~b.occupied):
        if u.promotion or b.is_castling(u):
            continue
        by_src[u.from_square].append(u)
    srcs=[s for s,v in by_src.items() if len(v)>1]
    rng.shuffle(srcs)
    for s in srcs:
        occ=b.occupied^chess.BB_SQUARES[s]
        defmask=sum(chess.BB_SQUARES[d.to_square] for d in by_src[s])
        for a in chess.scan_forward(attackers):
            p=b.piece_type_at(a)
            targets=rays(a,p,occ)&rays(k,p,occ^chess.BB_SQUARES[a])&~occ
            if not targets&(targets-1):
                continue
            lines=[(t,chess.between(t,k)&defmask) for t in chess.scan_forward(targets)]
            rng.shuffle(lines)
            for (x,u),(y,v) in itertools.combinations(lines,2):
                if not u or not v or u&v:
                    continue
                def options(mask):
                    choices=list(chess.scan_forward(mask))
                    rng.shuffle(choices)
                    return choices
                for d,e in itertools.product(options(v),options(u)):
                    r=dict(history=' '.join(m.uci() for m in b.move_stack),
                           defenses=[chess.Move(s,t).uci() for t in (d,e)],
                           moves=[chess.Move(a,t).uci() for t in (x,y)])
                    try:
                        pair=validate(r)
                    except ValueError:
                        continue
                    return r,pair,geometry(r,k)


def generate(month,limit=None):
    path=DIR/f'pass_{month}.zst'
    if digest(path)!=SOURCES[month]:
        raise ValueError('source differs')
    rng=random.Random(1703+int(month))
    with path.open('rb') as f,zstandard.ZstdDecompressor().stream_reader(f) as stream:
        for n,line_text in enumerate((l for l in io.TextIOWrapper(stream,errors='replace') if l.startswith('1. '))):
            if limit and n>=limit:
                break
            san=re.sub(r'\{[^}]*\}|\d+\.+','',line_text).split()[:-1]
            b=chess.Board()
            for j,token in enumerate(san[:68]):
                try:
                    b.push_san(token.rstrip('!?'))
                except ValueError:
                    break
                if j<13 or j%2!=n%2 or b.is_check():
                    continue
                found=find(b,rng)
                if found:
                    r,pair,g=found
                    yield dict(r,month=month,game=n,geometry=g),pair
                    break


SPLIT={'07':384,'06':192}


def encode(rows):
    # No board key, outcome, player data, labels, or alternative move goes
    # into a prompt. Both candidate stems follow identical histories until
    # the final defending move, which also has no check/capture suffix.
    DIR.mkdir(exist_ok=True,parents=True)
    tok=tokenizer()
    ids=[]
    for row in rows:
        for b in validate(row):
            for u in row['moves']:
                san=b.root().variation_san([*b.move_stack,chess.Move.from_uci(u)]).rstrip('+#')
                seq=tok.encode(san).ids
                if tok.encode(san+'+').ids!=seq+[10] or len(seq)>1024:
                    raise ValueError('invalid marker boundary')
                ids.append(seq)
    if len({tuple(s) for s in ids})!=len(ids):
        raise ValueError('repeated input')
    n=4*SPLIT['07']
    INPUTS.write_text(json.dumps(dict(pack=digest(PACK),train=n,ids=ids),separators=(',',':')))
    print(digest(PACK),digest(INPUTS),len(ids),sum(map(len,ids)))


def build():
    if PACK.exists():
        raise ValueError('pack exists')
    seen=set()
    for f in [HOLD]+[DIR/(s+'.jsonl') for s in ('pilot','extra','standard','conversion')]:
        with f.open() as stream:
            seen.update(' '.join(json.loads(s)['fen'].split()[:4]) for s in stream)
    seen.update(' '.join(r['fen'].split()[:4]) for r in json.loads((ROOT/'inkconv_pack.json').read_text()))
    histories={r['history'] for p in ('inkcheck_swap','inkmate_pairs','inkpass_crossed')
               for r in json.loads((ROOT/(p+'.json')).read_text())}
    samples=[]
    for month,size in SPLIT.items():
        rows=[]
        for r,bs in generate(month):
            keys=set(map(key,bs))
            if r['history'] in histories or len(keys)!=2 or keys & seen:
                continue
            rows.append(r)
            seen.update(keys)
            histories.add(r['history'])
            if len(rows)==size:
                break
        print(month,len(rows),Counter(r['geometry'] for r in rows),flush=True)
        if len(rows)!=size:
            raise ValueError('too few positions')
        random.Random(1700+int(month)).shuffle(rows)
        samples.extend(rows)
    write(PACK,samples)
    encode(samples)


if __name__=='__main__':
    if sys.argv[1:]==['build']:
        build()
    elif sys.argv[1:]==['encode']:
        encode(json.loads(PACK.read_text()))
    elif len(sys.argv)==3 and sys.argv[1]=='survey' and sys.argv[2] in SOURCES:
        print(Counter(r['geometry'] for r,_ in generate(sys.argv[2],1000)))
    else:
        raise SystemExit('build | encode | survey 06|07')
