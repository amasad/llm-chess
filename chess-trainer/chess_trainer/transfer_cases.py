"""Filter the public puzzle snapshot by what the first move actually does."""
from collections import Counter
from pathlib import Path
import hashlib
import io
import json
import random
import sys

import chess
import chess.engine
import zstandard

from . import direction_cases as dc, balance_cases as bc
from .direction_cases import old, q, d, ROOT, key, batches
from .direction_data import legal

HOME=q.data.WORK/"transfer"
PLAN=ROOT/"QWEN_TRANSFER_PLAN.md"
NAMES=("fork","discovery","overload")
TAGS=(b"fork",b"discoveredAttack",b"deflection",b"attraction",b"capturingDefender",b"removeDefender")


def read(name):
    return json.loads((HOME/name).read_text())


def start(row):
    b=chess.Board(row["fen"])
    b.push_uci(row["setup"])
    return b


def classify(b,line):
    """Use legal continuations, not only a tag anywhere in the full line."""
    first,reply,last=map(chess.Move.from_uci,line)
    if any(m.promotion for m in (first,reply,last)) or first not in b.legal_moves:
        return
    us=b.turn
    hit=first.to_square
    target=last.to_square
    guard=reply.from_square
    enemy=b.occupied_co[not us]
    substantial=enemy&~b.pawns&~b.kings
    if not chess.BB_SQUARES[target]&substantial or target in (hit,guard):
        return
    c=b.copy()
    c.push(first)
    if reply not in c.legal_moves:
        return
    after=c.copy()
    after.push(reply)
    if last not in after.legal_moves or not after.is_capture(last):
        return
    # A defender could recapture on two *different* occupied squares.
    # Drawing it onto the first must remove its attack on the second.
    if (b.is_capture(first) and reply.to_square==hit and guard in b.attackers(not us,hit)
            and guard in b.attackers(not us,target) and hit not in after.attackers(not us,target)
            and target in c.attacks(guard) and b.piece_type_at(guard)!=chess.KING
            and last.from_square in b.attackers(us,target)):
        return "overload"
    # After the first move a newly unmasked *stationary* slider wins a piece.
    src=last.from_square
    if (src!=hit and b.piece_type_at(src) in (chess.QUEEN,chess.BISHOP,chess.ROOK)
            and target not in b.attacks(src) and target in c.attacks(src)
            and chess.between(src,target)&chess.BB_SQUARES[first.from_square]):
        return "discovery"
    if (src==hit and target in c.attacks(hit)
            and chess.popcount(c.attacks_mask(hit)&c.occupied_co[not us]&~c.pawns)>=2):
        return "fork"


def lines():
    paths=[old.WORK/"puzzles.zst",dc.WORK/"extra.zst",dc.WORK/"more.zst"]
    if [q.digest(f) for f in paths]!=[old.SHA,dc.SHA,bc.NEW]:
        raise ValueError("wrong CC0 source")
    buf=io.BytesIO(b"".join(p.read_bytes() for p in paths))
    with zstandard.ZstdDecompressor().stream_reader(buf) as data:
        for line in io.BufferedReader(data):
            if line.endswith(b"\n"):
                yield line


def extract():
    seen=bc.excluded()
    for g,rows in {**dc.read("b_tactics.json"),**dc.read("b_games.json")}.items():
        for r in rows:
            seen.update(map(key,bc.dd.rows(g,r)))
    games=set()
    for line in lines():
        if b"mateIn2" in line and b"sacrifice" in line:
            games.add(hashlib.sha256(line.split(b",")[8].split(b"#")[0]).hexdigest())
    result={k:[] for k in NAMES}
    sequences=set()
    for line in lines():
        if b"mate" in line or not any(tag in line for tag in TAGS):
            continue
        pid,fen,seq,_,_,_,_,themes,url,*_=line.decode().strip().split(",")
        game=hashlib.sha256(url.split("#")[0].encode()).hexdigest()
        if game in games or "crushing" not in themes:
            continue
        setup,*moves=seq.split()
        if len(moves)<3 or tuple(moves[:3]) in sequences:
            continue
        r=dict(id=pid,fen=fen,setup=setup,line=moves[:3],game=game)
        b=start(r)
        if b.ply()<12 or not b.is_valid():
            continue
        family=classify(b,r["line"])
        if not family or len(result[family])>=780 or key(b) in seen:
            continue
        seen.add(key(b))
        games.add(game)
        sequences.add(tuple(r["line"]))
        result[family].append(dict(r,family=family))
        if min(map(len,result.values()))>=780:
            break
    print({k:len(v) for k,v in result.items()},flush=True)
    q.seal(HOME/"pool.json",result)


def referee(chunk):
    out=[]
    with d.engine() as sf:
        for r in chunk:
            b=start(r)
            pv=sf.analyse(b,chess.engine.Limit(nodes=20000),multipv=2,game=object())
            if len(pv)!=2 or pv[0]["pv"][0].uci()!=r["line"][0]:
                continue
            cp=[v["score"].pov(b.turn).score() for v in pv]
            if None in cp or cp[0]-cp[1]<100 or cp[0]<100:
                continue
            allowed=old.s.allowed(b)
            if len(allowed)<2 or r["line"][0] not in allowed:
                continue
            out.append(dict(r,cp=cp,rival=pv[1]["pv"][0].uci()))
    return out


def build():
    if not (HOME/"pool.json").exists():
        extract()
    pool=read("pool.json")
    if not (HOME/"qualified.json").exists():
        qualified=batches([r for k in NAMES for r in pool[k]],12,referee,"motifs")
        q.seal(HOME/"qualified.json",qualified)
    rows=read("qualified.json")
    print("qualified",Counter(r["family"] for r in rows))
    tok=d.tokenizer()
    panels={"fit":[],"test":[]}
    for name in NAMES:
        section=[r for r in rows if r["family"]==name]
        random.Random(16131).shuffle(section)
        if len(section)<224:
            raise ValueError("insufficient support for "+name)
        panels["fit"].extend(section[:128])
        panels["test"].extend(section[128:384])
    for name,panel in panels.items():
        random.Random(15217).shuffle(panel)
        jobs=[]
        for row in panel:
            b=start(row)
            x=legal(tok,b)
            x["correct"]=sorted(m.uci() for m in b.legal_moves).index(row["line"][0])
            jobs.append(x)
        q.seal(HOME/(name+".json"),jobs)
    q.seal(HOME/"cases.json",panels)
    print("sealed",list(map(len,panels.values())))


if __name__=="__main__":
    HOME.mkdir(exist_ok=True)
    q.validate_inputs()
    build()
