"""Separate data for a second, predeclared test of composing the edits."""
import hashlib
import io
import json
from pathlib import Path
import random
import sys

import chess
import zstandard

from . import direction_cases as dc, direction_data as dd
from .direction_cases import WORK,ROOT,old,d,q,read,board,key,field,screen,batches

NEW="f91a5bf3f185e8152f4bcb2d9fb9cd2e30b10aede0860eacf8aeb64b4490a967"
SPEC=ROOT/"balance_inputs.json"
PLAN=ROOT/"QWEN_BALANCE_PLAN.md"


def puzzles():
    if q.digest(WORK/"more.zst")!=NEW or q.digest(WORK/"extra.zst")!=dc.SHA:
        raise ValueError("unrecognized continuation")
    used={g for _,g,_,_ in old.inputs()}
    used.update(g for _,g,_,_ in dc.new_puzzles())
    data=io.BytesIO((old.WORK/"puzzles.zst").read_bytes()+(WORK/"extra.zst").read_bytes()+
                    (WORK/"more.zst").read_bytes())
    x=[]
    with zstandard.ZstdDecompressor().stream_reader(data) as stream:
        for line in io.BufferedReader(stream):
            if not (b"mateIn2" in line and b"sacrifice" in line and line.endswith(b"\n")):
                continue
            k,fen,moves,_,_,_,_,_,url,*_=line.decode().strip().split(",")
            g=hashlib.sha256(url.split("#")[0].encode()).hexdigest()
            if g not in used:
                used.add(g)
                x.append((k,g,fen,moves.split()))
    return x


def excluded():
    seen=dc.excluded()
    for name,group in {**read("games.json"),**read("tactics.json")}.items():
        for row in group:
            boards=dd.rows(name,row)
            if len(boards)==2:
                parent=boards[0].copy()
                parent.pop()
                seen.add(key(parent))
            seen.update(map(key,boards))
    return seen


def tactics():
    # No scores have been seen on the unused suffix of the screened pool.
    leftover=read("screen.json")[1216:]
    seen=excluded()
    for row in leftover:
        seen.update((key(chess.Board(row["fen"])),key(board(row,True)),key(board(row,False))))
    if not (WORK/"b_screen.json").exists():
        mined=batches(puzzles(),100,dc.mine_batch,"bm",True)
        eligible=screen.eligible(mined)
        todo=[r for r in eligible if not {key(chess.Board(r["fen"])),key(board(r,True)),
                                           key(board(r,False))}&seen]
        screened=batches(todo,28,screen.worker,"bs")
        q.seal(WORK/"b_screen.json",[r for r in screened if len(r["alternative"])==4])
    raw=leftover+read("b_screen.json")
    dev=raw[:192]
    test=batches(raw[192:1056],12,dc.recheck,"bc")
    if len(test)<650:
        raise ValueError("insufficient new confirmation games")
    for row in dev+test:
        dc.verify(row)
    q.seal(WORK/"b_tactics.json",dict(dev=dev,test=test))


def games():
    seen=excluded()
    rng=random.Random(7361)
    game,quiet=[],[]
    for i,b in d.games(field.prior.WORK/"08.zst",field.prior.SHA["08"]):
        if i<7600 or key(b) in seen:
            continue
        if len(game)<768:
            game.append(dict(i=i,history=d.history(b)))
            seen.add(key(b))
            continue
        r=next((r for r in field.prior.gen.cases(b,rng) if r["piece"]=="Q" and not r["rank"]),None)
        if not r:
            continue
        keys={key(b),*(key(z) for z in field.prior.boards(r))}
        if len(keys)!=3 or keys&seen:
            continue
        seen.update(keys)
        if rng.random()<.5:
            r["moves"].reverse()
            r["replies"].reverse()
        quiet.append(dict(i=i,**r))
        if len(quiet)==640:
            break
    if len(quiet)<640:
        raise ValueError("short ordinary panel")
    print("August range",game[0]["i"],quiet[-1]["i"],flush=True)
    q.seal(WORK/"b_games.json",dict(ordinary=game,safe_dev=quiet[:128],safe_test=quiet[128:]))
    scores=batches(game,16,dd.roots,"br")
    q.seal(WORK/"b_roots.json",dict(engine=d.ENGINE,values=scores,games=q.digest(WORK/"b_games.json")))


def prepare():
    packs={**read("b_games.json"),**read("b_tactics.json")}
    dd.check_split(packs)
    tok=d.tokenizer()
    hashes={"check":q.digest(WORK/"check.json")}
    for name,group in packs.items():
        jobs=[]
        for r in group:
            for b in dd.rows(name,r):
                if name.startswith("safe_"):
                    jobs.append(dd.pair_job(tok,b,r["moves"][::-1]))
                else:
                    jobs.append(dd.legal(tok,b,r if name!="ordinary" else None))
        f=WORK/("b_"+name+".json")
        q.seal(f,jobs)
        hashes[f.stem]=q.digest(f)
    if read("b_roots.json")["games"]!=q.digest(WORK/"b_games.json"):
        raise ValueError("wrong game roots")
    spec=dict(inputs=hashes,plan=q.digest(PLAN),source=NEW,program=q.digest(Path(__file__)),
              parent=q.digest(dd.PACK),fit=q.digest(WORK/"fitted.npz"),lock=q.digest(WORK/"lock.json"),
              cases={k:q.digest(WORK/(k+".json")) for k in ("b_tactics","b_games","b_roots","b_screen")},
              counts={k:len(v) for k,v in packs.items()})
    q.seal(SPEC,spec)
    print("frozen",spec["counts"],q.digest(SPEC))


if __name__=="__main__":
    q.validate_inputs()
    {"games":games,"tactics":tactics,"prepare":prepare}[sys.argv[1]]()
