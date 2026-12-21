"""Independent cases for the static, low-rank Qwen repair study.

The first 32 MiB were already explored. Decode through that prefix (zstd
needs it), but exclude all its source games, including failed candidates.
We use the same chess verifier and referee as the whole-head study.
"""
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
import hashlib
import io
import json
import random
import sys

import chess
import zstandard

from . import sac_pairs as old, sac_field as field, sac_screen as screen
from .sac_data import verify, recheck
from .sac_pairs import RunStatus, ROOT, d, q, key
from .sac_screen import board

WORK=q.data.WORK/"direction"
SHA="baef5ed40db9cb1df49d352932f36830efa81386a775c9d4dd8bc80183e5989c"


def read(name):
    return json.loads((WORK/name).read_text())


def new_puzzles():
    extra=WORK/"extra.zst"
    if q.digest(extra)!=SHA:
        raise ValueError("unrecognized continuation")
    used={game for _,game,_,_ in old.inputs()}
    stream=io.BytesIO((old.WORK/"puzzles.zst").read_bytes()+extra.read_bytes())
    out=[]
    with zstandard.ZstdDecompressor().stream_reader(stream) as data:
        for line in io.BufferedReader(data):
            if b"mateIn2" not in line or b"sacrifice" not in line or not line.endswith(b"\n"):
                continue
            k,fen,moves,_,_,_,_,_,url,*_=line.decode().strip().split(",")
            game=hashlib.sha256(url.split("#")[0].encode()).hexdigest()
            if game not in used:
                used.add(game)
                out.append((k,game,fen,moves.split()))
    random.Random(8127).shuffle(out)
    return out


def mine_batch(part):
    out=[]
    for k,game,fen,moves in part:
        row=old.mine(fen,moves,random.Random(game))
        if row:
            out.append(dict(id=k,game=game,**row))
    return out


def batches(records, size, fn, name, processes=False):
    rs=RunStatus("direction_"+name,kind="eval",total_steps=len(records))
    out=[]
    pool=ProcessPoolExecutor if processes else ThreadPoolExecutor
    try:
        with pool(6) as t:
            parts=(records[i:i+size] for i in range(0,len(records),size))
            for i,chunk in enumerate(t.map(fn,parts)):
                out.extend(chunk)
                rs.update(step=min(len(records),(i+1)*size),phase=name,metrics={"kept":len(out)})
        print(name,len(records),len(out),flush=True)
        rs.finish(note=f"retained {len(out)} rows")
        return out
    except BaseException as exc:
        rs.fail(str(exc))
        raise


def excluded():
    seen=field.seen_boards()
    previous=json.loads((old.WORK/"panels.json").read_text())
    for name,group in previous.items():
        for row in group:
            if name in ("ordinary","crossed"):
                seen.add(key(d.board(row)))
                if name=="crossed":
                    seen.update(key(b) for b in field.prior.boards(row))
            else:
                seen.update((key(chess.Board(row["fen"])),key(board(row,True)),key(board(row,False))))
    return seen


def tactics():
    if not (WORK/"candidates.json").exists():
        mined=batches(new_puzzles(),96,mine_batch,"mine",True)
        rows=screen.eligible(mined)
        seen=excluded()
        rows=[r for r in rows if not {key(chess.Board(r["fen"])),key(board(r,True)),
                                      key(board(r,False))}&seen]
        q.seal(WORK/"candidates.json",rows)
    if not (WORK/"screen.json").exists():
        rows=read("candidates.json")[:4400]
        screened=batches(rows,32,screen.worker,"screen")
        q.seal(WORK/"screen.json",[r for r in screened if len(r["alternative"])==4])
    rows=read("screen.json")
    if len(rows)<1050:
        raise ValueError("not enough independent examples")
    fit=rows[:512]
    dev=rows[512:672]
    test=batches(rows[672:1216],12,recheck,"confirm")
    for r in fit+dev+test:
        verify(r)
    if len(test)<350:
        raise ValueError("too few confirmed examples")
    q.seal(WORK/"tactics.json",dict(fit=fit,dev=dev,test=test))


def ordinary():
    """No selection on earlier model behavior; one example per game."""
    seen=excluded()
    rng=random.Random(3991)
    ordinary,crossed=[],[]
    for i,b in d.games(field.prior.WORK/"08.zst",field.prior.SHA["08"]):
        if i<3500 or key(b) in seen:
            continue
        if len(ordinary)<1024:
            ordinary.append(dict(i=i,history=d.history(b)))
            seen.add(key(b))
            continue
        row=next((r for r in field.prior.gen.cases(b,rng) if r["piece"]=="Q" and not r["rank"]),None)
        if row is None:
            continue
        keys={key(b),*(key(v) for v in field.prior.boards(row))}
        if len(keys)!=3 or seen&keys:
            continue
        if rng.random()<.5:
            row["moves"].reverse()
            row["replies"].reverse()
        row["i"]=i
        crossed.append(row)
        seen.update(keys)
        if len(crossed)==896:
            break
    if len(crossed)!=896:
        raise ValueError("field truncated")
    print("fresh games",ordinary[0]["i"],crossed[-1]["i"],flush=True)
    q.seal(WORK/"games.json",dict(anchor=ordinary[:256],ordinary=ordinary[256:],
                                  safe_fit=crossed[:256],safe_dev=crossed[256:384],
                                  safe_test=crossed[384:]))


if __name__=="__main__":
    q.validate_inputs()
    {"tactics":tactics,"ordinary":ordinary}[sys.argv[1]]()
