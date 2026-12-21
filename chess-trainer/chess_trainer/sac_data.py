"""Build immutable Qwen input panels before opening a model copy."""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path

import chess

from . import sac_pairs as gen, sac_screen as filter_, sac_field as field
from .sac_pairs import ROOT,WORK,RunStatus,q,s,d,key,dumps_safe
from .sac_screen import board

PLAN=ROOT/"QWEN_SAC_PLAN.md"
PACK=ROOT/"sac_inputs.json"


def verify(r):
    a,b=board(r,True),board(r,False)
    offer,take=map(chess.Move.from_uci,(r["offer"],r["take"]))
    positive=gen.witness(a,offer,take)
    negative=gen.witness(b,offer,take)
    if (not positive or not negative or not positive["proof"] or negative["proof"]
            or positive["proof"]!=r["proof"] or positive["loss"]!=negative["loss"]
            or a.peek().from_square!=b.peek().from_square
            or a.halfmove_clock!=b.halfmove_clock or gen.mates(a) or gen.mates(b)
            or any(a.piece_at(z)!=b.piece_at(z) for z in
                   (offer.from_square,offer.to_square,take.from_square))):
        raise ValueError("invalid compensated pair")
    for br in (a,b):
        br.parse_uci(r["alternative"])
    e=r["evidence"]
    if any(e[x]["cp"]-e["taken"]["cp"]<300 for x in ("root","safe")):
        raise ValueError("insufficient gap")


def recheck(rows):
    with d.engine() as sf:
        return [r for row in rows if (r:=filter_.screen(sf,row,40000))]


def panels():
    candidates=json.loads((WORK/"screen.json").read_text())
    fresh=json.loads((WORK/"field.json").read_text())
    seen=field.seen_boards()
    for r in fresh["ordinary"]+fresh["crossed"]:
        seen.add(key(d.board(r)))
        if "moves" in r:
            seen.update(key(b) for b in field.prior.boards(r))
    records=[]
    games=set()
    for r in candidates:
        fp={key(chess.Board(r["fen"])),key(board(r,True)),key(board(r,False))}
        if fp&seen or r["game"] in games or len(r["alternative"])!=4:
            continue
        verify(r)
        seen.update(fp)
        games.add(r["game"])
        records.append(r)
    a,b=min(len(records)//3,384),min(len(records)//6,128)
    hold=records[a+b:a+b+512]
    rs=RunStatus("qwen_sac_confirm",kind="eval",total_steps=len(hold))
    try:
        kept=[]
        with ThreadPoolExecutor(7) as pool:
            for i,batch in enumerate(pool.map(recheck,[hold[i:i+12] for i in range(0,len(hold),12)])):
                kept+=batch
                rs.update(step=min((i+1)*12,len(hold)),phase="40k",metrics={"kept":len(kept)})
        if len(kept)<128:
            raise ValueError("not enough corroborated pairs")
        groups=dict(fit=records[:a],dev=records[a:a+b],test=kept,**fresh)
        q.seal(WORK/"panels.json",groups)
        print("panels:",{k:len(v) for k,v in groups.items()},"pre-check",len(hold),flush=True)
        rs.finish(note="40k corroboration complete")
        return groups,dict(screen=len(candidates),eligible=len(records),rechecked=len(hold),
                           excluded=len(hold)-len(kept))
    except BaseException as exc:
        rs.fail(str(exc))
        raise


def pair_job(tok,b,moves):
    tails=[tok.encode(" "+b.parse_uci(u).uci()+"\n").ids for u in moves]
    if any(len(v)!=5 for v in tails) or tails[0]==tails[1]:
        raise ValueError("invalid pair")
    return [tok.encode(q.data.chess_core.render_prompt(b,perception=False)).ids,tails]


def render(groups,stats):
    tok=d.tokenizer()
    jobs={}
    for k in ("fit","dev","test","stripped"):
        rows=groups["test" if k=="stripped" else k]
        jobs[k]=[]
        for r in rows:
            for live in (True,False):
                b=board(r,live)
                if k=="stripped":
                    b=b.copy(stack=False)
                jobs[k].append(pair_job(tok,b,[r["offer"],r["alternative"]]))
    jobs["crossed"]=[pair_job(tok,b,[r["moves"][1],r["moves"][0]]) for r in groups["crossed"]
                     for b in field.prior.boards(r)]
    jobs["legal"]=[d.jobs(tok,board(r,live)) for r in groups["test"] for live in (True,False)]
    jobs["ordinary"]=[d.jobs(tok,d.board(r)) for r in groups["ordinary"]]
    jobs["check"]=json.loads((field.prior.WORK/"check.json").read_text())
    assert jobs["check"]==json.loads(q.data.INPUT.read_text())[:120]
    hashes={}
    for k,rows in jobs.items():
        path=WORK/(k+".json")
        path.write_text(dumps_safe(rows,separators=(",",":")))
        hashes[k]=q.digest(path)
    meta=dict(inputs=hashes,protocol=q.digest(PLAN),panels=q.digest(WORK/"panels.json"),
              counts={k:len(v) for k,v in groups.items()},stats=stats,source=gen.SHA,
              field=field.prior.SHA["08"],engine=d.ENGINE,tokenizer=q.data.TOK,
              pool=q.digest(WORK/"pool.json"),screen=q.digest(WORK/"screen.json"),
              code={Path(p).name:q.digest(Path(p)) for p in
                    (gen.__file__,filter_.__file__,field.__file__,__file__)})
    q.seal(PACK,meta)
    print(stats,Counter(r["piece"] for r in groups["test"]),q.digest(PACK))


if __name__=="__main__":
    q.validate_inputs()
    render(*panels())
