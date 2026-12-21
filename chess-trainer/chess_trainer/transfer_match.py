"""Run the same full-legal policy in each seat, using an offline score pipe.

The device sees only token lists and the arm to score. Position construction,
guarding, outcome adjudication and independent replay happen on the CPU.
There is no Stockfish process during games. A round receipt is sealed before
the next round starts, so a disconnected scorer can resume at a ply boundary.
"""
import hashlib
import json
import math
from pathlib import Path
import sys

import chess

from . import direction_audit as previous
from .direction_cases import field
from .transfer_cases import HOME, ROOT, PLAN, dc, d, key, legal, q, read

CHALLENGERS=("D","M")
LIMIT=160
MANIFEST=ROOT/"transfer_inputs.json"
GPU_FILES=(*previous.TRACES,"transfer_run")


def openings():
    games=[]
    seen=set()
    HOME.mkdir(exist_ok=True)
    with d.engine() as sf:
        for i,b in d.games(field.prior.WORK/"08.zst",field.prior.SHA["08"]):
            if i<10500:
                continue
            while len(b.move_stack)>12:
                b.pop()
            if key(b) in seen or b.is_game_over() or b.is_check():
                continue
            score=sf.analyse(b,chess.engine.Limit(nodes=20000),game=object())["score"].white().score()
            if score is None or abs(score)>70:
                continue
            seen.add(key(b))
            games.append(dict(i=i,history=d.history(b),fen=b.fen(),cp=score))
            if len(games)==32:
                break
    if len(games)!=32:
        raise ValueError("short opening panel")
    q.seal(HOME/"openings.json",games)


def freeze():
    q.validate_inputs()
    if previous.verify_fit()["choice"]!="residual0":
        raise ValueError("need the simpler edit")
    src={k+".py":q.digest(q.GPU/(k+".py")) for k in GPU_FILES}
    inputs={k:q.digest(HOME/k) for k in ("cases.json","fit.json","test.json","openings.json")}
    inputs.update({k:q.digest(dc.WORK/k) for k in ("check.json","fitted.npz","lock.json")})
    manifest=dict(plan=q.digest(PLAN),sources=src,inputs=inputs,engine=d.ENGINE,
                  tokenizer=q.data.TOK,august=field.prior.SHA["08"],
                  policy=d.s.gate.shipped_policy_stamp()[1],limit=LIMIT,
                  scripts={p.name:q.digest(p) for p in (Path(__file__),Path(legal.__code__.co_filename),
                           Path(d.__file__),Path(d.s.evaluate.__file__),Path(__file__).with_name("transfer_cases.py"))})
    q.seal(MANIFEST,manifest)
    return q.digest(MANIFEST)


def end(b):
    outcome=b.outcome()
    if outcome:
        return outcome.result(),outcome.termination.name
    if b.is_repetition(3):
        return "1/2-1/2","CURRENT_THREEFOLD"
    if b.is_fifty_moves():
        return "1/2-1/2","CURRENT_FIFTY"
    if len(b.move_stack)>=12+LIMIT:
        return "*","CAP"
    return None


def schedule():
    rows=read("openings.json")
    if len({key(d.board(row)) for row in rows})!=32 or len(rows)!=32:
        raise ValueError("opening uniqueness")
    games=[]
    for i,row in enumerate(rows):
        b=d.board(row)
        if len(b.move_stack)!=12 or b.fen()!=row["fen"] or end(b):
            raise ValueError("opening does not replay")
        for name in CHALLENGERS:
            for white in (True,False):
                games.append(dict(opening=i,arm=name,white=white,board=b.copy(),moves=[]))
    return games


def action(b,tok):
    job=legal(tok,b)
    return job["job"],job["keep"],sorted(m.uci() for m in b.legal_moves)


def choose(scores,keep,moves):
    if len(moves)!=len(scores) or not all(map(math.isfinite,scores)) or not keep:
        raise ValueError("incomplete legal vector")
    return moves[max(keep,key=scores.__getitem__)]


def digest(request):
    return hashlib.sha256(json.dumps(request,separators=(",",":")).encode()).hexdigest()


def play(stamp,pipe=None,status=None):
    games=schedule()
    tok=d.tokenizer()
    steps=[]
    directory=HOME/"rounds"
    if pipe:
        directory.mkdir(exist_ok=True)
    for ply in range(LIMIT):
        pending=[(i,g) for i,g in enumerate(games) if not end(g["board"])]
        if not pending:
            break
        requests=[]
        choices=[]
        for i,g in pending:
            b=g["board"]
            arm=g["arm"] if g["white"]==b.turn else "original"
            job,keep,moves=action(b,tok)
            requests.append([i,arm,job])
            choices.append((keep,moves))
        request=dict(stamp=stamp,ply=ply,requests=requests)
        path=directory/f"{ply:03d}.json"
        if path.exists():
            receipt=json.loads(path.read_text())
        else:
            if pipe is None:
                raise ValueError("missing score receipt")
            receipt=pipe(request)
        if receipt["request"]!=digest(request):
            raise ValueError("wrong round, histories or policies")
        for (i,g),(keep,moves),(j,score) in zip(pending,choices,receipt["scores"],strict=True):
            if i!=j:
                raise ValueError("wrong game")
            move=choose(score,keep,moves)
            g["board"].push_uci(move)
            g["moves"].append(move)
        if pipe:
            q.seal(path,receipt)
        steps.append(q.digest(path))
        if status:
            status.update(step=ply+1,phase="paired games",metrics={"active":len(pending)})
    results=[]
    for g in games:
        b=g.pop("board")
        result,reason=end(b)
        results.append(dict(**g,final=b.fen(),result=result,reason=reason))
    return dict(stamp=stamp,rounds=steps,games=results)


if __name__=="__main__":
    if sys.argv[1:]==["openings"]:
        openings()
    else:
        print(freeze())
