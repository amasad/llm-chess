"""Label the broken tactic with independent, cold Stockfish searches."""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import json
import random
import sys

import chess
import chess.engine

from .sac_pairs import WORK, ROOT, d, q, s, key, witness, RunStatus


def board(row, live):
    b=chess.Board(row["fen"])
    b.push_uci(row["actual"] if live else row["other"])
    return b


def evaluate(sf,b,us,nodes):
    if b.is_game_over():
        return d.observe(sf,b,us)
    info=sf.analyse(b,chess.engine.Limit(nodes=nodes),game=object())
    score=info["score"].pov(us)
    return dict(cp=max(-1000,min(1000,score.score(mate_score=10000))),mate=score.mate(),
                nodes=info["nodes"],pv=" ".join(m.uci() for m in info["pv"][:6]))


def screen(sf,row,nodes):
    good,bad=board(row,True),board(row,False)
    us=bad.turn
    p=bad.copy()
    p.push_uci(row["offer"])
    p.push_uci(row["take"])
    taken=evaluate(sf,p,us,nodes)
    if taken["cp"]>-150:
        return None
    root=evaluate(sf,bad,us,nodes)
    if root["cp"] < -150 or root["cp"]-taken["cp"]<300:
        return None
    if "alternative" in row:
        candidates=[row["alternative"]]
    else:
        candidates=[root["pv"].split()[0]]
    safe=candidates[0]
    if safe==row["offer"] or chess.Move.from_uci(safe) not in good.legal_moves:
        return None
    if safe not in s.allowed(good) or safe not in s.allowed(bad):
        return None
    p=bad.copy()
    p.push_uci(safe)
    value=evaluate(sf,p,us,nodes)
    if value["cp"]-taken["cp"]<300 or value["cp"] < -150:
        return None
    if row["offer"] not in s.allowed(good) or row["offer"] not in s.allowed(bad):
        return None
    return dict(**{k:v for k,v in row.items() if k not in ("alternative","evidence")},
                alternative=safe, evidence=dict(root=root,taken=taken,safe=value))


def worker(part):
    with d.engine() as sf:
        return [r for row in part if (r:=screen(sf,row,8000))]


def eligible(pool):
    rng=random.Random(314592)
    rng.shuffle(pool)
    seen=set()
    out=[]
    for original in pool:
        r=dict(original)
        opt=r.pop("alternatives")[0]
        if not opt["same"]:
            continue
        r["other"]=opt["move"]
        actual=board(r,True)
        alt=board(r,False)
        # Both histories move the same piece; avoid easy material and
        # halfmove-clock cues from only one of the two moves capturing.
        if actual.board_fen()==alt.board_fen() or actual.halfmove_clock!=alt.halfmove_clock:
            continue
        root=chess.Board(r["fen"])
        if root.is_capture(actual.peek())!=root.is_capture(alt.peek()):
            continue
        if root.is_castling(actual.peek()) or root.is_castling(alt.peek()):
            continue
        keys={key(root),key(actual),key(alt)}
        if keys&seen or len(keys)!=3:
            continue
        seen.update(keys)
        out.append(r)
    return out


def run():
    pool=json.loads((WORK/"pool.json").read_text())
    rows=eligible(pool)
    rs=RunStatus("qwen_sac_screen",kind="eval",total_steps=len(rows))
    print("eligible",len(rows),flush=True)
    try:
        out=[]
        parts=[rows[i:i+32] for i in range(0,len(rows),32)]
        with ThreadPoolExecutor(7) as t:
            for j,kept in enumerate(t.map(worker,parts)):
                out.extend(kept)
                rs.update(step=min(len(rows),(j+1)*32),phase="screen",metrics={"kept":len(out)})
        q.seal(WORK/"screen.json",out)
        print("qualified",len(out),Counter(r["piece"] for r in out),
              "different file",sum(r["offer"][2]!=r["alternative"][2] for r in out))
        rs.finish(note="independent 8000-node screen")
    except BaseException as exc:
        rs.fail(str(exc))
        raise


if __name__=="__main__":
    run()
