"""Adjudicate paired games by independent replay, never by headline totals."""
from collections import Counter
import io
import json

import chess
import chess.pgn
import numpy as np

from .transfer_match import CHALLENGERS, LIMIT, ROOT, HOME, d, q, read, freeze, play

RESULT=ROOT/"transfer_games.json"
LABELS={"D":"Qwen directional edit","M":"Qwen scrambled edit"}


def replay(row,opening):
    """Check both players' moves and the claimed reason for stopping."""
    b=chess.Board()
    for u in opening["history"].split():
        b.push_uci(u)
    if b.fen()!=opening["fen"] or len(b.move_stack)!=12:
        raise ValueError("invalid opening")
    if not row["moves"] or len(row["moves"])>LIMIT:
        raise ValueError("invalid game length")
    for u in row["moves"]:
        if b.is_game_over() or b.is_repetition(3) or b.is_fifty_moves():
            raise ValueError("continued beyond the endpoint")
        b.push_uci(u)
    if b.fen()!=row["final"]:
        raise ValueError("final position mismatch")
    outcome=b.outcome()
    if outcome:
        result=outcome.result()
        reason=outcome.termination.name
    elif b.is_repetition(3):
        result,reason="1/2-1/2","CURRENT_THREEFOLD"
    elif b.is_fifty_moves():
        result,reason="1/2-1/2","CURRENT_FIFTY"
    elif len(row["moves"])==LIMIT:
        result,reason="*","CAP"
    else:
        raise ValueError("nonterminal result")
    if (row["reason"],row["result"])!=(reason,result):
        raise ValueError("incorrect termination")
    return b


def points(row):
    if row["result"] in ("*","1/2-1/2"):
        return .5
    return float(row["white"]==(row["result"]=="1-0"))


def pgn(row,opening,number):
    b=replay(row,opening)
    g=chess.pgn.Game.from_board(b)
    challenger=LABELS[row["arm"]]
    white,black=(challenger,"Original Qwen") if row["white"] else ("Original Qwen",challenger)
    g.headers.update(Event="Offline Qwen paired match",Round=str(number),White=white,
                     Black=black,Result=row["result"],Termination=row["reason"],
                     OpeningIndex=str(row["opening"]+1))
    g.comment="The opening is fixed for six moves by each side. An asterisk means the game reached its ply cap."
    list(g.mainline())[11].comment="End of fixed opening. Both sides now play their model's choices."
    g.end().comment=row["reason"].replace("_"," ").lower()
    return str(g)


def bootstrap(v,idx):
    return dict(mean=float(v.mean()),ci=np.percentile(v[idx].mean(axis=1),[2.5,97.5]).tolist())


def summarize(rows):
    """Four games from one opening remain together on every resample."""
    openings=sorted(set(r["opening"] for r in rows))
    index={(r["arm"],r["opening"],r["white"]):r for r in rows}
    expected={(a,i,w) for a in CHALLENGERS for i in openings for w in (False,True)}
    if len(index)!=len(rows) or set(index)!=expected:
        raise ValueError("incomplete or duplicate color pair")
    rng=np.random.default_rng(89967)
    ix=rng.integers(len(openings),size=(20000,len(openings)))
    result={}
    pairs={}
    for k in CHALLENGERS:
        games=[r for r in rows if r["arm"]==k]
        scores=[points(r) for r in games]
        pairs[k]=np.array([np.mean([points(index[k,i,w]) for w in (False,True)]) for i in openings])
        n=len(games)
        wins,losses=scores.count(1.),scores.count(0.)
        caps=sum(r["result"]=="*" for r in games)
        result[k]=dict(n=n,wins=wins,losses=losses,draws=n-wins-losses-caps,caps=caps,
                       score=bootstrap(pairs[k],ix),reasons=dict(Counter(g["reason"] for g in games)),
                       cap_bounds=[(sum(scores)+sign*caps/2)/n for sign in (-1,1)],
                       white=sum(points(g) for g in games if g["white"]),
                       black=sum(points(g) for g in games if not g["white"]),
                       openings=pairs[k].tolist())
    result["difference"]=bootstrap(pairs["D"]-pairs["M"],ix)
    result["passes"]=result["D"]["score"]["ci"][0]>.5 and result["difference"]["ci"][0]>0
    return result


def analyze():
    record=read("matches.json")
    stamp=freeze()
    if record!=play(stamp):
        raise ValueError("offline policy replay mismatch")
    rows=record["games"]
    openings=read("openings.json")
    texts=[pgn(r,openings[r["opening"]],i+1) for i,r in enumerate(rows)]
    data="\n\n".join(texts)+"\n\n"
    stream=io.StringIO(data)
    for r in rows:
        game=chess.pgn.read_game(stream)
        if (game is None or game.errors or game.end().board().fen()!=r["final"]
                or game.headers["Result"]!=r["result"]
                or [m.uci() for m in game.mainline_moves()][12:]!=r["moves"]):
            raise ValueError("PGN replay mismatch")
    if chess.pgn.read_game(stream) is not None:
        raise ValueError("unexpected PGN game")
    dest=HOME/"games.pgn"
    dest.write_text(data)
    result=dict(inputs=stamp,matches=q.digest(HOME/"matches.json"),pgn=q.digest(dest),
                decisions=sum(len(g["moves"]) for g in rows),**summarize(rows))
    q.seal(RESULT,result)
    print(json.dumps(result))


if __name__=="__main__":
    analyze()
