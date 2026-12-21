"""Small review bundle. The PGNs are analysis, never model-vs-model games."""
import io
import json
from zipfile import ZipFile, ZIP_DEFLATED

import chess.pgn

from .direction_cases import ROOT, WORK, read, q, board
from .direction_results import RESULT, ARMS, a
from .direction_review import REVIEW
from . import balance_audit as second
from .direction_lines import LINES

VERDICT=ROOT/"QWEN_DIRECTION_VERDICT.md"


def pick_examples(summary,picks,rows):
    out={}
    for key,title in (("found","New forced finish"),("missed","Missed forced finish")):
        for i in summary["switches"][key]["indices"][:2]:
            out[i]=title
    for mistake,title in ((False,"Losing offer avoided"),(True,"New losing offer")):
        for i,row in enumerate(rows):
            if i in out:
                continue
            p=picks[2*i+1]
            if (p["edit"]==row["offer"])==mistake and (p["original"]==row["offer"])!=mistake:
                out[i]=title
                break
    return out or {0:"First comparison"}


def example(title,r,live,pick,arms=ARMS):
    b=board(r,live)
    parent=b.root()
    game=chess.pgn.Game()
    game.setup(parent)
    game.headers.update(Event=title+(" / win" if live else " / trap"),
                        Site="https://lichess.org/training/"+r["id"],
                        White="White",Black="Black")
    game.comment="Lichess CC0 puzzle study. First move sets up the test. Lines are analysis, not a game."
    root=game.add_variation(b.peek())
    root.comment="Chosen by each model: "+"; ".join(
        k+" "+b.san(b.parse_uci(pick[k])) for k in arms)+"."
    check=root.add_variation(b.parse_uci(r["offer"]))
    take=check.add_variation(check.board().parse_uci(r["take"]))
    if live:
        check.comment="The piece can be taken, but every reply allows immediate mate."
        for defense,mate in r["proof"].items():
            response=take if defense==r["take"] else check.add_variation(check.board().parse_uci(defense))
            leaf=response.add_variation(response.board().parse_uci(mate))
            if not leaf.board().is_checkmate():
                raise ValueError("missing mating continuation")
    else:
        take.comment=f'Stockfish after taking: {r["evidence"]["taken"]["cp"]:+} cp for the sacrificing side.'
        node=take
        for m in r["evidence"]["taken"]["pv"].split():
            node=node.add_variation(node.board().parse_uci(m))
        alt=root.add_variation(b.parse_uci(r["alternative"]))
        alt.comment=f'Reference alternative: {r["evidence"]["safe"]["cp"]:+} cp.'
    game.headers["Result"]=game.end().board().result()
    return game


def examples_for(result,prefix,arms):
    summary=json.loads(result.read_text())
    if (q.digest(WORK/(prefix+"graded.json"))!=summary["graded"] or
            q.digest(WORK/(prefix+"choices.json"))!=read(prefix+"graded.json")["choices"]):
        raise ValueError("unbound illustration data")
    picks=read(prefix+"choices.json")["test"]
    rows=read(prefix+"tactics.json")["test"]
    selected=pick_examples(summary,picks,rows)
    examples=[example(f"{j:02}. {title}",rows[i],live,picks[2*i+int(not live)],arms)
              for j,(i,title) in enumerate(selected.items(),1) for live in (True,False)]
    text="\n\n".join(str(g) for g in examples)+"\n\n"
    stream=io.StringIO(text)
    for g in examples:
        replay=chess.pgn.read_game(stream)
        if replay is None or replay.errors or str(replay)!=str(g):
            raise ValueError("invalid PGN")
    print("verified PGNs",len(examples),selected)
    return text


def export():
    if json.loads(REVIEW.read_text())["results"]!=q.digest(RESULT):
        raise ValueError("unbound follow-up evidence")
    first=examples_for(RESULT,"",ARMS)
    other=examples_for(second.RESULT,"b_",second.ARMS)
    with ZipFile(WORK/"Qwen-directions.zip","w",compression=ZIP_DEFLATED) as z:
        z.writestr("01-directions.pgn",first)
        z.writestr("02-balance.pgn",other)
        for p in (VERDICT,a.data.PLAN,a.PACK,a.LOCK,a.RECEIPT,RESULT,REVIEW,
                  second.PLAN,second.SPEC,second.LOCK,second.ARCHIVE,second.RESULT,
                  ROOT/"balance_review.json",LINES):
            z.write(p,p.name)


if __name__=="__main__":
    export()
