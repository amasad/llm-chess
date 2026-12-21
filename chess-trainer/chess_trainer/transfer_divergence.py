"""How many effective games did the H2H test actually contain?

In two color-reversed games from one opening, both players can choose
exactly the same moves. Neither game can then provide a net advantage.
At the first disagreement only, compare the two choices on a common
history. Evaluation is secondary, never shown to the playing model.
"""
import json
import sys

from .transfer_match import CHALLENGERS, HOME, ROOT, d, read, q
from .transfer_games import RESULT,points
from .transfer_cases import batches
from .sac_screen import evaluate

FILE=ROOT/"transfer_divergence.json"


def common(games,openings):
    result=[]
    for arm in CHALLENGERS:
        for i,r in enumerate(openings):
            first,second=sorted((g for g in games if g["opening"]==i and g["arm"]==arm),
                                key=lambda g:not g["white"])
            b=d.board(r)
            diff=points(first)+points(second)-1
            record=dict(arm=arm,opening=i,net=diff)
            for u,v in zip(first["moves"],second["moves"]):
                if u!=v:
                    # Both games have reached the very same position, but
                    # only one seat is occupied by the edited model here.
                    record.update(plies=len(b.move_stack),history=d.history(b),
                                  edited=u if b.turn else v,original=v if b.turn else u)
                    break
                b.push_uci(u)
            else:
                if first["moves"]!=second["moves"] or diff!=0:
                    raise ValueError("prefix without common termination")
            result.append(record)
    return result


def grade(chunk):
    out=[]
    with d.engine() as sf:
        for row in chunk:
            obs={}
            if "history" in row:
                b=d.board(row)
                us=b.turn
                for name in ("original","edited"):
                    b.push_uci(row[name])
                    obs[name]=evaluate(sf,b,us,250000)
                    b.pop()
                obs["delta"]=obs["edited"]["cp"]-obs["original"]["cp"]
            out.append(dict(row,ref=obs))
    return out


def run(collect):
    match=json.loads(RESULT.read_text())
    if match["matches"]!=q.digest(HOME/"matches.json"):
        raise ValueError("changed games")
    pairs=common(read("matches.json")["games"],read("openings.json"))
    if collect:
        rows=batches(pairs,3,grade,"divergence")
    else:
        rows=json.loads(FILE.read_text())["rows"]
        if [{k:v for k,v in r.items() if k!="ref"} for r in rows]!=pairs:
            raise ValueError("not the same game pairs")
    stats={}
    for arm in CHALLENGERS:
        group=[r for r in rows if r["arm"]==arm]
        changes=[x["ref"]["delta"] for x in group if x["ref"]]
        stats[arm]=dict(diverged=len(changes),identical=len(group)-len(changes),
                        won_pairs=sum(x["net"]>0 for x in group),
                        lost_pairs=sum(x["net"]<0 for x in group),
                        better100=sum(x>=100 for x in changes),worse100=sum(x<=-100 for x in changes))
    print(stats)
    q.seal(FILE,dict(games=q.digest(RESULT),engine=d.ENGINE,rows=rows,summary=stats))


if __name__=="__main__":
    run(sys.argv[1:]==["grade"])
