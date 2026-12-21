"""Seal typed inputs and evidence. Labels never enter the playing forward."""
import json
from pathlib import Path

import chess

from . import direction_cases as cases
from .direction_cases import WORK,ROOT,read,field,old,board,d,q,key
from .sac_data import pair_job
from .sac_screen import evaluate

PACK=ROOT/"direction_inputs.json"
PLAN=ROOT/"QWEN_DIRECTION_PLAN.md"


def roots(chunk):
    with d.engine() as engine:
        scores=[]
        for row in chunk:
            b=d.board(row)
            scores.append(evaluate(engine,b,b.turn,40000))
        return scores


def roots_only():
    games=read("games.json")
    scores=cases.batches(games["ordinary"],16,roots,"roots")
    q.seal(WORK/"roots.json",dict(values=scores,games=q.digest(WORK/"games.json"),engine=d.ENGINE))


def rows(group, r):
    if group.startswith("safe_"):
        return list(field.prior.boards(r))
    if group in ("ordinary","anchor"):
        return [d.board(r)]
    return [board(r,live) for live in (True,False)]


def check_split(packs):
    seen=set()
    games=set()
    for name,group in packs.items():
        for row in group:
            identity=row.get("i",row.get("game"))
            if identity is None or identity in games:
                raise ValueError("repeated game")
            games.add(identity)
            boards=rows(name,row)
            if len(boards)==2:
                root=boards[0].copy()
                root.pop()
                boards.append(root)
            for b in boards:
                if key(b) in seen:
                    raise ValueError("repeated position")
                seen.add(key(b))
    if len(packs["test"])<350:
        raise ValueError("underpowered panel")


def legal(tok,b,row=None):
    job=d.jobs(tok,b)
    moves=sorted(m.uci() for m in b.legal_moves)
    keep=[moves.index(u) for u in old.s.allowed(b)]
    result=dict(job=job,keep=keep)
    if row:
        indices=[moves.index(row[s]) for s in ("offer","alternative")]
        if not all(i in keep for i in indices):
            raise ValueError("guard blocked a choice")
        result["pair"]=indices
    return result


def prepare():
    q.validate_inputs()
    tok=d.tokenizer()
    groups={**read("tactics.json"),**read("games.json")}
    check_split(groups)
    hashes={}
    for name,group in groups.items():
        batch=[]
        for row in group:
            for b in rows(name,row):
                if name.startswith("safe_"):
                    # Candidate zero is safe on the first board and unsafe on
                    # the other board. Keep the same order on both boards.
                    batch.append(pair_job(tok,b,row["moves"][::-1]))
                elif name=="anchor":
                    batch.append(d.jobs(tok,b))
                else:
                    batch.append(legal(tok,b,row if name in ("fit","dev","test") else None))
        q.seal(WORK/(name+".json"),batch)
        hashes[name]=q.digest(WORK/(name+".json"))
    reference=old.WORK/"check.json"
    previous=json.loads((ROOT/"sac_inputs.json").read_text())["inputs"]["check"]
    if q.digest(reference)!=previous or q.digest(field.prior.WORK/"check.json")!=previous:
        raise ValueError("archived parity inputs changed")
    # seal uses pretty JSON; the prior file used compact JSON. Verify the
    # exact original bytes before sealing and the exact token lists after.
    q.seal(WORK/"check.json",json.loads(reference.read_text()))
    hashes["check"]=q.digest(WORK/"check.json")
    if read("check.json")!=json.loads(reference.read_text()):
        raise ValueError("parity inputs differ")
    refs={f:q.digest(WORK/f) for f in ("tactics.json","games.json","roots.json","screen.json","candidates.json")}
    if read("roots.json")["games"]!=refs["games.json"]:
        raise ValueError("roots out of date")
    spec=dict(inputs=hashes,reference=refs,plan=q.digest(PLAN),source=cases.SHA,
              first=old.SHA,august=field.prior.SHA["08"],engine=d.ENGINE,tokenizer=q.data.TOK,
              counts={k:len(v) for k,v in groups.items()},
              scripts={p.name:q.digest(p) for p in (Path(__file__),Path(cases.__file__),
                        Path(old.__file__),Path(cases.screen.__file__),Path(field.prior.gen.__file__))})
    q.seal(PACK,spec)
    print("sealed",spec["counts"],q.digest(PACK))


if __name__=="__main__":
    import sys
    roots_only() if sys.argv[1:]==["roots"] else prepare()
