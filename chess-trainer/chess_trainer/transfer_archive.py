"""Private score archive with content hashes; separate shareable game bundle."""
from concurrent.futures import ThreadPoolExecutor
import io
import json
import sys
from zipfile import ZipFile, ZipInfo, ZIP_DEFLATED

import chess.pgn

from .transfer_cases import HOME, ROOT, PLAN, start, read, q, NAMES
from .transfer_match import MANIFEST, previous
from .transfer_tactics import RESULT as TACTICS
from .transfer_games import RESULT as GAMES
from .transfer_review import REVIEW
from .transfer_checks import CONTROL

ARCHIVE=ROOT/"transfer_archive.json"
DOC=ROOT/"QWEN_TRANSFER_VERDICT.md"
FILES=("cases.json","fit.json","test.json","openings.json","pool.json",
       "qualified.json","motifs.npz","choices.json","grade.json","matches.json","rounds.zip")


def mirror(mode):
    (HOME/"rounds").mkdir(parents=True,exist_ok=True)
    refs=json.loads(ARCHIVE.read_text()) if mode=="pull" else {}
    if mode=="save":
        with ZipFile(HOME/"rounds.zip","w",compression=ZIP_DEFLATED) as z:
            for i,h in enumerate(read("matches.json")["rounds"]):
                p=HOME/"rounds"/f"{i:03d}.json"
                if q.digest(p)!=h:
                    raise ValueError("different scoring evidence")
                z.writestr(ZipInfo(p.name),p.read_bytes(),compress_type=ZIP_DEFLATED)
    names=["transfer/"+f for f in FILES]
    with ThreadPoolExecutor(3) as pool:
        result=list(pool.map(lambda k:previous.archive.transfer(mode,k,refs),names))
    if mode=="pull":
        with ZipFile(HOME/"rounds.zip") as z:
            for i,h in enumerate(read("matches.json")["rounds"]):
                p=HOME/"rounds"/f"{i:03d}.json"
                if not p.exists():
                    with p.open("xb") as f:
                        f.write(z.read(p.name))
                if q.digest(p)!=h:
                    raise ValueError("incorrect round")
    q.seal(ARCHIVE,dict(zip(names,result,strict=True)))


def study():
    """Select successes AND failures by a fixed, easily audited ordering."""
    rows=read("cases.json")["test"]
    picks=read("choices.json")["rows"]
    examples=[]
    for family in NAMES:
        for model,base in (("D","original"),("E","D")):
            for gain in (True,False):
                for r,c in zip(rows,picks,strict=True):
                    a=c["picks"]
                    if (r["family"]!=family or (a[model]==r["line"][0])!=gain
                            or (a[base]==r["line"][0])==gain):
                        continue
                    b=start(r)
                    g=chess.pgn.Game()
                    g.setup(b.root())
                    title=f"{family}: {model} vs {base} "+("gain" if gain else "loss")
                    g.headers.update(Event=title,Site="https://lichess.org/training/"+r["id"])
                    g.comment="CC0 Lichess puzzle. The variation is a reference line, not a game played by Qwen."
                    node=g.add_variation(b.peek())
                    node.comment="; ".join(k+": "+b.san(b.parse_uci(u)) for k,u in a.items())
                    for move in r["line"]:
                        node=node.add_variation(node.board().parse_uci(move))
                    g.headers["Result"]=node.board().result()
                    examples.append(str(g))
                    break
    text="\n\n".join(examples)+"\n\n"
    stream=io.StringIO(text)
    for example in examples:
        g=chess.pgn.read_game(stream)
        if g is None or g.errors or str(g)!=example:
            raise ValueError("invalid illustration")
    print(len(examples),"illustrations replayed")
    return text


def bundle():
    game=json.loads(GAMES.read_text())
    puzzle=json.loads(TACTICS.read_text())
    if (game["pgn"]!=q.digest(HOME/"games.pgn") or game["matches"]!=q.digest(HOME/"matches.json")
            or puzzle["trace"]!=q.digest(HOME/"motifs.npz") or
            read("grade.json")["inputs"]!=q.digest(HOME/"choices.json")):
        raise ValueError("unbound evidence")
    with ZipFile(HOME/"qwen-transfer.zip","w",compression=ZIP_DEFLATED) as z:
        for p in (DOC,PLAN,MANIFEST,GAMES,TACTICS,ARCHIVE,REVIEW,CONTROL,
                  ROOT/"transfer_divergence.json",HOME/"games.pgn"):
            z.write(p,p.name)
        z.writestr("puzzles.pgn",study())


if __name__=="__main__":
    for mode in sys.argv[1:]:
        if mode in ("pull","save"):
            mirror(mode)
        elif mode=="bundle":
            bundle()
        else:
            raise ValueError(mode)
