"""Secondary diagnostic: does the new edit mostly favor checks?

Count first moves by whether the *reference* gives check. Check the
chosen move separately. Keep this out of the frozen selection criterion.
"""
import json

from .transfer_cases import HOME, ROOT, read, start, q, NAMES
from .transfer_tactics import ARMS, RESULT

REVIEW=ROOT/"transfer_review.json"


def review():
    result=json.loads(RESULT.read_text())
    if (result["grades"]!=q.digest(HOME/"grade.json") or
            read("grade.json")["inputs"]!=q.digest(HOME/"choices.json")):
        raise ValueError("puzzle inputs changed")
    scored=[]
    for r,p in zip(read("cases.json")["test"],read("choices.json")["rows"],strict=True):
        b=start(r)
        target=r["line"][0]
        if r["id"]!=p["id"]:
            raise ValueError("out of order")
        moves=p["picks"]
        scored.append(dict(family=r["family"],target=b.gives_check(b.parse_uci(target)),
                           correct={k:v==target for k,v in moves.items()},
                           check={k:b.gives_check(b.parse_uci(v)) for k,v in moves.items()}))
    summary={}
    for name in (*NAMES,"all"):
        subset=[r for r in scored if name=="all" or r["family"]==name]
        info={}
        for checking in (True,False):
            s=[r for r in subset if r["target"]==checking]
            info["checking" if checking else "nonchecking"]=dict(
                n=len(s),hits={k:sum(r["correct"][k] for r in s) for k in ARMS},
                checks={k:sum(r["check"][k] for r in s) for k in ARMS})
        summary[name]=info
        print(name,info)
    q.seal(REVIEW,dict(results=q.digest(RESULT),breakdown=summary))


if __name__=="__main__":
    review()
