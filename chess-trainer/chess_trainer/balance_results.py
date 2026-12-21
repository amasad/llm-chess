"""Evaluate the composition without fitting to either confirmation panel."""
import json

from . import balance_audit as a
from .balance_audit import SPEC, LOCK, RESULT, ARMS, read, q, d, WORK
from .direction_results import complete_report, policy, signature, old
from .direction_review import signal


def summarize():
    packs=a.inputs()
    t=a.trace("confirm")
    winner=a.verify()
    decisions=read("b_choices.json")
    ev=read("b_graded.json")
    if (ev["engine"]!=d.ENGINE or ev["choices"]!=q.digest(WORK/"b_choices.json")
            or decisions["trace"]!=q.digest(WORK/"b_heldout.npz") or decisions["choice"]!=winner):
        raise ValueError("unbound evidence")
    groups={}
    for name in ("test","ordinary"):
        records=[r for r in ev["rows"] if r["section"]==name]
        for i,(row,p) in enumerate(zip(records,decisions[name],strict=True)):
            if row["index"]!=i or set(p.values())!=set(row["proof"])|set(row["scores"]):
                raise ValueError("incomplete or reordered evaluations")
        groups[name]=records
    report=dict(inputs=q.digest(SPEC),lock=q.digest(LOCK),trace=decisions["trace"],
                graded=q.digest(WORK/"b_graded.json"),parity=decisions["parity"],
                winner=winner,cases=len(packs["test"]),n_safe=len(packs["safe_test"]))
    earlier=json.loads((old.WORK/"panels.json").read_text())
    known={signature(r) for panel in [*(earlier[k] for k in ("fit","dev","test")),
            *read("tactics.json").values(),packs["dev"]] for r in panel}
    fields=complete_report(report,packs["test"],groups,decisions,t,known,read("b_roots.json"),ARMS)
    report["replication"]={k:{s:policy(z,fields[k][s]) for s,z in fields["first"].items()}
                           for k in ("original","sham")}
    report["signal"]=signal(t,read("b_test.json"),ARMS)
    q.seal(RESULT,report)
    for k in ("winner","all","safe","novel","forced","gates","ordinary","broken","signal"):
        print(k,report[k])


if __name__=="__main__":
    summarize()
