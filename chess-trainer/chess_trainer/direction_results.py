"""Compare frozen policies at the source-game level, not the move level."""
import json

import numpy as np

from . import direction_audit as a
from .direction_audit import ARMS, ROOT, WORK, read, q, d, old
from .sac_results import binary, margins, success, forced_on_both
from .repair_transfer import quality
from .repair_analysis import compare

RESULT=ROOT/"direction_results.json"


def signature(row):
    return row["offer"],row["take"],row["proof"][row["take"]]


def policy(both,ref):
    out=binary(both,ref)
    delta=both.astype(float)-ref
    rng=np.random.default_rng(7788)
    ix=rng.integers(len(delta),size=(4000,len(delta)))
    out.update(rate=float(delta.mean()),ci=np.percentile(delta[ix].mean(1),[2.5,97.5]).tolist())
    return out


def gate(report):
    counts=report["all"]
    primary=all(report["effects"][k]["both"]["rate"]>0 and
                report["effects"][k]["both"]["sign"]<.025 for k in ("original","sham"))
    return dict(primary=primary,
                finish=counts["edit"]["mate"]>=counts["original"]["mate"],
                avoid=counts["edit"]["wrong"]<=counts["original"]["wrong"],
                safety=report["safe"]["edit"]>=report["safe"]["original"],
                ordinary=report["ordinary"]["edit"]["severe"]<=report["ordinary"]["original"]["severe"])


def summarize():
    packs=a.inputs()
    winner=a.verify_fit()
    t=a.trace("heldout")
    picks=read("choices.json")
    ev=read("graded.json")
    if (ev["engine"]!=d.ENGINE or ev["choices"]!=q.digest(WORK/"choices.json")
            or picks["scores"]!=q.digest(WORK/"heldout.npz") or
            picks["lock"]!=q.digest(a.LOCK) or picks["winner"]!=winner["choice"]):
        raise ValueError("unbound evidence")
    groups={}
    for name in ("test","ordinary"):
        records=[r for r in ev["rows"] if r["section"]==name]
        for i,(row,p) in enumerate(zip(records,picks[name],strict=True)):
            if row["index"]!=i or set(p.values())!=set(row["proof"])|set(row["scores"]):
                raise ValueError("incomplete or reordered evaluations")
        groups[name]=records
    rows=packs["test"]
    report=dict(inputs=q.digest(a.PACK),lock=q.digest(a.LOCK),trace=picks["scores"],
                graded=q.digest(WORK/"graded.json"),parity=picks["parity"],
                winner=winner["choice"],cases=len(rows),n_safe=len(packs["safe_test"]))
    old_panels=json.loads((old.WORK/"panels.json").read_text())
    known={signature(r) for group in [*(packs[k] for k in ("fit","dev")),
            *(old_panels[k] for k in ("fit","dev","test"))] for r in group}
    complete_report(report,rows,groups,picks,t,known,read("roots.json"),ARMS)
    q.seal(RESULT,report)
    for k in ("winner","all","safe","novel","forced","gates","ordinary","broken"):
        print(k,report[k])


def complete_report(report,rows,groups,picks,t,known,roots,arms):
    """Use identical denominators and decision rules for both experiments."""
    good,bad=groups["test"][::2],groups["test"][1::2]
    offers=np.array([r["offer"] for r in rows])
    fields={}
    for k in arms:
        yes=[p[k] for p in picks["test"][::2]]
        no=[p[k] for p in picks["test"][1::2]]
        correct=np.asarray(yes)==offers
        wrong=np.asarray(no)==offers
        mates=np.array([bool(r["proof"][u]) for r,u in zip(good,yes,strict=True)])
        if not (mates|~correct).all():
            raise ValueError("unproven offer")
        fields[k]=dict(good=correct,wrong=wrong,mate=mates,both=correct&~wrong)
    def counts(mask):
        return {k:{s:int(z[mask].sum()) for s,z in m.items()} for k,m in fields.items()}
    report["all"]=counts(np.ones(len(rows),bool))
    for key,mask in (("novel",np.array([signature(r) not in known for r in rows])),
                     ("forced",np.array([forced_on_both(r) for r in rows]))):
        report[key]=dict(n=int(mask.sum()),counts=counts(mask))
    report["effects"]={k:{s:policy(z,fields[k][s]) for s,z in fields["edit"].items()}
                       for k in arms if k!="edit"}
    safe={k:margins(t[k+"_safe"]) for k in arms}
    if any(len(y)!=report["n_safe"] for y in safe.values()):
        raise ValueError("incomplete safety set")
    report["safe"]={k:float(success(y).sum()) for k,y in safe.items()}
    report["safe_effects"]={k:compare(safe["edit"],y) for k,y in safe.items() if k!="edit"}
    if "original_norms" in t:
        report["norms"]={k:t[k+"_norms"].tolist() for k in arms}
    before_bad=[r["evidence"]["root"]["cp"] for r in rows]
    before_game=[r["cp"] for r in roots["values"]]
    for name,root,records,actions in (("broken",before_bad,bad,picks["test"][1::2]),
                ("ordinary",before_game,groups["ordinary"],picks["ordinary"])):
        scores={k:np.array([r["scores"][p[k]]["cp"] for r,p in zip(records,actions,strict=True)])
                for k in arms}
        report[name]={}
        for k,z in scores.items():
            report[name][k]=dict(**quality(np.array(root),z,scores["original"],np.ones(len(z),bool)),
                                 changed=sum(p["original"]!=p[k] for p in actions))
    report["switches"]={}
    for gained in (True,False):
        flip=np.where((fields["edit"]["mate"]==gained)&(fields["original"]["mate"]!=gained))[0]
        other="original" if gained else "edit"
        cp=[good[i]["scores"][picks["test"][2*i][other]]["cp"] for i in flip]
        report["switches"]["found" if gained else "missed"]=dict(
            indices=flip.tolist(),below100=sum(z<100 for z in cp),behind300=sum(z<=-300 for z in cp))
    report["gates"]=gate(report)
    report["joint"]=all(report["gates"].values())
    return fields


if __name__=="__main__":
    summarize()
