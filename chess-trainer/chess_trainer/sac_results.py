"""Paired analysis. One puzzle source, not one ply, is a sampling unit."""
import sys

import numpy as np
from scipy.stats import binomtest

from . import sac_audit as a
from .sac_audit import ARMS,WORK,ROOT,data,q,trace,read_json,panels,board
from .repair_analysis import compare,hit,success
from .repair_transfer import quality

PAIR=ROOT/"sac_tactics.json"
PLAY=ROOT/"sac_play.json"


def margins(lp):
    if lp.ndim!=3 or lp.shape[1:]!=(2,5) or len(lp)%2:
        raise ValueError("expected two boards with two five-token moves each")
    return (lp[:,0].astype("f8")-lp[:,1]).sum(1).reshape(-1,2)*[1,-1]


def stats(x):
    return dict(n=len(x),both=float(success(x).sum()),mate=float(hit(x[:,0]).sum()),
                avoid=float(hit(x[:,1]).sum()),positive=float(hit(x.mean(1)).sum()),
                mean_response=float(x.mean()),mate_margin=float(x[:,0].mean()),
                avoid_margin=float(x[:,1].mean()))


def summary(arms):
    return dict(results={k:stats(v) for k,v in arms.items()},
                safety_vs_original=compare(arms["safety"],arms["original"]),
                contrasts={k:compare(arms["combined"],arms[k]) for k in ARMS if k!="combined"})


def gate(contrasts):
    return all(contrasts[k]["rate"]>0 and contrasts[k]["exact_sign_p"]<.05/3
               for k in ("original","safety","control"))


def forced_on_both(row):
    """An especially strict control: the exact same capture is mandatory.

    No shortcut through the number of replies is possible in this subset.
    The difference cannot emerge until after the offered piece is taken.
    """
    for live in (True,False):
        b=board(row,live)
        b.push_uci(row["offer"])
        if [m.uci() for m in b.legal_moves]!=[row["take"]]:
            return False
    return True


def reply_count(row):
    """A weak tactical baseline: prefer offers giving fewer legal replies.

    This baseline only ranks the two versions of the offer relative to
    each other. It does not compare the offer to the alternative or pick
    a move for the player.
    """
    out=[]
    for live in (True,False):
        b=board(row,live)
        b.push_uci(row["offer"])
        out.append(b.legal_moves.count())
    return out


def previous_checks():
    """How many real checking sacrifices could the previous archive test?"""
    from . import repair_data as old, repair_referee
    receipt=read_json(ROOT/"repair_joint.json")
    if (receipt["choices"]!=q.digest(old.WORK/"joint.json") or
            receipt["evidence"]["joint"]!=q.digest(old.WORK/"joint_eval.json")):
        raise ValueError("previous archive mismatch")
    picks=read_json(old.WORK/"joint.json")["flags"]
    rows=repair_referee.packs()["flags"]
    evaluations=[r for r in read_json(old.WORK/"joint_eval.json")["rows"] if r["pack"]=="flags"]
    out=dict(n=len(rows),checks=0,preserved_checks=0,severe={k:0 for k in ("native","joint","control")})
    for row,choice,ref in zip(rows,picks,evaluations,strict=True):
        if row["history"]!=ref["history"]:
            raise ValueError("different previous position")
        b=a.d.board(row)
        if not b.gives_check(b.parse_uci(row["played"])):
            continue
        out["checks"]+=1
        before=row["before"]["cp"]
        value=min(row["after"]["cp"],row["taken"]["cp"])
        out["preserved_checks"]+=int(-100<=before<=900 and before-value<=50)
        for k in out["severe"]:
            out["severe"][k]+=int(before-ref["after"][choice[k]]["cp"]>=300)
    return out


def tactics():
    groups=panels()
    sel=read_json(WORK/"locked.json")
    if sel["manifest"]!=q.digest(data.PACK) or sel["localize"]!=q.digest(WORK/"localize.npz"):
        raise ValueError("unbound selection")
    fit=trace("localize")
    tr=trace("tactics")
    delta=(fit["direct"][::2]-fit["direct"][1::2]).mean(0)
    ordered=[[int(i//32),int(i%32)] for i in np.argsort(-delta.ravel())]
    if [z for z in ordered if z not in sel["safety"]][:4]!=sel["selected"]:
        raise ValueError("wrong attention heads")
    dev={k:stats(margins(v)) for k,v in fit.items() if k.startswith("dev")}
    gain=max([1.5,2.,3.],key=lambda g:(dev["dev"+str(g)]["both"],dev["dev"+str(g)]["positive"],-g))
    if gain!=sel["gain"]:
        raise ValueError("different multiplier")
    counts=np.array([reply_count(r) for r in groups["test"]])
    result=dict(pack=q.digest(data.PACK),selection=sel,development=dev,
                fewer_replies=float(hit(counts[:,1]-counts[:,0]).sum()),
                equal_replies=int((counts[:,0]==counts[:,1]).sum()),
                trace=q.digest(WORK/"tactics.npz"))
    for k in ("test","stripped","crossed"):
        x={arm:margins(tr[arm+"_"+k]) for arm in ARMS}
        if len(x["original"])!=len(groups["test" if k=="stripped" else k]):
            raise ValueError("missing test games")
        result[k]=summary(x)
        print(k,result[k]["results"])
        if k=="test":
            result["primary_passed"]=gate(result[k]["contrasts"])
            for arm in ("selected","control"):
                y=margins(tr["swap_"+arm])
                result["swap_"+arm]=dict(results=stats(y),effect=compare(y,x["safety"]))
            print("swap",result["swap_selected"],result["swap_control"])
            cuts=dict(queen=lambda r:r["piece"]=="Q",
                      others=lambda r:r["piece"]!="Q",
                      file_change=lambda r:r["offer"][2]!=r["alternative"][2],
                      same_source=lambda r:r["offer"][:2]==r["alternative"][:2],
                      forced=forced_on_both,
                      same_file=lambda r:r["offer"][2]==r["alternative"][2])
            result["slices"]={}
            for name,fn in cuts.items():
                mask=[fn(r) for r in groups[k]]
                result["slices"][name]={k:stats(z[mask]) for k,z in x.items()}
        if k=="crossed":
            attackers=sorted({r["actor"] for r in groups[k]})
            result["attackers"]={}
            for actor in attackers:
                mask=[r["actor"]==actor for r in groups[k]]
                result["attackers"][actor]={name:stats(z[mask]) for name,z in x.items()}
    print("predeclared gate",result["primary_passed"],result["test"]["contrasts"])
    q.seal(PAIR,result)


def binary(x,y):
    gains=int((x&~y).sum())
    losses=int((~x&y).sum())
    return dict(gains=gains,losses=losses,sign=float(binomtest(gains,gains+losses).pvalue)
                if gains+losses else 1.)


def play():
    groups=panels()
    choices=read_json(a.CHOICES)
    judged=read_json(a.EVAL)
    if (q.digest(a.CHOICES)!=judged["choices"] or choices["trace"]!=q.digest(WORK/"play.npz")
            or judged["roots"]!=q.digest(WORK/"roots.json")
            or judged["engine"]!=a.d.ENGINE or choices["panels"]!=q.digest(data.PACK)):
        raise ValueError("unbound legal move scores")
    result=dict(trace=choices["trace"],parity=choices["parity"],evaluation=q.digest(a.EVAL),
                tactics=q.digest(PAIR))
    rows=[r for r in judged["rows"] if r["name"]=="legal"]
    ordinary=[r for r in judged["rows"] if r["name"]=="ordinary"]
    n=len(groups["test"])
    if len(rows)!=2*n or len(ordinary)!=len(groups["ordinary"]):
        raise ValueError("bad panel size")
    for name,records in (("ordinary",ordinary),("legal",rows)):
        for i,r in enumerate(records):
            if r["i"]!=i or set(r["moves"])!=set(choices[name][i].values()):
                raise ValueError("bad replay index")
    offers=np.array([r["offer"] for r in groups["test"]])
    stats_by_arm={}
    for arm in ARMS:
        selected=[p[arm] for p in choices["legal"]]
        good=np.array(selected[::2])==offers
        bad=np.array(selected[1::2])==offers
        any_mate=np.array([bool(r["proofs"][u]) for r,u in zip(rows[::2],selected[::2],strict=True)])
        assert (any_mate|~good).all()
        stats_by_arm[arm]=dict(offer=good,wrong_offer=bad,mate=any_mate,
                              both=good&~bad,mate_and_reject=any_mate&~bad)
    result["tactics"]={arm:{k:int(v.sum()) for k,v in fields.items()}
                       for arm,fields in stats_by_arm.items()}
    forced=np.array([forced_on_both(row) for row in groups["test"]])
    result["forced"]={arm:{k:int(v[forced].sum()) for k,v in fields.items()}
                      for arm,fields in stats_by_arm.items()}
    result["mate_effects"]={k:binary(stats_by_arm["combined"]["mate"],v["mate"])
                            for k,v in stats_by_arm.items() if k!="combined"}
    result["policy_effects"]={k:binary(stats_by_arm["combined"]["both"],v["both"])
                              for k,v in stats_by_arm.items() if k!="combined"}
    result["safety_effects"]={k:binary(v,stats_by_arm["original"][k])
                              for k,v in stats_by_arm["safety"].items()}
    for name,records in (("broken",rows[1::2]),("ordinary",ordinary)):
        picks=choices["legal"][1::2] if name=="broken" else choices[name]
        before=np.array([r["evidence"]["root"]["cp"] for r in groups["test"]]
                        if name=="broken" else [r["root"]["cp"] for r in ordinary])
        scores={k:np.array([row["scores"][p[k]]["cp"] for row,p in zip(records,picks,strict=True)])
                for k in ARMS}
        result[name]={}
        for k,v in scores.items():
            result[name][k]=dict(**quality(before,v,scores["original"],np.ones(len(v),bool)),
                                 changed=sum(p[k]!=p["original"] for p in picks))
    print("forced mates",result["tactics"])
    for k in ("broken","ordinary"):
        print(k,{arm:(r["severe"],r["blunder"],round(r["mean_change"],2)) for arm,r in result[k].items()})
    examples={}
    for i,r in enumerate(groups["test"]):
        label=lambda k:bool(stats_by_arm[k]["mate"][i])
        better=label("combined") and not label("original") and not label("safety")
        worse=label("original") and not label("combined")
        if not (better or worse):
            continue
        tag="improved" if better else "regressed"
        if r["piece"]=="Q" and len(examples.setdefault(tag,[]))<4:
            examples[tag].append(dict(index=i,case=r,choices=choices["legal"][2*i:2*i+2],
                                      evidence=rows[2*i:2*i+2]))
    result["examples"]=examples
    q.seal(PLAY,result)


if __name__=="__main__":
    for arg in sys.argv[1:]:
        {"tactics":tactics,"play":play}[arg]()
