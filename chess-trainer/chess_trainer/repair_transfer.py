"""Is a different move actually better? Use the same referee on every arm."""
import json

import numpy as np

from .repair_analysis import margins
from .repair_evidence import WORK, ROOT, PACK, ARMS, referee, q, d, s, load, inputs


def eval_rows(name):
    doc = json.loads((WORK/(name+"_eval.json")).read_text())
    if doc["pack"] != q.digest(PACK) or doc["engine"] != d.ENGINE:
        raise ValueError("referee identity mismatch")
    if name in ("choices","joint") and doc["choices"] != q.digest(WORK/(name+".json")):
        raise ValueError("choices mismatch")
    if name == "joint" and doc["cache"] != q.digest(WORK/"choices_eval.json"):
        raise ValueError("cache mismatch")
    return doc["rows"]


def paired_referee():
    data = eval_rows("cross")
    delta = []
    for i,r in enumerate(data):
        assert (r["index"], r["branch"]) == divmod(i,2)
        u,v = r["moves"][::1 if i%2 == 0 else -1]
        delta.append(r["after"][v]["cp"] - r["after"][u]["cp"])
    gain = np.array(delta).reshape(-1, 2)
    clear = (gain >= 100).all(1)
    contrary = gain < -100
    report = dict(n=len(gain), both_clear=int(clear.sum()), safe_better=int((gain>100).sum()),
                  offered_better=int(contrary.sum()), arms={})
    tr = load("fixed")
    for arm in ARMS:
        x = margins(tr[arm+"_03_lp"]).sum(2)[:len(gain)]
        report["arms"][arm] = dict(both_safe=int((x[clear]>0).all(1).sum()),
            chose_better_offer=int((x[contrary]<0).sum()), chose_worse=int((gain*x<0).sum()),
            median_loss=float(np.median(np.maximum(0, -gain*np.sign(x)))),
            mean_loss=float(np.mean(np.maximum(0, -gain*np.sign(x)))))
    return report


def quality(before, after, native, mask):
    cost = before-after
    original = before-native
    delta = (after-native)[mask]
    if not len(delta):
        return dict(n=0)
    def n(m):
        return int((m & mask).sum())
    rng = np.random.default_rng(43130)
    ix = rng.integers(len(delta), size=(4000, len(delta)))
    return dict(n=len(delta), severe=n(cost>=300), blunder=n(cost>=100), near=n(cost<=50),
                fixed=n((original>=300)&(cost<300)), introduced=n((original<300)&(cost>=300)),
                better100=n(after-native>=100), worse100=n(after-native<=-100),
                mean_change=float(delta.mean()), mean_ci=np.percentile(delta[ix].mean(1),[2.5,97.5]).tolist())


def report(joint=False):
    inputs()
    name = "joint" if joint else "choices"
    target_arm = "joint" if joint else "target"
    cases = referee.packs()
    choices = json.loads((WORK/(name+".json")).read_text())
    if (choices["fixed"] != q.digest(WORK/"fixed.npz") or
            joint and choices["joint"] != q.digest(WORK/"selectivity.npz")):
        raise ValueError("trace changed")
    cold = eval_rows(name)
    result = dict(parity=choices["parity"], choices=q.digest(WORK/(name+".json")),
                  inputs=q.digest(PACK), evidence={key:q.digest(WORK/(key+"_eval.json"))
                                                 for key in ("cross","root",name)})
    if not joint:
        result["referee"] = paired_referee()
    for section in ("flags", "08"):
        rows = cases[section]
        probes = [r for r in cold if r["pack"] == section]
        roots = rows if section == "flags" else eval_rows("root")
        for old, new, root in zip(rows, probes, roots, strict=True):
            if old["history"] != new["history"] or root["history"] != old["history"]:
                raise ValueError("referee history mismatch")
        before = np.array([r["before"]["cp"] for r in roots])
        masks = dict(all=np.ones(len(rows),bool), playable=(before>=-100)&(before<=900),
                     ahead=(before>=100)&(before<=900))
        if section == "flags":
            offer = np.array([min(r[k]["cp"] for k in ("after","taken")) for r in rows])
            masks["preserved"] = (before-offer<=50)
            masks["sound"] = masks["preserved"] & masks["playable"]
        def moves(arm):
            return [r[arm] for r in choices[section]]
        def cp(arm):
            return np.array([r["after"][u]["cp"] for r,u in zip(probes, moves(arm), strict=True)])
        original = cp("native")
        boards = list(map(d.board, rows))
        result[section] = {}
        for arm in (("native","joint","control") if joint else (*ARMS, "veto")):
            scores = cp(arm)
            flip = np.array(moves(arm)) != np.array(moves("native"))
            hangs = [bool(s.capture(b,b.parse_uci(u))) for b,u in zip(boards,moves(arm),strict=True)]
            arm_stats = {m:dict(**quality(before,scores,original,mask), flips=int((mask&flip).sum()),
                                flags=int((mask&hangs).sum())) for m,mask in masks.items()}
            if section == "flags":
                arm_stats["reproduced"] = sum(r["played"] == u for r,u in zip(rows,moves(arm)))
            result[section][arm] = arm_stats
            print(section, arm, arm_stats["all"])
        examples = []
        for i,r in enumerate(probes):
            native, target = (choices[section][i][k] for k in ("native",target_arm))
            if native == target:
                continue
            examples.append(dict(i=i, fen=boards[i].fen(), history=r["history"],
                                 before=int(before[i]), native=native, target=target,
                                 evaluations={u:r["after"][u] for u in (native, target)}))
        result[section+"_flips"] = examples
    q.seal(ROOT/("repair_joint.json" if joint else "repair_transfer.json"), result)


if __name__ == "__main__":
    import sys
    report("joint" in sys.argv[1:])
