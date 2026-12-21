"""Independent-game, within-attacker uncertainty for the follow-up swaps."""
import json

import numpy as np

from .repair_analysis import summary, margins, compare
from .repair_evidence import load, WORK, ROOT, q, PACK
from .repair_queens import SPEC, MANIFEST


def selectivity(drops, groups, key):
    """Mean effect on the assigned attacker minus average of the other three."""
    rng = np.random.default_rng(5182)
    resampled = np.zeros(10000)
    estimate = 0.
    for letter in "PBNR":
        w = 1 if letter == key else -1/3
        x = drops[groups==letter]
        if not len(x):
            raise ValueError("missing attacker")
        estimate += w*x.mean()
        resampled += w*rng.choice(x, size=(len(resampled), len(x)), replace=True).mean(1)
    return dict(delta=float(estimate), ci9875=np.percentile(resampled,[.625,99.375]).tolist())


def run():
    meta = json.loads(MANIFEST.read_text())
    trace = WORK/"selectivity.npz"
    with np.load(trace) as z:
        lin = json.loads(str(z["lineage"]))
    if (lin["selectivity"] != q.digest(q.GPU/"repair_selectivity.py") or
            lin["manifest"] != q.digest(MANIFEST) or meta["source"] != q.digest(PACK) or
            meta["plan"] != q.digest(SPEC) or meta["inputs"] != q.digest(WORK/"queen.json") or
            meta["cases"] != q.digest(WORK/"queen_rows.json")):
        raise ValueError("changed queen study")
    rows = json.loads((WORK/"queen_rows.json").read_text())
    actor = np.array([r["actor"] for r in rows])
    if any((actor==k).sum()!=96 for k in "PBNRQ") or not all(r["piece"]=="Q" for r in rows):
        raise ValueError("unbalanced")
    data = load("selectivity")
    m = {k:margins(data[k]).sum(-1) for k in ("native","P","B","N","R","unrelated","joint","control")}
    out = dict(heads=lin["heads"], control=lin["control"], selection=q.digest(MANIFEST),
               trace=q.digest(trace), effects={}, stats={}, swaps={}, comparisons={})
    for arm in ("P","B","N","R"):
        drops = (m["native"]-m[arm]).mean(-1)
        out["effects"][arm] = selectivity(drops,actor,arm)
    for k in "PBNRQ":
        out["stats"][k] = {a:summary(v[actor==k]) for a,v in m.items()}
        out["swaps"][k] = {a:compare(v[actor==k],m["native"][actor==k])
                           for a,v in m.items() if a!="native"}
    out["stats"]["total"] = {a:summary(v) for a,v in m.items()}
    out["comparisons"] = {a:compare(m["joint"],m[a]) for a in ("native","control")}
    print("heads", out["effects"])
    for k,v in out["stats"].items():
        print(k, {a:(z["both"],round(z["nats"],2)) for a,z in v.items()})
    q.seal(ROOT/"repair_selectivity.json", out)


if __name__ == "__main__":
    run()
