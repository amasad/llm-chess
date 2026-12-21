"""Contrasts, not four independent draws per game.

Y should beat X on A and X should beat Y on B. An additive preference
for a move string cancels in the interaction, but an alignment heuristic
does not. Neither a positive interaction nor a linear probe guarantees
that the player would actually switch to the safe square on both boards.
"""
import json

import numpy as np
from scipy.stats import binomtest

from .repair_evidence import ARMS, WORK, ROOT, PACK, q, referee, inputs, load, pick


def margins(lp):
    if lp.ndim != 3 or lp.shape[1:] != (2, 5) or len(lp) % 2:
        raise ValueError("expected two complete decisions per source")
    diff = np.diff(lp.astype("f8"), axis=1).reshape(-1, 2, 5)
    return diff*np.array([1, -1])[None, :, None]


def hit(x):
    return (x > 0).astype(float) + .5*(x == 0)


def success(x):
    return hit(x).prod(1)


def missed(x, edited):
    """A positive response to the board may not be large enough to switch.

    If a and b are the safe margins, (a+b)/2 is the response to moving the
    attacker and (a-b)/2 is the average Y-vs-X preference across boards.
    This is an algebraic decomposition, not an identified latent motive.
    """
    response = x.mean(1)
    asymmetry = abs(x[:,0]-response)
    fail = x.min(1)<=0
    out = {}
    for k,keep in (("strict",~fail), ("not_strict",fail),
                   ("responded_not_strict",fail&(response>0)),
                   ("unresponsive",response<=0)):
        row = dict(n=int(keep.sum()))
        if keep.any():
            row.update(response=float(response[keep].mean()),
                       asymmetry=float(asymmetry[keep].mean()),
                       shift=float((edited-x)[keep].mean()),
                       after=int((edited[keep].min(1)>0).sum()))
        out[k]=row
    return out


def summary(x):
    return dict(n=len(x), both=float(success(x).sum()), correct=float(hit(x).sum()),
                interaction=float(hit(x.mean(1)).sum()), nats=float(x.mean()),
                median=float(np.median(x.mean(1))))


def compare(x, y):
    """Effect of x relative to y; bootstrap whole two-board cases."""
    delta = success(x) - success(y)
    wins, losses = int((delta>0).sum()), int((delta<0).sum())
    rng = np.random.default_rng(1486)
    indices = rng.integers(len(x), size=(4000, len(x)))
    def ci(z):
        return np.percentile(z[indices].mean(1), [2.5, 97.5]).tolist()
    effect = (x-y).mean(1)
    return dict(gains=wins, losses=losses, rate=float(delta.mean()), ci=ci(delta),
                exact_sign_p=float(binomtest(wins, wins+losses).pvalue) if wins+losses else 1.,
                nats=float(effect.mean()), nats_ci=ci(effect))


def probe(train, test):
    """Ridge on normalized safe-minus-hanging *paired* differences.

    A held-out probe predicts the sign of the interaction, not safety
    from one board alone. Training includes the reversed orientations
    implicitly (zero intercept). A random sign target is the control.
    """
    rng = np.random.default_rng(8161)
    labels = np.stack([np.ones(len(train)), rng.choice([-1, 1], len(train))], 1)
    result = []
    def unit(z):
        return z/np.maximum(1e-9, np.linalg.norm(z, axis=1, keepdims=True))
    for i in range(train.shape[1]):
        x, y = unit(train[:, i].astype("f8")), unit(test[:, i].astype("f8"))
        dual = np.linalg.solve(x@x.T + .1*np.eye(len(x)), labels)
        prediction = y@(x.T@dual)
        result.append(hit(prediction).mean(0).tolist())
    return result


def groups(rows):
    """Which cases can be solved by just distrusting the last rank digit?"""
    overlap = np.array([[[u[3] == v[3] for v in r["moves"]]
                         for u in r["replies"]] for r in rows], dtype="f8")
    cue = (overlap[:, :, 0]-overlap[:, :, 1])*np.array([1.,-1.])
    return cue, dict(match=cue.mean(1)>0, opposite=cue.mean(1)<0, neutral=cue.mean(1)==0,
                     knight=np.array([r["actor"] == "N" for r in rows]),
                     queen=np.array([r["piece"] == "Q" for r in rows]))


def report():
    inputs()
    selection = pick()
    cases = referee.packs()
    train, fixed, causal, base = map(load, ("discovery", "fixed", "causal", "base"))
    arms = {**fixed, **causal, **base}
    gain_scores = {k:summary(margins(v).sum(-1)) for k,v in train.items() if k.startswith("gain")}
    val = train["direct"].reshape(-1, 2, 36, 32).mean((0,1))
    if tuple(selection["target"]) != np.unravel_index(val.argmax(), val.shape):
        raise ValueError("different head")
    ranked = [dict(layer=int(idx//32), head=int(idx%32), nats=float(val.flat[idx]))
              for idx in np.argsort(-val.ravel())[:8]]
    data = dict(pack=q.digest(PACK), selection=selection, gains=gain_scores, ranked=ranked,
                training=summary(margins(train["lp"]).sum(-1)), cohorts={},
                files={k:q.digest(WORK/(k+".npz")) for k in ("discovery","fixed","causal","base")})
    print("January", data["training"], "top 3", ranked[:3])
    print("February", gain_scores)
    for key in ("03", "04t", "03t", "04"):
        rows = [r for r in cases[key[:2]] if not key.endswith("t") or r["transposed"]]
        cue, subsets = groups(rows)
        m = {name:margins(arms[name+"_"+key+"_lp"]) for name in
             (*ARMS, "swap", "sham", "ablate", "base") if name+"_"+key+"_lp" in arms}
        states = {name:v.sum(-1) for name,v in m.items()}
        if any(len(t) != len(rows) for t in states.values()):
            raise ValueError("incomplete data")
        stats = {k:summary(t) for k,t in dict(**states, rank_cue=cue).items()}
        contrasts = {k:compare(states["target"], states[k]) for k in ("native","norm","shuffled")
                     if k in states}
        effects = {k:compare(states[k], states["native"]) for k in ("swap","sham","ablate","base")
                   if k in states}
        slices = {tag:{k:summary(v[keep]) for k,v in states.items()}
                  for tag,keep in subsets.items() if keep.any()}
        result = dict(stats=stats, contrasts=contrasts, effects=effects, slices=slices,
                      misses=missed(states["native"],states["target"]),
                      rank={k:summary(v[...,3]) for k,v in m.items()},
                      newline={k:summary(v[...,4]) for k,v in m.items()})
        if key in ("03", "04t"):
            result["probe"] = {}
            result["lens"] = {}
            result["heads"] = {}
            for name, source in (("native", train["contrast"]), ("base",base["base_01_contrast"])):
                prefix = name+"_"+key+"_"
                result["probe"][name] = probe(source, arms[prefix+"contrast"])
                result["lens"][name] = arms[prefix+"lens"].mean(0).tolist()
                direct = arms[prefix+"direct"].mean(0)
                result["heads"][name] = {k:float(direct[tuple(selection[k])])
                                         for k in ("target", "norm", "shuffled")}
        data["cohorts"][key] = result
        print(key, "both, sign, nats", {k:(v["both"], v["interaction"], round(v["nats"],3))
                                         for k,v in stats.items()}, flush=True)
    c = data["cohorts"]
    data["gate"] = bool(all(t["rate"] >= .05 and t["exact_sign_p"] < .05/3
                            for t in c["03"]["contrasts"].values())
                        and c["04t"]["contrasts"]["native"]["rate"] > 0)
    print("confirmation passed?", data["gate"])
    q.seal(ROOT/"repair_results.json", data)


if __name__ == "__main__":
    report()
