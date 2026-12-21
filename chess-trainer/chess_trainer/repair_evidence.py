"""Audit the complete legal vectors before considering a chess effect."""
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import sys

import numpy as np

from . import qwen_edit_archive as archive, repair_referee as referee
from .repair_data import WORK, ROOT, PACK, q, s, d, gen

ARMS = ("native", "target", "norm", "shuffled")
RECORD = ROOT/"repair_archive.json"


def inputs():
    q.validate_inputs()
    meta = json.loads(PACK.read_text())
    if (meta["spec"] != q.digest(ROOT/"QWEN_REPAIR_PLAN.md") or
            meta["code"] != [q.digest(Path(p)) for p in (referee.data.__file__, gen.__file__)]):
        raise ValueError("pair protocol changed")
    for name, sha in meta["inputs"].items():
        if q.digest(WORK/(name+".json")) != sha:
            raise ValueError("input changed: "+name)
    return meta


def pick():
    data = json.loads((WORK/"selection.json").read_text())
    if (data["inputs"] != q.digest(PACK) or data["source"] != q.digest(q.GPU/"repair_run.py")
            or data["discovery"] != q.digest(WORK/"discovery.npz")):
        raise ValueError("selection changed")
    return data


def load(name):
    with np.load(WORK/(name+".npz"), allow_pickle=False) as z:
        lin = json.loads(str(z["lineage"]))
        if (lin["inputs"] != q.digest(PACK) or lin["stage"] != name or
            set(lin["sources"]) != {"repair_model.py", "repair_run.py", "qwen_edit_model.py",
                                    "qwen_edit_trace.py", "beyond_base.py"} or
            any(q.digest(q.GPU/k) != v for k,v in lin["sources"].items()) or
            (name not in ("discovery","selectivity") and lin["selection"] != q.digest(WORK/"selection.json"))):
            raise ValueError("incorrect trace lineage")
        data = {k:z[k] for k in z.files if k != "lineage"}
    if not all(np.isfinite(a).all() for a in data.values()):
        raise ValueError("nonfinite trace")
    return data


def vectors(values, jobs):
    widths = np.array([len(m) for _, cs in jobs for m in cs])
    if values.shape != (widths.sum(),):
        raise ValueError("token count mismatch")
    full = np.add.reduceat(values.astype("f8"), np.r_[0, widths.cumsum()[:-1]])
    return np.split(full, np.cumsum([len(cs) for _, cs in jobs])[:-1])


def parity(trace):
    hosted = json.loads((ROOT/"inkling_qwen_scores.json").read_text())["results"]
    v = vectors(trace["check"], json.loads((WORK/"check.json").read_text()))
    gaps, same, diff = [], [], []
    for row, scores in zip(hosted, v, strict=True):
        ref = np.array([row["scores"][m] for m in sorted(row["scores"])])
        gaps.append(float(np.diff(np.sort(ref)[-2:])[0]))
        same.append(scores.argmax() == ref.argmax())
        diff.extend(abs(scores-ref))
    subset = np.asarray(same)[np.asarray(gaps) >= .5]
    if np.mean(same) < .95 or np.mean(subset) < .99 or len(same) != 120:
        raise ValueError("not enough agreement with hosted Qwen")
    return dict(n=len(same), same=int(np.sum(same)), clear=len(subset), same_clear=int(subset.sum()),
                mean_abs=float(np.mean(diff)), max_abs=float(np.max(diff)))


def best(options, scores):
    return max(options, key=scores.__getitem__)


def choose(joint=False):
    inputs()
    pick()
    cases = referee.packs()
    tr = load("fixed")
    par = parity(tr)
    print("parity", par, flush=True)
    arms = ARMS
    result = dict(parity=par, fixed=q.digest(WORK/"fixed.npz"))
    if joint:
        tr.update(load("selectivity"))
        arms = ("native", "joint", "control")
        result["joint"] = q.digest(WORK/"selectivity.npz")
    tok = d.tokenizer()
    for sec in ("08", "flags"):
        jobs = json.loads((WORK/(sec+".json")).read_text())
        values = {k:vectors(tr[k+"_"+sec], jobs) for k in arms}
        result[sec] = []
        for i, (r, job) in enumerate(zip(cases[sec], jobs, strict=True)):
            b = d.board(r)
            if d.jobs(tok, b) != job or b.ply() < 12:
                raise ValueError("different scorer input or opening position")
            legal = sorted(m.uci() for m in b.legal_moves)
            allowed = s.allowed(b)
            moves = {}
            for k, arr in values.items():
                scores = dict(zip(legal, arr[i], strict=True))
                moves[k] = best(allowed, scores)
                if k == "native":
                    # Diagnostic hard veto with full legal recapture test;
                    # this is NOT the previously tested production guard.
                    ok = [u for u in allowed if not s.capture(b, b.parse_uci(u))]
                    moves["veto"] = best(ok or allowed, scores)
            result[sec].append(moves)
        print(sec, {k:sum(m[k]!=m["native"] for m in result[sec]) for k in moves})
    q.seal(WORK/("joint.json" if joint else "choices.json"), result)


def mirror(mode):
    files = ["cases.json", "selection.json", "choices.json", "cross_eval.json",
             "root_eval.json", "choices_eval.json", "queen.json", "queen_rows.json",
             "selectivity.npz", "joint.json", "joint_eval.json"]
    files += [k+".json" for k in json.loads(PACK.read_text())["inputs"]]
    files += [k+".npz" for k in ("discovery", "base", "fixed", "causal")]
    names = ["repair/"+name for name in files]
    if mode not in ("pull", "save"):
        raise ValueError("invalid transfer mode")
    if mode == "save" and RECORD.exists():
        raise ValueError("archive already sealed; use pull to verify")
    refs = json.loads(RECORD.read_text()) if mode == "pull" else {}
    WORK.mkdir(exist_ok=True, parents=True)
    with ThreadPoolExecutor(3) as pool:
        saved = list(pool.map(lambda k: archive.transfer(mode, k, refs), names))
    q.seal(RECORD, dict(zip(names, saved, strict=True)))


if __name__ == "__main__":
    if sys.argv[1] in ("choose","joint"):
        choose(sys.argv[1]=="joint")
    else:
        mirror(sys.argv[1])
