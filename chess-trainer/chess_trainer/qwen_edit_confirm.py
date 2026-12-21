"""Check the boundary-localized edit on frozen and independent decisions."""
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import shutil

import chess.engine
import numpy as np

from . import qwen_edit_local as local, qwen_edit_screen as s, qwen_edit_readout as q
from . import qwen_edit_choices as first, qwen_edit_archive as archive
from .inkling_pass_audit import exact
from .qwen_edit_audit import observe, ENGINE

MANIFEST = s.ROOT / "qwen_edit_local_archive.json"
FILES = ("stop.npy", "oct.zst", "october.json", "dense.npz")
RESULT = s.ROOT / "qwen_edit_confirm.json"
ARMS = (*q.ARMS, "first", "rule")


def store():
    if MANIFEST.exists():
        manifest = json.loads(MANIFEST.read_text())
        for name in FILES:
            archive.transfer("pull", name, manifest)
    else:
        q.seal(MANIFEST, {name: archive.transfer("save", name, {}) for name in FILES})


def inputs():
    frozen = json.loads(local.PATCH.read_text())
    for key, path in (("jobs", local.JOBS), ("stop", q.data.WORK / "stop.npy"),
                      ("source", Path(local.__file__)), ("boards", local.HISTORIES),
                      ("spec", local.SPEC), ("archive", s.ROOT / "qwen_edit_archive.json"),
                      ("fit", q.data.WORK / "fit.npz")):
        if frozen[key] != q.digest(path):
            raise ValueError("changed "+key)
    _, live, ordinary = q.data.saved_boards()
    new = json.loads(local.HISTORIES.read_text())["rows"]
    if len(new) != 512 or q.digest(q.data.WORK / "oct.zst") != local.OCTOBER:
        raise ValueError("wrong holdout")
    jobs = json.loads(q.data.INPUT.read_text())
    files = {"qwen_edit_fit.json": q.digest(first.FIT), "qwen_edit_local.json": q.digest(local.PATCH),
             "october.json": frozen["jobs"], "live": q.digest(q.data.WORK / "live.npz"),
             "parity": q.digest(q.data.WORK / "parity.npz")}
    with np.load(q.data.WORK / "dense.npz", allow_pickle=False) as f:
        if (json.loads(str(f["inputs"])) != files or
                str(f["model"]) != q.SOURCE["qwen_edit_model.py"] or
                str(f["trace"]) != q.SOURCE["qwen_edit_trace.py"] or
                str(f["script"]) != q.digest(q.GPU / "qwen_edit_october.py")):
            raise ValueError("changed dense scoring")
        for name, records, sample in (("ordinary", ordinary, jobs[:120]), ("live", live, jobs[120:269]),
                                      ("october", new, json.loads(local.JOBS.read_text()))):
            logp = f["parity" if name == "ordinary" else name].astype("f8")
            counts = np.array([len(c) for _, c in sample])
            spans = np.array([len(x) for _, c in sample for x in c])
            if (logp.shape != (sum(spans), 5) or not np.isfinite(logp).all() or (logp > .0001).any()):
                raise ValueError("incomplete projections")
            scores = np.add.reduceat(logp, np.r_[0, spans.cumsum()[:-1]], axis=0)
            yield name, records, np.split(scores, counts.cumsum()[:-1])


def choose(row, scores):
    b = s.gate.board_from_history(row["history"].split())
    legal = sorted(m.uci() for m in b.legal_moves)
    if len(legal) != len(scores):
        raise ValueError("expected all legal moves")
    allowed = s.allowed(b)
    picks = {k: max(allowed, key=lambda u: scores[legal.index(u), a]) for a, k in enumerate(ARMS[:-1])}
    rank = sorted(allowed, key=lambda u: -scores[legal.index(u), 0])
    picks["rule"] = next((u for u in rank if not s.capture(b, b.parse_uci(u))), rank[0])
    return dict(choices=picks, observations={}, loss={})


def adjudicate(tasks):
    if q.digest(Path(shutil.which("stockfish"))) != ENGINE:
        raise ValueError("teacher changed")
    with chess.engine.SimpleEngine.popen_uci(shutil.which("stockfish")) as eng:
        eng.configure({"Hash": 16, "Threads": 1})
        for row, r in tasks:
            b = s.gate.board_from_history(row["history"].split())
            side = b.turn
            if not r.get("root"):
                r["root"] = observe(eng, b, side)
            for u in sorted(set(r["choices"].values())-r["observations"].keys()):
                b.push_uci(u)
                r["observations"][u] = observe(eng, b, side)
                b.pop()


def losses(row, r):
    if "moves" in row:
        best = max(row["moves"].values())
        r["loss"] = {m: best-row["moves"][m] for m in set(r["choices"].values())}
        return
    for key, obs in [("", r["root"]), *r["observations"].items()]:
        b = s.gate.board_from_history(row["history"].split())
        if key:
            b.push_uci(key)
        if (not -1000 <= obs["cp"] <= 1000 or
                (obs["nodes"] < 40000 and not b.is_game_over() and obs["mate"] is None)):
            raise ValueError("invalid referee evaluation")
        for u in obs["pv"].split():
            b.push_uci(u)
        if key:
            r["loss"][key] = max(0, r["root"]["cp"]-obs["cp"])


def compare(rows, records):
    results = {}
    for arm in ARMS:
        picks = [r["choices"][arm] for r in records]
        old = [r["choices"]["original"] for r in records]
        loss = np.array([r["loss"][u] for r, u in zip(records, picks, strict=True)])
        before = np.array([r["loss"][u] for r, u in zip(records, old, strict=True)])
        rescued = int(((loss < 300) & (before >= 300)).sum())
        created = int(((loss >= 300) & (before < 300)).sum())
        counts = dict(n=len(records), changed=sum(a != b for a, b in zip(old, picks, strict=True)),
                      better=int((loss < before).sum()), worse=int((loss > before).sum()),
                      severe=int((loss >= 300).sum()), rescued=rescued, created=created,
                      net=rescued-created, p=exact(rescued, rescued+created))
        if "played" in rows[0]:
            counts["spoiled"] = sum(int(v >= 300 and row["before"]["cp"]-row["after"]["cp"] <= 50)
                                    for row, v in zip(rows, loss, strict=True))
        results[arm] = counts
    return results


def main():
    q.parity()
    store()
    previous = json.loads(first.CHOICES.read_text())
    cache = json.loads(RESULT.read_text())["decisions"] if RESULT.exists() else {}
    decisions, summary = {}, {}
    for name, rows, scores in inputs():
        records = [choose(r, v) for r, v in zip(rows, scores, strict=True)]
        for i, (r, row) in enumerate(zip(records, rows, strict=True)):
            if name != "october":
                prior = previous[name][i]
                if any(r["choices"][a] != prior["choices"][b]
                       for a, b in (("original", "original"), ("first", "edit"), ("rule", "rule"))):
                    raise ValueError("development policy drift")
            if name == "live":
                r["root"] = row["before"]
                r["observations"] = {u: v for u, v in prior["observations"].items()
                                     if u in r["choices"].values()}
            if name in cache and name != "ordinary":
                saved = cache[name][i]
                if name == "live" and r["root"] != saved["root"]:
                    raise ValueError("wrong root")
                r.update(root=saved["root"], observations=saved["observations"])
        if name != "ordinary" and name not in cache:
            tasks = list(zip(rows, records, strict=True))
            with ThreadPoolExecutor(5) as pool:
                list(pool.map(adjudicate, (tasks[i::5] for i in range(5))))
        for row, r in zip(rows, records, strict=True):
            losses(row, r)
        summary[name] = compare(rows, records)
        decisions[name] = records
        print(name, summary[name], flush=True)
    live = summary["live"]
    passes = (live["edit"]["net"] >= 15 and live["edit"]["spoiled"] <= 2
              and live["edit"]["net"] > max(live[k]["net"] for k in ("shuffled", "random"))
              and summary["ordinary"]["edit"]["created"] <= 2)
    new = summary["october"]["edit"]
    q.seal(RESULT, dict(dev_pass=passes, independent_gain=new["net"] > 0 and new["p"] < .05,
                        patch=q.digest(local.PATCH), archive=q.digest(MANIFEST), engine=ENGINE,
                        source=q.digest(Path(__file__)), summary=summary, decisions=decisions))


if __name__ == "__main__":
    main()
