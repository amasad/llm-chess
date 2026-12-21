"""Offline replay of a one-row weight intervention on the effective network.

The output projection isn't tied to the embeddings. Its rows have no
influence on the hidden states at any other position. Thus a complete
teacher-forced replay needs only h, log Z and the old competing logit at
every boundary, *including the four boundaries before the newline*.
"""
from __future__ import annotations

import json
from pathlib import Path
import sys

import numpy as np

from . import qwen_edit_data as data, qwen_edit_screen as screen
from .inkling_cross_audit import bf16
from .pointer_file import write_json_atomic

HERE = Path(__file__).resolve()
GPU = HERE.parents[1] / "gpu_box"
SPANS = {"parity": (0, 120), "live": (120, 269), "fit": (269, 2829)}
OFFERS = "31557d620c66294f5a2164845878029d9da699abc0f3b38f115be131c84b3f32"
ENDS = "944b2a7a0876fe13f66257ec198f6b0f9bc5c837de9d8a03c7a94a95e26a9797"
SOURCE = {"qwen_edit_model.py": "286eef6c3453aeaeaf2ee0fb2d1256a0c64d00cb96bce7babdb891b77519d135",
          "qwen_edit_trace.py": "3ab4949287a08e3c36e1e90ac252f88770a5bd24064618e8135c660d3ec29a41"}
PARITY = screen.ROOT / "qwen_edit_parity.json"
ARMS = ("original", "edit", "shuffled", "random")


def digest(path):
    import hashlib
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def seal(path, record):
    if path.exists():
        if json.loads(path.read_text()) != record:
            raise ValueError(f"would replace frozen {path.name}")
    else:
        write_json_atomic(str(path), record)


def validate_inputs():
    screen.verify_parent()
    meta = json.loads(data.PACK.read_text())
    for name, path in (("pairs", data.PAIRS), ("offers", data.INPUT),
                       ("screen", screen.RECEIPT), ("script", Path(data.__file__)),
                       ("plan", screen.ROOT / "QWEN_EDIT_READOUT.md")):
        if meta[name] != digest(path):
            raise ValueError(f"wrong {name}")
    if meta["offers"] != OFFERS:
        raise ValueError("wrong token sequences")
    for name, expected in SOURCE.items():
        if digest(GPU / name) != expected:
            raise ValueError("GPU code changed")


def read(mode):
    import importlib.util
    spec = importlib.util.spec_from_file_location("model", GPU / "qwen_edit_model.py")
    model = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(model)
    path = data.WORK / (mode+".npz")
    archive = screen.ROOT / "qwen_edit_archive.json"
    if archive.is_file() and digest(path) != json.loads(archive.read_text())[path.name]["sha"]:
        raise ValueError("changed archive")
    with np.load(path, allow_pickle=False) as f:
        meta = json.loads(str(f["lineage"]))
        if (meta["inputs"] != (ENDS if mode == "ends" else OFFERS) or
                meta["mode"] != mode or meta["source"] != SOURCE["qwen_edit_trace.py"] or
                meta["model"] != SOURCE["qwen_edit_model.py"] or meta["files"] != model.SHA):
            raise ValueError("lineage mismatch")
        h = (f["h"].astype("<u4") << 16).view("<f4")
        old = f["head"]
        if not (np.isfinite(h).all() and np.isfinite(old).all()):
            raise ValueError("invalid states")
        if mode == "ends":
            if h.shape != (56112, 4096) or old.shape != (2, 4096):
                raise ValueError("endgame shape")
            return h, old
        logs = f["log"].astype("f8")
    lo, hi = SPANS[mode]
    jobs = json.loads(data.INPUT.read_text())[lo:hi]
    counts = np.array([len(c) for _, c in jobs])
    widths = np.array([len(x) for _, c in jobs for x in c])
    n = widths.sum()
    if (logs.shape != (n, 3) or h.shape != (n, 4096) or old.shape != (4096,) or
            not np.isfinite(logs).all() or (logs[:, 0] > .0001).any()):
        raise ValueError("candidate shape")
    # An unchanged projection must reproduce the actual GPU row. Allow
    # the last rounding bit to differ between GEMV and full-width GEMM.
    err = abs(bf16(h @ old) - logs[:, 2])
    if err.max() > .26 or np.mean(err**2) > .001:
        raise ValueError(f"failed no-op check {err.max()}, {np.mean(err**2)}")
    return h, old, logs, widths, counts


def partition_change(old, log_z, new):
    """log Z' - log Z = log(1 - p_old + exp(new - log Z))."""
    if np.any(old >= log_z):
        raise ValueError("cannot subtract a saturated row")
    return np.logaddexp(np.log1p(-np.exp(old-log_z)), new-log_z)


def scores(bundle, rows=None):
    h, old, logs, widths, counts = bundle
    token = logs[:, 0, None]
    if rows is not None:
        # Treat each BF16 row as an actual replacement, not a post-hoc bias.
        new = bf16(h @ rows.T).astype("f8")
        penalty = partition_change(logs[:, 2, None], logs[:, 1, None], new)
        token = np.column_stack([token, token-penalty])
    values = np.add.reduceat(token, np.r_[0, widths.cumsum()[:-1]], axis=0)
    return np.split(values, counts.cumsum()[:-1], axis=0)


def parity():
    validate_inputs()
    hosted = json.loads((screen.ROOT / "inkling_qwen_scores.json").read_text())["results"]
    vector = scores(read("parity"))
    differences, rows = [], []
    for r, v in zip(hosted, vector, strict=True):
        moves = sorted(r["scores"])
        ref = np.array([r["scores"][u] for u in moves])
        order = np.argsort(-ref, kind="stable")
        differences.extend(abs(v[:, 0] - ref))
        rows.append(dict(hosted=moves[order[0]], local=moves[v[:, 0].argmax()],
                         gap=float(ref[order[0]]-ref[order[1]])))
    clear = [r for r in rows if r["gap"] >= .5]
    same = lambda xs: sum(r["hosted"] == r["local"] for r in xs)
    result = dict(n=len(rows), same=same(rows), clear=len(clear), same_clear=same(clear),
                  candidates=len(differences), median_abs=float(np.median(differences)),
                  max_abs=float(max(differences)),
                  passed=bool(clear and same(rows) >= .95*len(rows) and same(clear) >= .99*len(clear)))
    print(result)
    seal(PARITY, dict(trace=digest(data.WORK / "parity.npz"), source=SOURCE,
                      hosted=screen.INPUTS["inkling_qwen_scores.json"], summary=result, boards=rows))
    if not result["passed"]:
        raise ValueError("no permission to extrapolate to the live weights")


def solve(h, z, cp):
    """Fit in the smaller dual space. No averaging across the held-out pairs."""
    n = 2048
    x = h[:n].astype("f8")
    rng = np.random.default_rng(61216)
    d = x[:, 1] - x[:, 0]
    y = np.clip((cp[:n, 1]-cp[:n, 0])/400, -1, 1)
    gram = d @ d.T
    gram.flat[::n+1] += .01*np.trace(gram)/d.shape[1]
    fit, sham = np.linalg.solve(gram, np.stack((y, rng.permutation(y)), axis=1)).T @ d
    noise = rng.normal(size=len(fit))
    noise *= np.linalg.norm(fit)/np.linalg.norm(noise)
    directions = np.stack([fit, sham, noise])
    # One calibrated bias direction per sham as well as the candidate.
    mid = x.mean(axis=1)
    common = mid.mean(axis=0)
    common /= common @ common
    weights = -4*directions
    target = z[:n].mean(1) + np.log(np.expm1(1.))
    shift = np.median((target[:, None]-mid @ weights.T) / (mid @ common)[:, None], axis=0)
    return directions, bf16(weights+shift[:, None]*common)


def fit():
    bundle = read("fit")
    h, old, logs, widths, counts = bundle
    if not np.all(counts == 2):
        raise ValueError("not a two-candidate fit")
    last = widths.cumsum()-1
    x = h[last].reshape(-1, 2, 4096)
    z = logs[last, 1].reshape(-1, 2)
    cp = np.array([r["cp"] for r in json.loads(data.PAIRS.read_text())["rows"]])
    directions, weights = solve(x, z, cp)
    v = np.stack(scores(bundle, weights))[2048:]
    targets = np.sign(cp[2048:, 1]-cp[2048:, 0])
    diff = v[:, 1]-v[:, 0]
    readout = (x[2048:, 1]-x[2048:, 0]) @ directions.T
    summary = {}
    for k, predictions in (("policy", diff), ("direction", readout),
                           ("simple_rule", np.ones((len(diff), 1)))):
        summary[k] = dict(correct=((predictions*targets[:, None]) > 0).sum(0).tolist(),
                          better_flagged=((predictions < 0) & (targets[:, None] < 0)).sum(0).tolist())
    summary["n"] = len(diff)
    summary["ties"] = int((targets == 0).sum())
    summary["flagged_better"] = int((targets < 0).sum())
    summary["median_penalty"] = np.median(v[:, :, :1]-v[:, :, 1:], axis=(0, 1)).tolist()
    summary["replacement_norm"] = np.linalg.norm(weights-old, axis=1).tolist()
    summary["old_norm"] = float(np.linalg.norm(old))
    return weights, summary


if __name__ == "__main__":
    parity()
    if "--fit" in sys.argv:
        w, result = fit()
        print(result)
        seal(screen.ROOT / "qwen_edit_fit.json",
             dict(summary=result, arms=list(ARMS), rows=w.tolist(),
                  trace=digest(data.WORK / "fit.npz"), offers=digest(data.PACK)))
