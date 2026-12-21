"""Validate each replay by input, effective projection, code, and content hash."""
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import sys

import numpy as np

from . import beyond_data as data, qwen_edit_archive as archive
from .beyond_data import WORK, BOARDS, ROOT, END, PLAN, q

RULES = ROOT / "QWEN_BEYOND_RULES.md"
SCRIPT = q.GPU / "beyond_trace.py"


def receipt(mode):
    return ROOT / f"beyond_{mode}_archive.json"


def mirror(mode, names):
    manifest = receipt(mode)
    refs = json.loads(manifest.read_text()) if manifest.is_file() else {}
    base = (WORK.relative_to(q.data.WORK)).as_posix()
    files = [base+"/"+name for name in names]
    if refs and set(refs) != set(files):
        raise ValueError("inventory changed")
    with ThreadPoolExecutor(3) as pool:
        saved = list(pool.map(lambda n: archive.transfer("pull" if refs else "save", n, refs), files))
    q.seal(manifest, dict(zip(files, saved, strict=True)))


def verify(mode, name):
    path = WORK / name
    manifest = json.loads(receipt(mode).read_text())
    if q.digest(path) != manifest["beyond/"+name]["sha"]:
        raise ValueError("changed "+name)
    return path


def check(mode, save=False):
    q.validate_inputs()
    pawns = mode in ("locked", "single")
    doc = json.loads((END if pawns else BOARDS).read_text())
    if doc["spec"] != q.digest(PLAN) or doc["source"] != q.digest(Path(data.__file__)):
        raise ValueError("changed definition")
    meta = doc["stats" if pawns else "packs"][mode]
    name = mode+(".npz" if pawns else ".json")
    output = mode+"_trace.npz"
    if meta["sha"] != q.digest(WORK/name):
        raise ValueError("changed pack")
    if save:
        if not receipt(mode).exists() and (WORK/(mode+".remote")).read_text().splitlines()[-1] != (
                "sealed "+mode+"_trace "+q.digest(WORK/output)):
            raise ValueError("incomplete relay")
        mirror(mode, [name, output]+([] if pawns else [mode+".zst"]))
    n = meta["n"] if pawns else sum(len(c) for _, c in json.loads((WORK/name).read_text()))
    with np.load(verify(mode, output), allow_pickle=False) as f:
        lineage = json.loads(str(f["lineage"]))
        if (lineage["inputs"] != meta["sha"] or lineage["script"] != q.digest(SCRIPT)
                or lineage["model"] != q.SOURCE["qwen_edit_model.py"]
                or lineage["branches"] != q.SOURCE["qwen_edit_trace.py"]):
            raise ValueError("wrong model or code")
        head = f["head"]
        h = (f["h"].astype("<u4") << 16).view("<f4")
        if head.shape != (2, 4096) or h.shape != (n, 4096) or not np.isfinite(h).all():
            raise ValueError("incomplete trace")
        if pawns:
            with np.load(WORK/name, allow_pickle=False) as pack:
                return h, head, pack["xyz"], pack["d"]
        scores = f["scores"]
        if scores.shape != (n,) or not np.isfinite(scores).all() or scores.max() > .0001:
            raise ValueError("invalid probabilities")
        return h, head, meta["rows"], scores


def ridge(x, y, penalty, center=True):
    """Fit independent output columns with the same hidden-state covariance."""
    x = x.astype("f8")
    y = y.astype("f8")
    if center:
        x -= x.mean(0)
        y -= y.mean(0)
    xx = x.T@x
    xx.flat[::len(xx)+1] += penalty*np.trace(xx)/len(xx)
    solution = np.linalg.solve(xx, x.T@y).T
    return q.bf16(np.stack((solution, -solution), axis=1))


def project(h, rows):
    logits = q.bf16(h@rows.reshape(-1, h.shape[-1]).T)
    return logits[:, ::2]-logits[:, 1::2]


if __name__ == "__main__":
    WORK.mkdir(exist_ok=True, parents=True)
    for domain in sys.argv[1:]:
        names = receipt(domain)
        if names.exists():
            mirror(domain, [s.split("/", 1)[1] for s in json.loads(names.read_text())])
        if domain in {"06", "09", "single", "locked"}:
            print(domain, check(domain, save=True)[0].shape, flush=True)
