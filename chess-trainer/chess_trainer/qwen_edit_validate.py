"""Compare the efficient counterfactual against actual full-head replay."""
import json

import numpy as np

from . import qwen_edit_readout as q, qwen_edit_screen as s
from .qwen_edit_choices import FIT, CHOICES

OUT = s.ROOT / "qwen_edit_full_width.json"


def compare(mode, raw, counts, inputs, records, reference):
    if len(raw) != int(counts.sum()) or not np.isfinite(raw).all():
        raise ValueError("missing candidate scores")
    result = {}
    for j, arm in enumerate(q.ARMS):
        changed, errors = [], []
        split = np.split(raw[:, j], counts.cumsum()[:-1])
        for i, (v, stored, row, rec) in enumerate(zip(split, reference, inputs, records, strict=True)):
            b = s.gate.board_from_history(row["history"].split())
            moves = sorted(m.uci() for m in b.legal_moves)
            legal = s.allowed(b)
            chosen = max(legal, key=lambda u: v[moves.index(u)])
            errors.extend(abs(v-stored[:, j]))
            if rec["choices"][arm] != chosen:
                changed.append(dict(i=i, dense=chosen, shortcut=rec["choices"][arm]))
        result[arm] = dict(n=len(inputs), changed=changed, max_error=float(max(errors)),
                           mean_error=float(np.mean(errors)))
    return result


def main():
    q.parity()
    path = q.data.WORK / "projected.npz"
    _, live, ordinary = q.data.saved_boards()
    results = {}
    choices = json.loads(CHOICES.read_text())
    rows = np.asarray(json.loads(FIT.read_text())["rows"], dtype="f4")
    with np.load(path, allow_pickle=False) as f:
        if (str(f["script"]) != q.digest(q.GPU / "qwen_edit_project.py") or
                str(f["patch"]) != q.digest(FIT)):
            raise ValueError("different edit")
        for mode, boards, key in (("parity", ordinary, "ordinary"), ("live", live, "live")):
            if str(f[mode+"_source"]) != q.digest(q.data.WORK / (mode+".npz")):
                raise ValueError("different forward pass")
            bundle = q.read(mode)
            widths, counts = bundle[-2:]
            logp = np.stack([f[mode+"_"+a] for a in q.ARMS], 1).astype("f8")
            if logp.shape != (sum(widths), len(q.ARMS)) or (logp > .0001).any():
                raise ValueError("expected per-token log probabilities")
            raw = np.add.reduceat(logp, np.r_[0, widths.cumsum()[:-1]], axis=0)
            results[key] = compare(mode, raw, counts, boards, choices[key], q.scores(bundle, rows))
    ok = all(not r["changed"] for group in results.values() for r in group.values())
    print(results)
    q.seal(OUT, dict(all_picks_match=ok, comparison=results, projection=q.digest(path),
                     choices=q.digest(CHOICES), patch=q.digest(FIT)))
    if not ok:
        raise ValueError("report the dense projection disagreements before drawing conclusions")


if __name__ == "__main__":
    main()
