"""Can the competitor act only once Qwen has read the entire move?

Instead of estimating the absolute log partition, borrow a row that already
tracks it at precisely the intended boundary. Preserve that boundary by
fitting zero correction at all other steps. No inference-time detector.
"""
import json
from pathlib import Path

import numpy as np
from tokenizers import Tokenizer

from . import qwen_edit_readout as q, qwen_edit_data as d, qwen_edit_screen as s
from .inkling_data import games
from .pointer_file import dumps_safe

OCTOBER = "119c36c1d3ddf92c9dae2ab92c2611545458e3dd5e1f850a1a969c2a44995493"
STOP = "6a3105348d46ef6442947961995fef77a75e851eb670edb0958b2cf01bebf8b7"
SPEC = s.ROOT / "QWEN_EDIT_LOCAL.md"
PATCH = s.ROOT / "qwen_edit_local.json"
HISTORIES = s.ROOT / "qwen_edit_october.json"
JOBS = d.WORK / "october.json"


def reserve():
    """Use one decision per source game; drop all matches to previous boards."""
    flags, _, ordinary = d.saved_boards()
    seen = set(s.gate.load_pack()["holdout"]["position_fingerprints"])
    for r in flags + ordinary + json.loads(d.PAIRS.read_text())["rows"]:
        seen.add(s.gate.position_fingerprint(s.gate.board_from_history(r["history"].split()).fen()))
    path = Path(".cache/huggingface/hub/models--Qwen--Qwen3-8B/snapshots") / d.REV / "tokenizer.json"
    if q.digest(path) != d.TOK:
        raise ValueError("changed tokenizer")
    tok = Tokenizer.from_file(str(path))
    rows, jobs = [], []
    for _, b in games(d.WORK / "oct.zst", OCTOBER):
        key = s.gate.position_fingerprint(b.fen())
        if key in seen:
            continue
        seen.add(key)
        rows.append({"history": " ".join(m.uci() for m in b.move_stack)})
        prompt = tok.encode(d.chess_core.render_prompt(b, perception=False)).ids
        cs = [tok.encode(d.chess_core.render_completion(b.parse_uci(u))).ids
              for u in sorted(m.uci() for m in b.legal_moves)]
        if any(c[-1] != 198 or 19860 in c for c in cs):
            raise ValueError("unexpected completion")
        jobs.append([prompt, cs])
        if len(rows) == 512:
            break
    if len(rows) != 512:
        raise ValueError("insufficient non-overlap")
    JOBS.write_text(dumps_safe(jobs, separators=(",", ":")))
    q.seal(HISTORIES, dict(source=OCTOBER, rows=rows, tokens=q.digest(JOBS)))


def solve(x, cp, stop):
    """Absolute difference from the better candidate, capped at four pawns."""
    n = 2048
    rng = np.random.default_rng(61217)
    x = x[:n].reshape(-1, 5, x.shape[-1])
    cp = cp[:n]
    y = -3 + 6*np.clip((cp.max(1, keepdims=True)-cp)/400, 0, 1).flatten()
    h = x[:, -1].astype("f8")
    prefixes = x[:, :-1].reshape(-1, x.shape[-1]).astype("f8")
    gram = h.T@h + .25*(prefixes.T@prefixes)
    gram.flat[::len(gram)+1] += np.trace(gram)/len(gram)
    edit, perm = np.linalg.solve(gram, h.T@np.stack([y, rng.permutation(y)], 1)).T
    noise = rng.normal(size=len(edit))
    noise *= np.linalg.norm(edit)/np.linalg.norm(noise)
    return q.bf16(stop+np.stack([edit, perm, noise]))


def penalty(bundle, rows):
    h, _, logs, widths, _ = bundle
    costs = q.partition_change(logs[:, 2, None], logs[:, 1, None], q.bf16(h@rows.T))
    final = costs[widths.cumsum()-1]
    earlier = np.add.reduceat(costs, np.r_[0, widths.cumsum()[:-1]], axis=0) - final
    return {key: np.percentile(v[4096:], [50, 90, 99, 100], axis=0).tolist()
            for key, v in (("early", earlier), ("final", final))}


def freeze():
    q.parity()
    reserve()
    bundle = q.read("fit")
    if not (np.all(bundle[3] == 5) and np.all(bundle[4] == 2)):
        raise ValueError("irregular fit pairs")
    path = d.WORK / "stop.npy"
    if q.digest(path) != STOP:
        raise ValueError("wrong newline projection")
    stop = np.load(path, allow_pickle=False)
    old = np.asarray(json.loads((s.ROOT/"qwen_edit_fit.json").read_text())["rows"], dtype="f4")
    cp = np.asarray([row["cp"] for row in json.loads(d.PAIRS.read_text())["rows"]])
    weights = solve(bundle[0].reshape(-1, 2, 5, 4096), cp, stop)
    kwargs = dict(spec=q.digest(SPEC), fit=q.digest(d.WORK/"fit.npz"), stop=STOP,
                  archive=q.digest(s.ROOT/"qwen_edit_archive.json"),
                  boards=q.digest(HISTORIES), jobs=q.digest(JOBS), source=q.digest(Path(__file__)))
    q.seal(PATCH, dict(**kwargs, rows=weights.tolist(), arms=list(q.ARMS),
                       first=penalty(bundle, old), local=penalty(bundle, weights)))
    print("frozen", q.digest(PATCH), q.digest(JOBS))


if __name__ == "__main__":
    freeze()
