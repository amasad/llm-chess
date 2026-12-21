"""Replicate Inkling's cross-piece edit on a different, frozen network.

Reuse *exactly* the original starts, target, normalization of the ridge
penalty, defender, tie handling and game rules. One architectural difference:
Qwen3 has no final tanh cap. Use its actual log odds without the Inkling cap.
No live-guard or UCI claim follows from this specialized board encoding.
"""
import json
from pathlib import Path

import numpy as np
from tokenizers import Tokenizer
import chess

from . import inkling_end_confirm as conf
from . import inkling_end_progress as experiment
from . import inkling_end_play as direct
from . import inkling_end_search as search
from . import qwen_edit_readout as q
from .inkling_end_audit import transcript
from .inkling_end_board import PIECES, REPS, ROOT
from .inkling_end_data import checked, TEACHER_SHA
from .inkling_end_teacher import LABELS, tables

RESULT = ROOT / "qwen_edit_endgames.json"
PATCH = ROOT / "qwen_edit_end_rows.json"
STARTS = "b4b5cc082404ec29bbc772799609923a72f2dc827b7444d699eb0b6ea60dae04"


def inputs():
    path = Path(".cache/huggingface/hub/models--Qwen--Qwen3-8B/snapshots") / q.data.REV / "tokenizer.json"
    if q.digest(path) != q.data.TOK:
        raise ValueError("wrong tokenizer")
    tok = Tokenizer.from_file(str(path))
    texts = [kind+" "+" ".join(map(chess.square_name, triple)) for kind in PIECES for triple in REPS]
    ids = [t.ids for t in tok.encode_batch(texts)]
    if ([tok.encode(s).ids for s in (" win", " draw")] != [[3164], [4038]] or
            {len(x) for x in ids} != {7} or len(set(map(tuple, ids))) != len(ids)):
        raise ValueError("inconsistent encoding")
    return ids


def run():
    q.parity()
    starts = checked(experiment.PACK, STARTS)
    teacher = checked(LABELS, TEACHER_SHA)
    if q.digest(q.data.WORK / "ends.json") != q.ENDS or inputs() != json.loads((q.data.WORK / "ends.json").read_text()):
        raise ValueError("changed endgame tokens")
    h, old = q.read("ends")
    states = dict(zip(PIECES, np.split(h, 2), strict=True))
    changes = {}
    for j, kind in enumerate(PIECES):
        target = experiment.ALT[kind]
        changes[target] = experiment.solve(states[kind], old, teacher[kind], 17127+j)
    q.seal(PATCH, {k: v[-1].tolist() for k, v in changes.items()})
    results = {}
    with tables() as tb:
        defend = direct.defender(tb, last_tie=True)
        for kind, weights in changes.items():
            graph = search.graph(kind)
            eligible = conf.population(graph, kind)
            logits = q.bf16(states[kind] @ weights.reshape(-1, 4096).T)
            diff = logits[:, ::2] - logits[:, 1::2]
            values = dict(zip(experiment.ARMS, diff.T, strict=True),
                          constant=np.zeros(len(REPS)), geometry=direct.geometry())
            games, proofs = {}, {}
            for arm, v in conf.policy_set(graph, values).items():
                lines = [direct.play(kind, r["fen"], v, defend) for r in starts[kind]]
                for row, line in zip(starts[kind], lines, strict=True):
                    transcript(row, line)
                games[arm] = lines
                bound = conf.guaranteed(graph, v)
                proofs[arm] = dict(certified=int((bound[eligible] > 0).sum()),
                                   sha=q.screen.sha(bound.tobytes()))
            report = conf.report(games)
            print(kind, report["mates"], report["passed"], flush=True)
            results[kind] = dict(summary=report, n=int(eligible.sum()), proofs=proofs, games=games)
    q.seal(RESULT, dict(domains=results, starts=STARTS, labels=TEACHER_SHA,
                        parent=q.screen.SAMPLER_SHA, trace=q.digest(q.data.WORK / "ends.npz"),
                        patch=q.digest(PATCH), sources={p.name: q.digest(p) for p in map(
                            Path, (__file__, conf.__file__, experiment.__file__, direct.__file__, search.__file__))}))


if __name__ == "__main__":
    run()
