"""Fill in held-out verdicts whose baseline landed after the candidate did.

Two ladders run in parallel on separate workflow lanes, so a candidate can
finish before the baseline it is compared with. The loop then records
``baseline missing`` instead of a verdict. This step runs as an ordinary
queued experiment after the baseline. It rescans ``experiments/results/``
and computes every missing verdict with the frozen ``ladder_gain`` rule, so
the comparison still needs no manual step.
"""
from __future__ import annotations

import json

from chess_trainer.experiment_loop import RESULTS, WORKSPACE, _write
from chess_trainer.ladder_gain import gain


def backfill() -> list[str]:
    filled = []
    for path in sorted(RESULTS.glob("*.json")):
        doc = json.loads(path.read_text())
        pending = doc.get("gain_vs_baseline")
        if not (isinstance(pending, str) and pending.startswith("baseline missing")):
            continue
        base = WORKSPACE / pending.split(": ", 1)[1]
        if base.exists() and doc.get("result"):
            doc["gain_vs_baseline"] = gain(doc["result"], json.loads(base.read_text()))
            doc["baseline"] = str(base.relative_to(WORKSPACE))
            _write(path, doc)
            filled.append(doc["name"])
            print(f"[backfill] {doc['name']}: {json.dumps(doc['gain_vs_baseline'])}", flush=True)
    return filled


if __name__ == "__main__":
    print(f"[backfill] filled {backfill()}", flush=True)
