"""
chess_modeling_eval -- the held-out state-tracking diagnostic (task #492)
=========================================================================

Scores a checkpoint on ``chess_modeling_holdout_v1`` (built by
``chess_modeling_pipeline``, FEN-disjoint from the training slice by
construction). The ChessGPT paper reports baseline LLMs below 10% on
whole-board state tracking; this diagnostic establishes whether *our* shipped
engine has that weakness, and later whether the modeling-data arm fixed it.

The diagnostic is an INSTRUMENT, not a verdict axis: the A/B verdict is read
off match score + completion rate (the only metrics proven to predict Elo).
This tells us whether the *mechanism* (state tracking) moved.

Metrics per task type, all at temperature 0:
  * exact       -- normalized exact match of the whole completion
  * set_f1      -- for the four legal-move tasks, F1 between predicted and
                   true move sets (order-insensitive; exact is order-sensitive
                   and therefore stricter than the competence we care about)
Aggregates:
  * state_tracking_exact -- mean exact over pgn2fen/ucilist2fen/nextfen_*/board_draw
  * legal_set_f1         -- mean set F1 over the legal-move tasks
  * conversion_exact     -- mean exact over uci2san/san2uci

Run::

    PYTHONPATH=chess-trainer python -m chess_trainer.chess_modeling_eval \
        [sampler_path] [--label NAME] [--limit N]

With no sampler_path it scores the registry default (the shipped engine).
Results append to ``artifacts/chess_modeling/diag_results.jsonl`` and print.
"""

from __future__ import annotations

import json
import os
import re
import sys
import time

from tinker import types

from chess_trainer import checkpoints
from chess_trainer.chess_modeling_pipeline import (
    HOLDOUT_PATH, STATE_TRACKING, LEGAL_SET, CONVERSION, ensure_slices)
from chess_trainer.tinker_io import (
    ResilientSamplingClient, batch_sample_moves, get_tokenizer)

RESULTS_PATH = "chess-trainer/artifacts/chess_modeling/diag_results.jsonl"

# Completion budgets: FEN ~30 tokens, legal lists up to ~250, board ~150.
MAX_TOKENS = 320
BATCH = int(os.environ.get("CHESS_MODELING_EVAL_BATCH", "64"))


def _norm(s: str) -> str:
    return re.sub(r"\s+", " ", s.strip())


def _tokset(s: str) -> set[str]:
    return set(_norm(s).split())


def score_sampler(sampler_path: str, label: str,
                  limit: int = 0) -> dict:
    ensure_slices()
    rows = []
    with open(HOLDOUT_PATH) as f:
        for ln in f:
            if ln.strip():
                rows.append(json.loads(ln))
    if limit:
        rows = rows[:limit]

    client = ResilientSamplingClient(model_path=sampler_path)

    class _TokProxy:  # get_tokenizer wants a training client; mimic base_model
        pass

    from chess_trainer.config import CONFIG
    import transformers  # noqa: F401
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(CONFIG.model_name)

    params = types.SamplingParams(max_tokens=MAX_TOKENS, temperature=0.0,
                                  stop=["\n\n"])
    per: dict[str, dict] = {}
    t0 = time.time()
    for i in range(0, len(rows), BATCH):
        chunk = rows[i:i + BATCH]
        outs = batch_sample_moves(client, tokenizer,
                                  [r["prompt"] for r in chunk], 1, params)
        for r, samples in zip(chunk, outs):
            pred = samples[0].text
            task = r["task"]
            gold = r["completion"]
            d = per.setdefault(task, {"n": 0, "exact": 0, "f1": 0.0})
            d["n"] += 1
            # board_draw completions are multi-line; compare up to gold length.
            if task == "board_draw":
                ok = _norm(pred).startswith(_norm(gold))
            else:
                ok = _norm(pred.split("\n")[0]) == _norm(gold)
            d["exact"] += int(ok)
            if task in LEGAL_SET:
                p, g = _tokset(pred.split("\n")[0]), _tokset(gold)
                inter = len(p & g)
                prec = inter / len(p) if p else 0.0
                rec = inter / len(g) if g else 0.0
                d["f1"] += (2 * prec * rec / (prec + rec)) if prec + rec else 0.0
        print(f"[diag] {min(i + BATCH, len(rows))}/{len(rows)} "
              f"({time.time() - t0:.0f}s)", flush=True)

    def _mean(tasks, field):
        vals = [per[t][field] / per[t]["n"] for t in tasks if t in per]
        return round(sum(vals) / len(vals), 4) if vals else None

    report = {
        "label": label,
        "sampler_path": sampler_path,
        "rows": len(rows),
        "per_task": {t: {"n": d["n"],
                         "exact": round(d["exact"] / d["n"], 4),
                         **({"set_f1": round(d["f1"] / d["n"], 4)}
                            if t in LEGAL_SET else {})}
                     for t, d in sorted(per.items())},
        "state_tracking_exact": _mean(STATE_TRACKING, "exact"),
        "legal_set_f1": _mean(LEGAL_SET, "f1"),
        "conversion_exact": _mean(CONVERSION, "exact"),
        "ts": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    os.makedirs(os.path.dirname(RESULTS_PATH), exist_ok=True)
    with open(RESULTS_PATH, "a") as f:
        f.write(json.dumps(report, allow_nan=False) + "\n")
    return report


def main() -> None:
    args = [a for a in sys.argv[1:]]
    label = "default"
    limit = 0
    sampler = None
    it = iter(args)
    for a in it:
        if a == "--label":
            label = next(it)
        elif a == "--limit":
            limit = int(next(it))
        else:
            sampler = a
    if sampler is None:
        entry = checkpoints.get_default_checkpoint()
        sampler = entry.get("sampler_path") if entry else None
        if not sampler:
            raise SystemExit("no registry default sampler_path")
    report = score_sampler(sampler, label, limit)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
