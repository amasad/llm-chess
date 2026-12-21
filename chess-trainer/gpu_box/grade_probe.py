"""Grade on-box probe generations with the SAME parse as rawlit_run's probe.

Workspace side:
  PYTHONPATH=chess-trainer python chess-trainer/gpu_box/grade_probe.py \
      probe_prompts.jsonl generations.jsonl

Prints {"positions", "legal_rate", "format_rate"} -- directly comparable to
#522's stage characterization (base terse legal 0.0 -> rawstage 0.345).
"""
from __future__ import annotations

import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import chess  # noqa: E402

from chess_trainer import chess_core  # noqa: E402


def main() -> None:
    prompts = {r["id"]: r for r in map(json.loads, open(sys.argv[1]))}
    gens = {r["id"]: r for r in map(json.loads, open(sys.argv[2]))}
    missing = set(prompts) - set(gens)
    if missing:
        raise SystemExit(f"{len(missing)} probe ids missing generations")
    legal = fmt = 0
    for i, p in prompts.items():
        board = chess.Board(p["fen"])
        parsed = chess_core.parse_move(gens[i]["text"], board, cot=False)
        fmt += bool(parsed.format_ok)
        legal += bool(parsed.legal and parsed.move is not None)
    n = len(prompts)
    print(json.dumps({"positions": n, "legal_rate": round(legal / n, 4),
                      "format_rate": round(fmt / n, 4)}))


if __name__ == "__main__":
    main()
