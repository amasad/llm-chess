"""Export the #522-style terse probe as a prompts jsonl for on-box generation.

Workspace side:  PYTHONPATH=chess-trainer python chess-trainer/gpu_box/make_probe.py out.jsonl
Rows: {"id": i, "fen": ..., "prompt": ...} -- first 200 frozen-pack FENs,
terse prompt via chess_core.render_prompt (identical semantics to
rawlit_run._terse_probe). Generations come back for grade_probe.py.
"""
from __future__ import annotations

import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import chess  # noqa: E402

from chess_trainer import chess_core, frozen_eval  # noqa: E402

PROBE_POSITIONS = 200


def main() -> None:
    out = sys.argv[1]
    pack = frozen_eval.load_pack(frozen_eval.build_pack())[:PROBE_POSITIONS]
    with open(out, "w") as f:
        for i, r in enumerate(pack):
            b = chess.Board(r["fen"])
            f.write(json.dumps({"id": i, "fen": r["fen"],
                                "prompt": chess_core.render_prompt(
                                    b, cot=False)}) + "\n")
    print(f"wrote {len(pack)} probe prompts -> {out}")


if __name__ == "__main__":
    main()
