"""
build_diversity_pair -- a controlled SFT dataset pair for the diversity experiment
=================================================================================

Task #28 asks whether teaching a *broader* SFT prior (every move within a
centipawn margin of Stockfish's best, the ``sft_diversity_margin_cp`` variant)
reduces the wing-pawn mode collapse RL falls into.

The clean way to answer that is to change **exactly one variable** -- the number
of labels per position -- and hold the *positions themselves* fixed. Game
generation is not reproducible across runs (the explore engine uses wall-clock
``think_time``), so we cannot just build two datasets with the same seed. Instead
we build the **diversity** dataset once (multiple best-first rows per FEN) and
*derive* the **single-best** dataset from it by keeping only the first row of
each FEN. Both datasets then cover byte-for-byte the same positions; they differ
only in how many good moves each position teaches.

Usage (from the workspace root, PYTHONPATH=chess-trainer)::

    SFT_DIVERSITY_MARGIN_CP=40 SFT_DIVERSITY_MAX_LABELS=3 \
    NUM_GAMES=80 MAX_PLIES=40 \
    python -m chess_trainer.experiments.build_diversity_pair
"""

from __future__ import annotations

import json
import os

from chess_trainer.config import CONFIG
from chess_trainer import data_pipeline as dp


DIV_PATH = os.environ.get(
    "DIV_DATASET_PATH", "chess-trainer/artifacts/dexp_div_dataset.jsonl"
)
SINGLE_PATH = os.environ.get(
    "SINGLE_DATASET_PATH", "chess-trainer/artifacts/dexp_single_dataset.jsonl"
)


def derive_single_best(div_path: str, single_path: str) -> int:
    """Write a single-best-move dataset by keeping the first row per FEN.

    ``good_moves_within`` returns moves best-first, and ``generate_examples``
    yields a position's rows contiguously, so the first row seen for a FEN is
    Stockfish's single best move -- exactly the default single-label behaviour.
    """
    seen: set[str] = set()
    kept = 0
    with open(div_path) as fin, open(single_path, "w") as fout:
        for line in fin:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            fen = row["fen"]
            if fen in seen:
                continue
            seen.add(fen)
            fout.write(json.dumps(row) + "\n")
            kept += 1
    return kept


def main() -> None:
    if CONFIG.sft_diversity_margin_cp <= 0:
        raise SystemExit(
            "Set SFT_DIVERSITY_MARGIN_CP > 0 (e.g. 40) so the diversity dataset "
            "actually teaches multiple good moves per position."
        )
    print(CONFIG.summary())
    print(f"\nBuilding diversity dataset -> {DIV_PATH}")
    div_rows = dp.build_dataset(CONFIG, out_path=DIV_PATH, seed=int(os.environ.get("GEN_SEED", "0")))
    print(f"\nDeriving single-best dataset -> {SINGLE_PATH}")
    single_rows = derive_single_best(DIV_PATH, SINGLE_PATH)

    multiplier = div_rows / single_rows if single_rows else float("nan")
    print(
        f"\nPair built:\n"
        f"  unique positions (single-best rows): {single_rows}\n"
        f"  diversity rows (<= {CONFIG.sft_diversity_max_labels}/pos, "
        f"margin {CONFIG.sft_diversity_margin_cp}cp): {div_rows}\n"
        f"  labels-per-position multiplier: {multiplier:.2f}x"
    )


if __name__ == "__main__":
    main()
