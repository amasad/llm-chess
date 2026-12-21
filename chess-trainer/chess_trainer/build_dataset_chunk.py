"""
build_dataset_chunk -- append a new batch of games to the SFT dataset
======================================================================

Designed for chunked generation: each invocation adds NUM_GAMES more games
(with a unique GEN_SEED) to the existing dataset file, skipping any FEN already
seen.  Run several times with different seeds to accumulate a large, diverse
dataset without needing a single long-running process.

Usage (from workspace root with PYTHONPATH=chess-trainer)::

    # First chunk (seed 0)
    NUM_GAMES=200 MAX_PLIES=55 GEN_SEED=0 python -u -m chess_trainer.build_dataset_chunk

    # Second chunk (seed 1 -- different random openings, same dedup)
    NUM_GAMES=200 MAX_PLIES=55 GEN_SEED=1 python -u -m chess_trainer.build_dataset_chunk

Env vars:
  NUM_GAMES   -- games to play in this chunk (default 200)
  MAX_PLIES   -- max half-moves per game (default 55)
  GEN_SEED    -- RNG seed for this chunk; use different seeds across chunks (default 0)
  DATA_DIR    -- inherited from Config (default chess-trainer/artifacts)
"""

from __future__ import annotations

import json
import os

from chess_trainer.config import Config, CONFIG
from chess_trainer import data_pipeline

_DATASET_PATH = data_pipeline.DEFAULT_DATASET_PATH


def _load_seen_fens(path: str) -> set[str]:
    """Read FENs already written to *path* so we can skip duplicates."""
    if not os.path.exists(path):
        return set()
    seen: set[str] = set()
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line:
                try:
                    seen.add(json.loads(line)["fen"])
                except (json.JSONDecodeError, KeyError):
                    pass
    return seen


def build_chunk(config: Config = CONFIG, seed: int | None = None, out_path: str = _DATASET_PATH) -> int:
    """Generate one chunk and append new examples to *out_path*. Returns new rows added."""
    if seed is None:
        seed = int(os.environ.get("GEN_SEED", "0"))

    seen_fens = _load_seen_fens(out_path)
    print(f"Existing dataset: {len(seen_fens)} unique FENs in {out_path}")

    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    added = 0
    with open(out_path, "a") as f:
        for ex in data_pipeline.generate_examples(config, seed=seed):
            if ex.fen in seen_fens:
                continue  # already in dataset from a previous chunk
            seen_fens.add(ex.fen)
            f.write(ex.to_json() + "\n")
            added += 1
            if added % 200 == 0:
                print(f"  ... +{added} new examples (total unique: {len(seen_fens)})")

    print(f"Chunk done: added {added} new examples. Dataset now has {len(seen_fens)} unique positions.")
    return added


if __name__ == "__main__":
    seed = int(os.environ.get("GEN_SEED", "0"))
    print(f"Building dataset chunk: seed={seed}, num_games={CONFIG.num_games}, max_plies={CONFIG.max_plies}")
    build_chunk(CONFIG, seed=seed)
