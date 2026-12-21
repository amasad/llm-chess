"""
data_pipeline -- building the supervised dataset
================================================

Before a model can be *refined* with RL, it needs to first stop embarrassing
itself: play legal, sensible moves. The cheapest way to teach that is *imitation*
-- show it thousands of (position -> good move) pairs and have it copy them. This
module manufactures that dataset.

The trick: expert relabeling
----------------------------
We want two things that pull in opposite directions:

* **Diverse positions.** If we always played the single best move, every game
  would be nearly identical and the model would only ever see one narrow slice of
  chess. So we *explore* with a weak, fast, slightly random Stockfish.
* **Strong labels.** But the move we *teach* for each visited position should be
  a genuinely good one. So we *relabel* every position with a stronger Stockfish
  search.

This "explore weakly, label strongly" pattern is a classic and it is exactly what
lets a small dataset punch above its weight. It is also just *distillation*:
we are compressing a bit of Stockfish into the language model.

Output format
-------------
A JSON Lines file (one JSON object per line). Each line is self-contained and
already holds the exact ``prompt``/``completion`` strings the trainer will use,
so ``sft_train`` never needs to know anything about chess::

    {"prompt": "...", "completion": " e2e4\\n", "best_move": "e2e4", "fen": "..."}

Keeping the chess logic here and out of the trainer is a deliberate separation of
concerns: this file understands chess; ``sft_train`` understands optimization.
"""

from __future__ import annotations

import json
import os
import random
from dataclasses import dataclass
from typing import Iterator

import chess

from chess_trainer.config import Config, CONFIG
from chess_trainer import chess_core
from chess_trainer import stockfish_engine as sf


DEFAULT_DATASET_PATH = "chess-trainer/artifacts/sft_dataset.jsonl"


@dataclass
class Example:
    prompt: str
    completion: str
    best_move: str
    fen: str

    def to_json(self) -> str:
        return json.dumps(
            {"prompt": self.prompt, "completion": self.completion, "best_move": self.best_move, "fen": self.fen}
        )


def _explore_move(engine, board: chess.Board, config: Config, rng: random.Random) -> chess.Move:
    """Pick the move we actually *play* while wandering through a game.

    Mostly we let a weak Stockfish choose (so games stay coherent), but with some
    probability we play a random legal move to force the exploration into fresh
    territory (unusual openings, odd middlegames).
    """
    if rng.random() < 0.25:
        return rng.choice(list(board.legal_moves))
    return sf.skill_move(engine, board, skill_level=config.gen_skill, think_time=0.03)


def generate_examples(config: Config = CONFIG, seed: int = 0) -> Iterator[Example]:
    """Yield deduplicated (position -> strong best move) examples.

    We keep one Stockfish process open for the whole run (opening a subprocess per
    move would be painfully slow) and dedupe positions by FEN so the model isn't
    over-trained on the handful of positions every game passes through (the
    opening).
    """
    rng = random.Random(seed)
    seen_fens: set[str] = set()

    with sf.open_engine() as engine:
        for game_idx in range(config.num_games):
            board = chess.Board()
            for _ply in range(config.max_plies):
                if board.is_game_over():
                    break

                fen = board.fen()
                if fen not in seen_fens:
                    seen_fens.add(fen)
                    # STRONG label(s): the teacher's best move for this exact
                    # position -- or, in the diversity variant, every move within a
                    # centipawn margin of it, so the prior spreads over good moves.
                    yield from _labels_for_position(engine, board, fen, config)

                # WEAK/explore move: advances the game to a new position.
                board.push(_explore_move(engine, board, config, rng))


def _labels_for_position(engine, board: chess.Board, fen: str, config: Config) -> Iterator[Example]:
    """Yield the training example(s) for one visited position.

    Default: a single row with Stockfish's best move (a sharply-peaked prior).
    Diversity variant (``config.sft_diversity_margin_cp > 0``): one row per move
    within that margin of the best (a broader, higher-entropy prior). Each row is a
    self-contained (prompt -> good move) pair, so the SFT trainer needs no changes.
    """
    if config.sft_diversity_margin_cp > 0:
        moves = sf.good_moves_within(
            engine,
            board,
            margin_cp=config.sft_diversity_margin_cp,
            depth=config.teacher_depth,
            max_moves=config.sft_diversity_max_labels,
        )
    else:
        moves = [sf.best_move(engine, board, depth=config.teacher_depth)]

    for move in moves:
        yield Example(
            prompt=chess_core.render_prompt(board),
            completion=chess_core.render_completion(move),
            best_move=move.uci(),
            fen=fen,
        )


def build_dataset(config: Config = CONFIG, out_path: str = DEFAULT_DATASET_PATH, seed: int = 0) -> int:
    """Generate the dataset and write it to ``out_path``. Returns the row count."""
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    count = 0
    with open(out_path, "w") as f:
        for ex in generate_examples(config, seed=seed):
            f.write(ex.to_json() + "\n")
            count += 1
            if count % 100 == 0:
                print(f"  ... {count} examples")
    print(f"Wrote {count} examples to {out_path}")
    return count


def load_dataset(path: str = DEFAULT_DATASET_PATH) -> list[dict]:
    """Read a JSONL dataset back into a list of dicts (used by ``sft_train``)."""
    rows: list[dict] = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


# --- Optional: learn from human games instead of self-play -------------------
def examples_from_pgn(pgn_path: str, max_games: int | None = None) -> Iterator[Example]:
    """Alternative source: label each position with the move a human actually
    played, read from a standard ``.pgn`` file. Cheaper (no engine) and a nice
    contrast to the distillation approach -- the model learns *human* style
    rather than *engine* style. Requires a PGN file you supply."""
    import chess.pgn

    with open(pgn_path) as f:
        game_count = 0
        while True:
            game = chess.pgn.read_game(f)
            if game is None or (max_games is not None and game_count >= max_games):
                break
            game_count += 1
            board = game.board()
            for move in game.mainline_moves():
                yield Example(
                    prompt=chess_core.render_prompt(board),
                    completion=chess_core.render_completion(move),
                    best_move=move.uci(),
                    fen=board.fen(),
                )
                board.push(move)


if __name__ == "__main__":
    # Build and save the dataset. Override size for a fast smoke test:
    #   NUM_GAMES=2 MAX_PLIES=8 python -m chess_trainer.data_pipeline
    cfg = CONFIG
    print(f"Generating up to {cfg.num_games} games x {cfg.max_plies} plies ...")
    count = build_dataset(cfg)
    # Also print a few examples so the run is informative.
    rows = load_dataset()
    for i, row in enumerate(rows[:3]):
        print(f"\nEXAMPLE {i}")
        print(row["prompt"])
        print("completion:", repr(row["completion"]))
    print(f"\nTotal unique positions saved: {count}")
