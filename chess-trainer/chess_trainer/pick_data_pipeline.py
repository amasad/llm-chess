"""
pick_data_pipeline -- format-teaching corpus for the harness-enumerated pick lane
=================================================================================

The pick format (see the pick section of :mod:`chess_core`) is a different
engine design: the harness enumerates the legal moves into the prompt and the
model only picks one. The best terse 10M checkpoint has never seen that prompt
shape, so before RL can spend its reward budget on strength we run a *small*
warm-up SFT whose only job is to teach the format -- the chess strength lives
in the warm-start weights, not in this corpus.

We therefore reuse the exact same Stockfish-labeled public positions the 10M
run trained on (:mod:`public_data_pipeline` -- Lichess evaluations, min depth
20, served from the object-storage-backed local cache, so no re-streaming) and
simply re-render each (FEN, best move) pair in the pick format:

    prompt      -- pick instruction + FEN + side + the sorted-UCI legal list
    completion  -- " <move>{best}</move>"

Rows keep the ``data_pipeline.Example`` schema, so ``sft_train`` consumes the
output unchanged via ``SFT_DATASET_PATH``.

Realistic counters flow through by default (task #183): the upstream generator
yields FENs with plausible halfmove/fullmove counters (instead of the corpus'
normalised "0 1"), and :func:`pick_example` re-renders from that FEN verbatim,
so pick rows inherit realistic counters too. Set
``PUBLIC_REALISTIC_COUNTERS=0`` to opt out (see public_data_pipeline).

Standalone::

    PICK_SFT_ROWS=40000 PYTHONPATH=chess-trainer \\
      python -u -m chess_trainer.pick_data_pipeline
"""

from __future__ import annotations

import os

import chess

from chess_trainer import chess_core
from chess_trainer import public_data_pipeline
from chess_trainer.config import CONFIG, Config
from chess_trainer.data_pipeline import Example

DEFAULT_PICK_DATASET_PATH = "chess-trainer/artifacts/pick_sft_dataset.jsonl"


def pick_example(fen: str, best_uci: str) -> Example | None:
    """Re-render one labeled position in the pick format.

    Returns ``None`` (row skipped) if the FEN doesn't parse, the position has
    no legal moves, or the label itself isn't on the legal list -- a corpus
    teaching "pick from the list" must never contain an off-list target.
    """
    try:
        board = chess.Board(fen)
    except ValueError:
        return None
    legal = chess_core.legal_moves_sorted(board)
    if not legal or best_uci not in legal:
        return None
    return Example(
        prompt=chess_core.render_pick_prompt(board),
        completion=chess_core.render_pick_completion(best_uci),
        best_move=best_uci,
        fen=board.fen(),
    )


def build(
    out_path: str = DEFAULT_PICK_DATASET_PATH,
    *,
    max_positions: int | None = None,
    config: Config = CONFIG,
) -> int:
    """Write ``max_positions`` pick-format rows (default ``config.pick_sft_rows``)
    re-rendered from the public labeled positions. Returns rows written."""
    target = max_positions if max_positions is not None else config.pick_sft_rows
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    print(f"Building pick-format corpus -> {out_path} (target {target} rows)")
    count = 0
    skipped = 0
    with open(out_path, "w") as f:
        # Ask for a little headroom: a few source rows re-render to None.
        for ex in public_data_pipeline.generate_examples(
            max_positions=int(target * 1.02) + 100
        ):
            row = pick_example(ex.fen, ex.best_move)
            if row is None:
                skipped += 1
                continue
            f.write(row.to_json() + "\n")
            count += 1
            if count >= target:
                break
    print(f"Wrote {count} pick rows to {out_path} (skipped {skipped})")
    if count == 0:
        raise SystemExit("pick corpus came out empty -- refusing to continue")
    return count


if __name__ == "__main__":
    build()
