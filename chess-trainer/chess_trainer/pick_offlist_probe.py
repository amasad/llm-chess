"""
pick_offlist_probe -- why does the model ever ignore the list it was handed?
============================================================================

The pick lane (see docs/research/PICK_RL_RESULT.md) hands the model every
legal move in the prompt, yet ~3% of picks are still off-list. This probe
plays pick-benchmark games and, for every off-list pick, records the full
evidence needed to distinguish the two candidate causes:

* **corpus coverage** -- benchmark games drift into positions unlike the
  Lichess-eval midgame corpus the warm-up SFT saw (long games, sparse boards,
  huge or tiny legal lists), and the format skill degrades there; vs
* **decoding** -- the picks are "near-miss" moves (real squares, plausible
  piece motion, sometimes pseudo-legal-but-leaves-king-in-check) that the
  greedy decoder commits to token by token with no way to check the list.

Per event we record: FEN, ply, legal-list size, the raw completion text and
token logprobs, and a classification of the off-list UCI (pseudo-legal /
uses a real from-square with the right piece / from-square empty / target of
another legal move / etc.). Events append to a JSONL so short shell-friendly
chunks accumulate into one evidence file.

Standalone (chunked -- run several times with different seeds)::

    CKPT_PREFIX=pick_ PICK_FORMAT=1 PROBE_GAMES=8 PROBE_SEED=0 \\
      PYTHONPATH=chess-trainer python -u -m chess_trainer.pick_offlist_probe
"""

from __future__ import annotations

import json
import os

import chess

from chess_trainer import chess_core
from chess_trainer import pick_benchmark
from chess_trainer import stockfish_engine as sf
from chess_trainer.config import CONFIG

EVENTS_PATH = "chess-trainer/artifacts/pick_offlist_events.jsonl"


def classify_off_list(fen: str, raw: str) -> dict:
    """Explain HOW an off-list UCI relates to the actual position."""
    board = chess.Board(fen)
    info: dict = {"raw": raw}
    try:
        move = chess.Move.from_uci(raw.strip().rstrip(".,;:!").lower())
    except ValueError:
        info["kind"] = "malformed"
        return info
    legal = set(chess_core.legal_moves_sorted(board))
    info["uci"] = move.uci()
    if move.uci() in legal:
        info["kind"] = "actually_legal"  # shouldn't happen; parser bug if it does
        return info
    piece = board.piece_at(move.from_square)
    info["from_piece"] = piece.symbol() if piece else None
    info["own_piece"] = bool(piece and piece.color == board.turn)
    info["pseudo_legal"] = move in board.pseudo_legal_moves
    # Does the move share a from- or to-square with some legal move?
    info["from_sq_has_legal"] = any(
        m.from_square == move.from_square for m in board.legal_moves
    )
    info["to_sq_has_legal"] = any(
        m.to_square == move.to_square for m in board.legal_moves
    )
    if info["pseudo_legal"]:
        info["kind"] = "pseudo_legal_leaves_check"
    elif piece is None:
        info["kind"] = "empty_from_square"
    elif not info["own_piece"]:
        info["kind"] = "opponent_piece"
    else:
        info["kind"] = "own_piece_bad_motion"
    return info


def main() -> None:
    from chess_trainer import checkpoints
    from chess_trainer.evaluate import load_sampling_client

    games = int(os.environ.get("PROBE_GAMES", "8"))
    seed = int(os.environ.get("PROBE_SEED", "0"))
    sampling_client, _service = load_sampling_client(CONFIG, prefer=checkpoints.RL_SAMPLER)
    tokenizer = sampling_client.get_tokenizer()

    events: list[dict] = []

    def on_off_list(g, fen_before, sample, parsed):
        board = chess.Board(fen_before)
        events.append(
            {
                "seed": seed,
                "fen": fen_before,
                "ply": g.plies,
                "legal_count": board.legal_moves.count(),
                "piece_count": len(board.piece_map()),
                "fullmove": board.fullmove_number,
                "text": sample.text,
                "logprobs": sample.logprobs,
                "well_formed": parsed.well_formed,
                "format_ok": parsed.format_ok,
                **classify_off_list(fen_before, parsed.raw),
            }
        )

    with sf.open_engine() as engine:
        played = pick_benchmark.play_pick_games(
            sampling_client,
            tokenizer,
            engine,
            CONFIG,
            games,
            skill_level=0,
            seed=seed,
            on_off_list=on_off_list,
        )

    total = sum(len(g.model_moves) for g in played)
    off = sum(1 for g in played for (_f, _u, o) in g.model_moves if o)
    os.makedirs(os.path.dirname(EVENTS_PATH), exist_ok=True)
    with open(EVENTS_PATH, "a") as f:
        for e in events:
            f.write(json.dumps(e) + "\n")
    print(
        f"PROBE_RESULT seed={seed} games={games} model_moves={total} "
        f"off_list={off} rate={off / total:.3%}" if total else "no moves?"
    )
    print(f"appended {len(events)} events -> {EVENTS_PATH}")


if __name__ == "__main__":
    main()
