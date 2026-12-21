"""
play -- a game against your trained model
=========================================

The payoff. This is a small interactive command-line game: you versus the model
you trained. It is also the most honest test there is -- play a few games and you
will *feel* whether SFT + RL worked.

How it works is deliberately unglamorous: loop forever, print the board, and on
the model's turn ask it (greedily, temperature 0) for a move. If the model ever
produces an illegal move we retry a couple of times and then fall back to a random
legal move with a visible warning -- for *play* we want the game to continue; for
*measurement* (see ``evaluate``) we are stricter and count illegal moves as losses.

Run it::

    python -m chess_trainer.play            # you are White
    python -m chess_trainer.play --black     # you are Black
"""

from __future__ import annotations

import random
import sys

import chess

from chess_trainer.config import CONFIG
from chess_trainer import chess_core
from chess_trainer.evaluate import load_sampling_client, model_move


def _human_move(board: chess.Board) -> chess.Move:
    """Read a legal move from the human, in UCI (e.g. e2e4) or SAN (e.g. Nf3)."""
    while True:
        raw = input("Your move (UCI or SAN, e.g. e2e4): ").strip()
        if raw in ("quit", "exit"):
            raise SystemExit("Goodbye.")
        parsed = chess_core.parse_model_move(raw, board)
        if parsed.legal and parsed.move is not None:
            return parsed.move
        print("  Not a legal move. Try again (or 'quit').")


def _model_move_with_fallback(sampling_client, tokenizer, board: chess.Board) -> chess.Move:
    """Get the model's move, retrying then falling back so play never stalls."""
    for _attempt in range(3):
        parsed = model_move(sampling_client, tokenizer, board, CONFIG)
        if parsed.legal and parsed.move is not None:
            return parsed.move
    fallback = random.choice(list(board.legal_moves))
    print(f"  (model produced no legal move; falling back to {fallback.uci()})")
    return fallback


def main() -> None:
    human_is_white = "--black" not in sys.argv

    sampling_client, _ = load_sampling_client(CONFIG)
    tokenizer = sampling_client.get_tokenizer()

    board = chess.Board()
    print("You are", "White" if human_is_white else "Black")
    print(chess_core.ascii_board(board), "\n")

    while not board.is_game_over():
        human_turn = board.turn == (chess.WHITE if human_is_white else chess.BLACK)
        if human_turn:
            move = _human_move(board)
        else:
            move = _model_move_with_fallback(sampling_client, tokenizer, board)
            print(f"Model plays: {move.uci()}")
        board.push(move)
        print("\n" + chess_core.ascii_board(board), "\n")

    outcome = board.outcome()
    if outcome is None or outcome.winner is None:
        print("Game over: draw.")
    else:
        won = outcome.winner == (chess.WHITE if human_is_white else chess.BLACK)
        print("Game over:", "you win!" if won else "the model wins.")


if __name__ == "__main__":
    main()
