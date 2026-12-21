"""
bench_forensics -- explain archived bench games after the run (task #380)
-------------------------------------------------------------------------

The 50-game draw-guard bench (task #373) finished W29/D14/L7 but the 14 draws
could not be classified -- ``wide_bench`` used to delete its per-game cache on
success. Finished benches now archive those records as
``<cache>.games.archive.jsonl`` next to the run's other artifacts, and this
read-only script replays them with python-chess to answer "why did these
games draw (or end the way they did)?".

For every record that carries a ``moves`` list it reports:

* the **draw mechanism**: checkmate/forfeit for decisive games; stalemate,
  insufficient material, fivefold repetition, 75-move rule, a *claimable*
  threefold/50-move draw, or the bench's max-plies cap for draws;
* the **final material balance** from the model's point of view (pawn units),
  so "drew while winning" is visible per game;
* the **conversion tally** (task #386): how many games reached a winning
  material edge and how many of those were won, how often a mate in one was
  available and taken, stalemates delivered while ahead, and how long the
  model kept playing after going up nine pawns -- the one-ply, engine-free
  half of the Lichess conversion audit, so bench arms can be compared on
  *finishing* and not only on move quality.

Records written before task #380 have no move list and are tallied as
``unreplayable`` -- the script never guesses.

Usage (read-only; never modifies the archive)::

    PYTHONPATH=chess-trainer python -m chess_trainer.bench_forensics \
        chess-trainer/artifacts/runs/<bench>.greedy.json.games.archive.jsonl
"""

from __future__ import annotations

import json
import sys
from collections import Counter

import chess

# Standard material values in pawn units (king excluded).
_PIECE_VALUES = {
    chess.PAWN: 1,
    chess.KNIGHT: 3,
    chess.BISHOP: 3,
    chess.ROOK: 5,
    chess.QUEEN: 9,
}


def material_balance(board: chess.Board, from_white: bool) -> int:
    """Material balance in pawn units from ``from_white``'s point of view."""
    total = 0
    for piece_type, value in _PIECE_VALUES.items():
        total += value * (
            len(board.pieces(piece_type, chess.WHITE))
            - len(board.pieces(piece_type, chess.BLACK))
        )
    return total if from_white else -total


def replay(moves: list[str]) -> chess.Board:
    """Replay a UCI move list onto a fresh board (raises on an illegal move --
    an archived record is a claim that these moves were played legally)."""
    board = chess.Board()
    for uci in moves:
        board.push_uci(uci)
    return board


def classify_end(board: chess.Board, result: str) -> str:
    """Name the mechanism that ended a replayed game.

    For draws the precedence mirrors how the bench actually ended games:
    automatic terminations first (stalemate, insufficient material, fivefold,
    75-move), then claimable draws (the Stockfish opponent wrapper claims
    threefold/50-move immediately), else the bench's max-plies cap."""
    if result == "illegal":
        return "forfeit (illegal move)"
    if board.is_checkmate():
        return "checkmate"
    if board.is_stalemate():
        return "stalemate"
    if board.is_insufficient_material():
        return "insufficient material"
    if board.is_fivefold_repetition():
        return "fivefold repetition"
    if board.is_seventyfive_moves():
        return "75-move rule"
    if board.can_claim_threefold_repetition():
        return "threefold repetition (claimed)"
    if board.can_claim_fifty_moves():
        return "50-move rule (claimed)"
    if result == "draw":
        return "max-plies cap"
    return "unknown"


def game_conversion(moves: list[str], model_is_white: bool) -> dict:
    """Replay ONE game and report how well the model finished it.

    The shared primitive behind both conversion readouts: the archive
    forensics below and the live bench's own conversion counters (task #387,
    :meth:`completion_benchmark.CompletionReport.add_outcome_conversion`).
    Engine-free by design -- material (pawn units, model POV) stands in for
    the Lichess audit's centipawn evaluation, so any bench can afford it:
    ``winning`` = ahead by >= 3, ``crushing`` = >= 9.

    Returns, for this one game::

        ever_winning            reached a winning material edge on a ply it
                                was to move (so it had a chance to convert)
        ever_crushing           ... a crushing edge
        mate_in_one_offered     plies where a mate in one was available
        mate_in_one_played      ... of those, plies where it played a mate
        final_material          material balance at the end (model POV)
        stalemate_while_ahead   ended in stalemate while >= +3 up
        moves_after_crushing    model moves played after first going >= +9
                                (None when it never got there)
    """
    model_colour = chess.WHITE if model_is_white else chess.BLACK
    board = chess.Board()
    ever_winning = False
    mate_offered = mate_played = 0
    model_moves_after_crushing = None
    for uci in moves:
        move = chess.Move.from_uci(uci)
        if board.turn == model_colour:
            mat = material_balance(board, model_is_white)
            if mat >= 3:
                ever_winning = True
            if mat >= 9 and model_moves_after_crushing is None:
                model_moves_after_crushing = 0
            elif model_moves_after_crushing is not None:
                model_moves_after_crushing += 1
            # Mate delivery: did the model have a mate in one, and take it?
            offered = False
            for cand in board.legal_moves:
                board.push(cand)
                mates = board.is_checkmate()
                board.pop()
                if mates:
                    offered = True
                    break
            if offered:
                mate_offered += 1
                board.push(move)
                if board.is_checkmate():
                    mate_played += 1
                board.pop()
        board.push(move)
    final_mat = material_balance(board, model_is_white)
    return {
        "ever_winning": ever_winning,
        "ever_crushing": model_moves_after_crushing is not None,
        "mate_in_one_offered": mate_offered,
        "mate_in_one_played": mate_played,
        "final_material": final_mat,
        "stalemate_while_ahead": bool(board.is_stalemate() and final_mat >= 3),
        "moves_after_crushing": model_moves_after_crushing,
    }


def conversion_stats(recs: list[dict]) -> dict:
    """Tally how well the model *finished* the games it was winning.

    The one-ply half of the Lichess conversion audit (task #386), computed
    with python-chess alone -- no engine calls, so it runs on any archive in
    seconds. Material (pawn units, model POV) stands in for the audit's
    centipawn evaluation: ``winning`` = ahead by >= 3, ``crushing`` = >= 9.

    Returns per-game counts plus the two headline rates the guards target:

    * ``conversion_rate`` -- of the games that ever reached a winning
      material edge, the share actually won;
    * ``mate_in_one_rate`` -- of the plies where the model had mate in one
      available, the share where it played a mating move.
    """
    reached = won = drawn = lost = 0
    mate_offered = mate_played = 0
    stalemates_while_ahead = 0
    draws_while_winning = 0
    moves_after_crushing: list[int] = []
    replayed = 0
    for i, rec in enumerate(recs):
        moves = rec.get("moves")
        if not moves:
            continue
        replayed += 1
        model_is_white = rec.get("model_is_white")
        if model_is_white is None:
            model_is_white = int(rec.get("game_index", i)) % 2 == 0
        conv = game_conversion(moves, model_is_white)
        result = rec.get("result", "?")
        mate_offered += conv["mate_in_one_offered"]
        mate_played += conv["mate_in_one_played"]
        if conv["stalemate_while_ahead"]:
            stalemates_while_ahead += 1
        if conv["ever_winning"]:
            reached += 1
            if result == "win":
                won += 1
            elif result == "draw":
                drawn += 1
                draws_while_winning += 1
            else:
                lost += 1
        if conv["moves_after_crushing"] is not None:
            moves_after_crushing.append(conv["moves_after_crushing"])
    median_after_crushing = None
    if moves_after_crushing:
        ordered = sorted(moves_after_crushing)
        median_after_crushing = ordered[len(ordered) // 2]
    return {
        "replayed_games": replayed,
        "reached_winning": reached,
        "won_from_winning": won,
        "drew_from_winning": drawn,
        "lost_from_winning": lost,
        "conversion_rate": round(won / reached, 4) if reached else None,
        "mate_in_one_offered": mate_offered,
        "mate_in_one_played": mate_played,
        "mate_in_one_rate": (round(mate_played / mate_offered, 4)
                             if mate_offered else None),
        "stalemates_while_ahead": stalemates_while_ahead,
        "draws_while_winning": draws_while_winning,
        "median_model_moves_after_crushing": median_after_crushing,
    }


def load_records(path: str) -> tuple[str, list[dict]]:
    """(checkpoint name from the header, game records) of a games JSONL."""
    with open(path) as f:
        lines = [ln for ln in f.read().splitlines() if ln.strip()]
    if not lines:
        return "", []
    header = json.loads(lines[0])
    recs = []
    for ln in lines[1:]:
        try:
            rec = json.loads(ln)
        except ValueError:
            break  # torn trailing line (same tolerance as the resume loader)
        if isinstance(rec, dict):
            recs.append(rec)
    return str(header.get("ckpt", "")), recs


def analyze(path: str) -> None:
    ckpt, recs = load_records(path)
    print(f"\n== Bench forensics: {path} ==")
    print(f"  checkpoint : {ckpt or '(no header)'}")
    print(f"  games      : {len(recs)}")
    mechanisms: Counter[str] = Counter()
    unreplayable = 0
    draw_rows = []
    for i, rec in enumerate(recs):
        moves = rec.get("moves")
        if not moves:
            unreplayable += 1
            continue
        board = replay(moves)
        # Colour: stored explicitly for new records; the bench convention
        # (game i is white iff i is even) is only a fallback for hand-built
        # files that carry moves but no flag.
        model_is_white = rec.get("model_is_white")
        if model_is_white is None:
            model_is_white = i % 2 == 0
        result = rec.get("result", "?")
        mech = classify_end(board, result)
        mechanisms[f"{result}: {mech}"] += 1
        if result == "draw":
            mat = material_balance(board, model_is_white)
            draw_rows.append((i, mech, mat, len(moves)))
    if unreplayable:
        print(f"  unreplayable: {unreplayable} record(s) predate move logging "
              "(archived before task #380)")
    print("  endings:")
    for name, n in mechanisms.most_common():
        print(f"    {n:3d}  {name}")
    if draw_rows:
        print("  draws in detail (material = model's POV, pawn units at the end):")
        for i, mech, mat, plies in draw_rows:
            state = ("model winning" if mat >= 4
                     else "model behind" if mat <= -4 else "balanced")
            print(f"    game {i + 1:3d}: {mech:32s} material {mat:+3d} "
                  f"({state}), {plies} plies")
    conv = conversion_stats(recs)
    if conv["replayed_games"]:
        print("  conversion (material proxy: winning >= +3, crushing >= +9):")
        print(f"    reached winning : {conv['reached_winning']} game(s) -> "
              f"W{conv['won_from_winning']}/D{conv['drew_from_winning']}/"
              f"L{conv['lost_from_winning']}"
              + (f"  conversion {conv['conversion_rate']:.0%}"
                 if conv["conversion_rate"] is not None else ""))
        print(f"    mate in one     : offered {conv['mate_in_one_offered']} ply(s), "
              f"played {conv['mate_in_one_played']}"
              + (f" ({conv['mate_in_one_rate']:.0%})"
                 if conv["mate_in_one_rate"] is not None else ""))
        print(f"    stalemates while ahead: {conv['stalemates_while_ahead']}   "
              f"draws while winning: {conv['draws_while_winning']}   "
              f"median model moves after +9: "
              f"{conv['median_model_moves_after_crushing']}")


def main() -> None:
    paths = sys.argv[1:]
    if not paths:
        raise SystemExit(
            "usage: python -m chess_trainer.bench_forensics "
            "<...games.archive.jsonl> [more files]")
    for path in paths:
        analyze(path)


if __name__ == "__main__":
    main()
