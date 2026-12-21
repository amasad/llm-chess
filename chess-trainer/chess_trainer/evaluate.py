"""
evaluate -- how strong did it get?
----------------------------------

A training run is only meaningful if we can measure the result. This module
answers three questions, from cheapest to most game-like:

1. **Does it play legal moves, and how good are they?** We sample the model's move
   on many positions and measure the *legality rate* plus the average *centipawn
   loss* versus Stockfish's best move. This is fast and catches the big failure
   mode of chat LLMs (illegal moves) directly.

2. **Where does it sit on the Stockfish ladder?** We play full games against
   Stockfish at several ``Skill Level`` rungs. This gives a stable, reproducible
   strength estimate that doesn't depend on our hardware.

3. **Does it beat a general chat LLM?** This is the headline goal. Because chat
   LLMs are famously weak at chess (illegal moves, losing track of the board),
   this is a realistic bar. The opponent is *pluggable*: wire in any callable
   that maps a board to a move. An OpenAI-compatible opponent is included but only
   runs if you configure it (so evaluation never silently depends on an external
   service).

Run it (uses the RL checkpoint if present, else SFT, else the base model)::

    python -m chess_trainer.evaluate
"""

from __future__ import annotations

import math
import os
import random
import sys
from collections import Counter
from dataclasses import dataclass, field
from typing import Callable, Optional

import chess

from chess_trainer.config import Config, CONFIG
from chess_trainer import checkpoints, chess_core, run_status
from chess_trainer import stockfish_engine as sf
from chess_trainer.provider_io import (
    make_sampling_params,
    sample_moves,
    batch_sample_moves,
)


# An "opponent" is any function that, given a board, returns a legal move.
Opponent = Callable[[chess.Board], chess.Move]


# --- the shipped always-score policy switch --------------------------------
# ARGMAX_EVERY_MOVE_VERDICT.md: echo-scoring every legal move on EVERY ply and
# playing the sequence-logprob argmax beats the greedy+rescue policy at zero
# training cost (match 0.41 vs 0.31, blunders 16.8%/5.8% vs 21.0%/7.0% on the
# shipped default). The webapp and the Elo ladder both key off this single
# switch so the served policy and the policy the ladder rates never diverge.
# Default ON (the verdict adopted it); set ENGINE_ALWAYS_SCORE=0 to fall back
# to greedy + constrained argmax-legal rescue.
ALWAYS_SCORE_POLICY_LABEL = "argmax-legal on every move (always-score)"


def always_score_enabled() -> bool:
    """Is the shipped terse policy the always-score argmax (default) rather
    than greedy + rescue? One env switch shared by the webapp and the Elo
    ladder so ratings are always labeled with the policy actually played."""
    return os.environ.get("ENGINE_ALWAYS_SCORE", "1").strip().lower() not in (
        "0", "false", "no", "off", "",
    )


# --- finishing guards (tasks #373, #386) ------------------------------------
# The shipped always-score policy is deterministic; a deterministic policy
# that cannot find the conversion in a won position repeats moves and gives
# the point away (Lichess game BggTxPFz: up Q+R+N, drew by threefold on a
# Qf5+/Qc8+ shuffle -- task #373's draw guard).
#
# The full-game audit (all 94 Lichess games, Stockfish depth 12 on every one
# of our 3,802 moves) then showed that draw is one symptom of a bigger
# failure: *finishing*. The engine reached a winning position (>= +300) in 75
# of 94 games and won 57% of them; it had mate-in-one available 59 times and
# played it 26 times; it stalemated a won game and repeated positions where a
# forced mate was on the board; and 36% of its severe blunders were the
# opponent simply capturing the piece we had just moved.
#
# Every one of those is a one-ply fact python-chess can check for free at
# serving time. The guards below extend the draw guard's pattern: re-rank the
# model's *already-scored* legal moves, never invent a move the model did not
# rank, and step aside whenever there is no safe alternative to offer. Each
# stage is individually flaggable and reported in the engine's policy report:
#
#   ENGINE_MATE_GUARD  (default ON)  play mate-in-1 when we have one; never
#                                    play a move that allows mate-in-1 while a
#                                    safe alternative exists
#   ENGINE_DRAW_GUARD  (default ON)  in a won position, exclude moves that
#                                    draw or hand over a claimable draw
#   ENGINE_HANG_GUARD  (default OFF) drop moves whose piece can be captured
#                                    for free on the next ply (experimental
#                                    arm -- ships only if it benches better)
#
# No engine eval, no search, no books: one ply of python-chess per candidate.

_PIECE_VALUES = {
    chess.PAWN: 1.0,
    chess.KNIGHT: 3.0,
    chess.BISHOP: 3.0,
    chess.ROOK: 5.0,
    chess.QUEEN: 9.0,
}


def draw_guard_enabled() -> bool:
    """Is the draw-avoidance guard active (default) in the always-score
    picker? ``ENGINE_DRAW_GUARD=0`` restores the unguarded argmax."""
    return os.environ.get("ENGINE_DRAW_GUARD", "1").strip().lower() not in (
        "0", "false", "no", "off", "",
    )


def draw_guard_threshold() -> float:
    """Material advantage (in pawns, side to move) above which the guard
    considers the position "clearly winning" and avoids claimable draws."""
    return float(os.environ.get("ENGINE_DRAW_GUARD_MATERIAL", "4"))


def draw_guard_soft_threshold() -> float | None:
    """Material balance (pawns, side to move) at or above which the guard
    refuses to hand over a *claimable draw* even though the position is not
    "clearly winning" by the +4 material gate (task #542).

    The Lichess audit's repetition draws from >= +300cp positions all happened
    at roughly level material (-1..+2 pawns): positional wins the material
    test cannot see were shuffled into threefold repetition. Statically we
    cannot tell +320 from -333 at +1 material -- but the audited cost of
    playing on when at least a pawn up is one saved half-point against three
    thrown-away wins, so "ahead on material" is the trigger and the Elo
    ladder is the gate. Default ``1`` (a pawn up); ``off`` disables the term
    (restores the pre-#542 winning test)."""
    raw = os.environ.get("ENGINE_DRAW_GUARD_SOFT_MATERIAL", "1").strip().lower()
    if not raw:
        raw = "1"
    if raw in ("off", "none", "no", "false"):
        return None
    return float(raw)


def draw_guard_pawn_race_enabled() -> bool:
    """Is the passed-pawn-race term of the winning test active (default)?
    ``ENGINE_DRAW_GUARD_PAWN_RACE=0`` disables it. It covers the audited
    repetition draw the soft-material term misses: nominally *down* a pawn
    but with a runaway passer two ranks ahead of anything the opponent has
    (Lichess game position-101, +723cp at -1 material)."""
    return os.environ.get("ENGINE_DRAW_GUARD_PAWN_RACE", "1").strip().lower() not in (
        "0", "false", "no", "off", "",
    )


def draw_guard_confine() -> int:
    """How few legal replies the opponent may have for the position to count
    as a *positional* win (the mating-attack term of the winning test).
    ``ENGINE_DRAW_GUARD_CONFINE=0`` drops the term, leaving material + mate."""
    return int(os.environ.get("ENGINE_DRAW_GUARD_CONFINE", "2"))


def mate_guard_enabled() -> bool:
    """Is the mate guard active (default)? It makes a mating candidate win the
    ranking outright and drops candidates that allow mate-in-1.
    ``ENGINE_MATE_GUARD=0`` restores the unguarded ranking."""
    return os.environ.get("ENGINE_MATE_GUARD", "1").strip().lower() not in (
        "0", "false", "no", "off", "",
    )


def hang_guard_enabled() -> bool:
    """Is the experimental hang filter active? Default **off**: a serving-side
    "never hang the piece you just moved" filter can also suppress real
    sacrifices, so it ships only if its A/B bench wins (``ENGINE_HANG_GUARD=1``
    turns it on)."""
    return os.environ.get("ENGINE_HANG_GUARD", "0").strip().lower() not in (
        "0", "false", "no", "off", "",
    )


def _most_advanced_passed_rank(board: chess.Board, color: chess.Color) -> int:
    """Relative rank (0-7, 6 = one square from promotion) of ``color``'s most
    advanced *passed* pawn, or -1 with none. A pawn is passed when no enemy
    pawn on the same or an adjacent file is ahead of it."""
    best = -1
    for sq in board.pieces(chess.PAWN, color):
        f, r = chess.square_file(sq), chess.square_rank(sq)
        rel = r if color == chess.WHITE else 7 - r
        if rel <= best:
            continue
        passed = True
        for osq in board.pieces(chess.PAWN, not color):
            of, orr = chess.square_file(osq), chess.square_rank(osq)
            if abs(of - f) <= 1 and (
                orr > r if color == chess.WHITE else orr < r
            ):
                passed = False
                break
        if passed:
            best = rel
    return best


def _winning_pawn_race(board: chess.Board) -> tuple[bool, int, int]:
    """Does the side to move hold a decisive passed-pawn race edge?
    ``(winning, our_rank, their_rank)`` -- our most advanced passer on the
    6th rank or beyond AND at least two ranks past the opponent's best."""
    ours = _most_advanced_passed_rank(board, board.turn)
    theirs = _most_advanced_passed_rank(board, not board.turn)
    return ours >= 5 and ours - theirs >= 2, ours, theirs


def material_balance(board: chess.Board) -> float:
    """Material balance in pawns from the *side to move*'s perspective."""
    total = 0.0
    for piece_type, value in _PIECE_VALUES.items():
        total += value * (
            len(board.pieces(piece_type, board.turn))
            - len(board.pieces(piece_type, not board.turn))
        )
    return total


def _move_gives_draw(board: chess.Board, move: chess.Move) -> bool:
    """Would playing ``move`` immediately draw the game or hand the opponent a
    claimable draw (threefold repetition / 50-move rule)? Repetition detection
    uses the board's move stack, so callers must pass a board built from the
    full game history (the webapp/bridge both do)."""
    board.push(move)
    try:
        return (
            board.is_stalemate()
            or board.is_insufficient_material()
            or board.is_fivefold_repetition()
            or board.is_seventyfive_moves()
            or board.can_claim_draw()
        )
    finally:
        board.pop()


def _move_allows_mate(board: chess.Board, move: chess.Move) -> bool:
    """Would playing ``move`` let the opponent mate in one? The cheap
    "never flip a won position to a lost one" safety net for the guard's
    alternatives (full eval is unavailable at serving time)."""
    board.push(move)
    try:
        for reply in board.legal_moves:
            board.push(reply)
            try:
                if board.is_checkmate():
                    return True
            finally:
                board.pop()
        return False
    finally:
        board.pop()


def _move_is_mate(board: chess.Board, move: chess.Move) -> bool:
    """Does ``move`` deliver checkmate right now?"""
    board.push(move)
    try:
        return board.is_checkmate()
    finally:
        board.pop()


def find_mate_in_one(board: chess.Board) -> chess.Move | None:
    """The first legal move that mates, or ``None``. The audit's headline
    miss: mate-in-one was available 59 times and played 26 times."""
    for move in board.legal_moves:
        if _move_is_mate(board, move):
            return move
    return None


def _opponent_reply_count(board: chess.Board) -> int | None:
    """How many legal moves the opponent would have if we passed (null-move
    probe). ``None`` when the probe does not apply -- we are in check, so the
    position is being squeezed in the other direction."""
    if board.is_check():
        return None
    board.push(chess.Move.null())
    try:
        return board.legal_moves.count()
    finally:
        board.pop()


def winning_for_side_to_move(
    board: chess.Board, *, mate_available: bool | None = None
) -> tuple[bool, str]:
    """Is the side to move *clearly winning*? ``(winning, reason)``.

    The audit found the material-only test too narrow: mating attacks and
    positional wins with level material were repeated away because the guard
    never fired. Three cheap one-ply signals, no engine eval and no search:

    * **forced mate** -- a mate-in-1 is on the board right now;
    * **material** -- at least ``ENGINE_DRAW_GUARD_MATERIAL`` pawns ahead
      (the original test, unchanged);
    * **mating attack** -- we are not in check, not behind on material, and
      the opponent has at most ``ENGINE_DRAW_GUARD_CONFINE`` legal replies.
      A paralysed opponent is the positional-win case material misses; the
      "not behind" clause keeps a real drawing resource in a bad position.

    Task #542 added two more, aimed at the audited repetition draws from
    >= +300cp positions that all three tests above missed (positional wins at
    roughly level material, shuffled into threefold while Lichess adjudicates
    at the 3rd occurrence):

    * **ahead on material** -- at least ``ENGINE_DRAW_GUARD_SOFT_MATERIAL``
      pawns up (default 1). Not "clearly winning", but ahead: playing on
      beats handing the opponent a claimable draw.
    * **pawn race won** -- a passed pawn on the 6th rank or beyond, two or
      more ranks past the opponent's best passer, while at most 2 pawns
      behind on material (``ENGINE_DRAW_GUARD_PAWN_RACE=0`` disables).

    ``mate_available`` lets a caller that already scanned for mate skip the
    rescan (the picker does)."""
    if mate_available is None:
        mate_available = find_mate_in_one(board) is not None
    if mate_available:
        return True, "mate in 1 available"
    balance = material_balance(board)
    if balance >= draw_guard_threshold():
        return True, f"{balance:+.0f} material"
    confine = draw_guard_confine()
    if confine > 0 and balance >= 0:
        replies = _opponent_reply_count(board)
        if replies is not None and replies <= confine:
            return True, (f"mating attack ({balance:+.0f} material, opponent "
                          f"has {replies} legal repl{'y' if replies == 1 else 'ies'})")
    soft = draw_guard_soft_threshold()
    if soft is not None and balance >= soft:
        return True, f"ahead on material ({balance:+.0f})"
    if draw_guard_pawn_race_enabled() and balance >= -2:
        won, ours, theirs = _winning_pawn_race(board)
        if won:
            return True, (f"pawn race won (our passer on relative rank "
                          f"{ours} vs {theirs}, {balance:+.0f} material)")
    return False, ""


def _move_hangs_piece(board: chess.Board, move: chess.Move) -> bool:
    """Would ``move`` hand the opponent the piece it just moved, for free?

    36% of the audit's severe blunders were exactly this: the opponent's best
    reply captures the piece that just arrived on that square. This is a
    static-exchange approximation limited to the destination square -- the
    opponent captures there, we recapture with our cheapest attacker if we
    can, and the move "hangs" when we are still down at least a pawn."""
    mover = board.piece_at(move.from_square)
    if mover is None or mover.piece_type == chess.KING:
        return False  # a king can never be captured; illegal moves aside
    moved_value = _PIECE_VALUES.get(move.promotion or mover.piece_type, 0.0)
    captured = board.piece_at(move.to_square)
    gain = _PIECE_VALUES.get(captured.piece_type, 0.0) if captured else 0.0
    if board.is_en_passant(move):
        gain = _PIECE_VALUES[chess.PAWN]
    board.push(move)
    try:
        worst = 0.0
        for reply in board.legal_moves:
            if reply.to_square != move.to_square:
                continue  # only the "took the piece we just moved" reply
            taker = board.piece_at(reply.from_square)
            if taker is None:
                continue
            taker_value = _PIECE_VALUES.get(taker.piece_type, 0.0)
            board.push(reply)
            try:
                recaptures = any(
                    r.to_square == move.to_square for r in board.legal_moves
                )
            finally:
                board.pop()
            worst = max(worst, moved_value - (taker_value if recaptures else 0.0))
        return worst - gain >= 1.0
    finally:
        board.pop()


# Task #400: how often each finishing guard fired used to exist only as
# console lines, which a workflow reap wipes. Every _guard_log call now also
# bumps this process-level counter so benches can persist the tally into
# their per-game resume records / status doc and survive a restart.
GUARD_FIRE_COUNTS: Counter = Counter()


def guard_fire_counts() -> dict:
    """A JSON-safe snapshot of how many times each guard stage fired so far
    in this process (e.g. ``{"draw-guard": 3, "mate-guard": 1}``)."""
    return {k: int(v) for k, v in sorted(GUARD_FIRE_COUNTS.items())}


def restore_guard_fire_counts(counts: dict | None) -> None:
    """Reset the fire counters to a snapshot (resume after a workflow reap).
    ``None``/empty restores a clean slate."""
    GUARD_FIRE_COUNTS.clear()
    for k, v in (counts or {}).items():
        GUARD_FIRE_COUNTS[str(k)] = int(v)


def _guard_log(stage: str, message: str) -> None:
    """One-line serving-side note that a guard changed the ranking (also
    counted in :data:`GUARD_FIRE_COUNTS` -- console scrollback is not durable)."""
    GUARD_FIRE_COUNTS[stage] += 1
    print(f"[{stage}] {message}", file=sys.stderr, flush=True)


def _draw_stage(
    board: chess.Board,
    moves: list[chess.Move],
    idx: list[int],
    *,
    reason: str,
    drop_mate_allowing: bool,
) -> list[int] | None:
    """Indices of ``idx`` that do not draw, or ``None`` to leave it alone
    (nothing draws, everything draws, or every non-drawing move loses to
    mate-in-1 -- a claimable draw beats a forced loss).

    ``drop_mate_allowing`` is False when the mate stage already dropped the
    mate-allowing moves from ``idx``; it only saves the rescan."""
    drawing = {i for i in idx if _move_gives_draw(board, moves[i])}
    if not drawing or len(drawing) == len(idx):
        return None
    keep = [
        i for i in idx
        if i not in drawing
        and not (drop_mate_allowing and _move_allows_mate(board, moves[i]))
    ]
    if not keep:
        return None
    _guard_log(
        "draw-guard",
        f"winning position ({reason}): excluded {len(drawing)} "
        f"draw-claimable move(s) of {len(idx)}",
    )
    return keep


def draw_guard_keep(board: chess.Board, candidates: list[str]) -> list[int] | None:
    """The draw stage on its own (task #373), kept as a named entry point.

    Returns ``None`` when the stage does not apply (disabled, not clearly
    winning, no candidate draws, every candidate draws, or every non-drawing
    candidate allows mate-in-1) -- the caller then ranks all candidates
    unchanged. Otherwise returns the indices of the safe non-drawing
    candidates to rank instead. The shipped picker calls
    :func:`finishing_guard_keep`, which runs this stage after the mate guard."""
    if not draw_guard_enabled():
        return None
    winning, reason = winning_for_side_to_move(board)
    if not winning:
        return None
    moves = [chess.Move.from_uci(u) for u in candidates]
    return _draw_stage(board, moves, list(range(len(moves))),
                       reason=reason, drop_mate_allowing=True)


def _hang_stage(board: chess.Board, moves: list[chess.Move],
                idx: list[int]) -> list[int] | None:
    """Indices of ``idx`` that do not hang the piece they move. ``None`` when
    nothing hangs or everything does. Checking moves are exempt: the reply may
    be forced, and one ply cannot price that compensation."""
    hanging = {
        i for i in idx
        if not board.gives_check(moves[i]) and _move_hangs_piece(board, moves[i])
    }
    if not hanging or len(hanging) == len(idx):
        return None
    keep = [i for i in idx if i not in hanging]
    _guard_log(
        "hang-guard",
        f"excluded {len(hanging)} move(s) of {len(idx)} that hang the moved piece",
    )
    return keep


def finishing_guard_keep(board: chess.Board,
                         candidates: list[str]) -> list[int] | None:
    """Which candidate indices the always-score argmax should rank over.

    Runs the serving-side finishing guards in order -- deliver mate, avoid
    being mated, avoid drawing a won game, (optionally) avoid hanging the
    moved piece -- over the model's own scored legal moves. Returns ``None``
    when no stage narrowed the set, in which case the ranking is byte-
    identical to the unguarded argmax."""
    if not candidates:
        return None
    moves = [chess.Move.from_uci(u) for u in candidates]
    idx = list(range(len(moves)))
    changed = False
    mate_available = False
    mate_dropped = False  # did the mate stage already drop mate-allowing moves?

    if mate_guard_enabled():
        mating = [i for i in idx if _move_is_mate(board, moves[i])]
        mate_available = bool(mating)
        if mating:
            if len(mating) == len(idx):
                return None  # every candidate mates: ranking is unaffected
            _guard_log(
                "mate-guard",
                f"mate in 1 available: ranking only the {len(mating)} mating "
                f"move(s) of {len(idx)}",
            )
            return mating
        safe = [i for i in idx if not _move_allows_mate(board, moves[i])]
        if safe:
            mate_dropped = True
            if len(safe) < len(idx):
                _guard_log(
                    "mate-guard",
                    f"excluded {len(idx) - len(safe)} move(s) of {len(idx)} "
                    "that allow mate in 1",
                )
                idx, changed = safe, True

    if draw_guard_enabled():
        # The mate stage only scanned the *candidates*; that answers "is a
        # mate available in this position" only when the candidates are the
        # whole legal set (they are in the shipped picker, but callers may
        # pass a subset). Otherwise let the winning test rescan.
        scanned_all = (mate_guard_enabled()
                       and len(moves) == board.legal_moves.count())
        winning, reason = winning_for_side_to_move(
            board, mate_available=mate_available if scanned_all else None
        )
        if winning:
            kept = _draw_stage(board, moves, idx, reason=reason,
                               drop_mate_allowing=not mate_dropped)
            if kept is not None:
                changed = changed or len(kept) < len(idx)
                idx = kept

    if hang_guard_enabled():
        kept = _hang_stage(board, moves, idx)
        if kept is not None:
            changed = changed or len(kept) < len(idx)
            idx = kept

    return idx if changed else None


# Named guard configurations for A/B benches (task #386 step 5). Every arm
# sets *every* flag so an arm never inherits a stray env var from the shell
# that launched it.
GUARD_ARMS: dict[str, dict[str, str]] = {
    # The pre-#386 shipped policy: material-only draw guard, nothing else.
    "baseline": {
        "ENGINE_MATE_GUARD": "0",
        "ENGINE_DRAW_GUARD": "1",
        "ENGINE_DRAW_GUARD_CONFINE": "0",
        "ENGINE_DRAW_GUARD_SOFT_MATERIAL": "off",
        "ENGINE_DRAW_GUARD_PAWN_RACE": "0",
        "ENGINE_HANG_GUARD": "0",
    },
    # Steps 1-2: mate delivery/avoidance + the widened winning test
    # (the shipped policy between tasks #386 and #542).
    "guards": {
        "ENGINE_MATE_GUARD": "1",
        "ENGINE_DRAW_GUARD": "1",
        "ENGINE_DRAW_GUARD_CONFINE": "2",
        "ENGINE_DRAW_GUARD_SOFT_MATERIAL": "off",
        "ENGINE_DRAW_GUARD_PAWN_RACE": "0",
        "ENGINE_HANG_GUARD": "0",
    },
    # Step 4: the experimental hang filter on top of the guards.
    "hang": {
        "ENGINE_MATE_GUARD": "1",
        "ENGINE_DRAW_GUARD": "1",
        "ENGINE_DRAW_GUARD_CONFINE": "2",
        "ENGINE_DRAW_GUARD_SOFT_MATERIAL": "off",
        "ENGINE_DRAW_GUARD_PAWN_RACE": "0",
        "ENGINE_HANG_GUARD": "1",
    },
    # Task #542: the repetition-averse winning test (ahead-on-material +
    # pawn-race terms) on top of the #386 guards. The current code defaults.
    "repdraw": {
        "ENGINE_MATE_GUARD": "1",
        "ENGINE_DRAW_GUARD": "1",
        "ENGINE_DRAW_GUARD_CONFINE": "2",
        "ENGINE_DRAW_GUARD_SOFT_MATERIAL": "1",
        "ENGINE_DRAW_GUARD_PAWN_RACE": "1",
        "ENGINE_HANG_GUARD": "0",
    },
}


def apply_guard_arm(name: str) -> dict[str, str]:
    """Pin the guard flags for a named bench arm (see :data:`GUARD_ARMS`) and
    return what was set, so the bench can print and record it."""
    try:
        env = GUARD_ARMS[name]
    except KeyError:
        raise SystemExit(
            f"unknown guard arm {name!r}; pick one of {sorted(GUARD_ARMS)}"
        ) from None
    os.environ.update(env)
    return dict(env)


def finishing_guard_report() -> dict:
    """The live guard flags, for the engine's policy report / health output."""
    return {
        "mate_guard": mate_guard_enabled(),
        "draw_guard": draw_guard_enabled(),
        "draw_guard_material": draw_guard_threshold(),
        "draw_guard_confine": draw_guard_confine(),
        "draw_guard_soft_material": draw_guard_soft_threshold(),
        "draw_guard_pawn_race": draw_guard_pawn_race_enabled(),
        "hang_guard": hang_guard_enabled(),
    }


def finishing_guard_label() -> str:
    """Policy-label suffix naming the guards that are live, so a rating is
    never quoted for a different safety net than the one that played. Always
    non-empty: "no guards" is itself a policy worth labelling."""
    draw_label = "draw"
    if draw_guard_enabled():
        # The task #542 repetition-averse terms change *which* positions the
        # draw stage fires in, so they must change the policy label too --
        # the Elo ladder keys its rung cache on this label, and a rating
        # earned under a different winning test is a different rating.
        soft = draw_guard_soft_threshold()
        if soft is not None:
            draw_label += f"/soft{soft:g}"
        if draw_guard_pawn_race_enabled():
            draw_label += "/race"
    live = [
        name for name, on in (
            ("mate", mate_guard_enabled()),
            (draw_label, draw_guard_enabled()),
            ("hang", hang_guard_enabled()),
        ) if on
    ]
    return f" + finishing guards ({', '.join(live) if live else 'none'})"


# --- opening variance (task #326) ------------------------------------------
# The always-score policy is fully deterministic, so two engine-vs-engine
# arena games are near-identical replays. Opening variance confines a little
# randomness to where it is safe: for the first ``ENGINE_OPENING_PLIES`` plies
# the policy samples (softmax over score gaps) among the legal moves whose
# scored logprob is within ``ENGINE_OPENING_MARGIN`` nats of the best, then
# reverts to the pure argmax. Play/arena paths default it ON, and since task
# #500 the DEFAULT wide bench and the Elo ladder measure the same shipped
# shape (engine_policy.shipped_config) -- a bench diverges only by explicit
# flag, with the divergence stamped into its report. The flag stays a
# per-call argument, not a global, so pinned campaign arms remain comparable
# across time.
def opening_variance_knobs() -> tuple[int, float]:
    """(cutoff ply, logprob margin in nats) for the opening-variance sampler."""
    plies = int(os.environ.get("ENGINE_OPENING_PLIES", "12"))
    margin = float(os.environ.get("ENGINE_OPENING_MARGIN", "1.0"))
    return plies, margin


def select_scored_index(
    scores: list[float],
    *,
    opening: bool,
    margin: float,
    rng: random.Random | None = None,
) -> int:
    """Pick the index to play from per-candidate total logprobs.

    ``opening=False`` (every bench, and every ply past the cutoff): the exact
    argmax -- byte-identical to the pre-#326 policy. ``opening=True``: sample
    among the near-best set (score >= best - margin) with softmax weights
    ``exp(score - best)``, so a clearly-best move still dominates and a move
    outside the margin is never played."""
    best_i = max(range(len(scores)), key=scores.__getitem__)
    if not opening:
        return best_i
    best = scores[best_i]
    near = [i for i, s in enumerate(scores) if s >= best - margin]
    if len(near) <= 1:
        return best_i
    weights = [math.exp(scores[i] - best) for i in near]
    return (rng or random).choices(near, weights=weights, k=1)[0]


def _opening_now(board: chess.Board, opening_variance: bool) -> bool:
    """Is this ply inside the opening-variance window?"""
    if not opening_variance:
        return False
    plies, _ = opening_variance_knobs()
    return len(board.move_stack) < plies


# ---------------------------------------------------------------------------
# Move policies -- greedy vs the *sampled* policy the app actually ships.
#
# Our headline strength numbers are all measured greedily (temperature 0, one
# sample), but that is not the policy a player faces: the webapp plays by
# *majority vote* -- it draws several samples at a non-zero temperature and plays
# the most common *legal* move. If every sample is illegal the policy forfeits,
# just like greedy -- no random move is substituted. Greedy is the strictest
# possible policy (a single illegal token forfeits the whole game), so quoting it
# against ChessLLM's sampled numbers compares our worst case to their best case. A
# "MovePolicy" lets every eval run under either policy so both signals stay visible.
# ---------------------------------------------------------------------------
@dataclass
class PolicyMove:
    """One move chosen by a :data:`MovePolicy`, with *how* it was chosen.

    * ``move``       -- the chosen move, or ``None`` when the policy forfeits.
    * ``from_model`` -- did the model produce this move? ``False`` only accompanies
      a forfeit (no legal move); no policy substitutes a random move.
    * ``forfeit``    -- did the policy fail to produce a legal move (greedy: the one
      sample was illegal; sampled: every sample was illegal)? A forfeit ends the
      game as a loss.
    * ``format_ok``  -- was this move produced by a *clean-format* parse (proper
      ``<move>`` tag / post-``</think>`` answer)? ``False`` means the move was only
      recovered by the fallback last-legal-UCI scanner (task #207: full games must
      count these, or a rescued-spam reasoning arm looks like a decent finisher).
      For the sampled/batched vote it is ``True`` iff at least one clean-format
      candidate voted for the played move. Always ``True`` for the terse path.
    """

    move: chess.Move | None
    from_model: bool
    forfeit: bool
    format_ok: bool = True


# A policy maps a board to the move (and provenance) the engine plays there.
MovePolicy = Callable[[chess.Board], PolicyMove]


# ---------------------------------------------------------------------------
# Loading the model we want to evaluate as a sampling client.
# ---------------------------------------------------------------------------
def load_sampling_client(config: Config = CONFIG, prefer: str = checkpoints.RL_SAMPLER):
    """Load the best available checkpoint (RL > SFT > registry default > base).

    Sampling requires a *sampler* checkpoint (produced by
    ``save_weights_for_sampler`` in the trainers), not a training/state
    checkpoint. We resolve it through the registry-aware lookup so that the flat
    pointers, and -- if those are gone -- the registry's pinned default, all keep
    evaluate/play working.

    When ``CHESS_PROVIDER=fireworks``, the returned sampling client is a
    :class:`fireworks_io.FireworksSamplingClient` pinned to the resolved
    checkpoint's model.  It supports ``get_tokenizer()`` like the Tinker
    client; the returned service is ``None`` (Fireworks is stateless REST).
    """
    from chess_trainer.provider_io import PROVIDER, is_fireworks_path, is_river_path

    path, source = checkpoints.resolve_sampler_path(prefer)

    if PROVIDER == "fireworks" or (path and is_fireworks_path(path)):
        from chess_trainer.fireworks_io import (
            FireworksSamplingClient,
            resolve_model_for_path,
        )
        if path:
            print(f"Evaluating checkpoint '{source}' via Fireworks: {path}")
        else:
            print("No checkpoint found -- evaluating the configured Fireworks model.")
        # Only fireworks:// paths pin a checkpoint; legacy tinker:// entries
        # fall back to the configured Fireworks default model (with a warning).
        return FireworksSamplingClient(model=resolve_model_for_path(path)), None

    if PROVIDER == "river" or (path and is_river_path(path)):
        from chess_trainer.river_io import (
            RiverSamplingClient,
            get_base_model,
        )
        checkpoint = None
        if path and is_river_path(path):
            # Keep the full river:// URI -- that is what session.sample accepts.
            checkpoint = path
            print(f"Evaluating checkpoint '{source}' via River: {path}")
        else:
            if path:
                print(
                    f"[evaluate] WARNING: checkpoint path '{path}' is not a river:// "
                    f"pointer; falling back to the configured River base model."
                )
            else:
                print("No checkpoint found -- evaluating the configured River base model.")
        return RiverSamplingClient(base_model=get_base_model(), checkpoint=checkpoint), None

    # Resilient wrapper: a hung Tinker sampling session gets a watchdog
    # timeout + automatic session recreation (see tinker_io.run_resilient)
    # instead of freezing a long bench mid-half. The wrapper owns its service
    # client (it must be able to rebuild it), so the second element is None
    # like the other providers'.
    from chess_trainer.tinker_io import ResilientSamplingClient

    if path:
        print(f"Evaluating checkpoint '{source}': {path}")
        return ResilientSamplingClient(model_path=path), None
    print("No trained checkpoint found -- evaluating the untrained base model.")
    return ResilientSamplingClient(base_model=config.model_name), None


def model_move(sampling_client, tokenizer, board: chess.Board, config: Config) -> chess_core.ParsedMove:
    """Ask the model for its move on ``board`` (greedy: temperature 0).

    Honors the prompt-style flags. With ``config.native_thinking`` the position is
    rendered through Qwen3's instruct chat template (native ``<think>`` reasoning),
    the budget/stop come from :func:`make_sampling_params`, and the move is pulled
    from the post-``</think>`` answer. Otherwise it honors ``config.rl_cot``: CoT
    invites our custom reasoning + delimited-move parsing; the default terse path
    reads the first token. Every eval/benchmark routes through here, so all three
    arms of the native-vs-custom experiment share one move policy."""
    sp = make_sampling_params(config, temperature=0.0)
    if config.native_thinking:
        prompt = chess_core.render_native_prompt(board, tokenizer)
        samples = sample_moves(sampling_client, tokenizer, prompt, 1, sp)
        return chess_core.parse_native_move(samples[0].text, board)
    if config.dense_cot:
        # Dense enumerate-and-score trace: dense prompt, <move>-tag parsing
        # (rl_cot must be set alongside so the stop/budget come out right).
        prompt = chess_core.render_dense_prompt(board)
        samples = sample_moves(sampling_client, tokenizer, prompt, 1, sp)
        return chess_core.parse_move(samples[0].text, board, True)
    if config.pick_format:
        # Harness-enumerated pick: legal moves are listed in the prompt; an
        # off-list pick parses as legal=False (a wrong answer the caller
        # penalises), never a crash.
        prompt = chess_core.render_pick_prompt(board)
        samples = sample_moves(sampling_client, tokenizer, prompt, 1, sp)
        return chess_core.parse_pick_move(samples[0].text, board)
    prompt = config.prompt_prefix + chess_core.render_prompt(board, config.rl_cot)
    samples = sample_moves(sampling_client, tokenizer, prompt, 1, sp)
    return chess_core.parse_move(samples[0].text, board, config.rl_cot)


@dataclass
class SampledMove:
    """The move the *sampled* (best-of-N legal / majority-vote) policy plays.

    * ``move``        -- the winning legal move, or ``None`` when every sample was
      illegal (the policy forfeits, exactly like greedy -- no random move).
    * ``legal_votes`` -- how many of the ``samples`` drawn were legal.
    * ``samples``     -- how many candidates were drawn (N).
    * ``format_ok``   -- did at least one *clean-format* candidate vote for the
      winning move? ``False`` means every vote for the played move was rescued by
      the fallback scanner (see :class:`PolicyMove`).
    """

    move: chess.Move | None
    legal_votes: int
    samples: int
    format_ok: bool = True

def _draw_candidates(
    sampling_client,
    tokenizer,
    board: chess.Board,
    config: Config,
    *,
    n_samples: int,
    temperature: float,
) -> list[chess_core.ParsedMove]:
    """Draw ``n_samples`` candidate completions and parse each one.

    The single shared sampling step behind both the majority-vote policy and
    the value-reranked hybrid, so the two policies see the *identical*
    candidate distribution and differ only in how they pick among the legal
    ones. Honors the same prompt-style flags as :func:`model_move`."""
    sp = make_sampling_params(config, temperature=temperature)
    if config.native_thinking:
        prompt = chess_core.render_native_prompt(board, tokenizer)
        samples = sample_moves(sampling_client, tokenizer, prompt, n_samples, sp)
        return [chess_core.parse_native_move(s.text, board) for s in samples]
    if config.dense_cot:
        prompt = chess_core.render_dense_prompt(board)
        samples = sample_moves(sampling_client, tokenizer, prompt, n_samples, sp)
        return [chess_core.parse_move(s.text, board, True) for s in samples]
    if config.pick_format:
        prompt = chess_core.render_pick_prompt(board)
        samples = sample_moves(sampling_client, tokenizer, prompt, n_samples, sp)
        return [chess_core.parse_pick_move(s.text, board) for s in samples]
    prompt = config.prompt_prefix + chess_core.render_prompt(board, config.rl_cot)
    samples = sample_moves(sampling_client, tokenizer, prompt, n_samples, sp)
    return [chess_core.parse_move(s.text, board, config.rl_cot) for s in samples]
def sampled_model_move(
    sampling_client,
    tokenizer,
    board: chess.Board,
    config: Config,
    *,
    n_samples: int,
    temperature: float,
) -> SampledMove:
    """Pick a move by majority vote: draw ``n_samples`` candidates at
    ``temperature``, keep the legal ones, and play the most common. If every
    candidate is illegal, return ``move=None`` -- the policy forfeits rather than
    sneaking in a random legal move that would flatter a broken policy.

    Honors the same prompt-style flags as :func:`model_move` (native thinking /
    CoT / terse), so the sampled policy measures the identical engine, just under
    the app's majority-vote rule instead of greedy single-sampling."""
    parsed = _draw_candidates(
        sampling_client, tokenizer, board, config,
        n_samples=n_samples, temperature=temperature,
    )
    votes = _legal_votes(parsed)

    if votes:
        best_uci = votes.most_common(1)[0][0]
        return SampledMove(
            move=chess.Move.from_uci(best_uci),
            legal_votes=sum(votes.values()),
            samples=n_samples,
            format_ok=_clean_vote_for(parsed, best_uci),
        )
    return SampledMove(move=None, legal_votes=0, samples=n_samples)


# --- Policy factories (greedy vs sampled) ------------------------------------
def greedy_policy(sampling_client, tokenizer, config: Config) -> MovePolicy:
    """The strict, single-sample temperature-0 policy. An illegal move forfeits."""

    def policy(board: chess.Board) -> PolicyMove:
        parsed = model_move(sampling_client, tokenizer, board, config)
        if parsed.legal and parsed.move is not None:
            return PolicyMove(
                move=parsed.move, from_model=True, forfeit=False,
                format_ok=parsed.format_ok,
            )
        return PolicyMove(move=None, from_model=False, forfeit=True)

    return policy


def constrained_greedy_move(sampling_client, tokenizer, board: chess.Board,
                            config: Config, *,
                            opening_variance: bool = False,
                            rng: random.Random | None = None) -> chess.Move:
    """Deterministic legality-constrained pick for the *terse* engine.

    Teacher-forces every legal move's trained completion (`` {uci}\\n``) after the
    terse prompt with ``compute_logprobs`` and plays the argmax by total
    completion logprob -- the model's own most-preferred *legal* move, with zero
    randomness. This is the terse twin of ``pick_benchmark.constrained_pick``
    (same rescue mechanic that took the pick lane's off-list rate to 0% with
    unchanged move quality). Supported on Tinker (``compute_logprobs``) and
    Fireworks (echo-mode teacher-forced scoring); River does not expose
    teacher-forced logprobs."""
    if config.rl_cot or config.native_thinking or config.dense_cot or config.pick_format:
        raise RuntimeError(
            "constrained_greedy_move only supports the terse prompt format."
        )
    return constrained_terse_argmax(sampling_client, board, tokenizer=tokenizer,
                                    opening_variance=opening_variance, rng=rng)


def score_legal_moves(sampling_client, board: chess.Board,
                      tokenizer=None, *,
                      perception: bool | None = None
                      ) -> tuple[list[str], list[float]]:
    """Teacher-force every legal move of ``board`` and return
    ``(candidates, total completion logprobs)`` in :func:`legal_moves_sorted`
    order.

    The scoring primitive the whole always-score family is built on: the
    serving picker below, the two-ply search (task #439, which needs to score
    *the opponent's* replies with the same model) and the Stage-0 probe all go
    through it, so there is exactly one implementation of "what does the model
    think of these moves" per provider. Supported on Tinker
    (``compute_logprobs``) and Fireworks (echo-mode scoring); River has no
    teacher-forced logprobs and raises.

    Scores are total completion logprobs, comparable **within** a position and
    meaningless across positions (different prompt, different token count) --
    every consumer normalises before comparing.

    ``perception`` selects the prompt format (task #437); ``None`` means the
    process default. It belongs here rather than at the call sites because the
    format must be identical for every prompt the model sees in one decision --
    including the opponent replies the two-ply search scores.

    Every call is metered into :mod:`move_cost` so a bench can quote the
    inference price of a policy alongside its rating."""
    from chess_trainer import move_cost
    from chess_trainer.fireworks_io import FireworksSamplingClient

    candidates = chess_core.legal_moves_sorted(board)
    prompt = chess_core.render_prompt(board, perception=perception)
    completions = [
        chess_core.render_completion(chess.Move.from_uci(u)) for u in candidates
    ]

    if isinstance(sampling_client, FireworksSamplingClient):
        from chess_trainer.fireworks_io import score_completions

        scores = score_completions(
            prompt, completions, sampling_client=sampling_client
        )
        move_cost.record_scoring(
            calls=len(candidates),
            tokens=sum(len(prompt) + len(c) for c in completions) // 4,
        )
        return candidates, list(scores)

    from tinker import types

    from chess_trainer.tinker_io import encode, run_resilient

    if tokenizer is None:
        tokenizer = sampling_client.get_tokenizer()
    prompt_ids = encode(tokenizer, prompt)
    completion_ids = [encode(tokenizer, c) for c in completions]

    def _score_all(client):
        futures = [
            client.compute_logprobs(
                types.ModelInput.from_ints(prompt_ids + cids)
            )
            for cids in completion_ids
        ]
        out: list[float] = []
        for fut in futures:
            lps = fut.result()[len(prompt_ids):]
            if any(lp is None for lp in lps):
                raise RuntimeError(
                    "compute_logprobs returned None inside the completion span -- "
                    "cannot rank constrained greedy moves correctly."
                )
            out.append(sum(lps))
        return out

    # Hung-session watchdog (no-op for non-resilient clients): echo-scoring
    # runs one call per legal move on every rescued/always-score ply, so a
    # wedged session here froze wide benches for hours.
    scores = run_resilient(sampling_client, _score_all, label="compute_logprobs")
    move_cost.record_scoring(
        calls=len(candidates),
        tokens=sum(len(prompt_ids) + len(c) for c in completion_ids),
    )
    return candidates, scores


def constrained_terse_argmax(sampling_client, board: chess.Board,
                             tokenizer=None, *,
                             opening_variance: bool = False,
                             rng: random.Random | None = None,
                             perception: bool | None = None) -> chess.Move:
    """Provider-dispatched core of :func:`constrained_greedy_move`.

    Terse prompt format only (the caller guarantees it). Scores every legal
    move's trained completion by total logprob under the model and returns the
    argmax -- deterministic, never random -- unless ``opening_variance`` is set
    AND the position is inside the opening window (see
    :func:`opening_variance_knobs`), in which case it softmax-samples among
    the near-best set (task #326). Raises for providers without
    teacher-forced scoring (River) so callers degrade explicitly.

    **Guard ordering (task #439).** The finishing guards run first and narrow
    the scored set; the two-ply search (when ``ENGINE_SEARCH=1``) then ranks
    *within* the kept set. The guards are a pure filter over candidates, so
    filter-then-rank and rank-then-filter pick the same move -- except when
    every searched candidate is guard-rejected, where filtering first is the
    only ordering that keeps mate delivery and draw avoidance working. A
    mate-in-one therefore still short-circuits the whole search.

    ``perception`` selects the prompt format (task #437); ``None`` means the
    process default. The webapp passes it explicitly per checkpoint, since a
    perception checkpoint scored on plain prompts measures a format mismatch,
    not the model. The search's scorer inherits it, so the opponent replies it
    scores are rendered in the same format as the root position.

    **Ensemble (task #440).** With ``ENGINE_ENSEMBLE=1`` the score vector is
    the combination of several different-lineage checkpoints' normalised
    scores instead of this client's alone; ``sampling_client`` is the anchor
    (and the fallback for any member that fails). Everything downstream --
    guards, opening variance, the argmax -- is unchanged and runs *after* the
    combination. Each ensemble model scores in its own default prompt format.
    Search is skipped while the ensemble is on: the root deficit would be in
    combined units and the threat term in one member's nats, which is not a
    quantity."""
    from chess_trainer import ensemble, move_cost, search

    opening_now = _opening_now(board, opening_variance)
    flag: dict = {}
    with move_cost.timed_move(searched_flag=flag):
        ensembled = ensemble.ensemble_enabled()
        if ensembled:
            candidates, scores, _tel = ensemble.ensemble_scores(
                board, anchor_client=sampling_client,
                anchor_tokenizer=tokenizer,
            )
        else:
            candidates, scores = score_legal_moves(
                sampling_client, board, tokenizer, perception=perception
            )
        keep = finishing_guard_keep(board, candidates)
        if keep is not None:
            candidates = [candidates[i] for i in keep]
            scores = [scores[i] for i in keep]

        # Opening variance and search are mutually exclusive by design: inside
        # the opening window the *point* is to spread play over near-best
        # moves, and searching a move we then randomise away is wasted spend.
        if search.search_enabled() and not opening_now and not ensembled:
            idx, telemetry = search.two_ply_index(
                board, candidates, scores,
                scorer=lambda b: score_legal_moves(
                    sampling_client, b, tokenizer, perception=perception
                ),
            )
            flag["searched"] = telemetry.searched
        else:
            _, margin = opening_variance_knobs()
            idx = select_scored_index(
                scores, opening=opening_now, margin=margin, rng=rng
            )
        return chess.Move.from_uci(candidates[idx])


def greedy_rescue_policy(sampling_client, tokenizer, config: Config) -> MovePolicy:
    """Greedy, but an illegal single sample is rescued by
    :func:`constrained_greedy_move` instead of forfeiting -- still fully
    deterministic, never a random move. Rescued moves are flagged
    ``format_ok=False`` so the standard fallback accounting reports the rescue
    fire rate honestly (they are still the model's own argmax-legal choice)."""

    def policy(board: chess.Board) -> PolicyMove:
        parsed = model_move(sampling_client, tokenizer, board, config)
        if parsed.legal and parsed.move is not None:
            return PolicyMove(
                move=parsed.move, from_model=True, forfeit=False,
                format_ok=parsed.format_ok,
            )
        move = constrained_greedy_move(sampling_client, tokenizer, board, config)
        return PolicyMove(move=move, from_model=True, forfeit=False, format_ok=False)

    return policy


@dataclass
class ArgmaxLegalStats:
    """Bookkeeping for the *always-score* policy (task: bench argmax-legal on
    every move vs the shipped greedy+rescue policy).

    * ``plies``          -- model plies played under the policy.
    * ``greedy_legal``   -- plies where the greedy sample was itself legal.
    * ``diverged``       -- of those, plies where the scored argmax picked a
      *different* move than legal greedy (the decoding-gap signal).
    * ``greedy_illegal`` -- plies where greedy was illegal (rescue would have
      fired anyway; argmax and rescue coincide here by construction).
    * ``score_calls``    -- echo-scoring calls issued (== legal-move count per
      ply), the serving-cost side of the verdict. The +1 greedy probe per ply
      exists only to measure divergence; the pure policy wouldn't need it.
    """

    plies: int = 0
    greedy_legal: int = 0
    diverged: int = 0
    greedy_illegal: int = 0
    score_calls: int = 0

    @property
    def divergence_rate(self) -> float:
        """Fraction of legal-greedy plies where always-score played differently."""
        return self.diverged / self.greedy_legal if self.greedy_legal else float("nan")

    @property
    def calls_per_move(self) -> float:
        """Echo-score calls per ply (~average legal-move count)."""
        return self.score_calls / self.plies if self.plies else float("nan")

    def as_metrics(self) -> dict:
        return {
            "plies": self.plies,
            "greedy_legal": self.greedy_legal,
            "diverged": self.diverged,
            "greedy_illegal": self.greedy_illegal,
            "divergence_rate": round(self.divergence_rate, 4),
            "score_calls": self.score_calls,
            "calls_per_move": round(self.calls_per_move, 1),
        }


def argmax_legal_policy(sampling_client, tokenizer, config: Config,
                        stats: ArgmaxLegalStats | None = None,
                        opening_variance: bool = False) -> MovePolicy:
    """The *always-score* policy: on EVERY ply, teacher-force each legal move's
    terse completion and play the sequence-logprob argmax (the rescue mechanic
    applied unconditionally, not just on illegal greedy). Forfeit-free by
    construction; deterministic; terse format only.

    Token-by-token greedy decoding does not maximize sequence logprob, so this
    can pick a different (possibly better) move even when greedy is legal. A
    greedy probe sample is drawn per ply purely to measure that divergence;
    the probe never influences the played move. Moves are flagged
    ``format_ok=False`` only when greedy was illegal, keeping the fallback
    accounting comparable with :func:`greedy_rescue_policy` (same fire-rate
    meaning: "plies where greedy alone would have needed rescue").

    ``opening_variance`` (task #326, default OFF for bench comparability)
    softmax-samples among near-best moves inside the opening window only."""

    def policy(board: chess.Board) -> PolicyMove:
        move = constrained_greedy_move(sampling_client, tokenizer, board, config,
                                       opening_variance=opening_variance)
        parsed = model_move(sampling_client, tokenizer, board, config)
        greedy_ok = parsed.legal and parsed.move is not None
        if stats is not None:
            stats.plies += 1
            stats.score_calls += board.legal_moves.count()
            if greedy_ok:
                stats.greedy_legal += 1
                if parsed.move != move:
                    stats.diverged += 1
            else:
                stats.greedy_illegal += 1
        return PolicyMove(move=move, from_model=True, forfeit=False,
                          format_ok=bool(greedy_ok))

    return policy


def sampled_policy(
    sampling_client,
    tokenizer,
    config: Config,
    *,
    n_samples: int | None = None,
    temperature: float | None = None,
) -> MovePolicy:
    """The app's best-of-N legal majority-vote policy. If every sample is illegal
    it forfeits (just like greedy) -- no random-legal fallback. Sample count /
    temperature default to the config's shipped-policy knobs."""
    n = config.eval_sampled_samples if n_samples is None else n_samples
    temp = config.eval_sampled_temperature if temperature is None else temperature

    def policy(board: chess.Board) -> PolicyMove:
        sm = sampled_model_move(
            sampling_client, tokenizer, board, config, n_samples=n, temperature=temp
        )
        if sm.move is None:
            return PolicyMove(move=None, from_model=False, forfeit=True)
        return PolicyMove(move=sm.move, from_model=True, forfeit=False, format_ok=sm.format_ok)

    return policy


def sampled_rescue_policy(
    sampling_client,
    tokenizer,
    config: Config,
    *,
    n_samples: int | None = None,
    temperature: float | None = None,
) -> MovePolicy:
    """The shipped vote, but the all-illegal fallback is the constrained
    argmax-legal rescue instead of a forfeit (or the webapp's old random-legal
    move). Rescued moves are flagged ``format_ok=False`` so the standard
    fallback accounting reports the fire rate honestly."""
    n = config.eval_sampled_samples if n_samples is None else n_samples
    temp = config.eval_sampled_temperature if temperature is None else temperature

    def policy(board: chess.Board) -> PolicyMove:
        sm = sampled_model_move(
            sampling_client, tokenizer, board, config, n_samples=n, temperature=temp
        )
        if sm.move is not None:
            return PolicyMove(move=sm.move, from_model=True, forfeit=False,
                              format_ok=sm.format_ok)
        move = constrained_greedy_move(sampling_client, tokenizer, board, config)
        return PolicyMove(move=move, from_model=True, forfeit=False, format_ok=False)

    return policy


# --- Batched policies (many boards per round-trip) ---------------------------
#
# Tinker's own guidance for throughput is to keep sampling concurrency high:
# submit many requests and let the service work on them in parallel. The
# single-board MovePolicy above pays one network round-trip per ply per game --
# the dominant wall-clock cost of every full-game benchmark. A BatchMovePolicy
# takes the boards of *all concurrently-running games* that are waiting on the
# model and answers them with one batched sampling call, so a 20-game benchmark
# costs roughly the round-trips of one game.
BatchMovePolicy = Callable[[list[chess.Board]], list[PolicyMove]]


def _batch_moves(
    sampling_client,
    tokenizer,
    boards: list[chess.Board],
    config: Config,
    *,
    n_samples: int,
    temperature: float,
) -> list[PolicyMove]:
    """One concurrent sampling call for many boards; per-board majority vote.

    ``n_samples=1, temperature=0.0`` reproduces the greedy policy exactly;
    higher counts reproduce the shipped best-of-N legal majority vote. Same
    forfeit rule as the single-board policies: no random-legal fallback."""
    if not boards:
        return []
    sp = make_sampling_params(config, temperature=temperature)
    if config.native_thinking:
        prompts = [chess_core.render_native_prompt(b, tokenizer) for b in boards]
    elif config.dense_cot:
        prompts = [chess_core.render_dense_prompt(b) for b in boards]
    elif config.pick_format:
        prompts = [chess_core.render_pick_prompt(b) for b in boards]
    else:
        prompts = [config.prompt_prefix + chess_core.render_prompt(b, config.rl_cot) for b in boards]
    groups = batch_sample_moves(sampling_client, tokenizer, prompts, n_samples, sp)
    if len(groups) != len(boards):
        raise RuntimeError(
            f"batch_sample_moves returned {len(groups)} groups for "
            f"{len(boards)} prompts -- provider dropped requests?"
        )

    out: list[PolicyMove] = []
    for board, samples in zip(boards, groups):
        if config.native_thinking:
            parsed = [chess_core.parse_native_move(s.text, board) for s in samples]
        elif config.pick_format:
            parsed = [chess_core.parse_pick_move(s.text, board) for s in samples]
        else:
            parsed = [
                chess_core.parse_move(s.text, board, config.rl_cot or config.dense_cot)
                for s in samples
            ]
        votes: Counter[str] = Counter()
        for p in parsed:
            if p.legal and p.move is not None:
                votes[p.move.uci()] += 1
        if votes:
            best_uci = votes.most_common(1)[0][0]
            out.append(PolicyMove(
                move=chess.Move.from_uci(best_uci), from_model=True, forfeit=False,
                format_ok=_clean_vote_for(parsed, best_uci),
            ))
        else:
            out.append(PolicyMove(move=None, from_model=False, forfeit=True))
    return out


def greedy_batch_policy(sampling_client, tokenizer, config: Config) -> BatchMovePolicy:
    """Batched twin of :func:`greedy_policy` -- identical move choice, one
    round-trip for all boards instead of one per board."""

    def policy(boards: list[chess.Board]) -> list[PolicyMove]:
        return _batch_moves(
            sampling_client, tokenizer, boards, config, n_samples=1, temperature=0.0
        )

    return policy


def sampled_batch_policy(
    sampling_client,
    tokenizer,
    config: Config,
    *,
    n_samples: int | None = None,
    temperature: float | None = None,
) -> BatchMovePolicy:
    """Batched twin of :func:`sampled_policy` (the app's best-of-N legal vote)."""
    n = config.eval_sampled_samples if n_samples is None else n_samples
    temp = config.eval_sampled_temperature if temperature is None else temperature

    def policy(boards: list[chess.Board]) -> list[PolicyMove]:
        return _batch_moves(
            sampling_client, tokenizer, boards, config, n_samples=n, temperature=temp
        )

    return policy


def value_argmax_policy(sampling_client, config: Config) -> MovePolicy:
    """The **harness-assisted** action-value policy (arXiv 2402.04494).

    A different policy class from greedy/sampled above, and reported
    separately: the *rules engine* enumerates every legal move, the model only
    scores each candidate ("if I play this, what are my winning chances?" --
    see :func:`chess_core.render_value_prompt`), and the harness plays the
    argmax. The model never has to produce a legal move, so games completed
    under this policy say nothing about raw legality -- do not merge its
    numbers with the greedy/majority-vote legality signals.

    Candidates are scored batched/concurrently against the Fireworks
    deployment pinned in ``sampling_client``, via first-token logprobs over
    the bucket letters (one short token per candidate -- far cheaper than
    generation). Unscorable candidates (non-letter answers) rank below every
    scored one; if *no* candidate scores, the first legal move is played --
    the policy never forfeits, by construction.
    """
    from chess_trainer.provider_io import batch_score_value_prompts

    def policy(board: chess.Board) -> PolicyMove:
        moves = list(board.legal_moves)
        if not moves:
            # Only reachable if called on a terminal position; the game loop
            # checks game-over first, so this is defensive.
            return PolicyMove(move=None, from_model=False, forfeit=True)
        prompts = [chess_core.render_value_prompt(board, m) for m in moves]
        scores = batch_score_value_prompts(
            sampling_client, prompts, system_prompt=chess_core.VALUE_SYSTEM_PROMPT
        )
        best_i, best_score = 0, float("-inf")
        any_scored = False
        for i, s in enumerate(scores):
            if s is None:
                continue
            any_scored = True
            if s > best_score:
                best_i, best_score = i, s
        # from_model=False when nothing scored: the harness picked the move.
        return PolicyMove(move=moves[best_i], from_model=any_scored, forfeit=False)

    return policy

@dataclass
class HybridMove:
    """The move the value-reranked *hybrid* policy plays, with bookkeeping.

    * ``move``        -- the chosen legal move, or ``None`` when every sample was
      illegal (forfeit, exactly like the majority-vote policy).
    * ``legal_votes`` -- how many of the drawn samples were legal.
    * ``samples``     -- how many candidates were drawn (N).
    * ``candidates``  -- unique legal moves offered to the value model.
    * ``scored``      -- how many of those the value model actually scored.
    * ``used_value``  -- did the value score pick the move (``False`` means the
      policy fell back to the plain majority vote because nothing scored).
    """

    move: chess.Move | None
    legal_votes: int
    samples: int
    candidates: int
    scored: int
    used_value: bool
@dataclass
class MoveQuality:
    n: int
    legal_rate: float
    avg_centipawn_loss: float  # over legal moves only
    # Parse-origin bookkeeping (task #193). Reasoning parsers (CoT / native
    # thinking) have a graceful fallback that scans the whole completion for the
    # last legal UCI token; a degenerate move-spam completion usually contains
    # *one* token that happens to be legal, so legal_rate alone can look 95-100%
    # while real strength has collapsed. These two rates make that self-flagging:
    # * ``format_ok_rate``      -- fraction of positions whose parse was clean
    #   (proper <move> tag / post-</think> answer; always 1.0 for terse).
    # * ``fallback_legal_rate`` -- fraction of positions whose *legal* move was
    #   only recovered by the fallback scanner (format_ok=False). Any nonzero
    #   value here means that share of legal_rate is not clean-format competence.
    format_ok_rate: float = float("nan")
    fallback_legal_rate: float = float("nan")


def measure_move_quality(sampling_client, tokenizer, engine, positions, config: Config) -> MoveQuality:
    legal = 0
    format_ok = 0
    fallback_legal = 0
    cp_losses = []
    for pos in positions:
        board = pos.board
        parsed = model_move(sampling_client, tokenizer, board, config)
        if parsed.format_ok:
            format_ok += 1
        if not parsed.legal or parsed.move is None:
            continue
        legal += 1
        if not parsed.format_ok:
            fallback_legal += 1
        # Centipawn loss = how much worse the model's move is than Stockfish's
        # best, both measured from the mover's perspective.
        best = sf.best_move(engine, board, depth=config.teacher_depth)
        b_best = board.copy(); b_best.push(best)
        b_model = board.copy(); b_model.push(parsed.move)
        cp_best = -sf.evaluate_cp(engine, b_best, depth=config.teacher_depth)
        cp_model = -sf.evaluate_cp(engine, b_model, depth=config.teacher_depth)
        cp_losses.append(max(0, cp_best - cp_model))
    n = len(positions)
    return MoveQuality(
        n=n,
        legal_rate=legal / n if n else float("nan"),
        avg_centipawn_loss=(sum(cp_losses) / len(cp_losses)) if cp_losses else float("nan"),
        format_ok_rate=format_ok / n if n else float("nan"),
        fallback_legal_rate=fallback_legal / n if n else float("nan"),
    )


# ---------------------------------------------------------------------------
# 2 & 3) Game play against an arbitrary opponent.
# ---------------------------------------------------------------------------
@dataclass
class GamePlay:
    """The outcome of one full game under a policy, recorded so we can grade both
    the result and *where* the game ended (the forfeit-ply progress signal)."""

    result: str  # "win" | "draw" | "loss" | "illegal"
    plies: int
    forfeit_ply: int | None
    # Fallback-rescue bookkeeping (task #207): how many of the model's played
    # moves came from a clean-format parse vs the fallback last-legal-UCI
    # scanner. A reasoning arm whose games leaned on rescued moves self-flags.
    model_moves: int = 0
    fallback_moves: int = 0
    # Replayability (task #380): the full UCI move list + which colour the
    # model played, so an archived bench record can be replayed with
    # python-chess for post-hoc forensics (draw mechanism, final material).
    moves: list[str] = field(default_factory=list)
    model_is_white: bool | None = None


@dataclass
class MatchResult:
    games: int
    wins: int
    draws: int
    losses: int
    illegal_forfeits: int

    @property
    def score(self) -> float:
        """Chess match score: win=1, draw=0.5. Reported as a fraction of games."""
        return (self.wins + 0.5 * self.draws) / self.games if self.games else float("nan")


def play_policy_game(
    policy: MovePolicy,
    opponent: Opponent,
    model_is_white: bool,
    *,
    max_plies: int | None = None,
    on_model_move: Callable[[chess.Board, chess.Move], None] | None = None,
) -> GamePlay:
    """Play one full game under ``policy`` against ``opponent``.

    Whenever the policy cannot produce a legal move it forfeits -- an ``"illegal"``
    result -- a fair, strict strength measure for both greedy (a single illegal
    token loses) and sampled (every one of the N candidates was illegal). The
    optional ``max_plies`` cap ends a runaway game as a draw so eval can't hang on
    an endlessly shuffling position.

    ``on_model_move`` is called with (board-before-push, move) for every legal
    move the *model itself* produced (``from_model``) -- the hook the blunder
    metric hangs off. Harness/fallback-substituted moves are never reported,
    consistent with the honest-completion rule."""
    board = chess.Board()
    model_color = chess.WHITE if model_is_white else chess.BLACK
    ply = 0
    model_moves = 0
    fallback_moves = 0
    def _uci_moves() -> list[str]:
        return [m.uci() for m in board.move_stack]

    while not board.is_game_over():
        if max_plies is not None and ply >= max_plies:
            return GamePlay(result="draw", plies=ply, forfeit_ply=None,
                            model_moves=model_moves, fallback_moves=fallback_moves,
                            moves=_uci_moves(), model_is_white=model_is_white)
        if board.turn == model_color:
            pm = policy(board)
            if pm.forfeit or pm.move is None:
                return GamePlay(result="illegal", plies=ply, forfeit_ply=ply,
                                model_moves=model_moves, fallback_moves=fallback_moves,
                                moves=_uci_moves(), model_is_white=model_is_white)
            if on_model_move is not None and pm.from_model:
                on_model_move(board, pm.move)
            board.push(pm.move)
            model_moves += 1
            if not pm.format_ok:
                fallback_moves += 1
        else:
            board.push(opponent(board))
        ply += 1

    outcome = board.outcome()
    if outcome is None or outcome.winner is None:
        return GamePlay(result="draw", plies=ply, forfeit_ply=None,
                        model_moves=model_moves, fallback_moves=fallback_moves,
                        moves=_uci_moves(), model_is_white=model_is_white)
    won = outcome.winner == model_color
    return GamePlay(result="win" if won else "loss", plies=ply, forfeit_ply=None,
                    model_moves=model_moves, fallback_moves=fallback_moves,
                    moves=_uci_moves(), model_is_white=model_is_white)


def play_match(
    policy: MovePolicy,
    opponent: Opponent,
    games: int,
    *,
    max_plies: int | None = None,
) -> MatchResult:
    """Play ``games`` games under ``policy``, alternating colors for fairness."""
    res = MatchResult(games=0, wins=0, draws=0, losses=0, illegal_forfeits=0)
    for i in range(games):
        g = play_policy_game(policy, opponent, model_is_white=(i % 2 == 0), max_plies=max_plies)
        res.games += 1
        if g.result == "win":
            res.wins += 1
        elif g.result == "draw":
            res.draws += 1
        elif g.result == "illegal":
            res.illegal_forfeits += 1
            res.losses += 1
        else:
            res.losses += 1
    return res


# --- Opponent factories ------------------------------------------------------
def stockfish_opponent(engine, skill_level: int) -> Opponent:
    return lambda board: sf.skill_move(engine, board, skill_level=skill_level)


def openai_chat_opponent(model: str = "gpt-4o-mini") -> Optional[Opponent]:
    """A general chat-LLM opponent, if you configure one.

    Returns ``None`` (and evaluation skips this matchup) unless ``OPENAI_API_KEY``
    is set. This keeps the headline "beats a chat LLM" test *available* without
    making the whole evaluation depend on an external key. The opponent falls back
    to a random legal move whenever the chat model produces an illegal one -- so a
    weak LLM opponent still finishes its games rather than instantly forfeiting,
    making it a fair (not trivially winnable) benchmark."""
    import os
    import random

    if not os.environ.get("OPENAI_API_KEY"):
        return None

    from openai import OpenAI  # imported lazily; only needed if configured

    client = OpenAI()

    def move(board: chess.Board) -> chess.Move:
        prompt = chess_core.render_prompt(board)
        try:
            resp = client.chat.completions.create(
                model=model,
                messages=[{"role": "user", "content": prompt}],
                max_tokens=8,
                temperature=0.0,
            )
            parsed = chess_core.parse_model_move(resp.choices[0].message.content or "", board)
            if parsed.legal and parsed.move is not None:
                return parsed.move
        except Exception as exc:  # network/parse issues shouldn't crash the match
            print(f"  (chat opponent error: {exc}; playing random)")
        return random.choice(list(board.legal_moves))

    return move


def main(config: Config = CONFIG) -> None:
    from chess_trainer import rl_env

    sampling_client, service_client = load_sampling_client(config)
    tokenizer = sampling_client.get_tokenizer()
    positions = rl_env.sample_positions(config, n=min(50, config.eval_games * 3))

    with sf.open_engine() as engine:
        # 1) Move quality.
        mq = measure_move_quality(sampling_client, tokenizer, engine, positions, config)
        print("\n== Move quality ==")
        print(f"  positions      : {mq.n}")
        print(f"  legal rate     : {mq.legal_rate:.2%}")
        suspect_reason = run_status.legality_suspect(mq.legal_rate)
        if suspect_reason:
            print(f"  *** SUSPECT: {suspect_reason}")
        print(f"  avg cp loss    : {mq.avg_centipawn_loss:.0f}  (lower is better)")

        # 2) Stockfish ladder -- under BOTH policies, side by side. Greedy is the
        #    strict worst case; sampled is the majority-vote policy players face.
        greedy = greedy_policy(sampling_client, tokenizer, config)
        sampled = sampled_policy(sampling_client, tokenizer, config)
        n = config.eval_sampled_samples
        t = config.eval_sampled_temperature
        print("\n== vs Stockfish skill ladder (greedy vs sampled) ==")
        print(f"   sampled = best-of-{n} legal @ T={t} (majority vote, the app's policy)")
        for skill in (0, 1, 2, 3, 5):
            gm = play_match(greedy, stockfish_opponent(engine, skill), config.eval_games)
            sm = play_match(
                sampled, stockfish_opponent(engine, skill), config.eval_games,
                max_plies=config.completion_max_plies,
            )
            print(
                f"  skill {skill:>2}: greedy score={gm.score:.2f} "
                f"(W{gm.wins}/D{gm.draws}/L{gm.losses}, illegal={gm.illegal_forfeits})  |  "
                f"sampled score={sm.score:.2f} "
                f"(W{sm.wins}/D{sm.draws}/L{sm.losses}, illegal={sm.illegal_forfeits})"
            )

    # 3) Chat-LLM opponent (only if configured).
    print("\n== vs general chat LLM (headline goal) ==")
    opp = openai_chat_opponent()
    if opp is None:
        print("  skipped: set OPENAI_API_KEY (and `uv add openai`) to enable this matchup.")
    else:
        greedy = greedy_policy(sampling_client, tokenizer, config)
        sampled = sampled_policy(sampling_client, tokenizer, config)
        gm = play_match(greedy, opp, config.eval_games)
        sm = play_match(sampled, opp, config.eval_games, max_plies=config.completion_max_plies)
        print(f"  greedy  score={gm.score:.2f} (W{gm.wins}/D{gm.draws}/L{gm.losses})")
        print(
            f"  sampled score={sm.score:.2f} (W{sm.wins}/D{sm.draws}/L{sm.losses}, "
            f"illegal={sm.illegal_forfeits})"
        )
        print("  >= 0.50 means we meet the goal of beating a general chat model.")


def value_reranked_move(
    sampling_client,
    tokenizer,
    board: chess.Board,
    config: Config,
    value_client,
    *,
    n_samples: int,
    temperature: float,
) -> HybridMove:
    """The **hybrid** pick: the engine's own samples, re-ranked by the value model.

    Draws the shipped policy's N candidates from the *move-prediction* engine,
    keeps the legal ones, and asks the value model ("if I play this, what are
    my winning chances?") to pick among them instead of counting raw votes.
    Unlike :func:`value_argmax_policy` the rules engine never proposes a move:
    only moves the LLM emitted are on the ballot, so legality numbers are
    untouched -- if every sample is illegal this policy forfeits exactly like
    majority vote.

    Ranking: highest value score wins; ties break toward the candidate with
    more votes (then sampling order). Unscorable candidates rank below every
    scored one. If *no* candidate scores, fall back to the plain majority vote
    (``used_value=False``) -- the value model failing must never cost a game
    the vote would have played."""
    from chess_trainer.provider_io import batch_score_value_prompts

    parsed = _draw_candidates(
        sampling_client, tokenizer, board, config,
        n_samples=n_samples, temperature=temperature,
    )
    votes = _legal_votes(parsed)
    if not votes:
        return HybridMove(
            move=None, legal_votes=0, samples=n_samples,
            candidates=0, scored=0, used_value=False,
        )

    # Unique legal candidates, most-voted first (the tie-break order).
    ranked = votes.most_common()
    ucis = [u for u, _ in ranked]
    prompts = [
        chess_core.render_value_prompt(board, chess.Move.from_uci(u)) for u in ucis
    ]
    scores = batch_score_value_prompts(
        value_client, prompts, system_prompt=chess_core.VALUE_SYSTEM_PROMPT
    )

    best_i, best_score = None, float("-inf")
    scored = 0
    for i, s in enumerate(scores):
        if s is None:
            continue
        scored += 1
        if s > best_score:  # strict '>' keeps the vote-order tie-break
            best_i, best_score = i, s

    if best_i is None:
        # Value model scored nothing -- play the majority vote, honestly labeled.
        return HybridMove(
            move=chess.Move.from_uci(ucis[0]),
            legal_votes=sum(votes.values()),
            samples=n_samples,
            candidates=len(ucis),
            scored=0,
            used_value=False,
        )
    return HybridMove(
        move=chess.Move.from_uci(ucis[best_i]),
        legal_votes=sum(votes.values()),
        samples=n_samples,
        candidates=len(ucis),
        scored=scored,
        used_value=True,
    )

def _legal_votes(parsed: list[chess_core.ParsedMove]) -> "Counter[str]":
    votes: Counter[str] = Counter()
    for p in parsed:
        if p.legal and p.move is not None:
            votes[p.move.uci()] += 1
    return votes

def _clean_vote_for(parsed: list[chess_core.ParsedMove], uci: str) -> bool:
    """Did any *clean-format* candidate vote for ``uci``? ``False`` means every
    vote for the played move was rescued by the fallback last-legal-UCI scanner
    (a move-spam completion that happened to contain one legal token)."""
    return any(
        p.legal and p.move is not None and p.move.uci() == uci and p.format_ok
        for p in parsed
    )
def value_reranked_policy(
    sampling_client,
    tokenizer,
    config: Config,
    value_client,
    *,
    n_samples: int | None = None,
    temperature: float | None = None,
) -> MovePolicy:
    """Policy factory for the hybrid class ("LLM proposes, value model picks").

    Same sampling budget as :func:`sampled_policy` (defaults to the config's
    shipped-policy knobs), same forfeit rule (all-illegal forfeits, no random
    fallback), but the winner among the legal candidates is chosen by
    :func:`value_reranked_move`'s value score instead of the raw vote count.

    The returned policy carries a ``stats`` dict (``moves``, ``value_picks``,
    ``vote_fallbacks``, ``candidates``, ``scored``) so benchmarks can report how
    often the value model actually made the pick."""
    n = config.eval_sampled_samples if n_samples is None else n_samples
    temp = config.eval_sampled_temperature if temperature is None else temperature
    stats = {"moves": 0, "value_picks": 0, "vote_fallbacks": 0,
             "candidates": 0, "scored": 0}

    def policy(board: chess.Board) -> PolicyMove:
        hm = value_reranked_move(
            sampling_client, tokenizer, board, config, value_client,
            n_samples=n, temperature=temp,
        )
        if hm.move is None:
            return PolicyMove(move=None, from_model=False, forfeit=True)
        stats["moves"] += 1
        stats["candidates"] += hm.candidates
        stats["scored"] += hm.scored
        if hm.used_value:
            stats["value_picks"] += 1
        else:
            stats["vote_fallbacks"] += 1
        return PolicyMove(move=hm.move, from_model=True, forfeit=False)

    policy.stats = stats  # type: ignore[attr-defined]
    return policy


if __name__ == "__main__":
    main()
