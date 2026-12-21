"""
perception.py -- the engine-free "what the board looks like" prompt block
=========================================================================

Task #437. Every training row and every serving prompt this project has ever
built contains exactly three things: the move history, the FEN and the side to
move (:mod:`chess_trainer.chess_core`). ``docs/01-representation.md`` asserts
that the prompt format is not the strength lever -- but that claim has never
been A/B tested, while every residual failure mode we still measure (confident
picks that hang a piece, pseudo-legal-into-check choices, blunders that spike
when the model is already winning) looks like a *perception* failure rather
than a judgement failure.

A FEN is a run-length-encoded string. "Which squares does that bishop see" has
to be re-derived, from scratch, by attention, on every single token. This
module hands the model the derived view instead:

* an 8x8 **board diagram** (one square per token position),
* per-piece **attacker/defender counts** for every attacked piece, both sides,
* the **hanging** pieces on both sides,
* **mobility** (legal move counts) for both sides, and
* **check** and absolute-**pin** flags.

Three hard rules, because the block has to survive a promotion decision:

1. **No engine, ever.** Everything here is computed by python-chess from the
   position alone (`board.attackers`, `board.is_pinned`, `board.legal_moves`).
   No Stockfish, no cached evaluation, no cp label. A block that needed an
   engine could be built for training rows but never at serving, so the
   experiment could not ship. ``tests/test_perception.py`` enforces this.
2. **Position-only.** The block is a pure function of the *position* (the
   piece placement, side to move, castling rights and ep square) -- never of
   the move history, the clock, or anything the caller happens to know. The
   same position reached by different move orders renders the same block.
3. **The layout is frozen.** ``PERCEPTION_LAYOUT_VERSION`` names it. Changing
   the text mid-experiment silently invalidates the A/B and any checkpoint
   trained on the old layout, so a change means a new version string and a new
   arm -- not an edit.

Out of scope by design (see the task): no evaluation-derived feature, and no
legal-move list (the harness-enumerated pick lane was tried and closed --
``docs/research/PICK_VERDICT.md``). This is about *perception*, not candidate
enumeration.
"""

from __future__ import annotations

import os

import chess

# The frozen identity of the text layout below. Corpus builds and checkpoint
# registrations record it, so a checkpoint can never be served with a layout it
# was not trained on without the mismatch being visible.
PERCEPTION_LAYOUT_VERSION = "v1"

# Turns the block on for every ``chess_core.render_prompt`` call in the
# process (corpus builds, the in-training bench, wide bench, the ladder).
# Serving does NOT use this: the webapp decides per checkpoint, from the
# registry (a perception checkpoint and a plain one can be served side by
# side). Default off -- every existing lineage keeps its prompt byte-identical.
ENV_VAR = "CHESS_PERCEPTION"

# The header line of the block. Also the marker used to detect a prompt that
# already carries a block (so the corpus transform can never double-apply).
_HEADER = "Board (white uppercase):"

_FEN_PREFIX = "FEN: "

# Static piece values, used for exactly one thing: deciding whether an attacked
# piece is "hanging" (below). Deliberately the textbook 1/3/3/5/9 -- this is a
# naming rule for a static feature, not a position evaluation.
_PIECE_VALUE = {
    chess.PAWN: 1,
    chess.KNIGHT: 3,
    chess.BISHOP: 3,
    chess.ROOK: 5,
    chess.QUEEN: 9,
    chess.KING: 100,
}

_COLOR_NAME = {chess.WHITE: "white", chess.BLACK: "black"}


def enabled_from_env(default: bool = False) -> bool:
    """Whether this process should render perception prompts by default."""
    raw = os.environ.get(ENV_VAR)
    if raw is None or raw == "":
        return default
    return raw not in ("0", "false", "False", "no", "No")


# --------------------------------------------------------------------------- #
# The pieces of the block
# --------------------------------------------------------------------------- #
def board_diagram(board: chess.Board) -> list[str]:
    """The 8x8 diagram, rank 8 down to rank 1, plus a file legend.

    One space between squares so every square is its own token position -- the
    whole point is to spare the model from decoding run-length FEN digits.
    """
    lines = []
    for rank in range(7, -1, -1):
        squares = []
        for file in range(8):
            piece = board.piece_at(chess.square(file, rank))
            squares.append(piece.symbol() if piece else ".")
        lines.append(f"{rank + 1} " + " ".join(squares))
    lines.append("  " + " ".join("abcdefgh"))
    return lines


def _attack_map(board: chess.Board, color: chess.Color) -> list[tuple[str, int, int]]:
    """``(entry, attackers, defenders)`` for every attacked piece of ``color``.

    Kings are excluded: an attacked king is check, which the block reports on
    its own line, and "hanging K" would be nonsense. Sorted by square index so
    the text is deterministic.
    """
    out = []
    for square in chess.SQUARES:
        piece = board.piece_at(square)
        if piece is None or piece.color != color or piece.piece_type == chess.KING:
            continue
        attackers = board.attackers(not color, square)
        if not attackers:
            continue
        defenders = board.attackers(color, square)
        out.append(
            (
                f"{chess.square_name(square)} {piece.symbol()} "
                f"att{len(attackers)} def{len(defenders)}",
                square,
                piece.piece_type,
            )
        )
    return out


def _is_hanging(board: chess.Board, square: int, piece: chess.Piece) -> bool:
    """Static "this piece is loose" test -- no engine, no search.

    True when the piece is attacked AND either nothing defends it, or its
    cheapest attacker is worth less than the piece itself (a trade that loses
    material by the textbook values). It is a *feature*, not a verdict: a real
    exchange evaluation would need a search, which this module must not do.
    """
    attackers = board.attackers(not piece.color, square)
    if not attackers:
        return False
    if not board.attackers(piece.color, square):
        return True
    cheapest = min(
        _PIECE_VALUE[board.piece_at(a).piece_type] for a in attackers
    )
    return cheapest < _PIECE_VALUE[piece.piece_type]


def _hanging(board: chess.Board, color: chess.Color) -> list[str]:
    out = []
    for square in chess.SQUARES:
        piece = board.piece_at(square)
        if piece is None or piece.color != color or piece.piece_type == chess.KING:
            continue
        if _is_hanging(board, square, piece):
            out.append(f"{chess.square_name(square)} {piece.symbol()}")
    return out


def mobility(board: chess.Board) -> tuple[int, int]:
    """Legal move counts ``(white, black)`` for the position.

    The side that is *not* to move gets its count from a turn-flipped copy --
    a hypothetical, not a null move. One correction is needed there: when the
    side to move is in check, the flipped position lets the opponent "capture"
    the king (python-chess only filters moves that endanger the *mover's* own
    king), so those non-moves are excluded. The move stack is dropped so the
    count cannot depend on history.
    """
    counts = {}
    counts[board.turn] = board.legal_moves.count()
    other = board.copy(stack=False)
    other.turn = not board.turn
    if board.is_check():
        counts[other.turn] = sum(
            1
            for m in other.legal_moves
            if other.piece_type_at(m.to_square) != chess.KING
        )
    else:
        counts[other.turn] = other.legal_moves.count()
    return counts[chess.WHITE], counts[chess.BLACK]


def _pinned(board: chess.Board) -> list[str]:
    """Absolutely pinned pieces (both colours), lowest square first.

    Colour is already carried by the piece symbol's case, so one line covers
    both sides.
    """
    out = []
    for square in chess.SQUARES:
        piece = board.piece_at(square)
        if piece is None or piece.piece_type == chess.KING:
            continue
        if board.is_pinned(piece.color, square):
            out.append(f"{chess.square_name(square)} {piece.symbol()}")
    return out


def _join(entries: list[str]) -> str:
    return ", ".join(entries) if entries else "none"


# --------------------------------------------------------------------------- #
# The block
# --------------------------------------------------------------------------- #
def perception_block(board: chess.Board) -> str:
    """The frozen ``v1`` perception block for ``board`` (no trailing newline).

    Pure, deterministic, engine-free, and a function of the position only.
    """
    white_mob, black_mob = mobility(board)
    lines = [_HEADER]
    lines += board_diagram(board)
    lines.append(f"Mobility: white {white_mob}, black {black_mob}")
    lines.append(
        f"Check: {_COLOR_NAME[board.turn]}" if board.is_check() else "Check: none"
    )
    for color in (chess.WHITE, chess.BLACK):
        entries = [e for e, _, _ in _attack_map(board, color)]
        lines.append(f"Attacked {_COLOR_NAME[color]}: {_join(entries)}")
    for color in (chess.WHITE, chess.BLACK):
        lines.append(f"Hanging {_COLOR_NAME[color]}: {_join(_hanging(board, color))}")
    lines.append(f"Pinned: {_join(_pinned(board))}")
    return "\n".join(lines)


def has_block(prompt: str) -> bool:
    """True when ``prompt`` already carries a perception block."""
    return _HEADER in prompt


def fen_from_prompt(prompt: str) -> str:
    """The FEN a rendered prompt describes (the one line every format shares)."""
    for line in prompt.split("\n"):
        if line.startswith(_FEN_PREFIX):
            return line[len(_FEN_PREFIX):].strip()
    raise ValueError("prompt has no 'FEN: ' line; cannot build a perception block")


def add_to_prompt(prompt: str) -> str:
    """Insert the block into an already-rendered prompt, from its FEN alone.

    This is how the treatment corpus is built: a control row's prompt goes in,
    the *same* row with the block goes out, so control and treatment differ by
    exactly the block and nothing else (same positions, same histories, same
    completions, same row order). It is byte-identical to rendering the prompt
    with ``perception=True`` in the first place -- ``tests/test_perception.py``
    pins that equality for both the terse and the CoT prompt.
    """
    if has_block(prompt):
        raise ValueError("prompt already carries a perception block")
    board = chess.Board(fen_from_prompt(prompt))
    head, sep, tail = prompt.rpartition("\n")
    if not sep:
        raise ValueError("prompt has no final answer line to insert before")
    return f"{head}\n{perception_block(board)}\n{tail}"
