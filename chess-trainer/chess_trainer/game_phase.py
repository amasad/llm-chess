"""
game_phase -- ONE deterministic definition of "which phase is this position?"
=============================================================================

Task #441 trains three *phase specialists* and routes between them at serving
time. That only works if a position is labelled **identically** in two places
that never talk to each other:

* the data builder, which buckets corpus rows into opening / middlegame /
  endgame pools, and
* the serving router, which -- months later, on a live board -- has to pick the
  checkpoint that was trained on this kind of position.

If those two disagree even slightly, every specialist gets served positions it
was not trained on and the experiment measures the mismatch instead of the
capacity trade. So the rule lives here, once, and both sides import it. There is
no second copy anywhere in the tree.

The rule (and why it is shaped like this)
-----------------------------------------
A phase is a *rule over ply count and material* -- deliberately not a learned or
model-based classifier (out of scope for #441, and a learned router would
confound the verdict with the router's own quality).

* **Endgame first, on material alone.** ``men <= 12`` OR non-pawn material
  ``<= 20``. Queens-off-plus-a-rook-each is an endgame at move 18 just as much as
  at move 60, so the material test outranks the clock. Two rooks + two bishops
  (2*5 + 2*3 = 16) is in; a queen + rook per side (2*14 = 28) is not.
* **Opening second, on the clock AND material.** ``ply < 20`` AND near-full
  material (``npm >= 52``, ``men >= 28``). The material half matters: a queen
  trade on move 6 is not an opening position any more, whatever the move number
  says, and we would rather hand that to the middlegame specialist.
* **Everything else is middlegame** -- the residual bucket by construction, so
  every legal position gets exactly one label and no position gets none.

Ply is derived from the FEN move counters (``fullmove``/side to move), NOT from
``len(board.move_stack)``. A corpus row is a bare FEN with no history, while the
serving router holds a board with a full move stack; deriving ply the same way
from the same field is what makes the two agree byte-for-byte.

Caveat, stated plainly because it lands in the verdict: the public Lichess-eval
corpus ships counter-normalised FENs and our builder resamples plausible
counters onto them (``public_data_pipeline.resample_counters``). So the ply axis
of a corpus label is the resampled counter, not the ply the position truly
occurred at. The router reads exactly that same token off the live FEN, so
training and serving still agree -- but "ply" here means "the ply this FEN
claims", and the material half of the rule is the part that is ground truth.

Thresholds are env-overridable (``GAME_PHASE_*``) purely so a sweep can move
them; every default is the definition of record.
"""

from __future__ import annotations

import os
from dataclasses import dataclass

import chess

# The three phases, in board order. Anything iterating phases uses this tuple so
# reports, pools and router specs can never drift out of sync.
PHASES: tuple[str, str, str] = ("opening", "middlegame", "endgame")

# Non-pawn material weights. Kings are not counted (always present) and pawns
# are deliberately excluded: a pawn-heavy position with no pieces is an endgame,
# and counting pawns would hide that. Full board = 62.
_PIECE_VALUES: dict[chess.PieceType, int] = {
    chess.QUEEN: 9,
    chess.ROOK: 5,
    chess.BISHOP: 3,
    chess.KNIGHT: 3,
}
STARTING_NON_PAWN_MATERIAL = 62
STARTING_MEN = 32


def _int_env(name: str, default: int) -> int:
    raw = os.environ.get(name, "").strip()
    return int(raw) if raw else default


@dataclass(frozen=True)
class PhaseBoundaries:
    """The four numbers that define the split. Reported next to every result so
    a verdict can never be read without the rule that produced it."""

    opening_max_ply: int
    opening_min_non_pawn_material: int
    opening_min_men: int
    endgame_max_non_pawn_material: int
    endgame_max_men: int

    def as_dict(self) -> dict:
        return {
            "opening_max_ply": self.opening_max_ply,
            "opening_min_non_pawn_material": self.opening_min_non_pawn_material,
            "opening_min_men": self.opening_min_men,
            "endgame_max_non_pawn_material": self.endgame_max_non_pawn_material,
            "endgame_max_men": self.endgame_max_men,
        }

    def describe(self) -> str:
        return (
            f"endgame: men<={self.endgame_max_men} or npm<="
            f"{self.endgame_max_non_pawn_material}; "
            f"opening: ply<{self.opening_max_ply} and npm>="
            f"{self.opening_min_non_pawn_material} and men>="
            f"{self.opening_min_men}; else middlegame"
        )


def boundaries() -> PhaseBoundaries:
    """The live boundaries (env-overridable, defaults are the definition)."""
    return PhaseBoundaries(
        opening_max_ply=_int_env("GAME_PHASE_OPENING_PLIES", 20),
        opening_min_non_pawn_material=_int_env("GAME_PHASE_OPENING_NPM", 52),
        opening_min_men=_int_env("GAME_PHASE_OPENING_MEN", 28),
        endgame_max_non_pawn_material=_int_env("GAME_PHASE_ENDGAME_NPM", 20),
        endgame_max_men=_int_env("GAME_PHASE_ENDGAME_MEN", 12),
    )


# --------------------------------------------------------------------------- #
# Position features
# --------------------------------------------------------------------------- #
def non_pawn_material(board: chess.Board) -> int:
    """Total Q/R/B/N material on the board for both sides (start: 62)."""
    total = 0
    for piece_type, value in _PIECE_VALUES.items():
        total += value * len(board.pieces(piece_type, chess.WHITE))
        total += value * len(board.pieces(piece_type, chess.BLACK))
    return total


def men(board: chess.Board) -> int:
    """Pieces on the board, kings and pawns included (start: 32)."""
    return chess.popcount(board.occupied)


def ply_of(board: chess.Board) -> int:
    """Half-moves elapsed, read off the FEN counters.

    ``fullmove_number`` starts at 1 and increments after Black moves, so ply is
    ``2*(fullmove - 1)`` plus one if Black is to move. Deliberately NOT
    ``len(board.move_stack)``: a corpus FEN has no move stack, and a live board
    that was set up from a FEN would disagree with the row it came from."""
    return 2 * (board.fullmove_number - 1) + (0 if board.turn == chess.WHITE else 1)


# --------------------------------------------------------------------------- #
# The rule
# --------------------------------------------------------------------------- #
def phase_of(board: chess.Board, limits: PhaseBoundaries | None = None) -> str:
    """Label ``board`` as ``"opening"`` / ``"middlegame"`` / ``"endgame"``.

    Total: every legal position gets exactly one label. The order of the tests
    IS the definition -- material-driven endgame outranks a low move number."""
    lim = limits or boundaries()
    npm = non_pawn_material(board)
    n_men = men(board)
    if n_men <= lim.endgame_max_men or npm <= lim.endgame_max_non_pawn_material:
        return "endgame"
    if (
        ply_of(board) < lim.opening_max_ply
        and npm >= lim.opening_min_non_pawn_material
        and n_men >= lim.opening_min_men
    ):
        return "opening"
    return "middlegame"


def phase_of_fen(fen: str, limits: PhaseBoundaries | None = None) -> str:
    """:func:`phase_of` for a bare FEN string (the data-builder entry point).

    Reads the three features straight off the FEN text instead of building a
    ``chess.Board``: the pool builder labels millions of rows and board
    construction dominates that scan by ~20x. This is a *derived* fast path,
    not a second definition -- ``tests/test_game_phase.py`` asserts it agrees
    with :func:`phase_of` position-for-position over played-out games, and any
    change to the rule above must keep that test green.
    """
    lim = limits or boundaries()
    parts = fen.split()
    placement = parts[0]
    n_men = 0
    npm = 0
    for ch in placement:
        if not ch.isalpha():
            continue
        n_men += 1
        upper = ch.upper()
        if upper == "Q":
            npm += 9
        elif upper == "R":
            npm += 5
        elif upper in ("B", "N"):
            npm += 3
    if n_men <= lim.endgame_max_men or npm <= lim.endgame_max_non_pawn_material:
        return "endgame"
    turn_white = len(parts) < 2 or parts[1] == "w"
    fullmove = int(parts[5]) if len(parts) > 5 and parts[5].isdigit() else 1
    ply = 2 * (fullmove - 1) + (0 if turn_white else 1)
    if (
        ply < lim.opening_max_ply
        and npm >= lim.opening_min_non_pawn_material
        and n_men >= lim.opening_min_men
    ):
        return "opening"
    return "middlegame"


# --------------------------------------------------------------------------- #
# Timelines -- used by the transition check, not by training or serving
# --------------------------------------------------------------------------- #
def phase_timeline(moves: list[str], limits: PhaseBoundaries | None = None) -> list[str]:
    """Phase of the position *before* each ply of a game, from its UCI moves.

    ``timeline[i]`` is the phase the side to move faced at ply ``i``, so it
    lines up with the ply index recorded on a bench move record."""
    lim = limits or boundaries()
    board = chess.Board()
    out = [phase_of(board, lim)]
    for uci in moves:
        try:
            board.push(chess.Move.from_uci(uci))
        except (ValueError, AssertionError):
            break
        out.append(phase_of(board, lim))
    return out[:-1] if moves else out


def handoff_plies(moves: list[str], limits: PhaseBoundaries | None = None) -> list[int]:
    """Plies at which the label changes -- i.e. where a router hands over.

    A ply ``p`` is a handoff when the phase at ``p`` differs from the phase at
    ``p-1``: the first ply the *new* specialist would be asked to move in."""
    timeline = phase_timeline(moves, limits)
    return [i for i in range(1, len(timeline)) if timeline[i] != timeline[i - 1]]


def distance_to_handoff(ply: int, handoffs: list[int]) -> int | None:
    """Signed distance from ``ply`` to the nearest handoff (negative = before).

    ``None`` when the game never changes phase, which is the honest answer for
    a game the router would have played with a single specialist throughout."""
    if not handoffs:
        return None
    return min((ply - h for h in handoffs), key=abs)
