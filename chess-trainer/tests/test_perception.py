"""Tests for the engine-free perception block (task #437).

Three properties have to hold or the experiment cannot be trusted, let alone
shipped:

* **engine-free** -- the block must be buildable at serving time from the
  position alone. Any Stockfish/eval dependency would make it a training-only
  feature, so the tests physically break the engine while building blocks.
* **position-only** -- the same position must render the same block no matter
  how it was reached (or whether a move history exists at all), because the
  control and treatment corpora are supposed to differ by the block and by
  nothing else.
* **frozen layout** -- a golden string pins ``PERCEPTION_LAYOUT_VERSION`` v1.
  If someone edits the text, this test fails and they have to bump the version
  and start a new arm rather than silently invalidating a trained checkpoint.
"""

from __future__ import annotations

import chess
import pytest

from chess_trainer import chess_core, perception


@pytest.fixture(autouse=True)
def _reset_perception_default(monkeypatch):
    """Every test starts from "no process-wide perception default"."""
    monkeypatch.delenv(perception.ENV_VAR, raising=False)
    monkeypatch.setattr(chess_core, "_PERCEPTION_DEFAULT", None)
    yield
    monkeypatch.setattr(chess_core, "_PERCEPTION_DEFAULT", None)


# A spread of positions: opening, tactical middlegame, check, pin, endgame,
# castling rights + ep square, and a mate.
POSITIONS = [
    chess.STARTING_FEN,
    "r1bqkbnr/pppp1ppp/2n5/1B2p3/4P3/5N2/PPPP1PPP/RNBQK2R b KQkq - 3 3",
    "rnbqkbnr/ppp1p1pp/8/3pPp2/8/8/PPPP1PPP/RNBQKBNR w KQkq f6 0 3",
    "r1bqk2r/pppp1ppp/2n2n2/2b1p3/2B1P3/2N2N2/PPPP1PPP/R1BQK2R w KQkq - 6 5",
    "rnb1kbnr/pppp1ppp/8/4p3/6Pq/5P2/PPPPP2P/RNBQKBNR w KQkq - 1 3",  # white in check
    "4k3/8/8/8/8/8/4Q3/4K3 b - - 0 1",                                # endgame
    "8/8/8/8/8/5K1k/8/7R b - - 0 1",                                  # black mated
]


def _board(fen: str) -> chess.Board:
    return chess.Board(fen)


# --------------------------------------------------------------------------- #
# 1. Engine-free
# --------------------------------------------------------------------------- #
def test_block_never_starts_an_engine(monkeypatch):
    """Break every way to reach Stockfish, then build the block anyway."""
    import subprocess

    def _boom(*a, **k):  # pragma: no cover - only runs if the guard fails
        raise AssertionError("perception must not spawn a process/engine")

    monkeypatch.setattr(subprocess, "Popen", _boom)
    monkeypatch.setattr(subprocess, "run", _boom)
    monkeypatch.setattr(chess.engine.SimpleEngine, "popen_uci", staticmethod(_boom))

    for fen in POSITIONS:
        assert perception.perception_block(_board(fen))


def test_module_imports_nothing_that_could_evaluate_a_position():
    """Structural guard against a future "just one little eval" feature.

    The whole module may only depend on python-chess and the standard library
    knobs; an import of ``stockfish_engine`` / ``chess.engine`` / ``subprocess``
    would mean the block is no longer buildable at serving time.
    """
    import ast
    import inspect

    tree = ast.parse(inspect.getsource(perception))
    imported = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported.update(a.name for a in node.names)
        elif isinstance(node, ast.ImportFrom):
            imported.add(node.module or "")
    assert imported == {"__future__", "os", "chess"}, imported


# --------------------------------------------------------------------------- #
# 2. Position-only + deterministic
# --------------------------------------------------------------------------- #
def test_same_position_different_move_order_same_block():
    a = chess.Board()
    for uci in ("g1f3", "g8f6", "d2d4", "d7d5"):
        a.push_uci(uci)
    b = chess.Board()
    for uci in ("d2d4", "d7d5", "g1f3", "g8f6"):
        b.push_uci(uci)
    assert a.board_fen() == b.board_fen()
    assert perception.perception_block(a) == perception.perception_block(b)


def test_history_free_board_renders_the_same_block():
    played = chess.Board()
    for uci in ("e2e4", "e7e5", "g1f3", "b8c6", "f1b5"):
        played.push_uci(uci)
    from_fen = chess.Board(played.fen())
    assert not from_fen.move_stack
    assert perception.perception_block(played) == perception.perception_block(from_fen)


def test_block_is_deterministic():
    for fen in POSITIONS:
        first = perception.perception_block(_board(fen))
        for _ in range(3):
            assert perception.perception_block(_board(fen)) == first


# --------------------------------------------------------------------------- #
# 3. Frozen layout
# --------------------------------------------------------------------------- #
STARTING_BLOCK = """Board (white uppercase):
8 r n b q k b n r
7 p p p p p p p p
6 . . . . . . . .
5 . . . . . . . .
4 . . . . . . . .
3 . . . . . . . .
2 P P P P P P P P
1 R N B Q K B N R
  a b c d e f g h
Mobility: white 20, black 20
Check: none
Attacked white: none
Attacked black: none
Hanging white: none
Hanging black: none
Pinned: none"""


def test_layout_is_frozen():
    assert perception.PERCEPTION_LAYOUT_VERSION == "v1"
    assert perception.perception_block(chess.Board()) == STARTING_BLOCK


# --------------------------------------------------------------------------- #
# 4. The features themselves
# --------------------------------------------------------------------------- #
def test_attack_counts_and_hanging():
    # Black queen on h4 is attacked by g2... no: build it explicitly instead.
    # White knight on e5 is attacked by the d6 pawn and defended by nothing.
    board = chess.Board("4k3/8/3p4/4N3/8/8/8/4K3 b - - 0 1")
    block = perception.perception_block(board)
    assert "Attacked white: e5 N att1 def0" in block
    assert "Hanging white: e5 N" in block
    assert "Hanging black: none" in block


def test_defended_piece_attacked_by_a_cheaper_one_is_still_hanging():
    # Rook on d5 attacked by the e6 pawn, defended by the king: defended, but
    # the cheapest attacker is cheaper than the piece, so it is loose.
    board = chess.Board("4k3/8/4p3/3R4/8/8/8/3K4 w - - 0 1")
    block = perception.perception_block(board)
    assert "Attacked white: d5 R att1 def0" in block
    assert "Hanging white: d5 R" in block


def test_check_and_pin_flags():
    # Black knight on c6 is pinned against its king (e8) by the bishop on b5.
    board = chess.Board("4k3/8/2n5/1B6/8/8/8/4K3 b - - 0 1")
    assert "Pinned: c6 n" in perception.perception_block(board)
    assert "Check: none" in perception.perception_block(board)

    in_check = chess.Board(
        "rnb1kbnr/pppp1ppp/8/4p3/6Pq/5P2/PPPPP2P/RNBQKBNR w KQkq - 1 3"
    )
    assert "Check: white" in perception.perception_block(in_check)


def test_mobility_matches_python_chess_both_sides():
    for fen in POSITIONS:
        board = _board(fen)
        white, black = perception.mobility(board)
        mover = board.legal_moves.count()
        assert (white if board.turn == chess.WHITE else black) == mover
        assert white >= 0 and black >= 0
    # A mated side has no moves at all.
    mated = chess.Board("8/8/8/8/8/5K1k/8/7R b - - 0 1")
    assert mated.is_checkmate()
    assert perception.mobility(mated)[1] == 0


def test_kings_are_never_listed_as_attacked_or_hanging():
    in_check = chess.Board(
        "rnb1kbnr/pppp1ppp/8/4p3/6Pq/5P2/PPPPP2P/RNBQKBNR w KQkq - 1 3"
    )
    block = perception.perception_block(in_check)
    attacked = [ln for ln in block.split("\n") if ln.startswith("Attacked ")]
    hanging = [ln for ln in block.split("\n") if ln.startswith("Hanging ")]
    for line in attacked + hanging:
        assert " K" not in line and " k" not in line


# --------------------------------------------------------------------------- #
# 5. Prompt plumbing: the corpus transform IS the renderer
# --------------------------------------------------------------------------- #
def _played_boards() -> list[chess.Board]:
    board = chess.Board()
    out = [board.copy()]
    for uci in ("e2e4", "c7c5", "g1f3", "d7d6", "d2d4", "c5d4", "f3d4", "g8f6"):
        board.push_uci(uci)
        out.append(board.copy())
    return out


@pytest.mark.parametrize("cot", [False, True])
def test_add_to_prompt_is_byte_identical_to_rendering(cot):
    for board in _played_boards():
        control = chess_core.render_prompt(board, cot=cot, perception=False)
        treatment = chess_core.render_prompt(board, cot=cot, perception=True)
        assert perception.add_to_prompt(control) == treatment


def test_arms_differ_by_exactly_the_block():
    for board in _played_boards():
        control = chess_core.render_prompt(board, perception=False)
        treatment = chess_core.render_prompt(board, perception=True)
        block = perception.perception_block(board)
        assert treatment.replace(block + "\n", "", 1) == control


def test_add_to_prompt_refuses_to_double_apply():
    prompt = chess_core.render_prompt(chess.Board(), perception=True)
    with pytest.raises(ValueError):
        perception.add_to_prompt(prompt)


def test_add_to_prompt_needs_a_fen_line():
    with pytest.raises(ValueError):
        perception.add_to_prompt("no fen here\nBest move (UCI):")


def test_render_prompt_is_off_by_default():
    assert not perception.has_block(chess_core.render_prompt(chess.Board()))


def test_env_flag_turns_the_block_on_process_wide(monkeypatch):
    monkeypatch.setenv(perception.ENV_VAR, "1")
    monkeypatch.setattr(chess_core, "_PERCEPTION_DEFAULT", None)
    assert perception.has_block(chess_core.render_prompt(chess.Board()))
    assert perception.has_block(chess_core.render_prompt(chess.Board(), cot=True))
    chess_core.set_perception_default(False)
    assert not perception.has_block(chess_core.render_prompt(chess.Board()))
