"""Task #441: the phase definition is shared, total, and fast-path-exact.

The whole experiment rests on the data builder and the serving router labelling
a position identically. These tests pin that: one rule, one label per position,
and the FEN fast path the million-row pool scan uses must agree with the
board-based definition move for move.
"""

from __future__ import annotations

import random

import chess
import pytest

from chess_trainer import game_phase as gp


def test_every_position_gets_exactly_one_phase():
    """Totality: the rule is a partition, not a filter."""
    board = chess.Board()
    rng = random.Random(441)
    for _ in range(400):
        assert gp.phase_of(board) in gp.PHASES
        if board.is_game_over():
            board = chess.Board()
            continue
        board.push(rng.choice(list(board.legal_moves)))


def test_start_position_is_opening():
    assert gp.phase_of(chess.Board()) == "opening"


def test_bare_kings_and_pawns_is_endgame():
    """No pieces at all -- the material test must fire regardless of ply."""
    assert gp.phase_of_fen("4k3/8/8/8/8/8/4P3/4K3 w - - 0 60") == "endgame"
    # ... and at move 3, where the clock would say "opening".
    assert gp.phase_of_fen("4k3/8/8/8/8/8/4P3/4K3 w - - 0 3") == "endgame"


def test_material_outranks_the_clock():
    """Queens off on move 6 is not an opening position any more."""
    # Both queens traded off (npm 44 < 52) but everything else home.
    fen = "rnb1kbnr/pppppppp/8/8/8/8/PPPPPPPP/RNB1KBNR w KQkq - 0 6"
    assert gp.non_pawn_material(chess.Board(fen)) == 44
    assert gp.phase_of_fen(fen) == "middlegame"


def test_late_full_material_is_middlegame_not_opening():
    """Full material but past the opening window -> middlegame."""
    fen = chess.Board().fen().replace(" 0 1", " 0 30")
    assert gp.phase_of_fen(fen) == "middlegame"


def test_endgame_boundary_is_where_it_says_it_is():
    lim = gp.boundaries()
    # Two rooks + two bishops each side = 2*(10+6) = 32 -> not endgame by npm,
    # and 20 men -> not endgame by men either.
    fen = "r1b1kb1r/pppppppp/8/8/8/8/PPPPPPPP/R1B1KB1R w KQkq - 0 20"
    board = chess.Board(fen)
    assert gp.non_pawn_material(board) == 32
    assert gp.phase_of(board) == "middlegame"
    # A rook + bishop each side = 2*8 = 16 <= 20 -> endgame.
    fen2 = "r3kb2/pppppppp/8/8/8/8/PPPPPPPP/R3KB2 w Qq - 0 20"
    assert gp.non_pawn_material(chess.Board(fen2)) == 16
    assert gp.non_pawn_material(chess.Board(fen2)) <= lim.endgame_max_non_pawn_material
    assert gp.phase_of_fen(fen2) == "endgame"


def test_men_test_catches_pawnless_piece_endings():
    """12 men or fewer is an endgame even with a queen each side."""
    fen = "3qk3/8/8/8/8/8/3P4/3QK3 w - - 0 25"
    board = chess.Board()
    board.set_fen(fen)
    assert gp.men(board) <= gp.boundaries().endgame_max_men
    assert gp.phase_of(board) == "endgame"


def test_ply_comes_from_the_fen_counters_not_the_move_stack():
    """A board set up from a FEN must label the same as the FEN it came from.

    This is the property that makes a corpus row and a live board agree: the
    corpus has no move stack at all."""
    played = chess.Board()
    rng = random.Random(7)
    for _ in range(24):
        played.push(rng.choice(list(played.legal_moves)))
    reloaded = chess.Board(played.fen())
    assert reloaded.move_stack == []
    assert gp.ply_of(played) == gp.ply_of(reloaded) == 24
    assert gp.phase_of(played) == gp.phase_of(reloaded)


def test_fast_fen_path_matches_the_board_definition():
    """The pool builder's fast path is a derived implementation, not a fork."""
    rng = random.Random(1441)
    checked = 0
    for game in range(30):
        board = chess.Board()
        for _ in range(120):
            if board.is_game_over():
                break
            fen = board.fen()
            assert gp.phase_of_fen(fen) == gp.phase_of(board), fen
            checked += 1
            board.push(rng.choice(list(board.legal_moves)))
    assert checked > 1000


def test_fast_fen_path_matches_on_counter_normalised_fens():
    """Corpus FENs may carry ``0 1`` counters; both paths must still agree."""
    rng = random.Random(99)
    board = chess.Board()
    for _ in range(60):
        if board.is_game_over():
            break
        normalised = " ".join(board.fen().split()[:4]) + " 0 1"
        assert gp.phase_of_fen(normalised) == gp.phase_of(chess.Board(normalised))
        board.push(rng.choice(list(board.legal_moves)))


def test_boundaries_are_env_overridable(monkeypatch):
    monkeypatch.setenv("GAME_PHASE_OPENING_PLIES", "4")
    assert gp.boundaries().opening_max_ply == 4
    fen = chess.Board().fen().replace(" 0 1", " 0 6")
    assert gp.phase_of_fen(fen) == "middlegame"


def test_phase_timeline_lines_up_with_ply_indices():
    board = chess.Board()
    rng = random.Random(3)
    moves = []
    for _ in range(40):
        if board.is_game_over():
            break
        mv = rng.choice(list(board.legal_moves))
        moves.append(mv.uci())
        board.push(mv)
    timeline = gp.phase_timeline(moves)
    assert len(timeline) == len(moves)
    # timeline[i] must equal the phase of the position *before* ply i.
    replay = chess.Board()
    for i, uci in enumerate(moves):
        assert timeline[i] == gp.phase_of(replay)
        replay.push(chess.Move.from_uci(uci))


def test_handoffs_are_the_plies_where_the_label_changes():
    # Scholar's-mate-ish opening then a forced queen trade: opening -> middlegame.
    moves = ["e2e4", "e7e5", "g1f3", "b8c6", "f1c4", "g8f6", "d2d3", "f8c5",
             "e1g1", "e8g8", "c1e3", "c5e3", "f2e3", "d7d6", "b1c3", "c8g4",
             "d1d2", "g4f3", "f1f3", "f6g4", "f3f1", "d8h4"]
    timeline = gp.phase_timeline(moves)
    handoffs = gp.handoff_plies(moves)
    assert timeline[0] == "opening"
    for h in handoffs:
        assert timeline[h] != timeline[h - 1]
    assert all(0 < h < len(timeline) for h in handoffs)


def test_distance_to_handoff_is_signed_and_nearest():
    assert gp.distance_to_handoff(10, []) is None
    assert gp.distance_to_handoff(10, [12]) == -2
    assert gp.distance_to_handoff(14, [12]) == 2
    assert gp.distance_to_handoff(13, [12, 40]) == 1
    assert gp.distance_to_handoff(39, [12, 40]) == -1


@pytest.mark.parametrize("fen,expected", [
    (chess.STARTING_FEN, "opening"),
    ("rnbqkbnr/pp1ppppp/8/2p5/4P3/5N2/PPPP1PPP/RNBQKB1R b KQkq - 1 2", "opening"),
    # Move 10, castled and developed, but nothing traded: still inside the
    # opening window by the clock AND by material. Borderline by feel, and
    # that is exactly why the boundary is written down instead of eyeballed.
    ("r2q1rk1/ppp2ppp/2n1bn2/3pp3/8/2NPPN2/PPPQBPPP/R3K2R w KQ - 0 10", "opening"),
    # Same shape two moves later: past ply 20 -> middlegame.
    ("r2q1rk1/ppp2ppp/2n1bn2/3pp3/8/2NPPN2/PPPQBPPP/R3K2R w KQ - 0 12", "middlegame"),
    ("8/5pk1/6p1/8/8/6P1/5PK1/8 w - - 0 40", "endgame"),
])
def test_reference_positions(fen, expected):
    assert gp.phase_of_fen(fen) == expected
    assert gp.phase_of(chess.Board(fen)) == expected
