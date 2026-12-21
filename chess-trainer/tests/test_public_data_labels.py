"""Label-integrity tests for the public-data SFT pipelines.

Both public pipelines turn *someone else's* labels into our training targets:

* :mod:`chess_trainer.public_data_pipeline` reads the best move off a Lichess eval
  row's principal variation, and
* :mod:`chess_trainer.tablebase_pipeline` reads the game-theoretically optimal move
  off a Syzygy tablebase.

A silent bug in either -- a mis-normalised FEN, the wrong PV token, a non-optimal
tablebase move -- would poison SFT with *illegal or wrong* best moves, and we'd
only notice as degraded completion many training runs later. These tests pin the
one invariant that matters most: **every emitted label is a legal move in its
FEN**, plus the specific correctness rules the docstrings promise (deepest-PV
first token for Lichess; WDL+DTZ optimality for Syzygy).

The Lichess tests never touch the network -- the ~20GB stream is replaced by an
in-memory fake. The Syzygy tests need real tablebases, but only the *tiny* 3-man
files (a few KB total); a session fixture fetches them once and the whole Syzygy
group skips cleanly when offline.
"""

from __future__ import annotations

import json
import urllib.request

import chess
import chess.syzygy
import pytest

from chess_trainer import chess_core
from chess_trainer import public_data_pipeline as pub
from chess_trainer import tablebase_pipeline as endgame
from chess_trainer.data_pipeline import Example


@pytest.fixture(autouse=True)
def _isolate_cache(tmp_path, monkeypatch):
    """Keep every test hermetic.

    Both pipelines cache by default, so tests that share a ``source`` string
    would otherwise pollute each other through the real on-disk cache (e.g. a
    prior test's rows being served to a later one), and a provisioned
    object-storage bucket would be touched. Point the caches at a private tmp
    dir and disable the object-storage backend.
    """
    monkeypatch.setenv("PUBLIC_CACHE_DIR", str(tmp_path / "cache"))
    monkeypatch.setenv("ENDGAME_CACHE_DIR", str(tmp_path / "cache"))
    monkeypatch.setenv("DATASET_OBJECT_STORAGE", "0")


# --------------------------------------------------------------------------- #
# Shared assertion: a label is only usable if it is a legal move in its FEN.
# --------------------------------------------------------------------------- #
def _assert_label_is_legal(ex: Example) -> chess.Move:
    """Every guarantee both pipelines make reduces to this one check."""
    board = chess.Board(ex.fen)
    assert board.is_valid(), f"emitted FEN is not a valid position: {ex.fen}"
    move = chess.Move.from_uci(ex.best_move)
    assert move in board.legal_moves, (
        f"labelled move {ex.best_move} is ILLEGAL in {ex.fen}"
    )
    # The trained strings must round-trip to the same move, or SFT learns a target
    # that disagrees with the recorded best_move.
    assert ex.completion == chess_core.render_completion(move)
    assert ex.prompt == chess_core.render_prompt(board)
    return move


# ===========================================================================
# Lichess public-evaluations pipeline
# ===========================================================================
def test_four_field_lichess_fen_is_normalized():
    """A 4-field eval FEN gains neutral clocks and parses to a valid board."""
    board = pub._board_from_lichess_fen(
        "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq -"
    )
    assert board is not None
    # python-chess round-trips to a full six-field FEN.
    assert len(board.fen().split()) == 6
    assert board.fen().endswith(" 0 1")


def test_five_field_lichess_fen_is_normalized():
    """A 5-field FEN (halfmove but no fullmove) gets a fullmove number appended."""
    board = pub._board_from_lichess_fen(
        "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 3"
    )
    assert board is not None
    assert len(board.fen().split()) == 6


def test_corrupt_and_invalid_fens_are_rejected():
    """Neither an unparseable string nor a parseable-but-illegal position survives."""
    assert pub._board_from_lichess_fen("not a fen at all") is None
    # Parseable layout, illegal position: two white kings.
    assert pub._board_from_lichess_fen("K6k/8/8/8/8/8/8/K7 w - -") is None
    # Parseable layout, illegal position: a pawn on the back rank.
    assert pub._board_from_lichess_fen("P6k/8/8/8/8/8/8/K7 w - -") is None


def test_best_move_reads_first_token_of_deepest_pv():
    """The label is pvs[0].line[0] of the *deepest* analysis, not a shallower one."""
    board = chess.Board()  # start position
    evals = [
        # Shallow analysis prefers d2d4 -- must be ignored.
        {"depth": 12, "pvs": [{"cp": 20, "line": "d2d4 d7d5"}]},
        # Deepest analysis prefers e2e4 (best line first) -- this is the label.
        {"depth": 40, "pvs": [{"cp": 30, "line": "e2e4 e7e5"},
                              {"cp": 10, "line": "g1f3 d7d5"}]},
    ]
    move = pub._best_move_from_evals(evals, board)
    assert move == chess.Move.from_uci("e2e4")


def test_best_move_rejects_illegal_pv_token():
    """A malformed / illegal first PV token yields no label (never a bad one)."""
    board = chess.Board()
    # e2e5 is not a legal first move from the start position.
    assert pub._best_move_from_evals([{"depth": 40, "pvs": [{"line": "e2e5"}]}], board) is None
    # Garbage token that isn't even UCI.
    assert pub._best_move_from_evals([{"depth": 40, "pvs": [{"line": "hello"}]}], board) is None
    # No pvs / empty line -> no label.
    assert pub._best_move_from_evals([{"depth": 40, "pvs": []}], board) is None
    assert pub._best_move_from_evals([{"depth": 40, "pvs": [{"line": ""}]}], board) is None


# A hand-built fake of the Lichess eval stream, exercising every accept/reject path.
_FAKE_LICHESS_ROWS = [
    # (A) 4-field FEN, deep, legal -> ACCEPT (best e2e4 from deepest eval).
    {"fen": "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq -",
     "evals": [{"depth": 15, "pvs": [{"line": "d2d4 d7d5"}]},
               {"depth": 45, "pvs": [{"line": "e2e4 c7c5"}]}]},
    # (B) A different real position, deep, legal -> ACCEPT.
    {"fen": "rnbqkbnr/pp1ppppp/8/2p5/4P3/8/PPPP1PPP/RNBQKBNR w KQkq -",
     "evals": [{"depth": 32, "pvs": [{"line": "g1f3 d7d6"}]}]},
    # (C) Same normalized FEN as (A) -> REJECT as duplicate.
    {"fen": "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq -",
     "evals": [{"depth": 50, "pvs": [{"line": "e2e4"}]}]},
    # (D) Depth below the gate -> REJECT (weak label).
    {"fen": "r1bqkbnr/pppp1ppp/2n5/4p3/4P3/5N2/PPPP1PPP/RNBQKB1R w KQkq -",
     "evals": [{"depth": 8, "pvs": [{"line": "f1b5 a7a6"}]}]},
    # (E) Deep enough but illegal PV token -> REJECT.
    {"fen": "r1bqkbnr/pppp1ppp/2n5/4p3/4P3/5N2/PPPP1PPP/RNBQKB1R w KQkq -",
     "evals": [{"depth": 40, "pvs": [{"line": "e1e3"}]}]},
    # (F) Corrupt row (no evals) -> REJECT.
    {"fen": "8/8/8/8/8/8/8/8 w - -"},
]


def test_generate_examples_emits_only_legal_deduped_labels(monkeypatch):
    """End-to-end over a fake stream: every accepted row is a legal, unique label."""
    lines = [json.dumps(r) for r in _FAKE_LICHESS_ROWS]
    monkeypatch.setattr(pub, "_open_public_stream", lambda src: iter(lines))

    examples = list(pub.generate_examples(max_positions=100, min_depth=20, source="fake"))

    # Only rows (A) and (B) survive: dup, shallow, illegal and corrupt are dropped.
    assert len(examples) == 2

    fens = set()
    for ex in examples:
        _assert_label_is_legal(ex)
        assert len(ex.fen.split()) == 6, "emitted FEN must be normalized to six fields"
        fens.add(ex.fen)
    assert len(fens) == len(examples), "generate_examples must dedupe by FEN"

    # Row (A)'s label is the deepest eval's first token, not the shallow one.
    row_a = next(e for e in examples if e.fen.startswith("rnbqkbnr/pppppppp"))
    assert row_a.best_move == "e2e4"


def test_generate_examples_respects_seen_fens(monkeypatch):
    """A FEN already in seen_fens is never re-emitted (composes with prior corpus)."""
    lines = [json.dumps(_FAKE_LICHESS_ROWS[0])]
    monkeypatch.setattr(pub, "_open_public_stream", lambda src: iter(lines))
    board = pub._board_from_lichess_fen(_FAKE_LICHESS_ROWS[0]["fen"])
    seen = {board.fen()}

    examples = list(
        pub.generate_examples(max_positions=100, min_depth=20, source="fake", seen_fens=seen)
    )
    assert examples == []


# ===========================================================================
# Syzygy tablebase pipeline
# ===========================================================================
# Only the 3-man material we can source from tiny tablebase files. Restricting to
# 3-man keeps every child position in-table too (captures drop to KvK, which we
# just skip), so these tests need only a few KB of downloads.
_THREE_MAN_SIGNATURES = [
    ((chess.QUEEN,), ()),
    ((chess.ROOK,), ()),
    ((chess.PAWN,), ()),
    ((chess.BISHOP,), ()),
    ((chess.KNIGHT,), ()),
]
_THREE_MAN_FILES = ["KQvK", "KRvK", "KPvK", "KBvK", "KNvK"]


@pytest.fixture(scope="session")
def syzygy3(tmp_path_factory):
    """A dir holding the tiny 3-man Syzygy files; skips the group when offline."""
    d = tmp_path_factory.mktemp("syzygy3")
    try:
        for name in _THREE_MAN_FILES:
            for base, ext in ((endgame._WDL_URL, "rtbw"), (endgame._DTZ_URL, "rtbz")):
                dst = d / f"{name}.{ext}"
                urllib.request.urlretrieve(base + f"{name}.{ext}", str(dst))
                if dst.stat().st_size == 0:
                    pytest.skip(f"empty tablebase download: {name}.{ext}")
    except Exception as e:  # offline / mirror down -> skip, don't fail.
        pytest.skip(f"could not fetch 3-man Syzygy tables: {e}")
    return str(d)


def _reference_optimal_moves(tb: chess.syzygy.Tablebase, board: chess.Board) -> set[str]:
    """Independently compute the set of WDL+DTZ-optimal moves per the documented rule.

    Mirrors the *spec* (not the implementation): keep the moves that maximise our
    resulting WDL; among those, when winning keep the smallest |DTZ| (convert
    fastest), when losing the largest |DTZ| (resist longest), when drawn keep all.
    Returns UCI strings; a set because ties are legitimate.
    """
    scored: list[tuple[int, int, str]] = []
    for mv in board.legal_moves:
        board.push(mv)
        try:
            child_wdl = tb.probe_wdl(board)
            child_dtz = tb.probe_dtz(board)
        except (KeyError, ValueError):
            board.pop()
            continue
        board.pop()
        scored.append((-child_wdl, abs(child_dtz), mv.uci()))
    assert scored, "reference found no probeable move"
    best_wdl = max(w for w, _, _ in scored)
    contenders = [(d, u) for w, d, u in scored if w == best_wdl]
    if best_wdl > 0:  # winning: fastest conversion
        best_dtz = min(d for d, _ in contenders)
    elif best_wdl < 0:  # losing: longest resistance
        best_dtz = max(d for d, _ in contenders)
    else:  # drawn: any holding move
        return {u for _, u in contenders}
    return {u for d, u in contenders if d == best_dtz}


def test_generated_positions_are_valid_and_playable(syzygy3):
    """_random_position must only ever yield valid, non-terminal boards to label."""
    rng = __import__("random").Random(1234)
    made = 0
    for _ in range(4000):
        we, be = rng.choice(_THREE_MAN_SIGNATURES)
        if rng.random() < 0.5:
            we, be = be, we
        board = endgame._random_position(we, be, rng)
        if board is None:
            continue
        made += 1
        assert board.is_valid(), f"generated an invalid position: {board.fen()}"
        assert not board.is_game_over(), f"generated a terminal position: {board.fen()}"
        # Exactly two kings plus the extra pieces -> the requested 3-man material.
        assert chess.popcount(board.occupied) == 2 + len(we) + len(be)
    assert made > 100, "generator produced almost nothing -- placement logic broke"


def test_optimal_move_mate_in_one_is_the_mate(syzygy3):
    """The strongest hand-checkable anchor: fastest conversion of a mate-in-1 = mate."""
    with chess.syzygy.open_tablebase(syzygy3) as tb:
        # Kb6 + Qg1 vs lone Ka8; White to move, Qg8# is mate in one.
        board = chess.Board("k7/8/1K6/8/8/8/8/6Q1 w - - 0 1")
        assert board.is_valid()
        move, wdl = endgame.optimal_move(tb, board)
        assert wdl == 2, "KQ vs K with White to move must be a win"
        assert move is not None
        board.push(move)
        assert board.is_checkmate(), "the fastest winning move here is checkmate"


def test_optimal_move_matches_wdl_dtz_spec(syzygy3):
    """Across many random 3-man positions, optimal_move agrees with the spec, and
    reports the correct WDL sign."""
    rng = __import__("random").Random(99)
    checked = {"win": 0, "loss": 0, "draw": 0}
    with chess.syzygy.open_tablebase(syzygy3) as tb:
        for _ in range(6000):
            we, be = rng.choice(_THREE_MAN_SIGNATURES)
            if rng.random() < 0.5:
                we, be = be, we
            board = endgame._random_position(we, be, rng)
            if board is None:
                continue
            move, wdl = endgame.optimal_move(tb, board)
            if move is None:
                continue
            # WDL sign must match an independent probe of the position itself.
            assert wdl == tb.probe_wdl(board)
            expected = _reference_optimal_moves(tb, board)
            assert move.uci() in expected, (
                f"optimal_move picked {move.uci()} but spec-optimal set is "
                f"{expected} for {board.fen()}"
            )
            checked["win" if wdl > 0 else "loss" if wdl < 0 else "draw"] += 1
            if all(v >= 20 for v in checked.values()):
                break
    # Make sure we actually exercised all three branches of the tie-break rule.
    assert checked["win"] >= 20 and checked["loss"] >= 20 and checked["draw"] >= 20, checked


def test_endgame_generate_examples_labels_are_legal_and_optimal(syzygy3, monkeypatch):
    """End-to-end: every generated endgame row is a legal, tablebase-optimal label."""
    monkeypatch.setattr(endgame, "_MATERIAL_SIGNATURES", _THREE_MAN_SIGNATURES)

    examples = list(
        endgame.generate_examples(num_positions=40, syzygy_path=syzygy3, seed=7, win_bias=0.75)
    )
    assert len(examples) == 40

    fens = set()
    with chess.syzygy.open_tablebase(syzygy3) as tb:
        for ex in examples:
            move = _assert_label_is_legal(ex)
            board = chess.Board(ex.fen)
            assert move.uci() in _reference_optimal_moves(tb, board), (
                f"endgame label {ex.best_move} is legal but NOT tablebase-optimal "
                f"for {ex.fen}"
            )
            fens.add(ex.fen)
    assert len(fens) == len(examples), "endgame generation must dedupe by FEN"
