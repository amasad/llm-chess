"""ECO catalog classification + openings-slice helpers (task #326). Offline:
the catalog is stubbed, never downloaded."""

from __future__ import annotations

import pytest

from chess_trainer import openings


@pytest.fixture(autouse=True)
def _tiny_book(monkeypatch):
    book = {
        ("e2e4",): ("B00", "King's Pawn Game"),
        ("e2e4", "c7c5"): ("B20", "Sicilian Defense"),
        ("e2e4", "c7c5", "g1f3", "b8c6", "d2d4", "c5d4", "f3d4"):
            ("B32", "Sicilian Defense: Open"),
        ("d2d4",): ("A40", "Queen's Pawn Game"),
    }
    monkeypatch.setattr(openings, "_BOOK", book)
    yield


def test_classify_longest_prefix_wins():
    eco, name = openings.classify(
        ["e2e4", "c7c5", "g1f3", "b8c6", "d2d4", "c5d4", "f3d4", "g8f6"])
    assert (eco, name) == ("B32", "Sicilian Defense: Open")


def test_classify_falls_back_to_shallower_line():
    assert openings.classify(["e2e4", "e7e5"]) == ("B00", "King's Pawn Game")
    assert openings.classify(["d2d4", "d7d5"]) == ("A40", "Queen's Pawn Game")


def test_classify_out_of_book_returns_none():
    assert openings.classify(["g2g4"]) is None
    assert openings.classify([]) is None


def test_board_key_strips_counters():
    from chess_trainer.opening_data_pipeline import _board_key

    a = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1"
    b = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 3 7"
    assert _board_key(a) == _board_key(b)


def test_trim_is_eco_round_robin():
    """Trimming to target keeps every ECO code represented (breadth beats
    order-of-harvest)."""
    from chess_trainer.opening_data_pipeline import _trim_round_robin

    kept = (
        [{"eco": "A00", "i": i} for i in range(10)]
        + [{"eco": "B01", "i": i} for i in range(10)]
        + [{"eco": "C02", "i": i} for i in range(10)]
    )
    out = _trim_round_robin(kept, 6)
    assert [c["eco"] for c in out] == ["A00", "B01", "C02"] * 2
    # Short input: returns everything without spinning.
    assert len(_trim_round_robin(kept[:4], 100)) == 4
