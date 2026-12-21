"""Tests for the web prose subsets feeding the raw-text slice.

These sources are the bulk of the raw supply, and they differ from the PGN and
video lanes in one non-obvious way: each post or article arrives as a single
whitespace-collapsed line, with the runs of 2+ spaces standing in for the
newlines that used to be there. Restoring those breaks before paragraph
splitting is load-bearing -- without it a whole document is one enormous
paragraph, so quoted movetext rides along with the prose instead of being
dropped as junk.
"""

import json

import pytest

from chess_trainer import rawtext_pipeline as rt


# A post as these subsets actually store it: a quoted variation, then prose,
# separated by the collapsed-whitespace run that used to be a paragraph break.
COLLAPSED = (
    "1. e4 e5 2. Nf3 Nc6 3. Bb5 a6 4. Ba4 Nf6 5. O-O Be7 6. Re1 b5 7. Bb3 d6"
    "    "
    "The Ruy Lopez is the oldest of the open games, and it rewards patient "
    "manoeuvring on the queenside far more than it rewards the sharp tactical "
    "melee that most club players are hoping for when they take it up."
)


def _stub_subset(monkeypatch, tmp_path, records):
    """Point the downloader at a local jsonl file instead of the network."""
    path = tmp_path / "subset.jsonl"
    path.write_text("\n".join(json.dumps(r) for r in records) + "\n")
    monkeypatch.setattr(rt, "_download_web", lambda name, p=str(path): p)
    return str(path)


def test_collapsed_whitespace_is_restored_so_movetext_can_be_dropped(
    monkeypatch, tmp_path
):
    _stub_subset(
        monkeypatch, tmp_path, [{"text": COLLAPSED, "metadata": {"id": "q1"}}]
    )

    docs = list(rt.iter_web_docs("web_stackexchange"))

    assert len(docs) == 1
    doc_id, prose = docs[0]
    assert doc_id == "web_stackexchange:q1"
    assert "Ruy Lopez" in prose
    # the variation became its own paragraph and the movetext filter took it
    assert "Nf3" not in prose

    # Control: skip the restore step and the same document keeps its junk,
    # which is exactly the failure this guards against.
    assert "Nf3" in "\n\n".join(rt.paragraphs_from_text(COLLAPSED))


def test_conversation_subsets_join_every_turn(monkeypatch, tmp_path):
    turns = [
        {
            "text": "Why does the engine want to give up the bishop pair here? "
                    "It feels like a concession that a human would never make "
                    "without a very concrete reason behind it."
        },
        {
            "text": "Because the resulting pawn structure is much harder to "
                    "break down than the bishops are worth in a closed "
                    "position, which is the sort of trade engines see clearly."
        },
    ]
    _stub_subset(monkeypatch, tmp_path, [{"conversations": turns}])

    docs = list(rt.iter_web_docs("web_reddit"))

    assert len(docs) == 1
    doc_id, prose = docs[0]
    assert doc_id == "web_reddit:0"
    assert "bishop pair" in prose
    assert "pawn structure" in prose


def test_empty_and_unparseable_records_are_skipped(monkeypatch, tmp_path):
    path = tmp_path / "subset.jsonl"
    path.write_text(
        "\n".join(
            [
                "{not json at all",
                json.dumps({"text": "   "}),
                json.dumps({"text": COLLAPSED, "metadata": {"id": "kept"}}),
            ]
        )
        + "\n"
    )
    monkeypatch.setattr(rt, "_download_web", lambda name, p=str(path): p)

    docs = list(rt.iter_web_docs("web_stackexchange"))

    assert [d for d, _ in docs] == ["web_stackexchange:kept"]


def test_every_mining_source_has_a_declared_order():
    """A source with no place in SOURCE_ORDER would silently never be mined."""
    assert set(rt.SOURCE_ITERS) == set(rt.SOURCE_ORDER)


def test_reddit_is_mined_last_so_it_cannot_eat_the_budget():
    """Reddit is the bulk fill; the finite sources have to be seen first."""
    assert rt.SOURCE_ORDER[-1] == "web_reddit"
    for finite in ("video", "pgn", "web_stackexchange", "web_chessable"):
        assert rt.SOURCE_ORDER.index(finite) < rt.SOURCE_ORDER.index("web_reddit")


@pytest.mark.parametrize("source", ["pgn", "video", "books"])
def test_source_bytes_is_zero_for_sources_with_no_single_cached_file(source):
    assert rt.source_bytes(source) == 0
