"""Tests for the raw-text blend slice (task #434).

Two things need to be true before a raw-prose arm is worth training:

1. the de-junker keeps prose and drops game scores / diagrams / running heads,
   and the chunker packs sentences into the declared token window without
   throwing text away; and
2. the completion-only rows it emits are actually trained the way we think --
   loss on the chunk, nothing on the prompt.

The second one is the load-bearing check: every other corpus in this repo is
prompt+move, so ``sft_train`` had never been asked to train a row whose prompt
carries no information.
"""

import pytest

from chess_trainer import rawtext_pipeline as rt


class _WordTokenizer:
    """Whitespace stand-in for the model tokenizer: one token per word.

    Keeps the chunker tests offline and lets them assert exact token counts.
    """

    def __init__(self):
        self._ids: dict[str, int] = {}
        self._words: list[str] = []

    def encode(self, text, add_special_tokens=False):
        out = []
        for w in text.split():
            if w not in self._ids:
                self._ids[w] = len(self._words)
                self._words.append(w)
            out.append(self._ids[w])
        return out

    def __call__(self, texts, add_special_tokens=False):
        return {"input_ids": [self.encode(t) for t in texts]}

    def decode(self, ids):
        return " ".join(self._words[i] for i in ids)


# --------------------------------------------------------------------------- #
# de-junking
# --------------------------------------------------------------------------- #
def test_move_scores_and_furniture_are_not_prose():
    prose = ("The knight on the rim is badly placed here because it cannot "
             "come back into play before the queenside breaks open.")
    assert rt.is_prose_line(prose)
    # SAN game score
    assert not rt.is_prose_line("1. e4 e5 2. Nf3 Nc6 3. Bb5 a6 4. Ba4 Nf6")
    # descriptive game score (pre-war books)
    assert not rt.is_prose_line("11 P-K4 P-K4 12 Kt-KB3 Kt-QB3 13 B-Kt5")
    # ASCII diagram rule / page furniture
    assert not rt.is_prose_line("+---+---+---+---+---+---+---+---+")
    assert not rt.is_prose_line("CHAPTER VII THE MIDDLE GAME")
    assert not rt.is_prose_line("42")
    # a PGN header line is not prose either
    assert not rt.is_prose_line('[White "Capablanca, Jose Raul"]')


def test_looks_like_movetext_needs_a_majority_of_moves():
    assert rt.looks_like_movetext("23. Qxd5 Rxd5 24. Rxd5 1-0")
    # A sentence that merely mentions a move is prose, not a score.
    assert not rt.looks_like_movetext(
        "White should have played Nf3 here instead of grabbing the pawn.")


def test_paragraphs_drop_tables_boilerplate_and_keep_prose():
    text = "\n".join([
        "This e-text was produced by a transcriber from page images.",
        "",
        "The point of the opening is rapid development and control of the",
        "centre; the resulting positions reward the player who understands",
        "why the pieces belong on those squares rather than merely learning",
        "the moves by heart in long variations.",
        "",
        "1. P-K4 P-K4 2. Kt-KB3 Kt-QB3 3. B-Kt5 P-QR3",
        "",
        "43",
    ])
    paras = rt.paragraphs_from_text(text)
    assert len(paras) == 1
    assert paras[0].startswith("The point of the opening")
    assert "P-K4" not in paras[0]


def test_clean_prose_strips_annotation_tags_and_urls():
    out = rt.clean_prose(
        "Nice   trap [%clk 0:03:00] see https://example.com/x for more }")
    assert out == "Nice trap see for more"


# --------------------------------------------------------------------------- #
# chunking
# --------------------------------------------------------------------------- #
def _chunk(docs, **kw):
    kw.setdefault("min_tokens", 4)
    kw.setdefault("target_tokens", 8)
    kw.setdefault("max_tokens", 12)
    return list(rt.chunk_documents(docs, tokenizer=_WordTokenizer(), **kw))


def test_chunks_stay_inside_the_token_window():
    doc = " ".join(f"word{i} word{i} word{i}." for i in range(40))
    chunks = _chunk([("d1", doc)])
    assert chunks, "expected at least one chunk"
    for text, n_tok, docs in chunks:
        assert 4 <= n_tok <= 12, (n_tok, text)
        assert docs == ["d1"]


def test_short_documents_are_packed_together_not_dropped():
    # Each document is far under the floor; packing must still produce chunks
    # that clear it, and provenance must list every contributing document.
    docs = [(f"d{i}", f"alpha{i} beta{i} gamma{i}.") for i in range(6)]
    chunks = _chunk(docs)
    assert chunks
    assert all(n >= 4 for _, n, _ in chunks)
    assert any(len(d) > 1 for _, _, d in chunks)


def test_oversized_sentence_is_hard_split():
    long_sentence = " ".join(f"w{i}" for i in range(50)) + "."
    chunks = _chunk([("d1", long_sentence)])
    assert len(chunks) >= 4
    assert all(n <= 12 for _, n, _ in chunks)


def test_token_budget_stops_the_stream():
    doc = " ".join(f"word{i} word{i} word{i}." for i in range(200))
    chunks = _chunk([("d1", doc)], token_budget=30)
    assert sum(n for _, n, _ in chunks) < 60  # stops shortly after the budget


def test_chunker_rejects_a_window_that_would_drop_text():
    with pytest.raises(SystemExit):
        _chunk([("d1", "a b c.")], min_tokens=8, max_tokens=12)


def test_rows_are_completion_only_and_dedupe_by_normalised_text():
    row = rt.make_row("Some chess prose.", "books", ["b1", "b2"])
    assert row["prompt"] == rt.RAW_PROMPT
    assert row["completion"].strip() == "Some chess prose."
    assert row["source"] == "books"
    # no FEN, no move, no position: that is the whole point of the arm
    assert "fen" not in row and "best_move" not in row
    assert rt._norm_key("Some  chess\nprose.") == rt._norm_key("some chess prose.")
    assert rt._norm_key("other prose") != rt._norm_key("Some chess prose.")


# --------------------------------------------------------------------------- #
# trainer handling: loss must land on the chunk, not the prompt
# --------------------------------------------------------------------------- #
def test_completion_only_datum_trains_on_the_whole_chunk():
    pytest.importorskip("tinker")
    import numpy as np

    from chess_trainer import tinker_io

    prompt_ids = [10, 11, 12]          # "Chess text:\n" is a few tokens
    completion_ids = [20, 21, 22, 23, 24]
    datum = tinker_io.build_sft_datum_from_ids(prompt_ids, completion_ids)

    weights = np.asarray(datum.loss_fn_inputs["weights"].data
                         if hasattr(datum.loss_fn_inputs["weights"], "data")
                         else datum.loss_fn_inputs["weights"].to_numpy())
    targets = np.asarray(datum.loss_fn_inputs["target_tokens"].data
                         if hasattr(datum.loss_fn_inputs["target_tokens"], "data")
                         else datum.loss_fn_inputs["target_tokens"].to_numpy())

    assert len(weights) == len(targets) == len(prompt_ids) + len(completion_ids) - 1
    # every prompt-internal prediction is masked out ...
    assert weights[: len(prompt_ids) - 1].tolist() == [0.0] * (len(prompt_ids) - 1)
    # ... and every chunk token carries loss, including the first one.
    assert weights[len(prompt_ids) - 1:].tolist() == [1.0] * len(completion_ids)
    assert targets[len(prompt_ids) - 1:].tolist() == completion_ids


def test_single_token_prompt_is_the_floor_for_completion_only_rows():
    """An *empty* prompt would silently misalign the mask -- guard the choice."""
    pytest.importorskip("tinker")
    from chess_trainer import tinker_io

    with pytest.raises(AssertionError):
        tinker_io.build_sft_datum_from_ids([], [20, 21, 22])
    # ...which is why raw rows ship a one-line non-empty prompt.
    assert len(rt.RAW_PROMPT.strip()) > 0
