"""Raw-only slices, provable freshness, and loss-bearing dose reporting.

Task #496 turned three assumptions into failures:

* a slice may be built from raw prose with ZERO structured rows (the
  structured lane's supply is spent), but only when asked for explicitly --
  the default must keep hard-failing on an empty structured slice;
* a "fresh" row must be *proven* fresh against a recorded prior consumption,
  including text that was re-chunked under a new row key;
* a row percentage is not a dose, so every build reports loss-bearing tokens
  and intensity per terse row.
"""

from __future__ import annotations

import json

import pytest

from chess_trainer import cot_blend, raw_freshness


# --------------------------------------------------------------------------- #
# fakes
# --------------------------------------------------------------------------- #
class _Tok:
    """Whitespace tokenizer: token counts are word counts, so they are obvious."""

    def __call__(self, texts, add_special_tokens=False):
        return {"input_ids": [t.split() for t in texts]}


def _raw_row(i: int, *, words: int = 10, source: str = "pgn",
             docs: list[str] | None = None) -> str:
    return json.dumps({
        "prompt": "Chess text:",
        "completion": " ".join(f"w{i}_{j}" for j in range(words)),
        "source": source,
        "docs": docs if docs is not None else [f"doc{i}"],
    })


def _terse_row(i: int) -> str:
    return json.dumps({"prompt": f"pos {i}", "completion": f"<move>e{i}</move>"})


def _cot_row(i: int) -> str:
    return json.dumps({"prompt": f"pos {i} Reasoning:",
                       "completion": "because " * 5 + f"<move>e{i}</move>"})


# --------------------------------------------------------------------------- #
# fill_cot_budget: raw-only is opt-in
# --------------------------------------------------------------------------- #
def test_raw_only_fills_whole_budget_from_raw_prose():
    pool = [_raw_row(i) for i in range(50)]
    rows, report = cot_blend.fill_cot_budget(
        [], 20, strategy="raw", max_repeats=1, raw_pool=pool,
        raw_key="rawtext_test", tokenizer=_Tok(), raw_only=True)

    assert len(rows) == 20
    assert len(set(rows)) == 20, "a raw-only slice must never repeat a row"
    assert set(rows) <= set(pool)
    assert report["raw_only"] is True
    assert report["unique_cot_rows"] == 0
    # The promotion gate keys off fill_strategy == raw with rows > 0.
    assert report["fill_strategy"] == "raw"
    assert report["raw_overflow_rows"] == 20
    assert report["raw_overflow_loss_tokens"] == 20 * 10


def test_raw_only_selection_is_seeded_and_reproducible():
    pool = [_raw_row(i) for i in range(50)]
    kw = dict(strategy="raw", max_repeats=1, raw_pool=pool, raw_key="k",
              tokenizer=_Tok(), raw_only=True)
    a, _ = cot_blend.fill_cot_budget([], 20, seed=7, **kw)
    b, _ = cot_blend.fill_cot_budget([], 20, seed=7, **kw)
    c, _ = cot_blend.fill_cot_budget([], 20, seed=8, **kw)
    assert a == b
    assert a != c


def test_raw_only_refuses_to_repeat_when_supply_is_short():
    pool = [_raw_row(i) for i in range(5)]
    with pytest.raises(SystemExit, match="refusing to repeat"):
        cot_blend.fill_cot_budget(
            [], 20, strategy="raw", max_repeats=1, raw_pool=pool, raw_key="k",
            tokenizer=_Tok(), raw_only=True)


def test_raw_only_refuses_structured_rows():
    with pytest.raises(SystemExit, match="must carry none"):
        cot_blend.fill_cot_budget(
            [_cot_row(0)], 5, strategy="raw", max_repeats=1,
            raw_pool=[_raw_row(1)], raw_key="k", tokenizer=_Tok(),
            raw_only=True)


def test_empty_structured_supply_still_hard_fails_by_default():
    """The default must not quietly become raw-only for other campaigns."""
    with pytest.raises(SystemExit, match="EMPTY"):
        cot_blend.fill_cot_budget(
            [], 20, strategy="raw", max_repeats=1,
            raw_pool=[_raw_row(i) for i in range(50)], raw_key="k",
            tokenizer=_Tok())


# --------------------------------------------------------------------------- #
# blend_cot_slice end to end
# --------------------------------------------------------------------------- #
def test_blend_raw_only_keeps_row_count_and_drops_the_cot_mode(tmp_path):
    corpus = tmp_path / "corpus.jsonl"
    corpus.write_text("\n".join(_terse_row(i) for i in range(200)) + "\n")
    pool = tmp_path / "fresh_pool.jsonl"
    pool.write_text("\n".join(_raw_row(i, words=100) for i in range(60)) + "\n")

    report = cot_blend.blend_cot_slice(
        str(corpus), raw_only=True, budget_rows=40, raw_key="rawtext_test",
        raw_pool_path=str(pool), tokenizer=_Tok(), record=False)

    assert report["total_rows"] == 200, "the corpus size is held"
    assert sum(1 for _ in corpus.read_text().splitlines() if _.strip()) == 200
    assert report["cot_rows"] == 0
    assert report["structured_rows"] == 0
    assert report["cot_key"] is None
    assert report["modes"] == ["terse"], "no structured rows -> no CoT interface"
    assert report["raw_only"] is True
    assert report["raw_overflow_rows"] == 40
    # No structured slice was drawn from, so there is nothing to repeat.
    assert report["repeat_factor"] == 0.0

    written = [json.loads(ln) for ln in corpus.read_text().splitlines() if ln.strip()]
    raw = [r for r in written if r["prompt"] == "Chess text:"]
    assert len(raw) == 40
    assert len({r["completion"] for r in raw}) == 40


def test_blend_reports_loss_bearing_tokens_and_intensity(tmp_path):
    corpus = tmp_path / "corpus.jsonl"
    corpus.write_text("\n".join(_terse_row(i) for i in range(200)) + "\n")
    pool = tmp_path / "fresh_pool.jsonl"
    # 100 loss-bearing tokens per raw row, 1 prompt token.
    pool.write_text("\n".join(_raw_row(i, words=100) for i in range(60)) + "\n")

    report = cot_blend.blend_cot_slice(
        str(corpus), raw_only=True, budget_rows=40, raw_key="rawtext_test",
        raw_pool_path=str(pool), tokenizer=_Tok(), record=False)

    acct = report["slice_tokens"]
    assert acct["raw"]["rows"] == 40
    assert acct["raw"]["loss_tokens"] == 40 * 100
    assert acct["raw"]["measured"] == "exact"
    assert acct["structured"]["rows"] == 0
    assert acct["slice_loss_tokens"] == 4000
    assert acct["terse_rows"] == 160
    # The number a row percentage cannot express: 4000 loss tokens / 160 terse.
    assert acct["loss_tokens_per_terse_row"] == pytest.approx(25.0)
    assert report["loss_tokens_per_terse_row"] == pytest.approx(25.0)
    assert 0.0 < acct["equivalent_structured_row_fraction"] < 1.0


def test_blend_reports_loss_tokens_for_a_structured_slice_too(tmp_path, monkeypatch):
    """The reporting is not raw-only: an ordinary blend gets it as well."""
    corpus = tmp_path / "corpus.jsonl"
    corpus.write_text("\n".join(_terse_row(i) for i in range(100)) + "\n")
    slice_path = tmp_path / "slice.jsonl"
    slice_path.write_text("\n".join(_cot_row(i) for i in range(50)) + "\n")
    monkeypatch.setattr(cot_blend, "pull_cot_slice",
                        lambda key, out: 50 if out == str(slice_path) else 50)

    report = cot_blend.blend_cot_slice(
        str(corpus), cot_key="fake_cot", fraction=0.10,
        slice_out=str(slice_path), tokenizer=_Tok(), record=False)

    acct = report["slice_tokens"]
    assert report["cot_rows"] == 10
    assert acct["structured"]["rows"] == 10
    assert acct["structured"]["loss_tokens"] > 0
    assert acct["structured"]["measured"].startswith("sampled")
    assert acct["loss_tokens_per_terse_row"] > 0
    assert report["modes"] == ["terse", "cot"]


def test_budget_larger_than_the_corpus_is_refused(tmp_path):
    corpus = tmp_path / "corpus.jsonl"
    corpus.write_text("\n".join(_terse_row(i) for i in range(10)) + "\n")
    pool = tmp_path / "pool.jsonl"
    pool.write_text("\n".join(_raw_row(i) for i in range(50)) + "\n")
    with pytest.raises(SystemExit, match="more rows than exist"):
        cot_blend.blend_cot_slice(
            str(corpus), raw_only=True, budget_rows=20, raw_key="k",
            raw_pool_path=str(pool), tokenizer=_Tok(), record=False)


# --------------------------------------------------------------------------- #
# raw_freshness
# --------------------------------------------------------------------------- #
def test_select_by_token_budget_is_deterministic_and_lands_on_target():
    costs = [10] * 100
    a = raw_freshness.select_by_token_budget(costs, 250, seed=1)
    b = raw_freshness.select_by_token_budget(costs, 250, seed=1)
    assert a == b
    assert sum(costs[i] for i in a) == 250


def test_fresh_rows_excludes_by_row_key_and_by_source_document(tmp_path):
    pool = tmp_path / "pool.jsonl"
    rows = [
        _raw_row(1, docs=["gameA"]),          # trained on: same row key
        _raw_row(99, docs=["gameA"]),         # re-chunked text from a used doc
        _raw_row(2, docs=["gameB"]),          # fresh
        _raw_row(3, docs=["gameC"]),          # fresh
    ]
    pool.write_text("\n".join(rows) + "\n")

    consumed = {"label": "prior run", "pool_key": "v1", "rows": 1,
                "keys": {raw_freshness.row_key(json.loads(rows[0]))},
                "docs": {"gameA"}}

    fresh, report = raw_freshness.fresh_rows(
        "pool", [consumed], pool_path=str(pool))
    assert report["excluded_by_row_key"] == 1
    assert report["excluded_by_source_document"] == 1
    assert report["fresh_rows"] == 2
    assert len(fresh) == 2
    assert report["proven_against"][0]["label"] == "prior run"

    # Row-key-only exclusion hands back the re-chunked text.
    fresh_loose, report_loose = raw_freshness.fresh_rows(
        "pool", [consumed], pool_path=str(pool), doc_level=False)
    assert report_loose["fresh_rows"] == 3
    assert len(fresh_loose) == 3


def test_assert_no_repeats_catches_a_duplicate_and_a_trained_row():
    a, b = _raw_row(1), _raw_row(2)
    raw_freshness.assert_no_repeats([a, b], [])
    with pytest.raises(SystemExit, match="repeats an earlier row"):
        raw_freshness.assert_no_repeats([a, b, a], [])
    consumed = {"label": "prior", "keys": {raw_freshness.row_key(json.loads(a))},
                "docs": set()}
    with pytest.raises(SystemExit, match="already trained on"):
        raw_freshness.assert_no_repeats([a, b], [consumed])


def test_ab_consumed_refuses_an_unverifiable_record(tmp_path):
    """No recorded numbers to check the replay against -> no exclusion set."""
    missing = tmp_path / "nope.json"
    with pytest.raises(SystemExit, match="unverified exclusion set"):
        raw_freshness.ab_consumed(str(missing))

    partial = tmp_path / "partial.json"
    partial.write_text(json.dumps(
        {"corpus_report": {"budget": {"raw_slice": {"rows": 10}}}}))
    with pytest.raises(SystemExit, match="records no prompt_tokens"):
        raw_freshness.ab_consumed(str(partial))
