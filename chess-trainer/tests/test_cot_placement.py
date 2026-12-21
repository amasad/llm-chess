"""Commentary PLACEMENT: three orderings of one provably-identical multiset.

An ordering A/B is only worth its GPU hours if the arms are the same data --
otherwise "commentary-first won" could just mean "commentary-first got
different rows". These tests pin the two properties the fresh-base placement
campaign (task #479) leans on:

* every placement is a permutation of the SAME rows (order-independent
  multiset digest), and the digest actually notices a substituted row, and
* each placement really produces the density curve it claims (block at the
  front / decaying / uniform), read back off the written rows.
"""

from __future__ import annotations

import json

import pytest

from chess_trainer import cot_placement as place


def _terse(n: int) -> list[str]:
    return [json.dumps({"prompt": f"FEN {i} :", "completion": " e2e4"})
            for i in range(n)]


def _cot(n: int) -> list[str]:
    return [json.dumps({"prompt": f"FEN c{i} :",
                        "completion": f"<think>idea {i}</think><move>e2e4</move>"})
            for i in range(n)]


# --------------------------------------------------------------------------- #
# Row classification
# --------------------------------------------------------------------------- #
def test_is_cot_row_follows_the_project_wide_move_tag_rule():
    assert place.is_cot_row(_cot(1)[0])
    assert not place.is_cot_row(_terse(1)[0])
    assert place.is_cot_row({"completion": "<move>e2e4</move>"})
    # Junk must be counted as not-CoT, never raise: this predicate runs over
    # whole corpora during the density report.
    assert not place.is_cot_row("{not json")
    assert not place.is_cot_row("")


# --------------------------------------------------------------------------- #
# The digest gate
# --------------------------------------------------------------------------- #
def test_every_placement_is_the_same_multiset():
    terse, cot = _terse(92), _cot(8)
    digests = {p: place.multiset_digest(
        place.order_rows(terse, cot, p, seed=7, segments=10))
        for p in place.PLACEMENTS}
    assert len(set(digests.values())) == 1, digests
    # ... and the orders really do differ (otherwise the gate is vacuous).
    orders = {p: place.order_rows(terse, cot, p, seed=7, segments=10)
              for p in place.PLACEMENTS}
    assert orders["inter"] != orders["staged"] != orders["front"]


def test_digest_is_order_independent_but_row_sensitive():
    rows = _terse(20) + _cot(4)
    assert place.multiset_digest(rows) == place.multiset_digest(list(reversed(rows)))
    # Duplication is visible (multiset, not set).
    assert place.multiset_digest(rows + rows[:1]) != place.multiset_digest(rows)
    # Substituting one row is visible.
    swapped = list(rows)
    swapped[3] = json.dumps({"prompt": "FEN 999 :", "completion": " d2d4"})
    assert place.multiset_digest(swapped) != place.multiset_digest(rows)
    # Trailing whitespace is not a difference.
    assert place.multiset_digest([r + "\n" for r in rows]) == place.multiset_digest(rows)


def test_digest_file_matches_the_rows_written(tmp_path):
    rows = _terse(30) + _cot(3)
    p = str(tmp_path / "corpus.jsonl")
    assert place.write_rows(p, rows) == 33
    assert place.digest_file(p) == place.multiset_digest(rows)
    assert place.read_rows(p) == rows


# --------------------------------------------------------------------------- #
# The orderings themselves
# --------------------------------------------------------------------------- #
def test_staged_puts_every_cot_row_first_and_splits_at_the_boundary():
    terse, cot = _terse(92), _cot(8)
    rows = place.order_rows(terse, cot, "staged", seed=3)
    assert all(place.is_cot_row(r) for r in rows[:8])
    assert not any(place.is_cot_row(r) for r in rows[8:])

    a, b = place.staged_stages(terse, cot, seed=3)
    # The two stages ARE the staged corpus -- training them as two consecutive
    # runs must not change the data, only where the bench can happen.
    assert a + b == rows
    assert len(a) == 8 and len(b) == 92


def test_front_weighted_density_decays_and_keeps_the_whole_dose():
    terse, cot = _terse(9200), _cot(800)
    rows = place.order_rows(terse, cot, "front", seed=11, segments=20)
    rep = place.density_report(rows, 20)
    shares = rep["per_segment_cot_share"]
    assert rep["cot_rows"] == 800                      # nothing dropped
    assert rep["cot_fraction"] == pytest.approx(0.08, abs=1e-3)
    # Linear decay over 20 segments: ~1.9x the mean dose up front, ~0.1x at the
    # end -- a real curriculum gradient, not a rounding wobble.
    assert shares[0] > 1.8 * rep["cot_fraction"] > shares[-1]
    assert shares[-1] < 0.2 * rep["cot_fraction"]
    assert shares == sorted(shares, reverse=True)      # monotone decay
    assert shares[-1] > 0                              # a taper, not a block


def test_inter_spreads_the_dose_without_a_front_block():
    terse, cot = _terse(9200), _cot(800)
    rep = place.density_report(
        place.order_rows(terse, cot, "inter", seed=5, segments=20), 20)
    shares = rep["per_segment_cot_share"]
    assert rep["cot_rows"] == 800
    # Uniform: every segment's dose is binomial noise around the mean (no
    # curriculum), unlike `front`, whose first segment sits ~6 SD above it.
    sd = (0.08 * 0.92 / 500) ** 0.5
    assert abs(shares[0] - 0.08) < 3 * sd
    assert abs(shares[-1] - 0.08) < 3 * sd
    assert max(shares) - min(shares) < 8 * sd


def test_front_weighted_counts_are_exact_under_capacity_pressure():
    sizes = place.segment_sizes(1000, 10)
    counts = place.front_weighted_counts(sizes, 80)
    assert sum(counts) == 80 and counts == sorted(counts, reverse=True)
    # A dose that overflows the leading segments still places every row.
    tight = place.front_weighted_counts(sizes, 900)
    assert sum(tight) == 900 and all(c <= s for c, s in zip(tight, sizes))
    with pytest.raises(ValueError):
        place.front_weighted_counts(sizes, 1001)


def test_segment_sizes_cover_the_corpus_exactly():
    for total, segs in ((1000, 20), (999, 20), (7, 3), (1_000_000, 20)):
        sizes = place.segment_sizes(total, segs)
        assert len(sizes) == segs and sum(sizes) == total
        assert max(sizes) - min(sizes) <= 1


def test_unknown_placement_is_refused():
    with pytest.raises(ValueError, match="unknown placement"):
        place.order_rows(_terse(2), _cot(1), "terse_first")
