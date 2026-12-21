"""Promotion and continuation gates must answer different questions."""

from __future__ import annotations

import math

import pytest

from chess_trainer import frozen_eval


def _pack(*, legal: float, regret: float = 900, blunder: float = 0.4,
          grounded: float = 0.8) -> dict:
    return {
        "greedy_legal_rate": legal,
        "mean_regret_cp": regret,
        "blunder_rate": blunder,
        "grounded_claim_rate": grounded,
    }


def _bench(*, completion: float, score: float = 0.1) -> dict:
    return {
        "greedy": {"match_score": 0.0},
        "sampled": {"completion_rate": completion, "match_score": score},
    }


def test_four_point_promotion_gap_is_inconclusive_not_hard_fail():
    ok, verdict = frozen_eval.ordered_gate(
        _pack(legal=0.63), _pack(legal=0.67),
        _bench(completion=0.26), _bench(completion=0.28),
    )
    assert not ok
    assert verdict.startswith("INCONCLUSIVE")
    assert "4.0%" in verdict


def test_more_than_five_point_promotion_gap_is_hard_fail():
    ok, verdict = frozen_eval.ordered_gate(
        _pack(legal=0.61), _pack(legal=0.67),
        _bench(completion=0.26), _bench(completion=0.28),
    )
    assert not ok
    assert verdict.startswith("FAIL")


def test_noninferior_checkpoint_still_needs_a_strength_win():
    ref_pack = _pack(legal=0.67, regret=980, blunder=0.42)
    ref_bench = _bench(completion=0.28, score=0.08)

    promoted, verdict = frozen_eval.ordered_gate(
        _pack(legal=0.65, regret=900, blunder=0.41), ref_pack,
        _bench(completion=0.27, score=0.08), ref_bench,
    )
    assert promoted
    assert verdict.startswith("improved")

    promoted, verdict = frozen_eval.ordered_gate(
        _pack(legal=0.65, regret=1000, blunder=0.43), ref_pack,
        _bench(completion=0.27, score=0.08), ref_bench,
    )
    assert not promoted
    assert verdict.startswith("not improved")


def test_continuation_gate_passes_directionally_positive_early_checkpoint():
    ok, verdict = frozen_eval.continuation_gate(
        _pack(legal=0.63, grounded=0.86),
        _pack(legal=0.605, grounded=0.85),
        _bench(completion=0.26),
        _bench(completion=0.16),
        groundedness_floor=0.67,
    )
    assert ok
    assert verdict.startswith("CONTINUE")


@pytest.mark.parametrize(
    ("new_pack", "new_bench", "reason"),
    [
        (_pack(legal=0.54), _bench(completion=0.16), "legality"),
        (_pack(legal=0.61), _bench(completion=0.04), "completion"),
        (_pack(legal=0.61, grounded=0.60), _bench(completion=0.16), "groundedness"),
        (_pack(legal=0.61, grounded=math.nan), _bench(completion=0.16), "groundedness"),
    ],
)
def test_continuation_gate_keeps_catastrophic_guards(new_pack, new_bench, reason):
    ok, verdict = frozen_eval.continuation_gate(
        new_pack,
        _pack(legal=0.605, grounded=0.85),
        new_bench,
        _bench(completion=0.16),
        groundedness_floor=0.67,
    )
    assert not ok
    assert reason in verdict


def test_resumed_session_stops_after_exactly_one_chunk():
    reason = frozen_eval.post_chunk_stop_reason(
        continuation_ok=True,
        continuation_verdict="CONTINUE",
        promoted=True,
        promotion_verdict="improved",
        steps_total=16,
        prior_best_steps=16,
        chunks_this_session=1,
        stop_after=1,
    )
    assert reason is not None
    assert "1 chunk(s)" in reason


def test_matched_exposure_review_precedes_session_cap_when_not_promoted():
    reason = frozen_eval.post_chunk_stop_reason(
        continuation_ok=True,
        continuation_verdict="CONTINUE",
        promoted=False,
        promotion_verdict="INCONCLUSIVE",
        steps_total=16,
        prior_best_steps=16,
        chunks_this_session=1,
        stop_after=1,
    )
    assert reason is not None
    assert reason.startswith("mandatory matched-exposure review")

# --------------------------------------------------------------------------- #
# Wide pack v2 selection (task #459)
# --------------------------------------------------------------------------- #
def _corpus_row(fen: str, stratum: str) -> dict:
    return {"fen": fen, "stratum": stratum}


def test_select_v2_rows_excludes_v1_positions_by_placement_and_turn():
    v1 = [{"fen": "8/8/8/8/8/8/8/K6k w - - 0 1"}]
    corpus = [
        # same placement+turn, different counters: must be excluded
        _corpus_row("8/8/8/8/8/8/8/K6k w - - 3 40", "midgame"),
        _corpus_row("8/8/8/8/8/8/8/K6k b - - 0 1", "midgame"),
    ]
    picks = frozen_eval.select_v2_rows(v1, corpus, quota=10)
    assert picks == [("8/8/8/8/8/8/8/K6k b - - 0 1", "midgame")]


def test_select_v2_rows_round_robins_strata_and_respects_quota():
    corpus = (
        [_corpus_row(f"a{i}", "midgame") for i in range(5)]
        + [_corpus_row(f"b{i}", "endgame") for i in range(2)]
        + [_corpus_row(f"c{i}", "tactics") for i in range(5)]
    )
    picks = frozen_eval.select_v2_rows([], corpus, quota=7)
    assert len(picks) == 7
    strata = [s for _, s in picks]
    # round-robin over sorted strata until a stratum runs dry
    assert strata[:6] == ["endgame", "midgame", "tactics"] * 2
    # endgame is dry after 2; remaining picks keep alternating the survivors
    assert strata[6] == "midgame"


def test_select_v2_rows_dedups_corpus_internally():
    corpus = [_corpus_row("x w extra", "midgame"),
              _corpus_row("x w other", "midgame")]
    picks = frozen_eval.select_v2_rows([], corpus, quota=5)
    assert len(picks) == 1
