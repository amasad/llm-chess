"""Explain-quality bench + routing (task: trustworthy move explanations).

Offline only: scoring is a pure function of texts + boards, and routing is a
pure function of the (temp-file-isolated) registry. Never calls Tinker.
"""

from __future__ import annotations

import chess

from chess_trainer import checkpoints, explain_bench


def _register(stage, path, modes=("terse", "cot"), metrics=None):
    cid = checkpoints.register_checkpoint(
        stage, path, metrics=metrics, modes=list(modes)
    )
    return cid


# --------------------------------------------------------------------------- #
# Hedging detector
# --------------------------------------------------------------------------- #
def test_hedging_matches_annotator_waffle():
    assert explain_bench.is_hedged("I am not sure what I should be doing here")
    assert explain_bench.is_hedged("no idea what my plan is, hopefully this works")
    assert explain_bench.is_hedged("I guess I'll just develop and see")
    assert explain_bench.is_hedged("Not really sure, we wait and see.")


def test_hedging_ignores_genuine_analysis():
    assert not explain_bench.is_hedged(
        "The knight on f3 attacks e5; maybe ...Nf6 is met by e5, "
        "so Black should prefer d6, keeping the bishop on c8 flexible."
    )
    assert not explain_bench.is_hedged("")


# --------------------------------------------------------------------------- #
# score_traces
# --------------------------------------------------------------------------- #
def test_score_traces_grounded_vs_waffle():
    start = chess.Board().fen()
    rows = [{"fen": start}]
    grounded = (
        "The knight on g1 can develop to f3, and the pawn on e2 controls "
        "nothing yet.<move>e2e4</move>"
    )
    waffle = "I am not sure what I should be doing here.<move>e2e4</move>"
    score = explain_bench.score_traces(rows, [[grounded, waffle]])
    assert score["traces"] == 2
    assert score["grounded_claims"] == 2  # knight on g1, pawn on e2
    assert score["grounded_claim_rate"] == 1.0
    assert score["hedging_rate"] == 0.5
    assert score["avg_reason_chars"] > 0


def test_score_traces_false_claims_lower_rate():
    rows = [{"fen": chess.Board().fen()}]
    wrong = "The queen on h5 is attacking f7.<move>e2e4</move>"  # no queen on h5
    score = explain_bench.score_traces(rows, [[wrong]])
    assert score["grounded_claims"] == 1
    assert score["grounded_claim_rate"] == 0.0


def test_score_traces_no_claims_is_none_not_zero():
    rows = [{"fen": chess.Board().fen()}]
    score = explain_bench.score_traces(rows, [["Just play chess.<move>e2e4</move>"]])
    assert score["grounded_claim_rate"] is None


# --------------------------------------------------------------------------- #
# Registry: merge_metrics + quality summary + default routing
# --------------------------------------------------------------------------- #
def test_merge_metrics_preserves_existing_keys():
    cid = _register("mix_sft", "tinker://a/sampler_weights/1",
                    metrics={"elo": 900})
    checkpoints.merge_metrics(cid, {"explain_quality": {"grounded_claim_rate": 0.9}})
    entry = checkpoints.get_checkpoint(cid)
    assert entry["metrics"]["elo"] == 900
    assert entry["metrics"]["explain_quality"]["grounded_claim_rate"] == 0.9


def test_explain_quality_summary_flags_below_threshold(monkeypatch):
    monkeypatch.setenv("EXPLAIN_GROUNDED_MIN", "0.6")
    good = {"metrics": {"explain_quality": {
        "grounded_claim_rate": 0.92, "hedging_rate": 0.0, "avg_reason_chars": 276}}}
    bad = {"metrics": {"explain_quality": {
        "grounded_claim_rate": 0.2, "hedging_rate": 0.7, "avg_reason_chars": 80}}}
    unscored = {"metrics": {}}
    no_claims = {"metrics": {"explain_quality": {"grounded_claim_rate": None}}}
    assert checkpoints.explain_quality_summary(good)["flagged"] is False
    assert checkpoints.explain_quality_summary(bad)["flagged"] is True
    assert checkpoints.explain_quality_summary(unscored) is None
    assert checkpoints.explain_quality_summary(no_claims)["flagged"] is True


def test_explain_default_prefers_best_grounded_over_newest_mixf(monkeypatch):
    monkeypatch.delenv("EXPLAIN_CHECKPOINT_ID", raising=False)
    grounded = _register(
        "mix_sft", "tinker://g/sampler_weights/1",
        metrics={"explain_quality": {"grounded_claim_rate": 0.92}})
    # Newer mixf entry, but a measured waffler — must NOT win.
    _register(
        "mixf9_sft", "tinker://w/sampler_weights/1",
        metrics={"explain_quality": {"grounded_claim_rate": 0.15}})
    # Newest of all, unscored — must not outrank a scored explainer.
    _register("commscale_sft", "tinker://u/sampler_weights/1")
    assert checkpoints.explain_default_id() == grounded


def test_explain_default_falls_back_to_legacy_rule_when_unscored(monkeypatch):
    monkeypatch.delenv("EXPLAIN_CHECKPOINT_ID", raising=False)
    _register("mix_sft", "tinker://a/sampler_weights/1")
    mixf = _register("mixf3_sft", "tinker://b/sampler_weights/1")
    assert checkpoints.explain_default_id() == mixf


def test_explain_default_env_override_still_wins(monkeypatch):
    _register("mix_sft", "tinker://a/sampler_weights/1",
              metrics={"explain_quality": {"grounded_claim_rate": 0.99}})
    monkeypatch.setenv("EXPLAIN_CHECKPOINT_ID", "forced-id")
    assert checkpoints.explain_default_id() == "forced-id"
