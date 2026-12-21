"""Multi-checkpoint ensemble scoring (task #440).

Covers what a game depends on: normalisation is per-member and scale-free
enough that one loud member cannot dictate the pick, combination happens
*before* the finishing guards, and any member failure degrades to exactly the
shipped single-checkpoint policy rather than to a broken one.
"""

from __future__ import annotations

import threading
import time

import chess
import pytest

from chess_trainer import ensemble


# --------------------------------------------------------------------------- #
# Flags + labels
# --------------------------------------------------------------------------- #
def test_disabled_by_default(monkeypatch):
    monkeypatch.delenv("ENGINE_ENSEMBLE", raising=False)
    assert ensemble.ensemble_enabled() is False
    assert ensemble.ensemble_policy_label() == ""


def test_policy_label_names_rule_and_roster(monkeypatch):
    monkeypatch.setenv("ENGINE_ENSEMBLE", "1")
    monkeypatch.setenv("ENGINE_ENSEMBLE_MEMBERS", "a,b")
    monkeypatch.setenv("ENGINE_ENSEMBLE_RULE", "rankmean")
    label = ensemble.ensemble_policy_label()
    assert "rankmean" in label and "anchor+a+b" in label
    # A different roster or rule must be a different label: the label keys the
    # ladder's rung cache, so two policies sharing one would silently merge.
    monkeypatch.setenv("ENGINE_ENSEMBLE_MEMBERS", "a,c")
    assert ensemble.ensemble_policy_label() != label


def test_unknown_rule_is_rejected(monkeypatch):
    monkeypatch.setenv("ENGINE_ENSEMBLE_RULE", "learned")
    with pytest.raises(ValueError):
        ensemble.ensemble_knobs()


def test_report_hides_config_when_off(monkeypatch):
    monkeypatch.delenv("ENGINE_ENSEMBLE", raising=False)
    rep = ensemble.ensemble_report()
    assert rep["ensemble"] is False and rep["ensemble_size"] == 1
    monkeypatch.setenv("ENGINE_ENSEMBLE", "1")
    monkeypatch.setenv("ENGINE_ENSEMBLE_MEMBERS", "a,b")
    rep = ensemble.ensemble_report()
    assert rep["ensemble"] is True and rep["ensemble_size"] == 3
    assert rep["ensemble_members"] == ["a", "b"]


# --------------------------------------------------------------------------- #
# Normalisation + combination
# --------------------------------------------------------------------------- #
def test_zmean_is_shift_and_scale_invariant():
    a = [-1.0, -3.0, -2.0]
    b = [10.0 * x + 100.0 for x in a]
    assert ensemble.normalise(a, "zmean") == pytest.approx(
        ensemble.normalise(b, "zmean")
    )


def test_rankmean_keeps_only_the_ordering():
    assert ensemble.normalise([-5.0, -1.0, -3.0], "rankmean") == [0.0, 1.0, 0.5]
    # Monotone transform: same ranks, same normalised vector.
    assert ensemble.normalise([-50.0, -1.0, -3.0], "rankmean") == [0.0, 1.0, 0.5]


def test_flat_member_expresses_no_preference():
    assert ensemble.normalise([-2.0, -2.0, -2.0], "zmean") == [0.0, 0.0, 0.0]
    # ...and therefore cannot move a combination.
    combined = ensemble.combine([[-1.0, -3.0], [-2.0, -2.0]], "zmean")
    assert combined[0] > combined[1]


def test_single_candidate_normalises_to_zero():
    for rule in ensemble.RULES:
        assert ensemble.normalise([-1.5], rule) == [0.0]


def test_normalisation_stops_the_widest_scale_member_dictating():
    """The reason raw summed logprobs are not combinable across adapters.

    Member A's scores live on a ten-times-wider scale than B's and C's, so a
    plain sum plays A's pick even though the other two both prefer the other
    move. Both pre-registered rules follow the majority instead."""
    wide = [-100.0, -110.0]      # prefers move 0, by 10 nats
    narrow_b = [-3.0, -1.0]      # prefers move 1, by 2
    narrow_c = [-3.0, -2.0]      # prefers move 1, by 1
    raw_sum = [sum(v) for v in zip(wide, narrow_b, narrow_c)]
    assert raw_sum.index(max(raw_sum)) == 0, "the failure mode being fixed"
    for rule in ensemble.RULES:
        combined = ensemble.combine([wide, narrow_b, narrow_c], rule)
        assert combined.index(max(combined)) == 1


def test_combine_rejects_ragged_vectors():
    with pytest.raises(ValueError):
        ensemble.combine([[1.0, 2.0], [1.0]], "zmean")


def test_single_member_combination_is_that_member_s_ordering():
    scores = [-3.0, -1.0, -2.0]
    for rule in ensemble.RULES:
        combined = ensemble.combine([scores], rule)
        assert combined.index(max(combined)) == scores.index(max(scores))


# --------------------------------------------------------------------------- #
# The scoring path
# --------------------------------------------------------------------------- #
class _FakeClient:
    """A stand-in scorer: maps uci -> score, or raises."""

    def __init__(self, table: dict[str, float] | None = None, *, boom=None):
        self.table = table or {}
        self.boom = boom
        self.calls = 0


def _fake_scorer(client, board, tokenizer=None):
    client.calls += 1
    if client.boom is not None:
        raise client.boom
    ucis = sorted(m.uci() for m in board.legal_moves)
    return ucis, [client.table.get(u, -9.0) for u in ucis]


def _install_members(monkeypatch, members: dict[str, _FakeClient]):
    monkeypatch.setattr(
        ensemble, "member_client",
        lambda mid: {"id": mid, "client": members[mid], "tokenizer": None},
    )


START = chess.Board()


def test_members_are_combined(monkeypatch):
    anchor = _FakeClient({"e2e4": -1.0, "d2d4": -2.0})
    other = _FakeClient({"d2d4": -1.0, "e2e4": -2.0})
    _install_members(monkeypatch, {"m": other})
    knobs = ensemble.EnsembleKnobs(members=("m",), rule="rankmean")
    ucis, scores, tel = ensemble.ensemble_scores(
        START, anchor_client=anchor, knobs=knobs, scorer=_fake_scorer)
    assert tel.combined and tel.members_failed == []
    assert tel.members_used == ["anchor", "m"]
    # Both models rank their favourite top and the other second, so the two
    # tie above every other move -- the point is that the *other* member's
    # opinion reached the combined vector at all.
    assert scores[ucis.index("e2e4")] == pytest.approx(scores[ucis.index("d2d4")])
    assert scores[ucis.index("e2e4")] > max(
        s for u, s in zip(ucis, scores) if u not in ("e2e4", "d2d4")
    )


def test_a_failed_member_falls_back_to_the_anchor_alone(monkeypatch):
    anchor = _FakeClient({"e2e4": -1.0})
    good = _FakeClient({"d2d4": -1.0})
    bad = _FakeClient(boom=RuntimeError("session wedged"))
    _install_members(monkeypatch, {"good": good, "bad": bad})
    knobs = ensemble.EnsembleKnobs(members=("good", "bad"), rule="zmean")
    ucis, scores, tel = ensemble.ensemble_scores(
        START, anchor_client=anchor, knobs=knobs, scorer=_fake_scorer)
    assert not tel.combined
    assert tel.members_failed == ["bad"]
    # Whole fallback, not a partial ensemble: the scores are the anchor's own,
    # so the degraded ply plays exactly the shipped single-model policy.
    assert ucis[scores.index(max(scores))] == "e2e4"
    assert scores == [-9.0 if u != "e2e4" else -1.0 for u in ucis]


def test_a_hung_member_cannot_stall_the_move(monkeypatch):
    """The timeout must bound wall clock, not just pick the fallback late.

    A ``with ThreadPoolExecutor`` would wait for the hung worker on exit
    (``shutdown(wait=True)``) even after the future timed out; the scoring
    path must abandon the straggler instead, so a wedged sampling session
    costs one timeout budget, never the length of the hang."""
    anchor = _FakeClient({"e2e4": -1.0})
    hung = _FakeClient()
    release = threading.Event()

    def slow_scorer(client, board, tokenizer=None):
        if client is hung:
            release.wait(10.0)  # a wedged member session
        return _fake_scorer(client, board, tokenizer)

    _install_members(monkeypatch, {"hung": hung})
    knobs = ensemble.EnsembleKnobs(members=("hung",), rule="zmean",
                                   timeout_s=0.2)
    t0 = time.monotonic()
    try:
        ucis, scores, tel = ensemble.ensemble_scores(
            START, anchor_client=anchor, knobs=knobs, scorer=slow_scorer)
        elapsed = time.monotonic() - t0
    finally:
        release.set()  # let the abandoned thread exit promptly
    assert elapsed < 2.0, f"hung member stalled the move for {elapsed:.1f}s"
    assert not tel.combined and tel.members_failed == ["hung"]
    assert "timeout" in tel.reason
    assert ucis[scores.index(max(scores))] == "e2e4"


def test_first_failure_skips_the_remaining_members(monkeypatch):
    """Once one member fails the ply falls back whole, so later members are
    not waited on (and telemetry says so honestly)."""
    anchor = _FakeClient({"e2e4": -1.0})
    bad = _FakeClient(boom=RuntimeError("dead"))
    slow = _FakeClient({"d2d4": -1.0})
    _install_members(monkeypatch, {"bad": bad, "slow": slow})
    knobs = ensemble.EnsembleKnobs(members=("bad", "slow"), rule="zmean",
                                   concurrency=1, timeout_s=30.0)
    _, scores, tel = ensemble.ensemble_scores(
        START, anchor_client=anchor, knobs=knobs, scorer=_fake_scorer)
    assert tel.members_failed == ["bad"]
    assert tel.members_skipped == ["slow"]
    assert not tel.combined and max(scores) == -1.0


def test_a_member_scoring_a_different_candidate_list_is_refused(monkeypatch):
    anchor = _FakeClient({"e2e4": -1.0})

    def _short_scorer(client, board, tokenizer=None):
        ucis, scores = _fake_scorer(client, board, tokenizer)
        if client is not anchor:
            return ucis[:5], scores[:5]
        return ucis, scores

    _install_members(monkeypatch, {"m": _FakeClient({"d2d4": -1.0})})
    knobs = ensemble.EnsembleKnobs(members=("m",), rule="zmean")
    _, scores, tel = ensemble.ensemble_scores(
        START, anchor_client=anchor, knobs=knobs, scorer=_short_scorer)
    assert not tel.combined and tel.members_failed == ["m"]
    assert max(scores) == -1.0


def test_no_members_configured_is_the_anchor(monkeypatch):
    anchor = _FakeClient({"e2e4": -1.0})
    knobs = ensemble.EnsembleKnobs(members=(), rule="zmean")
    ucis, scores, tel = ensemble.ensemble_scores(
        START, anchor_client=anchor, knobs=knobs, scorer=_fake_scorer)
    assert not tel.combined and tel.reason == "no members configured"
    assert ucis[scores.index(max(scores))] == "e2e4"


def test_member_client_rejects_unscorable_providers(monkeypatch):
    from chess_trainer import checkpoints

    monkeypatch.setattr(
        checkpoints, "get_checkpoint",
        lambda cid: {"id": cid, "sampler_path": "river://whatever"},
    )
    ensemble.reset_clients()
    with pytest.raises(LookupError):
        ensemble.member_client("riverish")


# --------------------------------------------------------------------------- #
# Serving integration: guards run AFTER combination, unchanged
# --------------------------------------------------------------------------- #
def test_guards_apply_after_combination(monkeypatch):
    """A mate-in-1 the ensemble ranks last is still played.

    The guards are a filter over the model's own scored legals; the ensemble
    only changes *which* scores those are, so mate delivery must survive it
    byte-for-byte."""
    from chess_trainer import evaluate

    # Back-rank mate: Ra8# is mate, and the ensemble is rigged to hate it.
    board = chess.Board("6k1/5ppp/8/8/8/8/8/R5K1 w - - 0 1")
    mate = ""
    for m in board.legal_moves:
        b = board.copy()
        b.push(m)
        if b.is_checkmate():
            mate = m.uci()
            break
    assert mate == "a1a8", "fixture must contain a mate in 1"

    anchor = _FakeClient({mate: -50.0})
    other = _FakeClient({mate: -60.0})
    monkeypatch.setenv("ENGINE_ENSEMBLE", "1")
    monkeypatch.setenv("ENGINE_ENSEMBLE_MEMBERS", "m")
    monkeypatch.setenv("ENGINE_ENSEMBLE_RULE", "zmean")
    monkeypatch.setenv("ENGINE_MATE_GUARD", "1")
    _install_members(monkeypatch, {"m": other})
    monkeypatch.setattr(evaluate, "score_legal_moves", _fake_scorer)

    played = evaluate.constrained_terse_argmax(anchor, board, tokenizer=None)
    assert played.uci() == mate
    assert other.calls >= 1, "the member must have been consulted"


def test_search_is_skipped_while_the_ensemble_is_on(monkeypatch):
    from chess_trainer import evaluate, search

    monkeypatch.setenv("ENGINE_ENSEMBLE", "1")
    monkeypatch.setenv("ENGINE_ENSEMBLE_MEMBERS", "m")
    monkeypatch.setenv("ENGINE_SEARCH", "1")
    # The label must not claim a search that never runs.
    assert search.search_policy_label() == ""

    anchor = _FakeClient({"e2e4": -1.0})
    _install_members(monkeypatch, {"m": _FakeClient({"e2e4": -1.0})})
    monkeypatch.setattr(evaluate, "score_legal_moves", _fake_scorer)
    called = []
    monkeypatch.setattr(search, "two_ply_index",
                        lambda *a, **k: called.append(1) or (0, None))
    evaluate.constrained_terse_argmax(anchor, chess.Board(), tokenizer=None)
    assert called == []


def test_ladder_policy_label_carries_the_ensemble(monkeypatch):
    from chess_trainer.elo_ladder import _shipped_policy_label

    monkeypatch.setenv("ENGINE_ENSEMBLE", "1")
    monkeypatch.setenv("ENGINE_ENSEMBLE_MEMBERS", "a,b")
    monkeypatch.setenv("ENGINE_ENSEMBLE_RULE", "zmean")
    with_ens = _shipped_policy_label(terse=True)
    monkeypatch.setenv("ENGINE_ENSEMBLE", "0")
    without = _shipped_policy_label(terse=True)
    assert "ensemble" in with_ens and "ensemble" not in without
    assert with_ens != without


# --------------------------------------------------------------------------- #
# Probe statistics
# --------------------------------------------------------------------------- #
def test_probe_reports_the_changed_decision_split():
    from chess_trainer import ensemble_probe

    # Two positions, three "members". The two non-anchor members outvote the
    # anchor on the first position (for the better) and agree on the second.
    rows = [
        {"candidates": ["a1a2", "b1b2"],
         "labels": {"a1a2": -100, "b1b2": 0},
         "scores": {"anchor": [-1.0, -2.0], "m1": [-3.0, -1.0],
                    "m2": [-3.0, -1.0]}},
        {"candidates": ["a1a2", "b1b2"],
         "labels": {"a1a2": 0, "b1b2": -100},
         "scores": {"anchor": [-1.0, -2.0], "m1": [-1.5, -2.0],
                    "m2": [-1.5, -2.0]}},
    ]
    out = ensemble_probe.compare_to_anchor(rows, "anchor",
                                           ["anchor", "m1", "m2"], "rankmean")
    assert out["changed_decisions"] == 1
    assert out["changed_better"] == 1 and out["changed_worse"] == 0
    assert out["mean_regret_delta_cp"] < 0
    assert out["ensemble"]["best_move_rate"] == 1.0
    assert out["anchor"]["best_move_rate"] == 0.5


def test_probe_disagreement_counts_argmax_flips():
    from chess_trainer import ensemble_probe

    rows = [
        {"candidates": ["a1a2", "b1b2"], "labels": {"a1a2": 0, "b1b2": -10},
         "scores": {"x": [-1.0, -2.0], "y": [-2.0, -1.0]}},
        {"candidates": ["a1a2", "b1b2"], "labels": {"a1a2": 0, "b1b2": -10},
         "scores": {"x": [-1.0, -2.0], "y": [-1.0, -3.0]}},
    ]
    d = ensemble_probe.pairwise_disagreement(rows, ["x", "y"])
    assert d["pairs"]["x|y"]["top1_disagreement"] == 0.5
    assert d["unanimous_rate"] == 0.5


def test_probe_regret_is_clipped():
    from chess_trainer import ensemble_probe

    labels = {"good": 0, "mate": -10_000}
    assert ensemble_probe._regret(labels, "mate") == ensemble_probe.REGRET_CLIP_CP
