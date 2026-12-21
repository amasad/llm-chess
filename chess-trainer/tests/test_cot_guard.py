"""Task #323: the CoT interface guard must be un-fakeable.

Covers: threshold behavior, the became-unmeasurable=FAIL rule, the hard-gate
raise, the legal_policy_run verdict wiring (a failing guard can never yield a
positive verdict), and the sweep's winner selection (a failing guard can
never win).
"""

import math

import pytest

from chess_trainer import cot_guard
from chess_trainer.cot_guard import CotGuardFailure, cot_guard as guard, enforce_cot_guard


PARENT = {
    "greedy_legal_rate": 0.667,
    "greedy_format_rate": 0.667,
    "mean_regret_cp": 196.4,
    "grounded_claim_rate": 1.0,
}


def _child(**over):
    c = dict(PARENT)
    c.update(over)
    return c


def test_within_thresholds_passes():
    detail, ok = guard(PARENT, _child(greedy_legal_rate=0.63, greedy_format_rate=0.64,
                                      mean_regret_cp=210.0, grounded_claim_rate=0.95))
    assert ok
    assert detail["legal_rate_drop"] == pytest.approx(0.037, abs=1e-6)


@pytest.mark.parametrize("over", [
    {"greedy_legal_rate": 0.60},          # 6.7pp legal drop
    {"greedy_format_rate": 0.60},         # 6.7pp format drop
    {"mean_regret_cp": 222.0},            # 25.6cp worse
    {"grounded_claim_rate": 0.85},        # 15pp grounded drop
])
def test_each_threshold_fails(over):
    _, ok = guard(PARENT, _child(**over))
    assert not ok


@pytest.mark.parametrize("key", ["greedy_legal_rate", "greedy_format_rate",
                                 "mean_regret_cp", "grounded_claim_rate"])
def test_child_none_is_fail_not_skip(key):
    """The task-297 hole: a child that produces nothing gradable must FAIL."""
    _, ok = guard(PARENT, _child(**{key: None}))
    assert not ok


def test_parent_none_is_skipped():
    base = dict(PARENT, grounded_claim_rate=None, mean_regret_cp=None)
    _, ok = guard(base, _child(grounded_claim_rate=None, mean_regret_cp=None))
    assert ok


def test_format_ok_rate_fallback_key():
    base = {"greedy_legal_rate": 0.6, "greedy_format_ok_rate": 0.6}
    _, ok = guard(base, {"greedy_legal_rate": 0.6, "greedy_format_ok_rate": 0.5})
    assert not ok
    _, ok = guard(base, {"greedy_legal_rate": 0.6, "greedy_format_ok_rate": 0.58})
    assert ok


def test_recorded_task297_failure_still_fails():
    # Exact recorded numbers: control 52.5%/56.7%, treatment 0%/0%+None regret.
    _, ok = guard(PARENT, {"greedy_legal_rate": 0.525, "greedy_format_rate": 0.5667,
                           "mean_regret_cp": 883.3, "grounded_claim_rate": None})
    assert not ok
    _, ok = guard(PARENT, {"greedy_legal_rate": 0.0, "greedy_format_rate": 0.0,
                           "mean_regret_cp": None, "grounded_claim_rate": None})
    assert not ok


def test_enforce_raises_and_env_optout(monkeypatch):
    monkeypatch.delenv("COT_GUARD_ENFORCE", raising=False)
    with pytest.raises(CotGuardFailure):
        enforce_cot_guard(PARENT, _child(greedy_legal_rate=0.0), context="unit")
    monkeypatch.setenv("COT_GUARD_ENFORCE", "0")
    detail = enforce_cot_guard(PARENT, _child(greedy_legal_rate=0.0))
    assert detail["legal_rate_drop"] == pytest.approx(0.667)
    # And a pass returns detail without raising, regardless of the env.
    monkeypatch.delenv("COT_GUARD_ENFORCE", raising=False)
    enforce_cot_guard(PARENT, dict(PARENT))


# --------------------------------------------------------------------------- #
# Verdict wiring: a failing CoT guard can never be reported as a pass.
# --------------------------------------------------------------------------- #
def _arm(cot, regret=900.0, blunder=0.5):
    return {
        "ranking": {
            "expected_cp_regret": regret,
            "blunder_probability": blunder,
            "ranking_change": {"mean_kl_from_parent": 0.5},
        },
        "cot": cot,
    }


def _diff(match=0.1, blunder=-0.1):
    return {"match_score": {"delta": match, "ci95": [0, 0]},
            "blunder_rate": {"delta": blunder, "ci95": [0, 0]}}


def test_verdict_never_positive_when_cot_guard_fails():
    from chess_trainer.legal_policy_run import _verdict

    baseline = {"ranking": {}, "cot": dict(PARENT)}
    ctl = _arm(dict(PARENT), regret=1000.0, blunder=0.6)
    # Treatment wins every game/ranking criterion but destroys the interface.
    trt = _arm(_child(greedy_legal_rate=0.0, greedy_format_rate=0.0,
                      mean_regret_cp=None, grounded_claim_rate=None),
               regret=900.0, blunder=0.5)
    category, detail = _verdict(baseline, ctl, trt, _diff())
    assert not detail["cot_guard_ok"]
    assert category != "improved shipped policy"

    # Identical setup with a healthy interface IS positive -- proving the
    # guard is the deciding wire, not some other criterion.
    trt_ok = _arm(dict(PARENT), regret=900.0, blunder=0.5)
    category_ok, detail_ok = _verdict(baseline, ctl, trt_ok, _diff())
    assert detail_ok["cot_guard_ok"]
    assert category_ok == "improved shipped policy"


# --------------------------------------------------------------------------- #
# Sweep wiring: a failing guard can never win; schedules are exact.
# --------------------------------------------------------------------------- #
def test_pick_winner_refuses_failed_guards():
    from chess_trainer.cot_rehearsal_sweep import pick_winner

    arms = {
        "w4": {"guard": {"ok": False}},
        "tail": {"guard": {"ok": False}},
        "s25": {"guard": {"ok": False}},
    }
    assert pick_winner(arms) is None
    arms["s25"]["guard"]["ok"] = True
    assert pick_winner(arms) == "s25"
    arms["w4"]["guard"]["ok"] = True   # preferred over s25
    assert pick_winner(arms) == "w4"
    # Missing / malformed guard never wins.
    assert pick_winner({"w4": {}, "tail": {"guard": {}}}) is None


def test_build_schedule_orderings():
    from chess_trainer.cot_rehearsal_sweep import build_schedule

    comm = [{"prompt": f"c{i}", "completion": "x"} for i in range(30)]
    terse = [{"prompt": f"t{i}", "completion": "y"} for i in range(100)]
    recipe = {"commentary_fraction": 0.10, "commentary_weight": 1.0,
              "ordering": "tail"}
    sched = build_schedule(recipe, comm, terse, rows=100)
    assert len(sched) == 100
    assert sum(r["kind"] == "commentary" for r in sched) == 10
    assert all(r["kind"] == "commentary" for r in sched[-10:])

    recipe["ordering"] = "interleaved"
    sched = build_schedule(recipe, comm, terse, rows=100)
    assert len(sched) == 100
    idx = [i for i, r in enumerate(sched) if r["kind"] == "commentary"]
    assert idx and idx[-1] < 99  # woven through, not clumped at the end
    assert math.isclose(len(idx) / 100, 0.10, abs_tol=0.02)

    with pytest.raises(ValueError):
        build_schedule({"commentary_fraction": 0.5, "commentary_weight": 1.0,
                        "ordering": "bogus"}, comm * 2, terse, rows=100)


def test_continuation_defaults_shape():
    d = cot_guard.CONTINUATION_DEFAULTS
    assert set(d) == {"commentary_fraction", "commentary_weight", "ordering"}
    assert 0 < d["commentary_fraction"] < 1
    assert d["commentary_weight"] >= 1.0
    assert d["ordering"] in {"interleaved", "tail"}


def test_paired_regret_overrides_confounded_aggregate():
    """A child that answers MORE positions must be judged on the both-legal
    intersection, not on unpaired means over different populations."""
    base_pp = ([{"legal": True, "regret_cp": 10, "grounded_ok": 1, "grounded_total": 1}] * 60
               + [{"legal": False, "regret_cp": None, "grounded_ok": 1, "grounded_total": 1}] * 60)
    # Child: legal everywhere; same regret (12) on shared positions, huge
    # regret (900) on the previously-unanswerable ones -> unpaired mean
    # explodes but paired delta is only +2cp.
    child_pp = ([{"legal": True, "regret_cp": 12, "grounded_ok": 1, "grounded_total": 1}] * 60
                + [{"legal": True, "regret_cp": 900, "grounded_ok": 1, "grounded_total": 1}] * 60)
    base = dict(PARENT, mean_regret_cp=10.0, per_position=base_pp)
    child = _child(mean_regret_cp=456.0, per_position=child_pp)
    detail, ok = guard(base, child)
    assert detail["paired"] is True and detail["paired_positions"] == 60
    assert detail["cp_regret_worse"] == pytest.approx(2.0)
    assert ok
    # And genuinely worse paired play still fails.
    for r in child_pp[:60]:
        r["regret_cp"] = 40
    _, ok2 = guard(base, _child(mean_regret_cp=456.0, per_position=child_pp))
    assert not ok2
