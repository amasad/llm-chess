"""Task #449: mean-regret deltas must ship with their median + better/worse
split, and a near-even split must warn -- so a static-pack win carried by a
fat tail can never pass a gate on its mean alone."""

from chess_trainer import decision_split, frozen_eval
from chess_trainer.search_probe import simulate_policy


def test_split_reports_median_and_counts():
    # The two-ply search shape: a few huge rescues, mostly coin flips.
    deltas = [-500, -450, -5, -3, -2, 4, 3, 5, 2, 0]
    s = decision_split.split_paired_deltas(deltas)
    assert s["n"] == 10
    assert s["better"] == 5 and s["worse"] == 4 and s["tied"] == 1
    assert s["median_delta_cp"] == -1.0
    assert s["mean_delta_cp"] < -90  # the mean the tail sells
    assert s["warning"]  # ...is flagged as a near-even split


def test_lopsided_split_does_not_warn():
    s = decision_split.split_paired_deltas([-10] * 20 + [5] * 2)
    assert s["better"] == 20 and s["worse"] == 2
    assert s["warning"] is None


def test_empty_and_all_tied_are_safe():
    assert decision_split.split_paired_deltas([])["warning"] is None
    s = decision_split.split_paired_deltas([0, 0])
    assert s["tied"] == 2 and s["warning"] is None


def test_search_lane_numbers_warn():
    # 38 better / 26 worse -- the exact split that hid a zero-Elo lane.
    assert decision_split.near_even_warning(38, 26)
    assert decision_split.near_even_warning(60, 10) is None


def test_format_split_carries_the_warning():
    s = decision_split.split_paired_deltas([-300, -1, 1, -2, 2, 1])
    text = decision_split.format_split(s)
    assert "median" in text and "better" in text
    assert "WARNING" in text


def test_simulate_policy_reports_changed_decision_split():
    # Two positions where search overrides the one-ply pick: one big rescue,
    # one small harm -- great mean, coin-flip split.
    def cand(uci, root_score, regret):
        return {"uci": uci, "root_score": root_score, "true_regret_cp": regret,
                "threats": {"peak": 0.0}}

    records = [
        {"candidates": [cand("a", 1.0, 400), cand("b", 0.9, 0)]},
        {"candidates": [cand("c", 1.0, 0), cand("d", 0.9, 10)]},
    ]
    # lam huge + zero threat means value is -deficit... force override via
    # threats instead: give the one-ply pick a huge threat penalty.
    records[0]["candidates"][0]["threats"]["peak"] = 100.0
    records[1]["candidates"][0]["threats"]["peak"] = 100.0
    out = simulate_policy(records, variant="peak", lam=1.0, k=2)
    cd = out["changed_decisions"]
    assert cd["n"] == 2
    assert cd["better"] == 1 and cd["worse"] == 1
    assert cd["median_delta_cp"] is not None
    assert "median_delta_cp" in cd and cd["warning"]


def test_ordered_gate_notes_include_the_split(monkeypatch):
    per_ref = [{"legal": True, "regret_cp": r} for r in [100, 100, 100, 0]]
    per_new = [{"legal": True, "regret_cp": r} for r in [0, 90, 110, 0]]
    ref_pack = {"greedy_legal_rate": 0.9, "mean_regret_cp": 75.0,
                "blunder_rate": 0.2, "per_position": per_ref}
    new_pack = {"greedy_legal_rate": 0.9, "mean_regret_cp": 50.0,
                "blunder_rate": 0.1, "per_position": per_new}
    bench = {"greedy": {"match_score": 0.3, "completion_rate": 0.5},
             "sampled": {"match_score": 0.3, "completion_rate": 0.5}}
    ok, verdict = frozen_eval.ordered_gate(new_pack, ref_pack, bench, bench)
    assert "changed decisions" in verdict
    assert "median" in verdict
    # 1 better / 2 worse of 3 changed -> near-even, surfaced in the verdict.
    assert "NEAR-EVEN SPLIT" in verdict


def test_paired_regret_split_none_without_records():
    assert frozen_eval.paired_regret_split({}, {}) is None
