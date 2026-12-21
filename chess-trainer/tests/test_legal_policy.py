import math

import chess

from chess_trainer.legal_policy import (
    game_clustered_difference,
    game_clustered_metrics,
    improved_target,
    phase_bucket,
    ranking_metrics,
    severity_bucket,
    stratified_split,
)
from chess_trainer.frozen_eval import evaluate_pack


def test_improved_target_normalizes_is_deterministic_and_stays_soft():
    args = ([-1.0, -1.2, -3.0], [20, 15, -500])
    p1, q1 = improved_target(*args)
    p2, q2 = improved_target(*args)
    assert p1 == p2
    assert q1 == q2
    assert math.isclose(sum(p1), 1.0, abs_tol=1e-12)
    assert math.isclose(sum(q1), 1.0, abs_tol=1e-12)
    assert all(x > 0 for x in q1)
    assert max(q1) < 0.99
    # The very bad move loses mass; the two near-equivalent alternatives both
    # remain live instead of the target collapsing to one hard label.
    assert q1[2] < p1[2]
    assert q1[0] > 0.25 and q1[1] > 0.20


def test_lower_value_temperature_makes_target_more_selective():
    scores = [-1.0, -1.0, -1.0]
    values = [0, -60, -300]
    _, cold = improved_target(scores, values, value_temperature_cp=40)
    _, warm = improved_target(scores, values, value_temperature_cp=300)
    assert cold[0] > warm[0]
    assert cold[2] < warm[2]


def test_near_equivalent_moves_are_preserved():
    _, q = improved_target([-2.0, -2.0, -5.0], [50, 48, -400])
    assert abs(q[0] - q[1]) < 0.02
    assert q[0] > 0.35 and q[1] > 0.35


def test_phase_and_severity_buckets():
    assert phase_bucket(chess.Board()) == "opening"
    assert phase_bucket(chess.Board("8/8/8/8/8/4k3/8/4K3 w - - 0 60")) == "endgame"
    assert severity_bucket(99) == "sound"
    assert severity_bucket(100) == "blunder"
    assert severity_bucket(300) == "severe"


def test_stratified_split_is_deterministic_disjoint_and_balanced():
    rows = [
        {"fen": f"fen-{s}-{i}", "stratum": s}
        for s in ("opening:sound", "middlegame:blunder", "endgame:severe")
        for i in range(10)
    ]
    a = stratified_split(rows, total=24, holdout_fraction=0.25, seed=7)
    b = stratified_split(rows, total=24, holdout_fraction=0.25, seed=7)
    assert a == b
    assert len(a) == 24
    train = {r["fen"] for r in a if r["split"] == "train"}
    holdout = {r["fen"] for r in a if r["split"] == "holdout"}
    assert train.isdisjoint(holdout)
    counts = {}
    for r in a:
        counts[r["stratum"]] = counts.get(r["stratum"], 0) + 1
    assert set(counts.values()) == {8}


def test_ranking_metrics_report_soft_blunder_probability_and_change():
    rows = [{
        "actions": [
            {"cp_regret": 0, "parent_prob": 0.3},
            {"cp_regret": 150, "parent_prob": 0.6},
            {"cp_regret": 400, "parent_prob": 0.1},
        ],
        "current": [0.7, 0.2, 0.1],
    }]
    m = ranking_metrics(
        rows,
        lambda r: r["current"],
        parent_probability_fn=lambda r: [a["parent_prob"] for a in r["actions"]],
    )
    assert m["top_choice_agreement"] == 1.0
    assert math.isclose(m["expected_cp_regret"], 70.0)
    assert math.isclose(m["blunder_probability"], 0.3)
    assert math.isclose(m["severe_blunder_probability"], 0.1)
    assert m["ranking_change"]["top_choice_changed"] == 1.0
    assert m["ranking_change"]["top_choice_improved"] == 1.0


def test_clustered_bootstrap_uses_game_records_and_reports_differences():
    control = [
        {"result": "loss", "scored_moves": 10, "blunders": 3, "severe_blunders": 1},
        {"result": "draw", "scored_moves": 20, "blunders": 4, "severe_blunders": 2},
        {"result": "win", "scored_moves": 10, "blunders": 1, "severe_blunders": 0},
    ]
    treatment = [
        {"result": "loss", "scored_moves": 10, "blunders": 1, "severe_blunders": 0},
        {"result": "draw", "scored_moves": 20, "blunders": 2, "severe_blunders": 1},
        {"result": "win", "scored_moves": 10, "blunders": 0, "severe_blunders": 0},
    ]
    ctl = game_clustered_metrics(control, samples=200, seed=1)
    diff = game_clustered_difference(treatment, control, samples=200, seed=1)
    assert ctl["games"] == 3
    assert len(ctl["blunder_rate_ci95"]) == 2
    assert diff["blunder_rate"]["delta"] < 0
    assert diff["match_score"]["delta"] == 0


def test_cot_frozen_eval_reports_clean_format_and_severe_blunders():
    board = chess.Board()
    pack = [{
        "fen": board.fen(),
        "moves": {"e2e4": 20, "a2a3": -400},
    }]
    calls = 0

    def sample_fn(prompts, n, temperature):
        nonlocal calls
        calls += 1
        # Greedy is legal but recovered only by the fallback scanner; sampled
        # call can use the same text. Regret is severe by the 300cp threshold.
        return [["reason without tag a2a3"] * n for _ in prompts]

    metrics = evaluate_pack(sample_fn, pack, sampled_n=1)
    assert calls == 2
    assert metrics["greedy_legal_rate"] == 1.0
    assert metrics["greedy_format_ok_rate"] == 0.0
    assert metrics["severe_blunder_rate"] == 1.0