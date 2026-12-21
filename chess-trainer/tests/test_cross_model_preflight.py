import pytest

from chess_trainer.cross_model_preflight import estimate, scenarios


def test_counts_selector_both_models_and_separate_incumbent_control():
    result = estimate(
        positions=10, games_per_arm=4, model_moves_per_game=20,
        tokens_per_model_move=1000, dual_move_seconds=2,
    )
    assert result["incumbent_full_legal_set_evaluations"] == 170
    assert result["fullweight_full_legal_set_evaluations"] == 90
    assert result["tinker_input_tokens_no_cache_discount"] == 170_000
    assert result["launch_authorized"] is False


def test_protective_cost_includes_paid_endpoint_overhead_and_contingency():
    result = scenarios()
    cost = result["protective_planning"]
    assert cost["fireworks_billed_hours_planning"] > 55
    assert cost["total_with_contingency_usd"] == pytest.approx(1021.95)
    assert result["approval"]["approved_usd"] == 0
    assert result["approval"]["metered_smoke_requested_all_in_cap_usd"] == 10
    assert result["static_only_planning"]["total_with_contingency_usd"] == pytest.approx(76.39)
    assert cost["total_with_contingency_usd"] > result["expected_planning"]["total_with_contingency_usd"]


def test_negative_rate_cannot_make_budget_look_affordable():
    with pytest.raises(ValueError):
        estimate(model_moves_per_game=100, tokens_per_model_move=1000,
                 dual_move_seconds=2, fireworks_per_gpu_hour=-8)