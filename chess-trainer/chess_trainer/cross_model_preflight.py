"""Offline, all-in cost arithmetic for the cross-model correction diagnostic.

No provider client is constructed here. Estimates are scenarios, NOT a spend
authorization or measured throughput. The selector scores two models; its
control scores the incumbent again on its own trajectories. Forgetting that
third scoring stream would materially underprice the experiment.
"""

from __future__ import annotations

import json
import math


def estimate(
    *,
    positions: int = 798,
    games_per_arm: int = 400,
    model_moves_per_game: int,
    tokens_per_model_move: int,
    dual_move_seconds: float,
    fixed_endpoint_hours: float = 6,
    fireworks_per_gpu_hour: float = 8,
    tinker_per_million_input: float = 0.195,
    storage_transfer_reserve: float = 10,
    contingency: float = 0.25,
) -> dict:
    """Price all phases, with baseline games outside the Fireworks billing window.

    Six fixed endpoint hours reserve identity/capability smoke, static scoring,
    wake-up/retry allowance and teardown; offline labels/fitting must happen
    while the endpoint is deleted. The clock ceiling is an assumption that a
    paid smoke must validate, not a latency measurement.
    """
    numeric = locals().copy()
    if any(isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) or v < 0
           for v in numeric.values()):
        raise ValueError("preflight inputs must be nonnegative numbers")
    if not model_moves_per_game or not tokens_per_model_move or not dual_move_seconds:
        raise ValueError("workload/latency inputs must be positive")
    incumbent_positions = positions + 2 * games_per_arm * model_moves_per_game
    fullweight_positions = positions + games_per_arm * model_moves_per_game
    tinker_tokens = incumbent_positions * tokens_per_model_move
    endpoint_hours = (
        fixed_endpoint_hours
        + games_per_arm * model_moves_per_game * dual_move_seconds / 3600
    )
    tinker_usd = tinker_tokens * tinker_per_million_input / 1_000_000
    fireworks_usd = endpoint_hours * fireworks_per_gpu_hour
    subtotal = tinker_usd + fireworks_usd + storage_transfer_reserve
    return {
        "assumptions": numeric,
        "incumbent_full_legal_set_evaluations": incumbent_positions,
        "fullweight_full_legal_set_evaluations": fullweight_positions,
        "tinker_input_tokens_no_cache_discount": tinker_tokens,
        "fireworks_billed_hours_planning": round(endpoint_hours, 3),
        "tinker_usd": round(tinker_usd, 2),
        "fireworks_usd": round(fireworks_usd, 2),
        "storage_transfer_reserve_usd": storage_transfer_reserve,
        "total_with_contingency_usd": round(subtotal * (1 + contingency), 2),
        "launch_authorized": False,
    }


def scenarios() -> dict:
    return {
        "schema": "cross-model-correction-cost-preflight/1",
        "status": "BLOCKED_PENDING_SEPARATE_SPEND_APPROVAL_AND_METERED_SMOKE",
        "scope": "798 paired static states; conditional 400 selector + 400 incumbent games, 200-ply game cap",
        "expected_planning": estimate(
            model_moves_per_game=75, tokens_per_model_move=10_000,
            dual_move_seconds=3.5,
        ),
        "protective_planning": estimate(
            model_moves_per_game=100, tokens_per_model_move=20_000,
            dual_move_seconds=5,
        ),
        "static_only_planning": estimate(
            games_per_arm=0, model_moves_per_game=100,
            tokens_per_model_move=20_000, dual_move_seconds=5,
        ),
        "important_limits": [
            "Throughput/token workloads are planning assumptions, not measurements of this paired runner.",
            "The 200-ply game cap bounds moves, not tokens per move or wall time; live admission control must enforce the cash cap.",
            "Tinker compute_logprobs billing must be checked against the input-rate assumption in the initial metered smoke.",
            "No cached-token discounts, free inference, or existing credits assumed.",
            "One unrestricted-region H100 replica; baseline-only games and CPU-only work run with Fireworks deleted.",
            "Delete and verify terminal DELETED on every stop, exception, phase pause and reboot; never leave paid capacity idle for user approval.",
            "A cap is not a promise to finish: stop BLOCKED_COST if the smoke or updated projection cannot fit the remaining full stage.",
        ],
        "approval": {
            "approved_usd": 0,
            "metered_smoke_requested_all_in_cap_usd": 10,
            "smoke_max_positions": 10,
            "smoke_excludes_bulk_static_and_games": True,
            "later_static_budget_planning_usd_not_requested": 100,
            "later_all_in_budget_planning_usd_not_requested": 1100,
            "training_or_promotion_authorized": False,
        },
        "price_sources_checked": {
            "as_of": "2026-09-05",
            "fireworks": {
                "url": "https://fireworks.ai/pricing",
                "h100_usd_per_gpu_hour_from_2026_09_01": 8,
                "historical_august_rate_not_used": 7,
            },
            "tinker": {
                "url": "https://tinker-docs.thinkingmachines.ai/tinker/models/",
                "model": "Qwen/Qwen3-8B",
                "prefill_usd_per_million": 0.195,
                "cached_prefill_usd_per_million_not_used": 0.039,
                "sample_usd_per_million_not_used": 0.60,
            },
        },
    }


if __name__ == "__main__":
    print(json.dumps(scenarios(), indent=2, allow_nan=False))