"""River sampling reservations keep concurrent campaign spend hard-boxed."""

from __future__ import annotations

import pytest

from chess_trainer import river_io
from chess_trainer.config import CONFIG


def test_budget_reserves_concurrent_requests_and_settles_actual_usage():
    seen = []
    budget = river_io.SamplingAccounting(
        100, lambda p, c, r: seen.append((p, c, r))
    )
    a = budget.reserve(60)
    b = budget.reserve(40)
    assert budget.remaining == 0
    with pytest.raises(river_io.CompletionTokenBudgetExceeded):
        budget.reserve(1)

    budget.settle(a, prompt_tokens=10, completion_tokens=20, requests=2)
    assert budget.spent == 20
    assert budget.remaining == 40
    budget.settle(b, prompt_tokens=5, completion_tokens=10, requests=1)
    assert budget.spent == 30
    assert budget.remaining == 70
    assert seen == [(10, 20, 2), (5, 10, 1)]


def test_budget_release_after_failed_request_restores_capacity():
    budget = river_io.SamplingAccounting(50)
    reservation = budget.reserve(50)
    budget.release(reservation)
    assert budget.remaining == 50


def test_budget_rejects_resume_that_already_overspent():
    with pytest.raises(river_io.CompletionTokenBudgetExceeded):
        river_io.SamplingAccounting(100, spent=101)


def test_parallelism_is_limited_by_worst_case_reservations():
    budget = river_io.SamplingAccounting(200, spent=40)
    assert budget.parallelism(50, requested=16) == 3
    held = budget.reserve(150)
    with pytest.raises(river_io.CompletionTokenBudgetExceeded):
        budget.parallelism(50, requested=16)
    budget.release(held)


def test_batch_sampling_seam_reserves_and_records_every_provider_chunk(monkeypatch):
    seen = []
    budget = river_io.SamplingAccounting(
        60, lambda p, c, r: seen.append((p, c, r))
    )
    sc = river_io.RiverSamplingClient(sampling_accounting=budget)
    params = river_io._RiverSamplingParams(
        max_tokens=10, temperature=0.8, stop=[]
    )
    monkeypatch.setattr(CONFIG, "river_sample_batch", 2)
    monkeypatch.setattr(river_io, "encode", lambda tokenizer, prompt: [1] * len(prompt))

    def fake_sample_batch(params, prompt_ids, n, tokenizer, base_model, checkpoint):
        return [
            [
                river_io.Sample(
                    text="ok", token_ids=[1, 2, 3], logprobs=[-1.0, -1.0, -1.0]
                )
                for _ in range(n)
            ]
            for _ in prompt_ids
        ]

    monkeypatch.setattr(river_io, "_sample_batch", fake_sample_batch)
    groups = river_io.batch_sample_moves(
        sc, object(), ["a", "bb", "ccc"], 2, params
    )

    assert [len(g) for g in groups] == [2, 2, 2]
    assert budget.spent == 18
    assert budget.remaining == 42
    assert sum(x[0] for x in seen) == 12  # prompt lengths, each sampled twice
    assert sum(x[1] for x in seen) == 18
    assert sum(x[2] for x in seen) == 3