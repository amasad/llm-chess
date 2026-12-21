"""Gates and accounting for the Opus-vs-commentary CoT probe (task #427).

Fully offline: the measurements are synthetic, because what is under test is the
*decision rule* -- which numbers kill a paid generator lane and which let it
through -- not any particular measurement of any particular model.
"""

from __future__ import annotations

import json

import chess

from chess_trainer import opus_cot_probe as probe


def _result(**over) -> dict:
    """A probe result for a generator that matches commentary and is cheap."""
    move = {
        "positions_probed": 174, "legal_rate": 0.99, "starved_rate": 0.0,
        "legal_rate_of_answered": 0.99,
        "opus_mean_cp_loss": 12.0, "opus_median_cp_loss": 4.0,
        "opus_mean_cp_loss_capped": 12.0,
        "human_mean_cp_loss": 4.2, "human_median_cp_loss": 0.0,
        "human_mean_cp_loss_capped": 4.2, "cp_cap": 300,
        "paired_positions": 172,
        "paired_mean_regret_delta_cp": 7.8,
        "paired_mean_regret_delta_cp_capped": 7.8,
        "opus_within_gate_rate": 0.8, "keep_rate": 0.9,
        "keep_rate_first_round": 0.8,
    }
    prose = {
        "opus_kept": {"grounded_claim_rate": 0.95},
        "human_same_positions": {"grounded_claim_rate": 1.0},
        "human_all_probed": {"grounded_claim_rate": 0.85},
    }
    econ = {"model": "m", "reasoning_effort": "low", "calls": 200,
            "input_tokens": 1, "output_tokens": 1, "reasoning_tokens": 0,
            "cost_usd": 1.0, "kept_traces": 160, "usd_per_kept_trace": 0.005,
            "projected_usd": {}}
    move.update(over.pop("move_quality", {}))
    prose.update(over.pop("trace_quality", {}))
    econ.update(over.pop("economics", {}))
    return {"move_quality": move, "trace_quality": prose, "economics": econ}


def _gate(verdict: dict, name: str) -> dict:
    return next(c for c in verdict["checks"] if c["gate"] == name)


def test_cheap_accurate_generator_passes_every_gate():
    v = probe.decide(_result())
    assert v["decision"] == "GO"
    assert all(c["pass"] for c in v["checks"])
    assert v["largest_affordable_scale"] == max(probe.SLICE_SCALES)


def test_regret_gate_reads_the_capped_statistic():
    """A couple of missed forced mates are worth thousands of centipawns and would
    otherwise decide the gate by themselves, so the capped mean is what counts --
    the reading most favourable to the generator."""
    v = probe.decide(_result(move_quality={
        "paired_mean_regret_delta_cp": 900.0,          # mate-score outliers
        "paired_mean_regret_delta_cp_capped": 8.0,     # typical move is fine
    }))
    assert _gate(v, "paired move quality")["pass"]
    assert "+900.0cp raw" in _gate(v, "paired move quality")["detail"]

    v = probe.decide(_result(move_quality={
        "paired_mean_regret_delta_cp": 753.6,
        "paired_mean_regret_delta_cp_capped": 128.5,   # typical move is worse too
    }))
    assert not _gate(v, "paired move quality")["pass"]
    assert v["decision"] == "KILL"


def test_good_traces_do_not_rescue_an_unaffordable_generator():
    """Keep rate, not token price, sets $/kept trace: a generator whose traces grade
    well but whose moves are usually rejected still fails the budget gate."""
    v = probe.decide(_result(economics={"usd_per_kept_trace": 0.1084}))
    assert _gate(v, "grounded-claim rate")["pass"]
    assert not _gate(v, "stage-1 affordability")["pass"]
    assert v["largest_affordable_scale"] is None
    assert v["decision"] == "KILL"


def test_ungrounded_prose_fails_even_when_the_moves_are_strong():
    v = probe.decide(_result(trace_quality={
        "opus_kept": {"grounded_claim_rate": 0.5},
    }))
    assert not _gate(v, "grounded-claim rate")["pass"]


def test_usage_accumulates_across_resumed_runs(tmp_path, monkeypatch):
    """The probe is resumable, so spend has to survive the restart -- otherwise a
    resumed run reports only its own tail and $/kept trace reads far too cheap."""
    monkeypatch.setattr(probe, "USAGE_PATH", str(tmp_path / "usage.json"))
    first = probe._save_usage({"calls": 10, "cost_usd": 1.5}, base=probe._load_usage())
    assert first["calls"] == 10 and first["cost_usd"] == 1.5
    # a fresh process: base is whatever is on disk, session starts at zero again
    total = probe._save_usage({"calls": 4, "cost_usd": 0.5}, base=probe._load_usage())
    assert total["calls"] == 14 and total["cost_usd"] == 2.0
    assert probe._load_usage()["cost_usd"] == 2.0


def test_starved_replies_are_not_counted_as_illegal_moves(tmp_path, monkeypatch):
    """A reasoning model that spends its whole output budget on hidden thinking
    returns an empty reply. That is a token-budget failure, not a bad move, and
    reporting it as illegal would libel the model."""
    board = chess.Board()
    other = chess.Board()
    other.push_uci("e2e4")
    third = chess.Board()
    third.push_uci("d2d4")
    entries = [
        {"fen": b.fen(), "ply": b.ply(), "scored": [], "best_cp": 0,
         "human_move": "e2e4", "human_cp_loss": 0,
         "human_completion": " The centre is contested. <move>e2e4</move>"}
        for b in (board, other, third)
    ]
    records = [
        {"fen": board.fen(), "round": 1, "legal": True, "cp_loss": 10,
         "move": "e2e4", "accepted": True, "text": "prose <move>e2e4</move>"},
        {"fen": other.fen(), "round": 1, "legal": False, "cp_loss": None,
         "move": None, "accepted": False, "text": "prose <move>a1a8</move>"},
        {"fen": third.fen(), "round": 1, "legal": False, "cp_loss": None,
         "move": None, "accepted": False, "text": ""},  # starved
    ]
    rec_path = tmp_path / "records.jsonl"
    rec_path.write_text("".join(json.dumps(r) + "\n" for r in records))
    monkeypatch.setattr(probe, "RECORDS_PATH", str(rec_path))
    monkeypatch.setattr(probe, "TRACES_PATH", str(tmp_path / "traces.jsonl"))

    move = probe.grade(entries, {"cost_usd": 0.0})["move_quality"]
    assert move["starved_rate"] == round(1 / 3, 4)
    assert move["legal_rate"] == round(1 / 3, 4)
    # the honest denominator for legality is the replies that actually answered
    assert move["legal_rate_of_answered"] == 0.5
