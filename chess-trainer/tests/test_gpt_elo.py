"""gpt_elo -- adaptive rung walk, harness arms, results/verdict plumbing.

No network: the walk is tested with scripted per-rung scores, and the verdict
doc from synthetic result entries. Live OpenAI play is exercised by the
workflow run, not the test suite.
"""

from __future__ import annotations

import json

import pytest

from chess_trainer import gpt_elo
from chess_trainer.elo_ladder import LevelReport

LADDER = ["sfmix-20", "sfmix-10", "1320", "1500", "1700", "1900"]


def scripted_walk(scores: dict[str, float], start: str = "1320"):
    played: list[str] = []

    def play_rung(key: str) -> LevelReport:
        played.append(key)
        rep = LevelReport(opponent_elo=int(key) if key.isdigit() else 1000)
        rep.games, rep.wins = 10, int(round(scores[key] * 10))
        rep.losses = rep.games - rep.wins
        return rep

    reports = gpt_elo.adaptive_walk(LADDER, start, play_rung)
    return played, reports


def test_walk_descends_until_bracketed():
    played, reports = scripted_walk({"1320": 0.1, "sfmix-10": 0.2, "sfmix-20": 0.4})
    assert played == ["1320", "sfmix-10", "sfmix-20"]
    assert len(reports) == 3


def test_walk_ascends_on_high_scores():
    played, _ = scripted_walk({"1320": 0.9, "1500": 0.8, "1700": 0.5})
    assert played == ["1320", "1500", "1700"]


def test_walk_stops_at_ladder_edge():
    played, _ = scripted_walk({"1320": 0.0, "sfmix-10": 0.0, "sfmix-20": 0.0})
    assert played == ["1320", "sfmix-10", "sfmix-20"]  # no rung below the floor


def test_walk_mid_score_still_plays_a_neighbor():
    played, _ = scripted_walk({"1320": 0.5, "sfmix-10": 0.3})
    assert played == ["1320", "sfmix-10"]


def test_walk_oscillation_stops():
    # Down once, then the lower rung scores high: bracketed, stop.
    played, _ = scripted_walk({"1320": 0.2, "sfmix-10": 0.8})
    assert played == ["1320", "sfmix-10"]


def test_harness_arms():
    legacy = gpt_elo.harness_config("legacy")
    assert not legacy.chain and legacy.reasoning_effort is None
    assert legacy.starve_retries == 0
    improved = gpt_elo.harness_config("improved")
    assert improved.chain
    with pytest.raises(SystemExit):
        gpt_elo.harness_config("nope")


def _entry(harness: str, elo: float) -> dict:
    return {
        "model": "m", "harness": harness,
        "elo": {"display": f"{elo:.0f} (95% CI x-y)", "elo": elo},
        "levels": [{"opponent_elo": 1320, "games": 10, "score": 0.4,
                    "fallback_fire_rate": 0.05}],
        "games_per_rung": 12, "max_plies": 120, "attempts_per_move": 3,
        "reasoning_effort": "medium", "chained": harness == "improved",
        "usage": {"api_calls": 1, "input_tokens": 1, "output_tokens": 1,
                  "est_cost_usd": 1.0},
        "created": "2026-07-30T00:00:00+00:00",
    }


def test_save_and_verdict(tmp_path, monkeypatch):
    monkeypatch.setattr(gpt_elo, "GPT_ELO_PATH", str(tmp_path / "gpt_elo.json"))
    monkeypatch.setattr(gpt_elo, "VERDICT_PATH", str(tmp_path / "VERDICT.md"))
    gpt_elo._save_entry("m", _entry("legacy", 700))
    gpt_elo.write_verdict("m")  # only one arm: no verdict yet
    assert not (tmp_path / "VERDICT.md").exists()
    gpt_elo._save_entry("m", _entry("improved", 950))
    doc = json.loads((tmp_path / "gpt_elo.json").read_text())
    assert set(doc["models"]["m"]) == {"legacy", "improved"}
    gpt_elo.write_verdict("m")
    text = (tmp_path / "VERDICT.md").read_text()
    assert "+250 Elo" in text and "legacy" in text and "improved" in text
