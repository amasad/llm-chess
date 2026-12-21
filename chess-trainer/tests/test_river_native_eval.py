"""Offline tests for the River 35B native-eval harness (no network)."""

import json

from chess_trainer import river_native_eval as rne
from chess_trainer import run_status
from chess_trainer.config import CONFIG


def test_arm_configs_set_prompt_flags():
    terse = rne.ARMS["terse"]["cfg"](CONFIG)
    assert not terse.rl_cot and not terse.native_thinking

    native = rne.ARMS["native"]["cfg"](CONFIG)
    assert native.native_thinking and not native.rl_cot
    assert native.native_thinking_max_tokens == rne.NATIVE_MAX_TOKENS

    cot = rne.ARMS["cot"]["cfg"](CONFIG)
    assert cot.rl_cot and not cot.native_thinking
    assert cot.cot_max_tokens == rne.COT_MAX_TOKENS


def test_budgets_recorded_per_arm():
    for arm, spec in rne.ARMS.items():
        assert isinstance(spec["max_tokens"], int) and spec["max_tokens"] > 0
        assert "prompt_style" in spec and spec["prompt_style"]


def test_results_resume(tmp_path, monkeypatch):
    path = tmp_path / "results.json"
    monkeypatch.setattr(rne, "_RESULTS_FILE", str(path))
    assert rne._load_results() == {}
    rne._save_result("terse", {"label": "x"})
    rne._save_result("native", {"label": "y"})
    data = rne._load_results()
    assert set(data) == {"terse", "native"}
    # 'all' mode resume: only cot remains
    todo = [a for a in rne.REPORT_ORDER if a not in data]
    assert todo == ["cot"]


def test_bench_row_presets_suspect_false():
    payload = {
        "label": "native long thinking (35B base)",
        "completion": {"completion_rate": 0.0, "match_score": 0.0, "games": 4},
        "move_quality": {"legal_rate": 0.0},
        "max_tokens_budget": 4096,
    }
    row = rne._bench_row("native", payload)
    assert row["suspect"] is False
    # append-time annotation must respect the explicit suspect key even though
    # legal_rate 0.0 is far below the trained-checkpoint plausibility floor.
    annotated = run_status.annotate_suspect(dict(row))
    assert annotated["suspect"] is False
    assert "suspect_reason" not in annotated


def test_report_prints_without_all_arms(capsys, monkeypatch, tmp_path):
    path = tmp_path / "results.json"
    payload = {
        "label": "terse prompt (35B base)",
        "max_tokens_budget": 300,
        "completion": {"completion_rate": 0.0, "match_score": 0.0,
                       "avg_game_plies": 6.0, "forfeit_plies": [3, 5], "games": 4},
        "move_quality": {"legal_rate": 0.75, "avg_cp_loss": 100.0},
        "cost": {"median_completion_tokens": 10.0, "avg_completion_tokens": 10.0,
                 "avg_seconds_per_move": 2.0, "median_seconds_per_move": 2.0},
        "samples": ["g8f6"],
    }
    path.write_text(json.dumps({"terse": payload}))
    monkeypatch.setattr(rne, "_RESULTS_FILE", str(path))
    rne.print_report(rne._load_results())
    out = capsys.readouterr().out
    assert "terse prompt (35B base)" in out
    assert "8B reference" in out
