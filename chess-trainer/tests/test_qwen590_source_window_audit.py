import importlib.util
import json
from pathlib import Path
import pytest


SCRIPT = Path(__file__).parents[1] / "scripts" / "qwen590_source_window_audit.py"
SPEC = importlib.util.spec_from_file_location("qwen590_source_window_audit", SCRIPT)
MOD = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MOD)


def test_hash_selection_is_stable_and_bounded(tmp_path):
    source = tmp_path / "rows.jsonl"
    rows = [{"fen": f"8/8/8/8/8/8/8/K6k w - - 0 {i}"} for i in range(1, 9)]
    source.write_text("\n".join(json.dumps(row) for row in rows) + "\n")

    first, first_prefix, first_full = MOD._select(
        source, limit=5, count=3, salt="test", hash_full_file=True
    )
    second, second_prefix, second_full = MOD._select(
        source, limit=5, count=3, salt="test", hash_full_file=True
    )

    assert first == second
    assert first_prefix == second_prefix
    assert first_full == second_full
    assert first_full != first_prefix
    assert len(first) == 3
    assert all(line <= 5 for line, _ in first)


def test_history_parser_distinguishes_missing_and_empty():
    assert MOD._history_from_prompt("no history") is None
    assert MOD._history_from_prompt("Moves so far: (none)\nFEN: x") == []
    assert MOD._history_from_prompt("Moves so far: e2e4 e7e5\nFEN: x") == ["e2e4", "e7e5"]


def test_stored_deterministic_metadata_matches_script_and_names_incumbent():
    stored = json.loads(
        (Path(__file__).parents[1] / "docs/research/qwen590_source_window_results.json").read_text()
    )
    expected = MOD.static_metadata(
        MOD.EXPECTED_ENDGAME_SHA256, MOD.EXPECTED_ENDGAME_PREFIX_20000_SHA256
    )

    for key, value in expected.items():
        assert stored[key] == value
    assert {
        item["warning"] for item in stored["tracked_proxy_findings"]
    } == {MOD.PROXY_WARNING}
    serialized = json.dumps(expected).lower()
    assert "commscale5_sft-3e25da17" in serialized
    assert "not evidence about the exact archived commscale5 source interval" in serialized
    assert "fullweight2m" not in serialized


def test_receipt_empirical_aggregates_and_invariants_without_engine(monkeypatch):
    def forbidden(*args, **kwargs):
        raise AssertionError("Receipt verification must not start an engine")
    monkeypatch.setattr(MOD.chess.engine.SimpleEngine, "popen_uci", forbidden)
    monkeypatch.setattr(MOD.chess.syzygy, "open_tablebase", forbidden)
    stored = json.loads(MOD.RECEIPT_PATH.read_text())
    result = MOD.verify_receipt(stored)
    assert result["new_engine_calls"] == 0
    assert result["findings"]["wdl_optimal_targets"] == 48
    assert result["findings"]["positions_with_wdl_equivalent_alternative"] == 45
    assert result["findings"]["targets_sf_rank1"] == 18
    assert result["findings"]["sf_margin_cp_mean"] == pytest.approx(6227.083333333333)
    assert result["findings"]["sf_margin_cp_median"] == 1
    assert result["finite_search_receipt_details"] == {
        "within_10cp": 37, "within_50cp": 43, "sentinel_gap_ge_90000cp": 3,
        "non_sentinel_mean_cp": pytest.approx(13.444444444444445),
        "non_sentinel_median_cp": 1, "non_sentinel_max_cp": 313,
    }


def test_receipt_rejects_changed_aggregates_and_observations():
    stored = json.loads(MOD.RECEIPT_PATH.read_text())
    stored["endgame_findings"]["targets_sf_rank1"] = 17
    with pytest.raises(ValueError, match="aggregates"):
        MOD.verify_receipt(stored)
    stored = json.loads(MOD.RECEIPT_PATH.read_text())
    stored["rows"][0]["sf_margin_cp"] += 1
    with pytest.raises(ValueError, match="hash mismatch"):
        MOD.verify_receipt(stored)