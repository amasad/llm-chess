import hashlib
import json
from pathlib import Path
from unittest.mock import Mock

import pytest

from chess_trainer import chess_native_reference_plan as plan


def test_frozen_plan_verifies_and_only_static_incumbent_is_authorized():
    frozen = plan.load_plan()
    assert frozen["status"] == "COMPATIBILITY_PASSED__PINNED_INCUMBENT_STATIC_EVAL_FROZEN"
    assert frozen["authorization"]["all_in_paid_usd_ceiling"] == 100
    assert frozen["authorization"]["compatibility_270m_local_timing_native_authorized"] is True
    assert frozen["authorization"]["compatibility_270m_local_timing_native_consumed"] is True
    assert frozen["authorization"]["strength_evaluation_authorized"] is False
    assert frozen["authorization"]["game_execution_authorized"] is False
    assert frozen["authorization"]["incumbent_provider_calls_authorized"] is True
    assert frozen["authorization"]["pinned_incumbent_static_eval_authorized"] is True
    assert frozen["authorization"]["pinned_incumbent_static_eval_consumed"] is True
    assert frozen["arms"]["candidate"]["checkpoint_pin_status"] == (
        "TRUSTED_MANIFEST__EXTRACTED_AND_LOCALLY_VERIFIED"
    )
    assert frozen["static_pack"]["status"] == "STORAGE_PINNED__INCUMBENT_RESULT_FROZEN"
    assert frozen["analysis"]["primary_estimand"].startswith("mean within-scenario paired")


def test_materialized_suites_pair_colors_history_and_seeds():
    suites = plan.materialize_suites()
    assert len(suites["screen"]) == 32
    assert len(suites["confirmation"]) == 256
    confirmation = suites["confirmation"]
    assert len({row["opening_cluster_id"] for row in confirmation}) == 16
    assert len({row["id"].split("-r")[1][:2] for row in confirmation}) == 8
    for scenarios in suites.values():
        grouped = {}
        for scenario in scenarios:
            key = (scenario["opening_cluster_id"], scenario["id"].split("-r")[1][:2])
            grouped.setdefault(key, []).append(scenario)
            assert scenario["moves_uci"]
            assert scenario["source_cluster_id"]
        assert all(
            {row["model_is_white"] for row in pair} == {True, False}
            and len({row["incumbent_rng_seed"] for row in pair}) == 2
            for pair in grouped.values()
        )


def test_same_scenario_is_the_arm_pair_contract():
    row = {"id": "x", "moves": ["e2e4", "e7e5"]}
    scenarios = plan.paired_scenarios(
        [row], repetitions=2, seed_base=10, source_cluster_id="source"
    )
    assert [s["incumbent_rng_seed"] for s in scenarios] == [10, 11, 1010, 1011]
    assert all("opponent_seed" not in s for s in scenarios)
    assert all(s["moves_uci"] == row["moves"] for s in scenarios)
    assert scenarios[0]["fen"] == scenarios[-1]["fen"]


def test_paired_scenarios_rejects_history_fen_mismatch():
    with pytest.raises(plan.PlanIntegrityError, match="FEN does not match"):
        plan.paired_scenarios(
            [{"id": "bad", "moves": ["e2e4"], "fen": "not the derived fen"}],
            repetitions=1,
            seed_base=1,
            source_cluster_id="source",
        )


def test_plan_hash_tamper_fails_before_execution(tmp_path):
    original = json.loads(plan.DEFAULT_PLAN_PATH.read_text())
    original["authorization"]["all_in_paid_usd_ceiling"] = 1
    copied = tmp_path / "docs" / "research" / "chess_native_reference"
    copied.mkdir(parents=True)
    path = copied / "evaluation_plan.json"
    path.write_text(json.dumps(original))
    with pytest.raises(plan.PlanIntegrityError, match="canonical hash mismatch"):
        plan.load_plan(path)


def test_file_pin_tamper_fails_closed(tmp_path):
    root = tmp_path
    docs = root / "docs" / "research" / "chess_native_reference"
    docs.mkdir(parents=True)
    payload = root / "input.json"
    payload.write_text("{}")
    body = {
        "schema": plan.SCHEMA,
        "authorization": {"all_in_paid_usd_ceiling": 0},
        "file_pins": [{
            "path": "input.json",
            "sha256": hashlib.sha256(b"different").hexdigest(),
        }],
    }
    path = docs / "evaluation_plan.json"
    path.write_text(json.dumps({**body, "plan_sha256": plan.canonical_sha256(body)}))
    with pytest.raises(plan.PlanIntegrityError, match="hash mismatch"):
        plan.load_plan(path)


def test_static_status_reports_missing_or_verified_local_cache_without_network(tmp_path, monkeypatch):
    root = tmp_path
    plan_path = root / "docs" / "research" / "chess_native_reference" / "evaluation_plan.json"
    plan_path.parent.mkdir(parents=True)
    plan_path.write_text("{}")
    body_path = "artifacts/r1z2_evalpack_v2.jsonl"
    metadata_path = "artifacts/r1z2_evalpack_v2.meta.json"
    body = b'{"fen":"example"}\n'
    metadata = b'{"rows":1}\n'
    frozen = {
        "static_pack": {
            "path": body_path,
            "metadata_path": metadata_path,
            "body_sha256": hashlib.sha256(body).hexdigest(),
            "metadata_sha256": hashlib.sha256(metadata).hexdigest(),
        }
    }
    monkeypatch.setattr(plan, "load_plan", lambda path=plan.DEFAULT_PLAN_PATH: frozen)

    assert plan.static_pack_status(plan_path)["local_status"] == "missing_pull_required"

    local_body = root / body_path
    local_metadata = root / metadata_path
    local_body.parent.mkdir(parents=True)
    local_body.write_bytes(body)
    local_metadata.write_bytes(metadata)
    assert plan.static_pack_status(plan_path)["local_status"] == "locally_verified"


def test_tracked_9m_summary_is_compatibility_only_and_compact():
    summary_path = plan.DOCS_DIR / "9m_smoke_summary.json"
    summary = json.loads(summary_path.read_text())
    assert summary["provenance"]["passed"] is True
    assert summary["provenance"]["strength_evaluation"] == "not_run"
    assert summary["provenance"]["runtime"]["missing"] == []
    assert summary["raw_output"]["tracked"] is False
    assert summary["raw_output"]["bytes"] == 669733
    assert len(summary["fixtures"]) == 9
    assert [row["chosen_move"] for row in summary["fixtures"]] == [
        "e2e4", "c7c5", "d2d4", "e7e5", "h1h8", "h8h1",
        "a7a8q", "h2h1q", "e1e2",
    ]
    for row in summary["fixtures"]:
        for key in ("bucket_log_probs_sha256", "expected_values_sha256",
                    "selection_values_sha256"):
            assert len(row[key]) == 64


def test_tracked_270m_summary_is_compatibility_only_and_compact():
    summary = json.loads((plan.DOCS_DIR / "270m_smoke_summary.json").read_text())
    assert summary["provenance"]["passed"] is True
    assert summary["provenance"]["strength_evaluation"] == "not_run"
    assert summary["raw_output"] == {
        "path": "artifacts/chess_native_reference/270m_native_smoke.json",
        "sha256": "56fc687b6c90a5ac6fc01d1fd4308d79e869b67369d60aa4291c980acac199b9",
        "bytes": 162404,
        "tracked": False,
    }
    assert [row["chosen_move"] for row in summary["fixtures"]] == ["e2e4", "c7c5"]
    assert summary["timings"]["warm_call_seconds"]["mean"] == pytest.approx(5.588171891)
    for row in summary["fixtures"]:
        assert row["legal_move_count"] == 20
        for key in ("bucket_log_probs_sha256", "expected_values_sha256",
                    "selection_values_sha256"):
            assert len(row[key]) == 64


def _opponent_plan(binary):
    digest = plan.file_sha256(binary)
    return {
        "suite_design": {
            "opponent": {
                "stockfish_binary_path": str(binary),
                "stockfish_binary_sha256": digest,
                "uci_elo": 1500,
                "think_time_seconds": 0.05,
                "threads": 1,
                "hash_mb": 16,
                "fresh_engine_process_per_game": True,
            }
        },
        "external_file_pins": [{"path": str(binary), "sha256": digest}],
    }


def test_open_frozen_opponent_binds_path_config_and_quits(tmp_path, monkeypatch):
    binary = tmp_path / "stockfish"
    binary.write_bytes(b"frozen executable")
    monkeypatch.setattr(plan, "load_plan", lambda path=plan.DEFAULT_PLAN_PATH: _opponent_plan(binary))
    engine = Mock()
    engine.id = {"name": "Stockfish 17"}
    factory = Mock(return_value=engine)

    with plan.open_frozen_opponent(engine_factory=factory) as opponent:
        assert callable(opponent)

    factory.assert_called_once_with(str(binary))
    engine.configure.assert_called_once_with({"Threads": 1, "Hash": 16})
    engine.quit.assert_called_once_with()


def test_open_frozen_opponent_quits_on_handshake_rejection(tmp_path, monkeypatch):
    binary = tmp_path / "stockfish"
    binary.write_bytes(b"wrong engine fixture")
    monkeypatch.setattr(plan, "load_plan", lambda path=plan.DEFAULT_PLAN_PATH: _opponent_plan(binary))
    engine = Mock()
    engine.id = {"name": "Not Stockfish"}

    with pytest.raises(plan.FrozenOpponentError, match="UCI identity"):
        with plan.open_frozen_opponent(engine_factory=Mock(return_value=engine)):
            pytest.fail("invalid engine must not be yielded")
    engine.configure.assert_not_called()
    engine.quit.assert_called_once_with()


def test_open_frozen_opponent_quits_when_game_body_errors(tmp_path, monkeypatch):
    binary = tmp_path / "stockfish"
    binary.write_bytes(b"body error fixture")
    monkeypatch.setattr(plan, "load_plan", lambda path=plan.DEFAULT_PLAN_PATH: _opponent_plan(binary))
    engine = Mock()
    engine.id = {"name": "Stockfish 17 dev"}

    with pytest.raises(RuntimeError, match="game failed"):
        with plan.open_frozen_opponent(engine_factory=Mock(return_value=engine)):
            raise RuntimeError("game failed")
    engine.quit.assert_called_once_with()