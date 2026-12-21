import hashlib
import io
import json
from pathlib import Path
import tarfile

import pytest

from chess_trainer.chess_native_reference_plan import canonical_sha256
from chess_trainer.chess_native_reference_report import (
    BOOTSTRAP_SAMPLES,
    build_final_report,
    finalize,
    reconstruct_phase_report,
)
from chess_trainer.chess_native_reference_run import SCHEMA


def _scenario(i, cluster_count):
    return {
        "id": f"s{i}",
        "opening_cluster_id": f"o{i % cluster_count}",
        "model_is_white": i % 2 == 0,
    }


def _progress(
    phase, scenarios, candidate="win", incumbent="loss",
    plan_sha256="plan", authorization_hash="auth", identity_scenarios=None,
):
    games = {}
    for i, scenario in enumerate(scenarios):
        for side, result in (("candidate", candidate), ("incumbent", incumbent)):
            games[f"{scenario['id']}:{side}"] = {
                "scenario_id": scenario["id"],
                "side": side,
                "opening_cluster_id": scenario["opening_cluster_id"],
                "result": {
                    "result": result,
                    "plies": 10,
                    "model_moves": 5,
                    "fallback_moves": 0,
                    "move_uci": ["e2e4"],
                    "scored_moves": 0,
                    "blunders": 0,
                    "severe_blunders": 0,
                },
                "budget": {
                    "calls": i + (side == "incumbent"),
                    "tokens": 10 * i,
                    "cost_usd": i / 100,
                    "reserved_usd": 0,
                    "latency_seconds": i,
                },
                "game_seconds": 2.0,
            }
    return {
        "schema": SCHEMA,
        "identity": {
            "phase": phase,
            "plan_sha256": plan_sha256,
            "scenario_sha256": canonical_sha256(identity_scenarios or scenarios),
            "authorization_hash": authorization_hash,
            "native_runtime": {"image": "frozen"},
        },
        "games": games,
    }


def _inputs():
    screen = [_scenario(i, 16) for i in range(32)]
    confirmation = [_scenario(i, 16) for i in range(256)]
    plan = {
        "plan_sha256": "plan",
        "compatibility_stage": {
            "270m_local_timing_compatibility": {
                "result": {"warm_seconds_mean": 5.58, "fixtures": 2}
            }
        },
    }
    auth = {
        "plan_sha256": "plan",
        "run_id": "native-reference-270m",
        "hard_budget_usd": 100,
        "wall_seconds": 432000,
    }
    auth["authorization_hash"] = canonical_sha256(auth)
    ledger = {
        "authorization_hash": auth["authorization_hash"],
        "spent_usd": 10,
        "tokens": 100,
        "calls": 20,
        "latency_seconds": 30,
        "phases": {"screen": {"started_at": 1000.0}},
        "reservations": {
            "pending": {"state": "reserved", "estimate_usd": 1.5}
        },
        "external_cost_reserve_usd": 35.48,
    }
    return plan, auth, {"screen": screen, "confirmation": confirmation}, ledger


def test_reconstruct_phase_report_matches_frozen_shape_and_seeded_bootstrap():
    scenarios = [_scenario(i, 2) for i in range(4)]
    progress = _progress("confirmation", scenarios)
    first = reconstruct_phase_report("confirmation", progress, scenarios)
    second = reconstruct_phase_report("confirmation", progress, scenarios)
    assert first == second
    assert first["completed_pairs"] == 4
    assert first["bootstrap"]["samples"] == BOOTSTRAP_SAMPLES
    assert first["bootstrap"]["clusters"] == 2
    assert first["decision"]["recommend_candidate"] is True
    body = {k: v for k, v in first.items() if k != "report_hash"}
    assert first["report_hash"] == canonical_sha256(body)


def test_report_cli_defaults_to_archived_execution_plan(tmp_path, monkeypatch):
    import chess_trainer.chess_native_reference_report as subject

    captured = {}
    monkeypatch.setattr(
        subject,
        "finalize",
        lambda **kwargs: captured.update(kwargs) or {
            "report_hash": "hash",
            "final_strength": {},
        },
    )
    subject.main([
        "--progress-prefix", str(tmp_path / "progress.json"),
        "--authorization", str(tmp_path / "authorization.json"),
    ])
    assert captured["plan_path"] == str(subject.DEFAULT_EXECUTION_PLAN_PATH)
    assert captured["execution_inputs_manifest"] == str(subject.DEFAULT_MANIFEST_PATH)


def test_frozen_input_snapshot_validates_while_live_tree_fails_closed():
    from chess_trainer.chess_native_reference_frozen_inputs import (
        DEFAULT_MANIFEST_PATH,
        materialized_execution_inputs,
    )
    from chess_trainer.chess_native_reference_plan import (
        DEFAULT_PLAN_PATH,
        PlanIntegrityError,
        load_plan,
    )
    from chess_trainer.chess_native_reference_report import DEFAULT_EXECUTION_PLAN_PATH

    with materialized_execution_inputs(
        DEFAULT_EXECUTION_PLAN_PATH, DEFAULT_MANIFEST_PATH
    ) as (plan, suites):
        assert plan["plan_sha256"] == (
            "b97037be6636200156db3740c4afc5168515b3f2419854f8ef36eefad726a9a1"
        )
        assert canonical_sha256(suites["screen"]) == (
            plan["suite_design"]["screen"]["scenario_sha256"]
        )
        assert canonical_sha256(suites["confirmation"]) == (
            plan["suite_design"]["confirmation"]["scenario_sha256"]
        )

    with pytest.raises(PlanIntegrityError, match="pinned input hash mismatch"):
        load_plan(DEFAULT_EXECUTION_PLAN_PATH)
    assert load_plan(DEFAULT_PLAN_PATH)["plan_sha256"] != plan["plan_sha256"]


def test_tampered_frozen_input_member_is_rejected(tmp_path):
    from chess_trainer.chess_native_reference_frozen_inputs import (
        DEFAULT_MANIFEST_PATH,
        FrozenExecutionInputsError,
        materialized_execution_inputs,
    )
    from chess_trainer.chess_native_reference_report import DEFAULT_EXECUTION_PLAN_PATH

    manifest = json.loads(DEFAULT_MANIFEST_PATH.read_text())
    source_archive = DEFAULT_MANIFEST_PATH.parent / manifest["archive"]
    destination_archive = tmp_path / "inputs.tar.gz"
    target = "docs/research/chess_native_reference/suite_inputs.json"
    with tarfile.open(source_archive, "r:gz") as source, tarfile.open(
        destination_archive, "w:gz"
    ) as destination:
        for member in source.getmembers():
            data = source.extractfile(member).read()
            if member.name == target:
                data += b"\n"
                member.size = len(data)
            destination.addfile(member, io.BytesIO(data))
    manifest["archive_sha256"] = hashlib.sha256(
        destination_archive.read_bytes()
    ).hexdigest()
    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_text(json.dumps(manifest))

    with pytest.raises(FrozenExecutionInputsError, match="member mismatch"):
        with materialized_execution_inputs(
            DEFAULT_EXECUTION_PLAN_PATH, manifest_path
        ):
            pass


def test_offline_finalize_uses_frozen_snapshot_without_local_progress(tmp_path):
    from chess_trainer.chess_native_reference_frozen_inputs import (
        DEFAULT_MANIFEST_PATH,
        materialized_execution_inputs,
    )
    from chess_trainer.chess_native_reference_report import DEFAULT_EXECUTION_PLAN_PATH

    with materialized_execution_inputs(
        DEFAULT_EXECUTION_PLAN_PATH, DEFAULT_MANIFEST_PATH
    ) as (plan, suites):
        pass
    auth = {
        "plan_sha256": plan["plan_sha256"],
        "run_id": "native-reference-270m",
        "hard_budget_usd": 100,
        "wall_seconds": 432000,
    }
    gpu_path = tmp_path / "gpu.json"
    gpu_path.write_text(json.dumps({
        "load_seconds": 1,
        "policy_equivalent_on_fixtures": True,
        "numerical_parity_atol_1e-5_rtol_1e-5": False,
        "records": [{"warm_call_seconds": .1}, {"warm_call_seconds": .1}],
    }))
    auth["gpu_preflight_evidence"] = str(gpu_path)
    auth["gpu_preflight_sha256"] = hashlib.sha256(gpu_path.read_bytes()).hexdigest()
    auth["authorization_hash"] = canonical_sha256(auth)
    ledger = {
        "authorization_hash": auth["authorization_hash"],
        "spent_usd": 1,
        "tokens": 10,
        "calls": 2,
        "latency_seconds": 3,
        "phases": {"screen": {"started_at": 1000.0}},
        "reservations": {},
        "external_cost_reserve_usd": 35.48,
    }
    prefix = tmp_path / "progress.json"
    for phase in ("screen", "confirmation"):
        progress = _progress(
            phase, suites[phase], plan_sha256=plan["plan_sha256"],
            authorization_hash=auth["authorization_hash"],
        )
        prefix.with_name(f"progress.{phase}.json").write_text(json.dumps(progress))
    prefix.with_name("progress.budget.json").write_text(json.dumps(ledger))
    authorization_path = tmp_path / "authorization.json"
    authorization_path.write_text(json.dumps(auth))
    cleanup_path = tmp_path / "cleanup.json"
    cleanup_path.write_text(
        '{"data":[],"checked_at_utc":"1970-01-01T00:20:00Z"}'
    )

    result = finalize(
        progress_prefix=prefix,
        plan_path=DEFAULT_EXECUTION_PLAN_PATH,
        execution_inputs_manifest=DEFAULT_MANIFEST_PATH,
        authorization_path=authorization_path,
        cleanup_evidence_path=cleanup_path,
    )
    persisted = json.loads(Path(result["json_path"]).read_text())
    assert persisted["plan_sha256"] == plan["plan_sha256"]
    assert persisted["evidence"]["execution_plan"]["path"] == str(
        DEFAULT_EXECUTION_PLAN_PATH
    )


def test_final_report_has_descriptives_bounds_and_explicit_latency_limits(
    tmp_path,
):
    plan, auth, suites, ledger = _inputs()
    cleanup_path = tmp_path / "inventory.json"
    cleanup_path.write_text('{"data":[]}')
    report = build_final_report(
        plan=plan,
        authorization=auth,
        suites=suites,
        screen_progress=_progress(
            "screen", suites["screen"],
            authorization_hash=auth["authorization_hash"],
        ),
        confirmation_progress=_progress(
            "confirmation", suites["confirmation"],
            authorization_hash=auth["authorization_hash"],
        ),
        budget_ledger=ledger,
        cleanup={"data": [], "checked_at_utc": "1970-01-01T00:20:00Z"},
        cleanup_path=cleanup_path,
    )
    assert report["screen_gate"]["passed"] is True
    assert report["confirmation"]["complete"] is True
    assert len(report["confirmation"]["descriptive"]["opening_clusters"]) == 16
    assert report["confirmation"]["descriptive"][
        "color_stratified_paired_score"
    ]["white"]["pairs"] == 128
    assert report["cost_bound"]["bounded_total_usd"] == 46.98
    assert report["cost_bound"]["not_an_invoice"] is True
    assert report["latency"]["cpu_preflight"]["fixture_count"] == 2
    assert report["latency"]["native_full_game_inference_latency_available"] is False
    assert report["operation_wall_time"]["elapsed_through_cleanup_check_seconds"] == 200
    assert "COMMON Stockfish" in report["experiment"]
    assert "do not play direct games" in report["experiment"]
    assert report["final_strength"]["recommend_candidate"] is True


def test_strength_is_refused_without_empty_cleanup_or_complete_confirmation(
    tmp_path,
):
    plan, auth, suites, ledger = _inputs()
    no_cleanup = build_final_report(
        plan=plan, authorization=auth, suites=suites,
        screen_progress=_progress(
            "screen", suites["screen"],
            authorization_hash=auth["authorization_hash"],
        ),
        confirmation_progress=_progress(
            "confirmation", suites["confirmation"][:-1],
            authorization_hash=auth["authorization_hash"],
            identity_scenarios=suites["confirmation"],
        ),
        budget_ledger=ledger,
    )
    assert no_cleanup["final_strength"]["eligible"] is False
    assert no_cleanup["final_strength"]["recommend_candidate"] is False

    cleanup_path = tmp_path / "inventory.json"
    cleanup_path.write_text('{"instances":[{"id":"still-running"}]}')
    nonempty = build_final_report(
        plan=plan, authorization=auth, suites=suites,
        screen_progress=_progress(
            "screen", suites["screen"],
            authorization_hash=auth["authorization_hash"],
        ),
        confirmation_progress=_progress(
            "confirmation", suites["confirmation"],
            authorization_hash=auth["authorization_hash"],
        ),
        budget_ledger=ledger,
        cleanup={
            "instances": [{"id": "still-running"}],
            "checked_at_utc": "1970-01-01T00:20:00Z",
        },
        cleanup_path=cleanup_path,
    )
    assert nonempty["cleanup"]["inventory_empty"] is False
    assert nonempty["final_strength"]["eligible"] is False


def test_finalize_persists_hashed_json_and_markdown(tmp_path, monkeypatch):
    import chess_trainer.chess_native_reference_report as subject

    plan, auth, suites, ledger = _inputs()
    prefix = tmp_path / "native.progress.json"
    screen = _progress(
        "screen", suites["screen"],
        authorization_hash=auth["authorization_hash"],
    )
    confirmation = _progress(
        "confirmation", suites["confirmation"],
        authorization_hash=auth["authorization_hash"],
    )
    (tmp_path / "native.progress.screen.json").write_text(json.dumps(screen))
    (tmp_path / "native.progress.confirmation.json").write_text(
        json.dumps(confirmation)
    )
    (tmp_path / "native.progress.budget.json").write_text(json.dumps(ledger))
    auth_path = tmp_path / "authorization.json"
    auth_path.write_text(json.dumps(auth))
    cleanup_path = tmp_path / "inventory.json"
    cleanup_path.write_text(
        '{"data":[],"checked_at_utc":"1970-01-01T00:20:00Z"}'
    )
    gpu_path = tmp_path / "gpu.json"
    gpu = {
        "load_seconds": 9.1,
        "policy_equivalent_on_fixtures": True,
        "numerical_parity_atol_1e-5_rtol_1e-5": False,
        "records": [
            {"warm_call_seconds": 0.085},
            {"warm_call_seconds": 0.087},
        ],
    }
    gpu_path.write_text(json.dumps(gpu))
    auth["gpu_preflight_evidence"] = str(gpu_path)
    auth["gpu_preflight_sha256"] = hashlib.sha256(
        gpu_path.read_bytes()
    ).hexdigest()
    auth.pop("authorization_hash")
    auth["authorization_hash"] = canonical_sha256(auth)
    ledger["authorization_hash"] = auth["authorization_hash"]
    screen = _progress(
        "screen", suites["screen"],
        authorization_hash=auth["authorization_hash"],
    )
    confirmation = _progress(
        "confirmation", suites["confirmation"],
        authorization_hash=auth["authorization_hash"],
    )
    (tmp_path / "native.progress.screen.json").write_text(json.dumps(screen))
    (tmp_path / "native.progress.confirmation.json").write_text(
        json.dumps(confirmation)
    )
    (tmp_path / "native.progress.budget.json").write_text(json.dumps(ledger))
    auth_path.write_text(json.dumps(auth))
    monkeypatch.setattr(subject, "load_plan", lambda path: plan)
    monkeypatch.setattr(subject, "materialize_suites", lambda path: suites)
    plan_path = tmp_path / "plan.json"
    plan_path.write_text(json.dumps(plan))

    result = finalize(
        progress_prefix=prefix,
        plan_path=plan_path,
        authorization_path=auth_path,
        cleanup_evidence_path=cleanup_path,
    )

    saved = json.loads((tmp_path / "native.progress.final-report.json").read_text())
    body = {key: value for key, value in saved.items() if key != "report_hash"}
    assert saved["report_hash"] == canonical_sha256(body)
    markdown = (tmp_path / "native.progress.final-report.md").read_bytes()
    assert saved["markdown_sha256"] == hashlib.sha256(markdown).hexdigest()
    assert result["report_hash"] == saved["report_hash"]
    text = markdown.decode()
    assert "| Candidate | 256 | 0 | 0 | 0 | 100.000% |" in text
    assert "2.5th-percentile lower endpoint" in text
    assert "not an invoice" in text
    assert "not direct candidate-versus-incumbent play" in text
    assert "Mean end-to-end game seconds" in text
    assert "CPU timing, not the A10 run" in text
    assert "0.08600000 seconds warm mean" in text
    assert "Strict numerical parity" in text
    assert "200.000 seconds" in text
    assert saved["reconstruction"]["original_phase_reports"]["screen"][
        "report_hash"
    ]