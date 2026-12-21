"""Paid-host safety tests; all Lambda interactions are fakes."""

from __future__ import annotations

import hashlib
import json

import pytest

from chess_trainer import chess_native_ceiling_host as host


def test_inventory_filters_to_live_affordable_a10(monkeypatch):
    monkeypatch.setattr(host.lambda_lab, "list_instance_types", lambda: {
        "a": {"instance_type": {"gpu_description": "NVIDIA A10",
                                "price_cents_per_hour": 129},
              "regions_with_capacity_available": [{"name": "us-east-1"}]},
        "expensive": {"instance_type": {"gpu_description": "A10",
                                        "price_cents_per_hour": 130},
                      "regions_with_capacity_available": [{"name": "x"}]},
        "other": {"instance_type": {"gpu_description": "A100",
                                    "price_cents_per_hour": 99},
                  "regions_with_capacity_available": [{"name": "x"}]},
    })
    monkeypatch.setattr(host.lambda_lab, "list_instances", lambda: [])
    result = host.live_a10_inventory()
    assert result["existing_instance_count"] == 0
    assert result["available"] == [{
        "instance_type": "a", "region": "us-east-1", "price_cents_per_hour": 129}]
    assert "key" not in json.dumps(result).lower()


def test_unresolved_intent_retains_full_liability_and_blocks_replacement(
        tmp_path, monkeypatch):
    ledger = tmp_path / "ledger.json"
    ledger.write_text(json.dumps({"schema": host.LEDGER_SCHEMA, "hosts": [{
        "name": "native-ceiling-x", "state": "launch_ambiguous",
        "instance_ids": [], "price_cents_per_hour": 129, "reserved_hours": 12,
    }]}))
    state = host.host_state(ledger)
    assert state["retained_host_hours"] == 12
    assert state["retained_usd"] == pytest.approx(15.48)
    monkeypatch.setattr(host, "validate_execution_manifest", lambda p: {
        "manifest_sha256": "x", "manifest": {}})
    monkeypatch.setattr(host, "validate_calibration_gate", lambda p: {})
    monkeypatch.setattr(host.lambda_lab, "quote_instance_type", lambda *a: {
        "price_cents_per_hour": 129})
    monkeypatch.setattr(host.lambda_lab, "list_instances", lambda: [])
    with pytest.raises(host.HostSafetyError, match="unresolved"):
        host.provision_authorized("a", "r", "m", authorized=True, ledger_path=ledger)


def test_intent_is_durable_before_single_nonretried_post(tmp_path, monkeypatch):
    ledger = tmp_path / "ledger.json"
    monkeypatch.setattr(host, "validate_execution_manifest", lambda p: {
        "manifest_sha256": "manifest", "manifest": {}})
    monkeypatch.setattr(host, "validate_calibration_gate", lambda p: {})
    monkeypatch.setattr(host.lambda_lab, "quote_instance_type", lambda *a: {
        "price_cents_per_hour": 129})
    monkeypatch.setattr(host.lambda_lab, "list_instances", lambda: [])
    monkeypatch.setattr(host.lambda_lab, "ensure_ssh_key", lambda n: "key")
    monkeypatch.setattr(host.lambda_lab, "_api_key", lambda: "never-logged")
    monkeypatch.setattr(host.lambda_lab, "build_user_data", lambda *a: "selfterm")
    calls = []

    def api(method, path, payload, *, retries=3):
        on_disk = json.loads(ledger.read_text())
        assert on_disk["hosts"][0]["state"] == "launch_intent"
        calls.append((method, path, retries))
        return {"data": {"instance_ids": ["i-1"]}}

    monkeypatch.setattr(host.lambda_lab, "_api", api)
    result = host.provision_authorized(
        "a", "r", "m", authorized=True, requested_hours=12, ledger_path=ledger)
    assert result["state"] == "active"
    assert calls == [("POST", "/instance-operations/launch", 0)]
    assert result["reserved_hours"] == 12


def test_ambiguous_post_never_forgiven(tmp_path, monkeypatch):
    ledger = tmp_path / "ledger.json"
    monkeypatch.setattr(host, "validate_execution_manifest", lambda p: {
        "manifest_sha256": "manifest", "manifest": {}})
    monkeypatch.setattr(host, "validate_calibration_gate", lambda p: {})
    monkeypatch.setattr(host.lambda_lab, "quote_instance_type", lambda *a: {
        "price_cents_per_hour": 129})
    monkeypatch.setattr(host.lambda_lab, "list_instances", lambda: [])
    monkeypatch.setattr(host.lambda_lab, "ensure_ssh_key", lambda n: "key")
    monkeypatch.setattr(host.lambda_lab, "_api_key", lambda: "secret")
    monkeypatch.setattr(host.lambda_lab, "build_user_data", lambda *a: "selfterm")
    monkeypatch.setattr(host.lambda_lab, "_api",
                        lambda *a, **k: (_ for _ in ()).throw(TimeoutError()))
    with pytest.raises(TimeoutError):
        host.provision_authorized("a", "r", "m", authorized=True, ledger_path=ledger)
    row = json.loads(ledger.read_text())["hosts"][0]
    assert row["state"] == "launch_ambiguous"
    assert row["reserved_hours"] == 12


def test_manifest_hashes_authorization_and_required_runners(tmp_path, monkeypatch):
    root = tmp_path / "project"
    (root / "chess_trainer").mkdir(parents=True)
    (root / "docs/research/chess_native_reference/ceiling").mkdir(parents=True)
    auth_name = "docs/research/chess_native_reference/ceiling/execution_authorization.json"
    files = {name: f"pin:{name}".encode() for name in host.REQUIRED_PROJECT_PINS}
    files[auth_name] = json.dumps({
                "schema": "chess-native-ceiling-execution-authorization/1",
                "status": "AUTHORIZED_BY_USER", "all_in_usd_cap": 25,
                "cumulative_paid_host_hours_cap": 12, "max_hourly_usd": 1.29,
                "incumbent_calls_authorized": False, "training_authorized": False,
            }).encode()
    engine = root / "stockfish"
    engine.write_bytes(b"engine")
    engine_sha = hashlib.sha256(b"engine").hexdigest()
    for name, data in files.items():
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
    digest = lambda name: hashlib.sha256(files[name]).hexdigest()
    manifest = root / "execution.json"
    manifest.write_text(json.dumps({
        "schema": host.MANIFEST_SCHEMA,
        "authorization": {"path": auth_name, "sha256": digest(auth_name)},
        "runner_pins": [
            {"path": name, "sha256": digest(name)}
            for name in host.REQUIRED_PROJECT_PINS
        ],
        "external": [{"path": str(engine), "sha256": engine_sha}],
    }))
    monkeypatch.setattr(host, "ROOT", root)
    monkeypatch.setattr(host, "AUTHORIZATION", root / auth_name)
    monkeypatch.setattr(host, "EXPECTED_ENGINE_PATH", engine)
    monkeypatch.setattr(host, "EXPECTED_ENGINE_SHA256", engine_sha)
    assert host.validate_execution_manifest(manifest)["authorization"]["status"] == "AUTHORIZED_BY_USER"
    (root / "chess_trainer/chess_native_ceiling_games.py").write_text("changed")
    with pytest.raises(host.HostSafetyError, match="hash mismatch"):
        host.validate_execution_manifest(manifest)


def test_cli_provision_requires_explicit_authorized(monkeypatch):
    called = []
    monkeypatch.setattr(host, "provision_authorized",
                        lambda *a, **k: called.append(k) or {})
    host.main(["provision", "--type", "a", "--region", "r",
               "--execution-manifest", "m"])
    assert called[0]["authorized"] is False


def test_remote_weights_uses_assets_not_scp():
    command = host.remote_weights_command("/srv/chess")
    assert "chess_native_reference_assets" in command
    assert "acquire_checkpoint" in command
    assert "270M" in command
    assert "scp" not in command


def test_calibration_gate_is_hash_bound_and_complete(tmp_path, monkeypatch):
    root = tmp_path / "project"
    gate_path = root / "artifacts/native_ceiling/calibration_gate.json"
    gate_path.parent.mkdir(parents=True)
    completion = root / "artifacts/native_ceiling/calibration/completion.json"
    completion.parent.mkdir(parents=True)
    completion.write_bytes(b"complete")
    completion_sha = hashlib.sha256(completion.read_bytes()).hexdigest()
    gate = {
        "schema": host.CALIBRATION_GATE_SCHEMA,
        "passed": True,
        "completed_games": 704,
        "panel": {"below_2000": True, "above_2000": True},
        "calibration_completion_sha256": completion_sha,
    }
    gate_path.write_text(json.dumps(gate))
    monkeypatch.setattr(host, "ROOT", root)
    monkeypatch.setattr(host, "CALIBRATION_GATE", gate_path)
    manifest = {"calibration_gate": {
        "path": "artifacts/native_ceiling/calibration_gate.json",
        "sha256": hashlib.sha256(gate_path.read_bytes()).hexdigest(),
    }, "calibration_completion": {
        "path": "artifacts/native_ceiling/calibration/completion.json",
        "sha256": completion_sha,
    }}
    assert host.validate_calibration_gate(manifest)["completed_games"] == 704
    gate["completed_games"] = 703
    gate_path.write_text(json.dumps(gate))
    manifest["calibration_gate"]["sha256"] = hashlib.sha256(gate_path.read_bytes()).hexdigest()
    with pytest.raises(host.HostSafetyError, match="704"):
        host.validate_calibration_gate(manifest)


def test_authoritative_admission_uses_ledger_clock_and_ten_hour_cutoff(tmp_path):
    ledger = tmp_path / "ledger.json"
    start = host.dt.datetime(2026, 1, 1, tzinfo=host.dt.timezone.utc)
    ledger.write_text(json.dumps({"schema": host.LEDGER_SCHEMA, "hosts": [{
        "name": "native-ceiling-a", "state": "active", "instance_ids": ["i-1"],
        "price_cents_per_hour": 129, "reserved_hours": 12,
        "launch_started_at": start.isoformat(),
        "deadline_utc": (start + host.dt.timedelta(hours=12)).isoformat(),
    }]}))
    admitted = host.authoritative_admission(
        ledger, now=start + host.dt.timedelta(hours=9, minutes=59))
    assert admitted["allowed"] is True
    assert admitted["reserved_usd"] == pytest.approx(15.48)
    with pytest.raises(host.HostSafetyError, match="10h cutoff"):
        host.authoritative_admission(ledger, now=start + host.dt.timedelta(hours=10))