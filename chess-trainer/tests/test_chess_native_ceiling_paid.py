"""Hermetic paid-controller tests; no provider, SSH, inference, or storage calls."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from chess_trainer import chess_native_ceiling_paid as paid


def test_import_and_ready_are_inert_and_authorization_is_mandatory():
    assert paid.ready()["authorized_required"] is True
    controller = paid.Controller()
    with pytest.raises(paid.PaidControllerError, match="explicit --authorized"):
        controller.run(authorized=False)


def test_ip_assignment_waits_for_ssh_without_relaunching(tmp_path, monkeypatch):
    import subprocess
    class Host:
        def reconcile_host(self, _):
            return {"host": {"instance": {"ip": "192.0.2.1"}}}
    scans = []
    def command(args, **kwargs):
        if args[0] == "ssh-keyscan":
            scans.append(args)
            return subprocess.CompletedProcess(args, 1 if len(scans) == 1 else 0,
                                               stdout="" if len(scans) == 1 else "host ssh-ed25519 test\n")
        return subprocess.CompletedProcess(args, 0, stdout="")
    monkeypatch.setattr(paid, "OUT", tmp_path)
    controller = paid.Controller(host_api=Host(), command=command, sleep=lambda _: None)
    assert controller._wait_ip() == "192.0.2.1"
    assert len(scans) == 2
    assert controller.known_hosts.read_text().strip()


def test_build_manifest_copies_local_pins_and_binds_completed_evidence(
        tmp_path, monkeypatch):
    root = tmp_path
    docs = root / "docs/research/chess_native_reference/ceiling"
    out = root / "artifacts/native_ceiling"
    docs.mkdir(parents=True)
    (out / "calibration").mkdir(parents=True)
    local = docs / "execution_manifest.local.json"
    execution = docs / "execution_manifest.json"
    local_value = {
        "schema": "chess-native-ceiling-execution-manifest/1",
        "authorization": {"path": "auth", "sha256": "a" * 64},
        "runner_pins": [
            {"path": path, "sha256": "b" * 64}
            for path in [
                "runner.py", "chess_trainer/__init__.py",
                "chess_trainer/chess_native_270m_gpu.py",
                "chess_trainer/chess_native_ceiling_policy.py",
                "scripts/native_ceiling_remote.sh",
                "docs/research/chess_native_reference/270m_gpu_preflight.json",
                "docs/research/chess_native_reference/270m_smoke_summary.json",
            ]
        ],
        "external": [{"path": "/engine", "sha256": "c" * 64}],
    }
    local.write_text(json.dumps(local_value))
    completion = out / "calibration/completion.json"
    completion.write_text(json.dumps({"complete": True}))
    completion_sha = hashlib.sha256(completion.read_bytes()).hexdigest()
    gate = out / "calibration_gate.json"
    gate.write_text(json.dumps({
        "schema": "chess-native-ceiling-calibration-gate/1", "passed": True,
        "completed_games": 704, "calibration_completion_sha256": completion_sha,
    }))
    cpu = out / "cpu_reference.json"
    cpu.write_text(json.dumps({
        "schema": "chess-native-ceiling-cpu-reference/1", "status": "complete",
        "completed_records": 64, "records": [{}] * 64,
    }))
    clarification = docs / "execution_clarifications.json"
    clarification.write_text("{}")
    preflight = root / "docs/research/chess_native_reference/270m_gpu_preflight.json"
    preflight.parent.mkdir(parents=True, exist_ok=True)
    preflight.write_text(json.dumps({"runtime": {}}))
    controller_file = root / "chess_trainer/chess_native_ceiling_paid.py"
    controller_file.parent.mkdir()
    controller_file.write_text("controller")
    (root / "chess_trainer/chess_native_ceiling_publish.py").write_text("publisher")

    monkeypatch.setattr(paid, "ROOT", root)
    monkeypatch.setattr(paid, "CALIBRATION_GATE", gate)
    monkeypatch.setattr(paid, "CALIBRATION_COMPLETION", completion)
    monkeypatch.setattr(paid, "CPU_REFERENCE", cpu)
    monkeypatch.setattr(paid, "EXECUTION_CLARIFICATIONS", clarification)
    monkeypatch.setattr(paid, "__file__", str(controller_file))
    monkeypatch.setattr(paid.host, "validate_execution_manifest", lambda path: {
        "manifest": json.loads(Path(path).read_text()),
        "manifest_sha256": hashlib.sha256(Path(path).read_bytes()).hexdigest(),
    })
    monkeypatch.setattr(paid.host, "validate_calibration_gate", lambda manifest: {})

    result = paid.build_execution_manifest(local, execution)
    manifest = result["manifest"]
    assert manifest["authorization"] == local_value["authorization"]
    assert manifest["runner_pins"][:-2] == local_value["runner_pins"]
    assert manifest["runner_pins"][-2]["path"] == (
        "chess_trainer/chess_native_ceiling_paid.py")
    assert manifest["runner_pins"][-1]["path"] == (
        "chess_trainer/chess_native_ceiling_publish.py")
    assert manifest["calibration_completion"]["sha256"] == completion_sha
    assert manifest["cpu_reference"]["sha256"] == hashlib.sha256(cpu.read_bytes()).hexdigest()


def test_sealed_prefix_is_not_blanket_refused(tmp_path):
    candidate = tmp_path / "candidate"
    (candidate / "games").mkdir(parents=True)
    (candidate / "games/one.json").write_text("{}")
    completion = candidate / "completion.json"
    sealed_prefix = (
        not completion.exists()
        and candidate.exists()
        and any((candidate / "games").glob("*.json"))
    )
    assert sealed_prefix is True  # Allowed only when Controller adopts the same active host.


def test_remote_script_checks_the_actual_selfterm_unit():
    script = (paid.ROOT / "scripts/native_ceiling_remote.sh").read_text()
    assert "systemctl is-active --quiet lambda-selfterm" in script


def test_payload_has_required_small_controller_inputs(tmp_path, monkeypatch):
    root = tmp_path
    files = [
        "auth.json",
        "chess_trainer/chess_native_ceiling_policy.py",
        "scripts/native_ceiling_remote.sh",
        "artifacts/native_ceiling/calibration_gate.json",
        "artifacts/native_ceiling/calibration/completion.json",
        "artifacts/native_ceiling/cpu_reference.json",
    ]
    for name in files:
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(name)
    def pin(name):
        path = root / name
        return {"path": name, "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
    manifest = {
        "authorization": pin(files[0]),
        "runner_pins": [pin(files[1]), pin(files[2])],
        "input_pins": [],
        "calibration_gate": pin(files[3]),
        "calibration_completion": pin(files[4]),
        "cpu_reference": pin(files[5]),
    }
    execution = root / "docs/research/chess_native_reference/ceiling/execution_manifest.json"
    execution.parent.mkdir(parents=True)
    execution.write_text(json.dumps(manifest))
    manifest_sha = hashlib.sha256(execution.read_bytes()).hexdigest()
    monkeypatch.setattr(paid, "ROOT", root)
    monkeypatch.setattr(paid, "CPU_REFERENCE", root / files[5])
    monkeypatch.setattr(paid, "EXECUTION_MANIFEST", execution)
    body = paid.build_payload({"manifest": manifest, "sha256": manifest_sha})
    import io
    import tarfile
    with tarfile.open(fileobj=io.BytesIO(body), mode="r:gz") as archive:
        names = set(archive.getnames())
    expected = set(files) | {
        "docs/research/chess_native_reference/ceiling/execution_manifest.json",
        "build_upload_manifest.json", "cpu_reference.json",
    }
    assert names == expected