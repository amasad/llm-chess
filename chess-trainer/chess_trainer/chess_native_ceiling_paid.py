"""Paid-stage controller for the frozen native-chess ceiling experiment.

Importing this module is inert.  In particular, no provider inventory request,
provisioning operation, SSH command, inference, or object-store operation is
performed until :func:`run_authorized` is called with ``authorized=True``.
"""
from __future__ import annotations

import argparse
import contextlib
import datetime as dt
import hashlib
import io
import json
import os
from pathlib import Path
import shlex
import signal
import socket
import subprocess
import tarfile
import tempfile
import time
from typing import Any, Callable

from chess_trainer import chess_native_ceiling_host as host
from chess_trainer import chess_native_ceiling_run as ceiling_run
from chess_trainer import chess_native_ceiling_store as ceiling_store
from chess_trainer import lambda_lab
from chess_trainer.chess_native_reference_run import SSHTunnel
from chess_trainer.pointer_file import write_json_atomic


ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / "docs/research/chess_native_reference/ceiling"
OUT = ROOT / "artifacts/native_ceiling"
LOCAL_MANIFEST = DOCS / "execution_manifest.local.json"
EXECUTION_MANIFEST = DOCS / "execution_manifest.json"
LEDGER = ROOT / "artifacts/chess_native_ceiling/host_ledger.json"
CPU_REFERENCE = OUT / "cpu_reference.json"
CALIBRATION_GATE = OUT / "calibration_gate.json"
CALIBRATION_COMPLETION = OUT / "calibration/completion.json"
EXECUTION_CLARIFICATIONS = DOCS / "execution_clarifications.json"
STATUS = OUT / "paid_controller_status.json"
REMOTE_ROOT = "/home/ubuntu/native-ceiling"
REMOTE_UNIT = "native-ceiling-paid"
REMOTE_PORT = 8765
LOCAL_PORT = 18765
IP_WAIT_SECONDS = 20 * 60
REMOTE_WAIT_SECONDS = 3 * 60 * 60
WHOLE_WINDOW_HOURS = 18
CONTROLLER_SCHEMA = "chess-native-ceiling-paid-controller/1"


class PaidControllerError(RuntimeError):
    """The paid stage was refused or could not produce complete evidence."""


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _json(path: Path) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise PaidControllerError(f"required evidence is unreadable: {path}: {exc}") from exc
    if not isinstance(value, dict):
        raise PaidControllerError(f"required evidence is not an object: {path}")
    return value


def _pin(path: Path) -> dict[str, str]:
    try:
        relative = path.resolve().relative_to(ROOT.resolve()).as_posix()
    except ValueError as exc:
        raise PaidControllerError(f"cannot pin a path outside the project: {path}") from exc
    if not path.is_file():
        raise PaidControllerError(f"required pinned file is absent: {relative}")
    return {"path": relative, "sha256": _sha(path)}


def _canonical_bytes(value: Any) -> bytes:
    return (json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n").encode()


def build_execution_manifest(
    local_manifest: Path = LOCAL_MANIFEST,
    output: Path = EXECUTION_MANIFEST,
) -> dict[str, Any]:
    """Copy verified local pins and bind all completed local release evidence."""
    verified = host.validate_execution_manifest(local_manifest)
    local = verified["manifest"]
    gate = _json(CALIBRATION_GATE)
    completion = _json(CALIBRATION_COMPLETION)
    cpu = _json(CPU_REFERENCE)
    if (
        gate.get("schema") != host.CALIBRATION_GATE_SCHEMA
        or gate.get("passed") is not True
        or gate.get("completed_games") != 704
        or gate.get("calibration_completion_sha256") != _sha(CALIBRATION_COMPLETION)
    ):
        raise PaidControllerError("the complete 704-game local calibration gate has not passed")
    if completion.get("complete") is not True and completion.get("status") != "complete":
        # The game collector's completion currently uses complete=True.  Accept
        # status=complete as a forward-compatible spelling, but never infer it.
        raise PaidControllerError("local calibration completion is not terminal-complete")
    if cpu.get("schema") != "chess-native-ceiling-cpu-reference/1":
        raise PaidControllerError("CPU reference schema is not trusted")
    if cpu.get("status") != "complete" or cpu.get("completed_records") != 64:
        raise PaidControllerError("CPU reference is not complete at exactly 64 records")
    if not isinstance(cpu.get("records"), list) or len(cpu["records"]) != 64:
        raise PaidControllerError("CPU reference record count is not exactly 64")

    controller_pin = _pin(Path(__file__))
    publisher_pin = _pin(ROOT / "chess_trainer/chess_native_ceiling_publish.py")
    runner_pins = json.loads(json.dumps(local.get("runner_pins")))
    if not isinstance(runner_pins, list):
        raise PaidControllerError("local execution manifest runner pins are malformed")
    if any(row.get("path") == controller_pin["path"] for row in runner_pins
           if isinstance(row, dict)):
        raise PaidControllerError("local manifest unexpectedly already pins the paid controller")
    runner_pins.extend([controller_pin, publisher_pin])
    clarification_pin = _pin(EXECUTION_CLARIFICATIONS)
    indexed_pins = {
        row.get("path"): row for row in runner_pins if isinstance(row, dict)
    }
    bootstrap_paths = [
        "chess_trainer/__init__.py",
        "chess_trainer/chess_native_270m_gpu.py",
        "chess_trainer/chess_native_ceiling_policy.py",
        "scripts/native_ceiling_remote.sh",
        "docs/research/chess_native_reference/270m_gpu_preflight.json",
        "docs/research/chess_native_reference/270m_smoke_summary.json",
    ]
    if any(path not in indexed_pins for path in bootstrap_paths):
        raise PaidControllerError("local manifest does not pin the complete sole GPU bootstrap route")
    local_manifest_pin = _pin(local_manifest)
    cpu_pin = _pin(CPU_REFERENCE)
    manifest = {
        "schema": host.MANIFEST_SCHEMA,
        "phase": "paid-candidate",
        "authorization": json.loads(json.dumps(local["authorization"])),
        "runner_pins": runner_pins,
        "input_pins": [local_manifest_pin, clarification_pin, cpu_pin],
        "external": json.loads(json.dumps(local["external"])),
        "local_manifest": local_manifest_pin,
        "execution_clarifications": clarification_pin,
        "remote_bootstrap": [json.loads(json.dumps(indexed_pins[path]))
                             for path in bootstrap_paths],
        "calibration_gate": _pin(CALIBRATION_GATE),
        "calibration_completion": _pin(CALIBRATION_COMPLETION),
        "cpu_reference": cpu_pin,
    }
    body = _canonical_bytes(manifest)
    if output.exists() and output.read_bytes() != body:
        raise PaidControllerError("execution_manifest.json already exists with different bytes")
    if not output.exists():
        output.parent.mkdir(parents=True, exist_ok=True)
        fd, temporary = tempfile.mkstemp(prefix=f".{output.name}.", dir=output.parent)
        try:
            with os.fdopen(fd, "wb") as stream:
                stream.write(body)
                stream.flush()
                os.fsync(stream.fileno())
            os.replace(temporary, output)
        finally:
            with contextlib.suppress(FileNotFoundError):
                os.unlink(temporary)
    final = host.validate_execution_manifest(output)
    host.validate_calibration_gate(final["manifest"])
    preflight_path = ROOT / "docs/research/chess_native_reference/270m_gpu_preflight.json"
    return {
        "manifest": manifest,
        "sha256": final["manifest_sha256"],
        "preflight": _json(preflight_path),
    }


def snapshot_inputs(manifest_path: Path = EXECUTION_MANIFEST) -> list[dict[str, Any]]:
    """Immutably archive every manifest-bound local byte before host launch."""
    manifest = _json(manifest_path)
    records = [manifest["authorization"], manifest["local_manifest"],
               manifest["execution_clarifications"],
               manifest["calibration_gate"], manifest["calibration_completion"],
               manifest["cpu_reference"]]
    for key in ("files", "runner_pins", "input_pins", "remote_bootstrap"):
        records.extend(manifest.get(key) or [])
    receipts = []
    seen: set[str] = set()
    for record in records:
        path_text = record.get("path") if isinstance(record, dict) else None
        if not isinstance(path_text, str) or path_text in seen:
            continue
        seen.add(path_text)
        path = ROOT / path_text
        if _sha(path) != record.get("sha256"):
            raise PaidControllerError(f"snapshot pin changed: {path_text}")
        receipt = ceiling_store.put_bytes(path.read_bytes(), "native-ceiling/inputs")
        receipts.append({"path": path_text, **receipt})
    manifest_receipt = ceiling_store.put_bytes(
        manifest_path.read_bytes(), "native-ceiling/execution-manifest")
    receipts.append({"path": manifest_path.relative_to(ROOT).as_posix(), **manifest_receipt})
    write_json_atomic(str(OUT / "input_snapshot.receipts.json"), {
        "schema": "chess-native-ceiling-input-snapshot/1",
        "manifest_sha256": _sha(manifest_path), "receipts": receipts,
    })
    return receipts


def _paid_pin_records(manifest: dict[str, Any]) -> list[dict[str, str]]:
    records = [manifest["authorization"], manifest["calibration_gate"],
               manifest["calibration_completion"], manifest["cpu_reference"]]
    for group in ("runner_pins", "input_pins"):
        records.extend(manifest.get(group) or [])
    unique: dict[str, dict[str, str]] = {}
    for record in records:
        if not isinstance(record, dict) or not isinstance(record.get("path"), str):
            raise PaidControllerError("paid manifest contains a malformed remote pin")
        prior = unique.get(record["path"])
        if prior is not None and prior["sha256"] != record.get("sha256"):
            raise PaidControllerError(f"conflicting paid pins for {record['path']}")
        unique[record["path"]] = record
    return [unique[path] for path in sorted(unique)]


def build_payload(manifest_info: dict[str, Any]) -> bytes:
    """Build only the exact paid-manifest pins plus manifest and CPU alias."""
    manifest = manifest_info["manifest"]
    records = _paid_pin_records(manifest)
    manifest_path = EXECUTION_MANIFEST
    if _sha(manifest_path) != manifest_info["sha256"]:
        raise PaidControllerError("paid manifest changed before payload construction")
    upload = {
        "schema": "chess-native-ceiling-paid-upload/1",
        "execution_manifest_sha256": manifest_info["sha256"],
        "files": records,
    }
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w:gz") as archive:
        for record in records:
            relative = record["path"]
            path = ROOT / relative
            if not path.is_file() or _sha(path) != record["sha256"]:
                raise PaidControllerError(f"paid payload pin mismatch: {relative}")
            archive.add(path, arcname=relative, recursive=False)
        manifest_relative = manifest_path.relative_to(ROOT).as_posix()
        archive.add(manifest_path, arcname=manifest_relative, recursive=False)
        info = tarfile.TarInfo("build_upload_manifest.json")
        body = _canonical_bytes(upload)
        info.size, info.mode = len(body), 0o444
        archive.addfile(info, io.BytesIO(body))
        cpu = CPU_REFERENCE.read_bytes()
        info = tarfile.TarInfo("cpu_reference.json")
        info.size, info.mode = len(cpu), 0o444
        archive.addfile(info, io.BytesIO(cpu))
    return buffer.getvalue()


class Controller:
    """Injectable managed-workflow implementation; tests supply fake host/SSH."""

    def __init__(
        self,
        *,
        host_api=host,
        runner=ceiling_run.stage,
        publisher=None,
        command: Callable[..., subprocess.CompletedProcess] = subprocess.run,
        sleep: Callable[[float], None] = time.sleep,
        monotonic: Callable[[], float] = time.monotonic,
        ledger: Path = LEDGER,
    ):
        self.host = host_api
        self.runner = runner
        self.publisher = publisher
        self.command = command
        self.sleep = sleep
        self.monotonic = monotonic
        self.ledger = ledger
        self.tunnel = None
        self.ip: str | None = None
        self.known_hosts = OUT / "paid_known_hosts"
        prior_started = None
        if STATUS.is_file():
            with contextlib.suppress(OSError, ValueError, TypeError):
                prior_started = json.loads(
                    STATUS.read_text(encoding="utf-8")).get("started_at_unix")
        self.started_at = (
            float(prior_started) if isinstance(prior_started, (int, float))
            else time.time()
        )
        local_deadline = OUT / "calibration.deadline.json"
        if local_deadline.exists():
            self.started_at = min(self.started_at, float(_json(local_deadline)["started_at"]))
        self.status: dict[str, Any] = {
            "schema": CONTROLLER_SCHEMA, "status": "preparing",
            "started_at_unix": self.started_at,
        }

    def _write_status(self, status: str, **fields: Any) -> None:
        self.status.update(status=status, updated_at_unix=time.time(), **fields)
        write_json_atomic(str(STATUS), self.status)

    def _ssh(self, remote_command: str, *, check: bool = True):
        if not self.ip:
            raise PaidControllerError("SSH requested before a unique host IP was adopted")
        args = [
            "ssh", "-i", str(lambda_lab.SSH_KEY_PATH), "-o", "BatchMode=yes",
            "-o", "ConnectTimeout=20", "-o", "StrictHostKeyChecking=yes",
            "-o", f"UserKnownHostsFile={self.known_hosts}",
            f"ubuntu@{self.ip}", remote_command,
        ]
        return self.command(args, check=check, capture_output=True, text=True, timeout=120)

    def _wait_ip(self) -> str:
        stop = self.monotonic() + IP_WAIT_SECONDS
        while self.monotonic() < stop:
            state = self.host.reconcile_host(self.ledger)
            row = state.get("host")
            ip = ((row or {}).get("instance") or {}).get("ip")
            if isinstance(ip, str) and ip:
                self.ip = ip
                self.known_hosts = OUT / ("paid_known_hosts_" + hashlib.sha256(ip.encode()).hexdigest()[:16])
                # Seed a controller-owned known-hosts file once, then all SSH
                # and tunnel operations use strict checking against those bytes.
                self.known_hosts.parent.mkdir(parents=True, exist_ok=True)
                # An assigned IP is not evidence that sshd/cloud-init is ready.
                # These read-only readiness probes do not retry launch or inference.
                scanned = self.command(
                    ["ssh-keyscan", "-T", "20", "-H", ip], check=False,
                    capture_output=True, text=True, timeout=30,
                )
                if scanned.returncode == 0 and scanned.stdout.strip():
                    if not self.known_hosts.exists() or not self.known_hosts.stat().st_size:
                        self.known_hosts.write_text(scanned.stdout)
                    # A prior host's key cannot authorize a replacement address.
                    authenticated = self._ssh("true", check=False)
                    if authenticated.returncode == 0:
                        return ip
            self.sleep(10)
        raise PaidControllerError("timed out waiting for the uniquely adopted host IP")

    def _upload(self, manifest_info: dict[str, Any]) -> None:
        payload = build_payload(manifest_info)
        with tempfile.NamedTemporaryFile(suffix=".tar.gz") as temporary:
            temporary.write(payload)
            temporary.flush()
            target = f"ubuntu@{self.ip}:/home/ubuntu/native-ceiling-upload.tar.gz"
            self.command([
                "scp", "-i", str(lambda_lab.SSH_KEY_PATH), "-o", "BatchMode=yes",
                "-o", "StrictHostKeyChecking=yes",
                "-o", f"UserKnownHostsFile={self.known_hosts}",
                temporary.name, target,
            ], check=True, capture_output=True, text=True, timeout=180)
        self._ssh(
            "set -e; mkdir -p /home/ubuntu/native-ceiling; "
            "tar -xzf /home/ubuntu/native-ceiling-upload.tar.gz "
            "-C /home/ubuntu/native-ceiling; "
            "rm -f /home/ubuntu/native-ceiling-upload.tar.gz")
        # This is intentionally stdlib-only and runs before the bootstrap
        # script can import any uploaded project module.
        code = """
import hashlib,json
from pathlib import Path
root=Path("/home/ubuntu/native-ceiling")
mp=root/"docs/research/chess_native_reference/ceiling/execution_manifest.json"
sha=lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
expected=%r
assert sha(mp)==expected, "execution manifest hash mismatch"
m=json.loads(mp.read_text())
records=[m["authorization"],m["calibration_gate"],m["calibration_completion"],m["cpu_reference"]]
for group in ("runner_pins","input_pins"):
    records.extend(m.get(group) or [])
for record in records:
    assert sha(root/record["path"])==record["sha256"], "paid pin mismatch: "+record["path"]
assert sha(root/"cpu_reference.json")==m["cpu_reference"]["sha256"], "CPU alias mismatch"
""" % manifest_info["sha256"]
        self._ssh("python3 -c " + shlex.quote(code))

    def _launch_remote_service(self) -> None:
        check = self._ssh(
            f"systemctl is-active --quiet {shlex.quote(REMOTE_UNIT)}",
            check=False,
        )
        if check.returncode == 0:
            return
        # A gate from a prior service attempt is never silently re-run.
        prior = self._ssh(
            f"test -e {REMOTE_ROOT}/gpu_gate.json || "
            f"test -e {REMOTE_ROOT}/gpu_gate.failed.json", check=False)
        if prior.returncode == 0:
            raise PaidControllerError("remote gate evidence exists but its service is inactive; refusing rerun")
        command = (
            f"sudo systemd-run --unit={REMOTE_UNIT} --collect "
            "--uid=ubuntu --gid=ubuntu --setenv=HOME=/home/ubuntu "
            "--setenv=PYTHONDONTWRITEBYTECODE=1 "
            f"/bin/bash {REMOTE_ROOT}/scripts/native_ceiling_remote.sh"
        )
        self._ssh(command)

    def _wait_gate(self) -> None:
        stop = self.monotonic() + REMOTE_WAIT_SECONDS
        while self.monotonic() < stop:
            probe = self._ssh(
                f"test -s {REMOTE_ROOT}/gpu_gate.json && "
                f"test -s {REMOTE_ROOT}/runtime.actual.json && "
                f"systemctl is-active --quiet {REMOTE_UNIT} && "
                "ss -H -ltn 'sport = :8765' | grep -q '127.0.0.1:8765'", check=False)
            if probe.returncode == 0:
                return
            failed = self._ssh(
                f"systemctl is-failed --quiet {REMOTE_UNIT}", check=False)
            if failed.returncode == 0:
                raise PaidControllerError("remote native gate/service failed")
            self.sleep(20)
        raise PaidControllerError("remote native gate/service readiness timed out")

    def _download(self, remote_name: str, local: Path) -> None:
        local.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(dir=local.parent, delete=False) as temporary:
            temporary_path = Path(temporary.name)
        try:
            self.command([
                "scp", "-i", str(lambda_lab.SSH_KEY_PATH), "-o", "BatchMode=yes",
                "-o", "StrictHostKeyChecking=yes",
                "-o", f"UserKnownHostsFile={self.known_hosts}",
                f"ubuntu@{self.ip}:{REMOTE_ROOT}/{remote_name}", str(temporary_path),
            ], check=True, capture_output=True, text=True, timeout=120)
            if local.exists() and local.read_bytes() != temporary_path.read_bytes():
                raise PaidControllerError(
                    f"downloaded {remote_name} differs from existing local evidence")
            if not local.exists():
                os.replace(temporary_path, local)
        finally:
            with contextlib.suppress(FileNotFoundError):
                temporary_path.unlink()

    def _verify_service(self, manifest_info: dict[str, Any]) -> None:
        policy = "chess_trainer/chess_native_ceiling_policy.py"
        script = "scripts/native_ceiling_remote.sh"
        result = self._ssh(f"cd {REMOTE_ROOT} && sha256sum {policy} {script}")
        observed = {}
        for line in result.stdout.splitlines():
            parts = line.split()
            if len(parts) == 2:
                observed[parts[1].lstrip("*")] = parts[0]
        expected = {
            row["path"]: row["sha256"]
            for row in _paid_pin_records(manifest_info["manifest"])
            if row["path"] in (policy, script)
        }
        if observed != expected:
            raise PaidControllerError("remote service/script hashes differ from frozen upload")
        runtime = _json(OUT / "runtime.actual.json")
        if runtime != manifest_info["preflight"].get("runtime"):
            raise PaidControllerError("remote runtime differs from paid-manifest-pinned preflight")
        gate = _json(OUT / "gpu_gate.json")
        cpu_expected = manifest_info["manifest"]["cpu_reference"]["sha256"]
        if (
            gate.get("schema") != "chess-native-ceiling-gpu-gate/1"
            or gate.get("passed") is not True
            or gate.get("rating_allowed") is not True
            or len(gate.get("records") or []) != 64
            or gate.get("behavioral_failures") != []
            or gate.get("cpu_reference_sha256") != cpu_expected
        ):
            raise PaidControllerError("downloaded GPU 64x2 gate report did not pass exactly")

    def _open_tunnel(self) -> None:
        self.tunnel = SSHTunnel(
            f"ubuntu@{self.ip}", REMOTE_PORT, LOCAL_PORT,
            str(lambda_lab.SSH_KEY_PATH), str(self.known_hosts),
        ).open()

    def _archive_finals(self) -> list[dict[str, Any]]:
        finals = [
            STATUS, OUT / "gpu_gate.json", OUT / "runtime.actual.json",
            OUT / "candidate_attestation.json", OUT / "candidate/completion.json",
            OUT / "candidate.complete.json", DOCS / "execution_results.json",
        ]
        receipts = []
        for path in finals:
            if path.is_file():
                receipt = ceiling_store.put_bytes(path.read_bytes(), "native-ceiling/final-files")
                receipts.append({"path": path.relative_to(ROOT).as_posix(), **receipt})
        return receipts

    def _whole_window_ok(self) -> None:
        if time.time() - self.started_at >= WHOLE_WINDOW_HOURS * 3600:
            raise PaidControllerError("the 18-hour whole-controller window expired")

    def run(self, *, authorized: bool) -> dict[str, Any]:
        if authorized is not True:
            raise PaidControllerError("paid controller requires explicit --authorized")
        terminal_error: BaseException | None = None
        old_handlers = {}

        def interrupted(signum, _frame):
            raise PaidControllerError(f"controller interrupted by signal {signum}")

        for sig in (signal.SIGINT, signal.SIGTERM):
            old_handlers[sig] = signal.getsignal(sig)
            signal.signal(sig, interrupted)
        try:
            manifest_info = build_execution_manifest()
            snapshot_inputs()
            self._whole_window_ok()
            state = self.host.reconcile_host(self.ledger)
            unresolved = state.get("host")
            candidate = OUT / "candidate"
            completion = candidate / "completion.json"
            sealed_prefix = (
                not completion.exists()
                and candidate.exists()
                and any((candidate / "games").glob("*.json"))
            )
            if sealed_prefix and (
                unresolved is None or unresolved.get("state") != "active"
            ):
                raise PaidControllerError(
                    "sealed candidate prefix has no same active host; refusing replacement provision")
            if unresolved is None:
                inventory = self.host.live_a10_inventory()
                if inventory.get("existing_instance_count") != 0:
                    raise PaidControllerError("provider inventory must be empty before launch")
                choices = inventory.get("available") or []
                if not choices:
                    raise PaidControllerError("no live A10 inventory at or below $1.29/hour")
                choice = choices[0]
                remaining_hours = float(state.get("remaining_host_hours", 0))
                requested_hours = min(12.0, remaining_hours)
                if requested_hours < lambda_lab.TTL_MIN_HOURS:
                    raise PaidControllerError("insufficient retained host hours for replacement")
                self.host.provision_authorized(
                    choice["instance_type"], choice["region"], EXECUTION_MANIFEST,
                    authorized=True, requested_hours=requested_hours, ledger_path=self.ledger,
                )
            else:
                deadline = dt.datetime.fromisoformat(unresolved["deadline_utc"])
                if deadline.tzinfo is None or deadline <= dt.datetime.now(dt.timezone.utc):
                    raise PaidControllerError("adopted host has no positive TTL remaining")
            self._write_status("host_active", manifest_sha256=manifest_info["sha256"])
            self._wait_ip()
            active = self._ssh(
                f"systemctl is-active --quiet {shlex.quote(REMOTE_UNIT)}",
                check=False,
            )
            if active.returncode != 0:
                self._upload(manifest_info)
                self._launch_remote_service()
            self._wait_gate()
            self._download("gpu_gate.json", OUT / "gpu_gate.json")
            self._download("runtime.actual.json", OUT / "runtime.actual.json")
            self._verify_service(manifest_info)
            self._open_tunnel()
            if sealed_prefix:
                prior_attestation = _json(OUT / "candidate_attestation.json")
                live_attestation = ceiling_run.NativeClient(
                    "127.0.0.1", LOCAL_PORT, lambda: None,
                ).request({"op": "attest"})
                if live_attestation != prior_attestation:
                    raise PaidControllerError(
                        "sealed candidate prefix attestation differs from same-host service")
            if not completion.exists():
                self._whole_window_ok()
                self.runner("candidate", str(EXECUTION_MANIFEST),
                            host="127.0.0.1", port=LOCAL_PORT)
            self._write_status("candidate_complete")
        except BaseException as exc:
            terminal_error = exc
            self._write_status("failed", error=f"{type(exc).__name__}: {exc}")
            # A hard gate writes its failed report before exiting.  Preserve
            # that report and the pre-inference runtime fingerprint even though
            # the service never became eligible for candidate traffic.
            if self.ip is not None:
                for remote_name in ("gpu_gate.json", "runtime.actual.json"):
                    with contextlib.suppress(BaseException):
                        exists = self._ssh(
                            f"test -s {REMOTE_ROOT}/{remote_name}", check=False)
                        if exists.returncode == 0:
                            self._download(remote_name, OUT / remote_name)
        finally:
            if self.tunnel is not None:
                with contextlib.suppress(BaseException):
                    self.tunnel.close()
            try:
                teardown = self.host.terminate_and_verify(self.ledger)
                self._write_status(
                    "failed" if terminal_error else "terminated_verified",
                    teardown_verified=True, host_accounting=teardown)
            except BaseException as exc:
                if terminal_error is None:
                    terminal_error = exc
                self._write_status(
                    "termination_unresolved",
                    teardown_verified=False,
                    termination_error=f"{type(exc).__name__}: {exc}")
            for sig, handler in old_handlers.items():
                signal.signal(sig, handler)

        if terminal_error is None:
            try:
                publisher = self.publisher
                if publisher is None:
                    from chess_trainer.chess_native_ceiling_publish import publish_final
                    publisher = publish_final
                report = publisher(str(EXECUTION_MANIFEST))
                self._write_status("complete", result="complete")
                self._archive_finals()
                return report
            except BaseException as exc:
                terminal_error = exc
                self._write_status("failed", error=f"{type(exc).__name__}: {exc}")
        self._archive_finals()
        raise terminal_error


def ready() -> dict[str, Any]:
    """Side-effect-free callable/harness discovery API."""
    required = {
        "local_manifest": LOCAL_MANIFEST,
        "calibration_gate": CALIBRATION_GATE,
        "calibration_completion": CALIBRATION_COMPLETION,
        "cpu_reference": CPU_REFERENCE,
        "execution_clarifications": EXECUTION_CLARIFICATIONS,
        "publisher": ROOT / "chess_trainer/chess_native_ceiling_publish.py",
    }
    blockers = [
        f"{name} is not complete/present: {path}"
        for name, path in required.items() if not path.is_file()
    ]
    return {
        "ready": not blockers,
        "blockers": blockers,
        "authorized_required": True,
        "module": "chess_trainer.chess_native_ceiling_paid",
        "local_manifest": str(LOCAL_MANIFEST),
        "execution_manifest": str(EXECUTION_MANIFEST),
        "ledger": str(LEDGER),
    }


def run_authorized(*, authorized: bool, **controller_kwargs: Any) -> dict[str, Any]:
    return Controller(**controller_kwargs).run(authorized=authorized)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--authorized", action="store_true")
    args = parser.parse_args(argv)
    result = run_authorized(authorized=args.authorized)
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())