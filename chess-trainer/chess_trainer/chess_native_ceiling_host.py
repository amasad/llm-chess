"""Fail-closed Lambda host orchestration for the native-ceiling experiment.

Importing this module is inert.  The only callable which can create a paid
resource is :func:`provision_authorized`; the CLI reaches it only when both an
explicit ``--authorized`` flag and a hash-bound execution manifest are given.
All provider operations go through :mod:`chess_trainer.lambda_lab`.
"""

from __future__ import annotations

import argparse
import contextlib
import datetime as dt
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import re
import secrets
import shlex
import sys
import time
from typing import Any, Callable, Iterator

from chess_trainer import lambda_lab


ROOT = Path(__file__).resolve().parents[1]
AUTHORIZATION = ROOT / "docs/research/chess_native_reference/ceiling/execution_authorization.json"
DEFAULT_LEDGER = ROOT / "artifacts/chess_native_ceiling/host_ledger.json"
MAX_USD = 25.0
MAX_HOURS = 12.0
MAX_CENTS_PER_HOUR = 129
MAX_TERMINATION_POLL_HOURS = 2.0
HOST_PREFIX = "native-ceiling"
LEDGER_SCHEMA = "chess-native-ceiling-host-ledger/1"
MANIFEST_SCHEMA = "chess-native-ceiling-execution-manifest/1"
CALIBRATION_GATE_SCHEMA = "chess-native-ceiling-calibration-gate/1"
CALIBRATION_GATE = ROOT / "artifacts/native_ceiling/calibration_gate.json"
EXPECTED_ENGINE_PATH = Path(
    "/nix/store/l4y0zjkvmnbqwz8grmb34d280n599i75-stockfish-17/bin/stockfish"
)
EXPECTED_ENGINE_SHA256 = "c6e9c394649d11d8ce72789b423d9d8768f4ad1473f334283c1d4de329a31603"
REQUIRED_PROJECT_PINS = {
    "docs/research/chess_native_reference/ceiling/plan.frozen.json",
    "docs/research/chess_native_reference/ceiling/openings.json",
    "docs/research/chess_native_reference/ceiling/parity_fixtures.json",
    "docs/research/chess_native_reference/ceiling/pins.json",
    "docs/research/chess_native_reference/270m_gpu_preflight.json",
    "docs/research/chess_native_reference/upstream_manifest.json",
    "chess_trainer/chess_native_reference.py",
    "chess_trainer/chess_native_reference_assets.py",
    "chess_trainer/chess_native_270m_gpu.py",
    "chess_trainer/chess_native_ceiling_host.py",
    "chess_trainer/chess_native_ceiling_games.py",
    "chess_trainer/chess_native_ceiling_policy.py",
    "chess_trainer/chess_native_ceiling_run.py",
    "chess_trainer/chess_native_ceiling_store.py",
    "chess_trainer/chess_native_ceiling_analysis.py",
    "chess_trainer/chess_native_ceiling_report.py",
    "chess_trainer/lambda_lab.py",
    "chess_trainer/pointer_file.py",
    "chess_trainer/run_status.py",
}


class HostSafetyError(RuntimeError):
    """A paid-host operation was refused by a safety invariant."""


def _now() -> dt.datetime:
    return dt.datetime.now(dt.timezone.utc)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _atomic_json(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    with temporary.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, indent=2, sort_keys=True)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)
    directory = os.open(path.parent, os.O_RDONLY)
    try:
        os.fsync(directory)
    finally:
        os.close(directory)


@contextlib.contextmanager
def _locked_ledger(path: str | os.PathLike[str]) -> Iterator[tuple[Path, dict[str, Any]]]:
    ledger_path = Path(path)
    ledger_path.parent.mkdir(parents=True, exist_ok=True)
    lock_path = ledger_path.with_suffix(ledger_path.suffix + ".lock")
    with lock_path.open("a+") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
        if ledger_path.exists():
            try:
                ledger = json.loads(ledger_path.read_text(encoding="utf-8"))
            except (OSError, ValueError) as exc:
                raise HostSafetyError(f"host ledger is unreadable: {exc}") from exc
            if ledger.get("schema") != LEDGER_SCHEMA or not isinstance(ledger.get("hosts"), list):
                raise HostSafetyError("host ledger schema is not trusted")
        else:
            ledger = {"schema": LEDGER_SCHEMA, "hosts": []}
        yield ledger_path, ledger


def _repo_file(path_text: str) -> Path:
    if not isinstance(path_text, str):
        raise HostSafetyError("manifest path must be a string")
    relative = Path(path_text)
    if relative.is_absolute() or ".." in relative.parts:
        raise HostSafetyError(f"manifest path is outside the project: {path_text!r}")
    path = (ROOT / relative).resolve()
    if ROOT.resolve() not in path.parents:
        raise HostSafetyError(f"manifest path is outside the project: {path_text!r}")
    return path


def validate_execution_manifest(path: str | os.PathLike[str]) -> dict[str, Any]:
    """Verify the authorization bytes and every runner pin before paid work.

    The manifest format is intentionally small: ``authorization`` contains
    ``path`` and ``sha256`` and ``runner_pins`` is a non-empty list of objects
    with those same fields.  The host orchestrator and candidate game runner
    must both be pinned.
    """
    manifest_path = Path(path)
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise HostSafetyError(f"cannot read execution manifest: {exc}") from exc
    if manifest.get("schema") != MANIFEST_SCHEMA:
        raise HostSafetyError("execution manifest schema is not trusted")
    authorization = manifest.get("authorization")
    # Inputs and instruments may be grouped for readability, but every group
    # has identical path+sha semantics and all required bytes are mandatory.
    pin_groups = [
        manifest.get("files", []),
        manifest.get("runner_pins", []),
        manifest.get("input_pins", []),
    ]
    if not isinstance(authorization, dict) or any(not isinstance(group, list) for group in pin_groups):
        raise HostSafetyError("execution manifest lacks authorization or file pins")
    records = [authorization, *(record for group in pin_groups for record in group)]
    pinned_paths: set[str] = set()
    for record in records:
        if not isinstance(record, dict) or not {"path", "sha256"}.issubset(record):
            raise HostSafetyError("malformed execution-manifest hash record")
        project_path = _repo_file(record["path"])
        expected = record["sha256"]
        if not project_path.is_file() or not isinstance(expected, str) or _sha256(project_path) != expected:
            raise HostSafetyError(f"execution-manifest hash mismatch: {record.get('path')}")
        pinned_paths.add(record["path"])
    if not REQUIRED_PROJECT_PINS.issubset(pinned_paths):
        raise HostSafetyError(
            "execution manifest does not pin every required input/instrument: "
            f"{sorted(REQUIRED_PROJECT_PINS - pinned_paths)}"
        )
    auth_path = _repo_file(authorization["path"])
    if auth_path.resolve() != AUTHORIZATION.resolve():
        raise HostSafetyError("manifest binds the wrong authorization")
    try:
        auth = json.loads(auth_path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise HostSafetyError(f"bound authorization is unreadable: {exc}") from exc
    if (
        auth.get("schema") != "chess-native-ceiling-execution-authorization/1"
        or auth.get("status") != "AUTHORIZED_BY_USER"
        or auth.get("all_in_usd_cap") != MAX_USD
        or auth.get("cumulative_paid_host_hours_cap") != MAX_HOURS
        or auth.get("max_hourly_usd") != MAX_CENTS_PER_HOUR / 100
        or auth.get("incumbent_calls_authorized") is not False
        or auth.get("training_authorized") is not False
    ):
        raise HostSafetyError("authorization does not grant this exact candidate-only ceiling")
    external = manifest.get("external")
    if not isinstance(external, list) or len(external) != 1:
        raise HostSafetyError("execution manifest must pin exactly the approved external engine")
    engine = external[0]
    if (
        not isinstance(engine, dict)
        or engine.get("path") != str(EXPECTED_ENGINE_PATH)
        or engine.get("sha256") != EXPECTED_ENGINE_SHA256
        or not EXPECTED_ENGINE_PATH.is_file()
        or _sha256(EXPECTED_ENGINE_PATH) != EXPECTED_ENGINE_SHA256
    ):
        raise HostSafetyError("external Stockfish path/hash is not the exact approved engine")
    return {"manifest": manifest, "manifest_sha256": _sha256(manifest_path), "authorization": auth}


def validate_calibration_gate(manifest: dict[str, Any]) -> dict[str, Any]:
    """Require the manifest-bound, complete local calibration release gate."""
    binding = manifest.get("calibration_gate")
    if not isinstance(binding, dict) or not {"path", "sha256"}.issubset(binding):
        raise HostSafetyError("execution manifest does not bind the calibration gate")
    gate_path = _repo_file(binding["path"])
    if gate_path.resolve() != CALIBRATION_GATE.resolve():
        raise HostSafetyError("execution manifest binds the wrong calibration gate path")
    if (
        not gate_path.is_file()
        or not isinstance(binding["sha256"], str)
        or _sha256(gate_path) != binding["sha256"]
    ):
        raise HostSafetyError("calibration gate hash mismatch")
    try:
        gate = json.loads(gate_path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise HostSafetyError(f"calibration gate is unreadable: {exc}") from exc
    panel = gate.get("panel")
    digest = gate.get("calibration_completion_sha256")
    completion_binding = manifest.get("calibration_completion")
    if (
        gate.get("schema") != CALIBRATION_GATE_SCHEMA
        or gate.get("passed") is not True
        or gate.get("completed_games") != 704
        or not isinstance(panel, dict)
        or panel.get("below_2000") is not True
        or panel.get("above_2000") is not True
        or not isinstance(digest, str)
        or re.fullmatch(r"[0-9a-f]{64}", digest) is None
    ):
        raise HostSafetyError(
            "calibration gate must prove 704 complete games and panel support below/above 2000"
        )
    if (
        not isinstance(completion_binding, dict)
        or not {"path", "sha256"}.issubset(completion_binding)
        or completion_binding.get("sha256") != digest
    ):
        raise HostSafetyError("calibration completion digest is not linked by the execution manifest")
    completion_path = _repo_file(completion_binding["path"])
    if not completion_path.is_file() or _sha256(completion_path) != digest:
        raise HostSafetyError("manifest-linked calibration completion hash mismatch")
    return gate


def live_a10_inventory() -> dict[str, Any]:
    """Read current inventory and return affordable live A10 locations only.

    This performs GETs only.  It never includes, accepts, or prints an API key.
    ``existing_instance_count`` is included so an empty account inventory is
    explicit rather than inferred from a filtered type listing.
    """
    types = lambda_lab.list_instance_types()
    instances = lambda_lab.list_instances()
    available: list[dict[str, Any]] = []
    for type_name, entry in types.items():
        spec = entry.get("instance_type") or {}
        description = str(spec.get("gpu_description") or "")
        cents = spec.get("price_cents_per_hour")
        if (
            re.search(r"(?<![A-Z0-9])A10(?![A-Z0-9])",
                      f"{type_name} {description}".upper()) is None
            or not isinstance(cents, int)
            or cents > MAX_CENTS_PER_HOUR
        ):
            continue
        for region in entry.get("regions_with_capacity_available") or []:
            name = region.get("name") if isinstance(region, dict) else None
            if name:
                available.append({
                    "instance_type": type_name,
                    "region": name,
                    "price_cents_per_hour": cents,
                })
    available.sort(key=lambda row: (row["price_cents_per_hour"], row["instance_type"], row["region"]))
    return {
        "quoted_at": _now().isoformat(),
        "max_price_cents_per_hour": MAX_CENTS_PER_HOUR,
        "existing_instance_count": len(instances),
        "available": available,
    }


def _exposure(ledger: dict[str, Any], now: dt.datetime) -> tuple[float, float]:
    """Return conservatively retained host-hours and dollars."""
    hours = dollars = 0.0
    for host in ledger["hosts"]:
        reserved = float(host["reserved_hours"])
        cents = int(host["price_cents_per_hour"])
        if host.get("state") == "terminated_verified":
            charged = float(host.get("charged_hours", reserved))
        else:
            # Intent, ambiguous POST, active, and unresolved termination all
            # retain their complete liability.
            charged = reserved
        hours += charged
        dollars += charged * cents / 100
    return hours, dollars


def host_state(ledger_path: str | os.PathLike[str] = DEFAULT_LEDGER) -> dict[str, Any]:
    with _locked_ledger(ledger_path) as (_, ledger):
        hours, dollars = _exposure(ledger, _now())
        return {
            "schema": ledger["schema"],
            "hosts": json.loads(json.dumps(ledger["hosts"])),
            "retained_host_hours": hours,
            "retained_usd": dollars,
            "remaining_host_hours": max(0.0, MAX_HOURS - hours),
            "remaining_usd": max(0.0, MAX_USD - dollars),
        }


def authoritative_admission(
    ledger_path: str | os.PathLike[str] = DEFAULT_LEDGER,
    *,
    now: dt.datetime | None = None,
) -> dict[str, Any]:
    """Authorize one new candidate call from persisted host timing and reserves.

    This is the runner-facing authority.  It does not accept caller-supplied
    elapsed time or spend.  Unverified/ambiguous hosts refuse calls, host time
    is cumulative across all ledger entries, and the full unresolved dollar
    reservation must remain within $25.
    """
    observed = _now() if now is None else now
    if observed.tzinfo is None:
        raise HostSafetyError("admission time must be timezone-aware")
    with _locked_ledger(ledger_path) as (_, ledger):
        elapsed_hours = 0.0
        active: list[dict[str, Any]] = []
        for row in ledger["hosts"]:
            if row.get("state") == "terminated_verified":
                elapsed_hours += float(row.get("charged_hours", row["reserved_hours"]))
                continue
            started_text = row.get("launch_started_at")
            if not isinstance(started_text, str):
                raise HostSafetyError("unresolved host has no authoritative launch start")
            try:
                started = dt.datetime.fromisoformat(started_text)
            except ValueError as exc:
                raise HostSafetyError("host launch start is malformed") from exc
            if started.tzinfo is None or started > observed:
                raise HostSafetyError("host launch timing is not trustworthy")
            elapsed_hours += min(
                float(row["reserved_hours"]),
                (observed - started).total_seconds() / 3600,
            )
            if row.get("state") == "active" and len(row.get("instance_ids") or []) == 1:
                active.append(row)
        retained_hours, retained_usd = _exposure(ledger, observed)
        allowed = (
            len(active) == 1
            and len([h for h in ledger["hosts"] if h.get("state") != "terminated_verified"]) == 1
            and elapsed_hours < 10.0
            and retained_hours <= MAX_HOURS
            and retained_usd <= MAX_USD
            and observed < dt.datetime.fromisoformat(active[0]["deadline_utc"])
        )
        result = {
            "allowed": allowed,
            "observed_at": observed.isoformat(),
            "cumulative_paid_host_hours": elapsed_hours,
            "new_candidate_calls_cutoff_hours": 10.0,
            "retained_host_hours": retained_hours,
            "reserved_usd": retained_usd,
            "all_in_usd_cap": MAX_USD,
            "remaining_usd_reserve": max(0.0, MAX_USD - retained_usd),
            "host": (
                {"id": active[0]["instance_ids"][0], "name": active[0]["name"],
                 "launch_started_at": active[0]["launch_started_at"]}
                if len(active) == 1 else None
            ),
        }
        if not allowed:
            raise HostSafetyError(
                "candidate call refused by host ledger: active identity, 10h cutoff, "
                "12h exposure, deadline, or $25 reserve failed"
            )
        return result


def _matching_inventory(instances: list[dict[str, Any]], record: dict[str, Any]) -> list[dict[str, Any]]:
    ids = set(record.get("instance_ids") or [])
    return [row for row in instances if row.get("name") == record["name"] or row.get("id") in ids]


def reconcile_host(ledger_path: str | os.PathLike[str] = DEFAULT_LEDGER) -> dict[str, Any]:
    """Adopt one intent by unique name/id after a reboot or ambiguous POST."""
    instances = lambda_lab.list_instances()
    with _locked_ledger(ledger_path) as (path, ledger):
        unresolved = [h for h in ledger["hosts"] if h.get("state") != "terminated_verified"]
        if not unresolved:
            hours, dollars = _exposure(ledger, _now())
            return {
                "schema": ledger["schema"],
                "hosts": json.loads(json.dumps(ledger["hosts"])),
                "retained_host_hours": hours,
                "retained_usd": dollars,
                "remaining_host_hours": max(0.0, MAX_HOURS - hours),
                "remaining_usd": max(0.0, MAX_USD - dollars),
            }
        if len(unresolved) != 1:
            raise HostSafetyError("multiple unresolved host liabilities; refusing ambiguous adoption")
        host = unresolved[0]
        matches = _matching_inventory(instances, host)
        unique = {row.get("id"): row for row in matches if row.get("id")}
        if len(unique) > 1:
            raise HostSafetyError("multiple provider instances match one launch intent")
        if len(unique) == 1:
            row = next(iter(unique.values()))
            host["instance_ids"] = [row["id"]]
            host["state"] = "active"
            host["last_seen_at"] = _now().isoformat()
            host["instance"] = {
                "id": row["id"], "name": row.get("name"), "status": row.get("status"),
                "ip": row.get("ip"), "region": (row.get("region") or {}).get("name"),
            }
            _atomic_json(path, ledger)
        # Zero matches is deliberately unresolved, never permission to launch.
        hours, dollars = _exposure(ledger, _now())
        return {"host": json.loads(json.dumps(host)), "retained_host_hours": hours,
                "retained_usd": dollars}


def provision_authorized(
    instance_type: str,
    region: str,
    execution_manifest: str | os.PathLike[str],
    *,
    authorized: bool,
    requested_hours: float = MAX_HOURS,
    ledger_path: str | os.PathLike[str] = DEFAULT_LEDGER,
    key_name: str | None = None,
) -> dict[str, Any]:
    """Atomically reserve liability, persist intent, and issue one launch POST."""
    if authorized is not True:
        raise HostSafetyError("paid provisioning requires explicit authorized=True")
    verified = validate_execution_manifest(execution_manifest)
    validate_calibration_gate(verified["manifest"])
    if not math.isfinite(requested_hours) or requested_hours <= 0:
        raise HostSafetyError("requested host hours must be positive and finite")

    # The quote and inventory are deliberately refreshed immediately before
    # reservation.  No cached/historic $1.29 observation can authorize launch.
    quote = lambda_lab.quote_instance_type(instance_type, region)
    cents = quote["price_cents_per_hour"]
    if cents > MAX_CENTS_PER_HOUR:
        raise HostSafetyError(f"live price ${cents / 100:.2f}/h exceeds $1.29/h")
    inventory = lambda_lab.list_instances()

    with _locked_ledger(ledger_path) as (path, ledger):
        unresolved = [h for h in ledger["hosts"] if h.get("state") != "terminated_verified"]
        if unresolved:
            raise HostSafetyError("an unresolved host or launch intent exists; no replacement is permitted")
        if inventory:
            raise HostSafetyError("provider inventory is not empty; singleton launch refused")
        used_hours, used_usd = _exposure(ledger, _now())
        remaining_hours = MAX_HOURS - used_hours
        remaining_usd_hours = (MAX_USD - used_usd) * 100 / cents
        ttl = min(float(requested_hours), remaining_hours, remaining_usd_hours)
        if ttl < lambda_lab.TTL_MIN_HOURS:
            raise HostSafetyError("insufficient retained ceiling remains for a safe host")
        deadline = _now() + dt.timedelta(hours=ttl)
        name = f"{HOST_PREFIX}-{secrets.token_hex(4)}-until-{deadline.strftime('%Y%m%dt%H%M')}z"
        host = {
            "name": name, "state": "launch_intent", "instance_ids": [],
            "instance_type": instance_type, "region": region,
            "price_cents_per_hour": cents, "reserved_hours": ttl,
            "intent_persisted_at": _now().isoformat(),
            "launch_started_at": _now().isoformat(),
            "deadline_utc": deadline.isoformat(),
            "execution_manifest_sha256": verified["manifest_sha256"],
        }
        ledger["hosts"].append(host)
        _atomic_json(path, ledger)  # MUST precede the sole, non-retried paid POST.

        try:
            remote_key_name = lambda_lab.ensure_ssh_key(key_name)
            payload = {
                "region_name": region, "instance_type_name": instance_type,
                "ssh_key_names": [remote_key_name], "name": name,
                "user_data": lambda_lab.build_user_data(lambda_lab._api_key(), name, deadline),
                "tags": [
                    {"key": "expires-at-utc", "value": deadline.isoformat(timespec="minutes")},
                    {"key": "purpose", "value": "chess-native-ceiling-candidate"},
                    {"key": "owner", "value": "chess-trainer"},
                ],
            }
            response = lambda_lab._api(
                "POST", "/instance-operations/launch", payload, retries=0
            )
        except BaseException:
            host["state"] = "launch_ambiguous"
            host["launch_error_at"] = _now().isoformat()
            _atomic_json(path, ledger)
            raise
        ids = (response.get("data") or {}).get("instance_ids") or []
        if len(ids) > 1:
            host["state"] = "launch_ambiguous"
            host["instance_ids"] = list(ids)
            _atomic_json(path, ledger)
            raise HostSafetyError("launch response named multiple instances; liability retained")
        host["instance_ids"] = list(ids)
        host["state"] = "active" if len(ids) == 1 else "launch_ambiguous"
        host["launch_acknowledged_at"] = _now().isoformat()
        _atomic_json(path, ledger)
        return json.loads(json.dumps(host))


def terminate_and_verify(
    ledger_path: str | os.PathLike[str] = DEFAULT_LEDGER,
    *,
    poll_interval_seconds: float = 20,
    sleep: Callable[[float], None] = time.sleep,
    monotonic: Callable[[], float] = time.monotonic,
) -> dict[str, Any]:
    """Independent controller: terminate once, then poll for confirmed absence."""
    adopted = reconcile_host(ledger_path)
    host = adopted.get("host")
    if host is None:
        return host_state(ledger_path)
    ids = host.get("instance_ids") or []
    if len(ids) != 1:
        raise HostSafetyError("cannot terminate: launch identity is unresolved; inspect provider inventory")
    host_id = ids[0]
    with _locked_ledger(ledger_path) as (path, ledger):
        current = next(h for h in ledger["hosts"] if h["name"] == host["name"])
        current["state"] = "termination_requested"
        current["termination_requested_at"] = _now().isoformat()
        _atomic_json(path, ledger)
    lambda_lab._api("POST", "/instance-operations/terminate", {"instance_ids": [host_id]})

    deadline_utc = dt.datetime.fromisoformat(host["deadline_utc"])
    seconds_to_host_deadline = max(0.0, (deadline_utc - _now()).total_seconds())
    poll_budget = min(MAX_TERMINATION_POLL_HOURS * 3600, seconds_to_host_deadline)
    stop = monotonic() + poll_budget
    while True:
        instances = lambda_lab.list_instances()
        if not _matching_inventory(instances, host):
            ended = _now()
            started = dt.datetime.fromisoformat(host["intent_persisted_at"])
            # Round up to a minute and never charge less than the lab minimum.
            charged = max(lambda_lab.TTL_MIN_HOURS,
                          math.ceil((ended - started).total_seconds() / 60) / 60)
            charged = min(float(host["reserved_hours"]), charged)
            with _locked_ledger(ledger_path) as (path, ledger):
                current = next(h for h in ledger["hosts"] if h["name"] == host["name"])
                current["state"] = "terminated_verified"
                current["terminated_verified_at"] = ended.isoformat()
                current["charged_hours"] = charged
                _atomic_json(path, ledger)
            return host_state(ledger_path)
        if monotonic() >= stop:
            raise HostSafetyError("termination remains unresolved after independent absence polling")
        sleep(min(poll_interval_seconds, max(0.0, stop - monotonic())))


def build_upload_manifest() -> dict[str, Any]:
    """Exact small project payload for the parent SSH uploader (never weights)."""
    relative = sorted(REQUIRED_PROJECT_PINS | {
        "docs/research/chess_native_reference/ceiling/execution_authorization.json",
    })
    return {"root": str(ROOT), "files": [
        {"path": item, "sha256": _sha256(_repo_file(item))} for item in relative
    ]}


def remote_weights_command(remote_project_root: str) -> str:
    """Shell command making the host download/verify the pinned public 270M archive."""
    root = shlex.quote(remote_project_root)
    # Uses the reviewed assets module on the remote host; no 2GB SCP and no key.
    return (
        f"cd {root} && PYTHONPATH=. python -c "
        + shlex.quote(
            "from chess_trainer.chess_native_reference_assets import acquire_checkpoint;"
            "print(acquire_checkpoint('270M'))"
        )
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Native-ceiling paid-host safety controller")
    sub = parser.add_subparsers(dest="command", required=True)
    inv = sub.add_parser("inventory", help="GET-only current A10 price/capacity and instance count")
    inv.set_defaults(command_fn=lambda a: live_a10_inventory())
    state = sub.add_parser("state", help="local retained-liability ledger")
    state.add_argument("--ledger", default=str(DEFAULT_LEDGER))
    state.set_defaults(command_fn=lambda a: host_state(a.ledger))
    provision = sub.add_parser("provision", help="one authorized, manifest-bound launch")
    provision.add_argument("--type", required=True)
    provision.add_argument("--region", required=True)
    provision.add_argument("--hours", type=float, default=MAX_HOURS)
    provision.add_argument("--execution-manifest", required=True)
    provision.add_argument("--ledger", default=str(DEFAULT_LEDGER))
    provision.add_argument("--authorized", action="store_true")
    provision.set_defaults(command_fn=lambda a: provision_authorized(
        a.type, a.region, a.execution_manifest, authorized=a.authorized,
        requested_hours=a.hours, ledger_path=a.ledger))
    terminate = sub.add_parser("terminate", help="terminate ledger host and prove absence")
    terminate.add_argument("--ledger", default=str(DEFAULT_LEDGER))
    terminate.set_defaults(command_fn=lambda a: terminate_and_verify(a.ledger))
    args = parser.parse_args(argv)
    result = args.command_fn(args)
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())