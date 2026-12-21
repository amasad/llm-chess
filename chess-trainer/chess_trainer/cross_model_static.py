"""Fail-closed static (700 representative + 98 challenge) cross-model runner.

Importing this module is offline.  The deliberately small transport seam is
also what makes its paid-resource lifecycle testable without credentials.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import multiprocessing
import os
import threading
import time
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

from chess_trainer.cross_model_smoke import (
    FULLWEIGHT_MODEL, INCUMBENT, ModelIdentity, SmokeBlocked, WorkspaceTransport,
    _canonical, _digest, _read_json, _atomic_json, CreationWatchdog,
    DeploymentWatchdog, _watchdog_delete, _reap_diagnostic_name_from_environment,
    _delete_transport_and_verify,
)

CAP_USD = 15.0
PRIOR_SMOKE_USD = 1.0
MAX_ENDPOINT_USD = 10.0
TINKER_REMAINING_USD = 4.0
TINKER_RESERVED_USD = 2.0
FW_H100_USD_PER_HOUR = 8.0
NEW_REQUEST_CUTOFF_SECONDS = 45 * 60.0
HARD_DELETE_SECONDS = 55 * 60.0
MAX_BILLED_ENDPOINT_SECONDS = 60 * 60.0
REPRESENTATIVE_COUNT, CHALLENGE_COUNT = 700, 98
PACK_SHA256 = "c577e1b8053699280aef75b5a4f738cbdbfda290913ca8415af7848eb53287b8"
CHALLENGE_SHA256 = "2140429ef4cce98c00b12be52cfe13a704b5b0f0400c669c1f68b85e1a90fbb1"
ROOT = Path(__file__).resolve().parents[1]
DEFAULT_PACK = ROOT / "docs/research/cross_model_correction_pack.json"
DEFAULT_CHALLENGE = ROOT / "docs/research/live_conversion_pack.json"
DEFAULT_APPROVAL = ROOT / "docs/research/cross_model_correction_static_approval.json"
DEFAULT_SEAL = ROOT / "docs/research/cross_model_correction_seal.json"


def _hash_text(value: str) -> str:
    return hashlib.sha256(value.encode()).hexdigest()


def _seal_path(name: str) -> Path:
    return ROOT / (name.removeprefix("chess-trainer/"))


def current_evidence_seal(path: Path = DEFAULT_SEAL) -> dict[str, Any]:
    """Check bytes named by the evidence seal; do not trust a dated assertion."""
    seal = _read_json(path)
    if seal.get("schema") != "cross-model-correction-seal/1":
        raise SmokeBlocked("wrong cross-model evidence seal schema")
    if seal.get("state") != "APPROVED_15_USD_STATIC_ONLY":
        raise SmokeBlocked("evidence seal is not the approved static-stage seal")
    files = seal.get("files")
    if not isinstance(files, dict) or not files:
        raise SmokeBlocked("evidence seal has no file identities")
    for name, expected in files.items():
        candidate = _seal_path(name)
        if not isinstance(expected, str) or len(expected) != 64 or not candidate.is_file():
            raise SmokeBlocked(f"sealed identity missing: {name}")
        if _digest(candidate) != expected:
            raise SmokeBlocked(f"sealed identity changed: {name}")
    return seal


def verify_arm(approval_path: Path, seal_path: Path, runner_path: Path,
               arm_path: Path, arm_sha256: str) -> dict[str, Any]:
    """Verify a static-only one-use arm binds every paid identity exactly."""
    if len(arm_sha256) != 64 or _digest(arm_path) != arm_sha256:
        raise SmokeBlocked("arm JSON SHA-256 does not match --arm-sha256")
    approval, arm = _read_json(approval_path), _read_json(arm_path)
    if approval.get("schema") != "cross-model-correction-static-approval/1":
        raise SmokeBlocked("wrong static approval schema")
    if (approval.get("approved_usd") != CAP_USD
            or approval.get("representative_positions") != REPRESENTATIVE_COUNT
            or approval.get("failure_challenge_positions") != CHALLENGE_COUNT
            or approval.get("total_positions") != REPRESENTATIVE_COUNT + CHALLENGE_COUNT):
        raise SmokeBlocked("approval is not the exact $15/798 static approval")
    required = {
        "approval_sha256": _digest(approval_path), "seal_sha256": _digest(seal_path),
        "runner_sha256": _digest(runner_path), "pack_sha256": PACK_SHA256,
        "challenge_sha256": CHALLENGE_SHA256, "incumbent_model_id": INCUMBENT,
        "fullweight_model_id": FULLWEIGHT_MODEL,
    }
    if arm.get("schema") != "cross-model-correction-static-arm/1" or arm.get("one_use") is not True:
        raise SmokeBlocked("static arm schema or one-use promise is invalid")
    if any(arm.get(key) != value for key, value in required.items()):
        raise SmokeBlocked("static arm does not bind the exact approved evidence")
    run_id = arm.get("run_id")
    if not isinstance(run_id, str) or not run_id.replace("-", "").isalnum():
        raise SmokeBlocked("static arm requires an opaque run_id")
    return arm


def consume_arm_once(arm_sha256: str, run_id: str, *, allow_resume: bool = False) -> Path:
    """The arm is consumed at a fixed experiment-owned location before POST."""
    if len(arm_sha256) != 64:
        raise SmokeBlocked("invalid arm hash")
    path = ROOT / "artifacts/cross_model_static/consumed" / f"{arm_sha256}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    except FileExistsError as exc:
        if allow_resume:
            prior = _read_json(path)
            if prior.get("arm_sha256") == arm_sha256 and prior.get("run_id") == run_id:
                return path
        raise SmokeBlocked("static approval arm was already consumed") from exc
    with os.fdopen(fd, "wb") as handle:
        handle.write(_canonical({"schema": "cross-model-correction-static-arm-consumption/1",
                                 "run_id": run_id, "arm_sha256": arm_sha256,
                                 "consumed_before_provider_create": True}))
        handle.flush(); os.fsync(handle.fileno())
    return path


def load_static_positions(pack_path: Path = DEFAULT_PACK,
                          challenge_path: Path = DEFAULT_CHALLENGE) -> list[dict[str, Any]]:
    """Reconstruct all frozen states, preserving representative and challenge IDs."""
    import chess
    from chess_trainer import chess_core
    if _digest(pack_path) != PACK_SHA256 or _digest(challenge_path) != CHALLENGE_SHA256:
        raise SmokeBlocked("frozen representative pack or challenge hash changed")
    pack, challenge = _read_json(pack_path), _read_json(challenge_path)
    representative, failures = pack.get("positions"), challenge.get("positions")
    if pack.get("schema") != "cross-model-correction-pack/1" or not isinstance(representative, list):
        raise SmokeBlocked("invalid frozen representative pack")
    if not isinstance(failures, list) or len(representative) != REPRESENTATIVE_COUNT or len(failures) != CHALLENGE_COUNT:
        raise SmokeBlocked("static population must be exactly 700 representative + 98 challenge")
    result: list[dict[str, Any]] = []
    for population, rows in (("representative", representative), ("challenge", failures)):
        for row in rows:
            sample_id = row.get("sample_id") if population == "representative" else row.get("id")
            history = row.get("history_uci")
            if not isinstance(sample_id, str) or not isinstance(history, list) or not all(isinstance(x, str) for x in history):
                raise SmokeBlocked("frozen state lacks stable ID or complete UCI history")
            board = chess.Board(row.get("root_fen", chess.STARTING_FEN))
            try:
                for move in history: board.push_uci(move)
            except ValueError as exc:
                raise SmokeBlocked("frozen history contains an illegal move") from exc
            if board.fen() != row.get("fen"):
                raise SmokeBlocked("frozen history does not reconstruct its FEN")
            actions = chess_core.legal_moves_sorted(board)
            if not actions:
                raise SmokeBlocked("terminal state is not scoreable")
            result.append({"sample_id": sample_id, "population": population,
                           "split": row.get("split") if population == "representative" else None,
                           "source": row.get("source_archive") if population == "representative" else "live_conversion_pack",
                           "source_game_fingerprint": row.get("source_game_fingerprint"),
                           "game_cluster_id": row.get("game_cluster_id"),
                           "fen": board.fen(), "history": history, "board": board,
                           "prompt": chess_core.render_prompt(board, cot=False, perception=False),
                           "legal_actions": actions,
                           "guards": {"policy": "terse/teacher-forced/full-legal/sorted",
                                      "perception": False}})
    return result


@dataclass
class StaticConfig:
    incumbent: ModelIdentity
    fullweight: ModelIdentity
    output_dir: Path
    seal_sha256: str
    tinker_projected_usd: float = TINKER_RESERVED_USD
    lease_seconds: float = 120.0
    retries: int = 1
    resume_run_id: str | None = None
    resume_after_teardown: bool = False


class StaticDeploymentWatchdog(DeploymentWatchdog):
    """Same proof-only disarm contract as smoke, with this stage's 75-min cap."""
    def start(self) -> None:
        self.hard_expires_at = time.time() + HARD_DELETE_SECONDS
        self.renew()
        target = self._delete_target()
        self.process = multiprocessing.Process(
            target=_watchdog_delete, args=(target, self.deployment_id, str(self.lease_file), self.poll_seconds),
            daemon=False,
        )
        self.process.start()


class StaticCreationWatchdog(CreationWatchdog):
    """Arm before POST, retaining discovery reaping through the static hard cap."""
    def __init__(self, display_name: str, before_names: list[str], lease_file: Path,
                 lease_seconds: float):
        super().__init__(display_name, before_names, lease_file, lease_seconds)
        self.hard_expires_at = time.time() + HARD_DELETE_SECONDS

    def start(self) -> None:
        self.renew()
        self.process = multiprocessing.Process(
            target=_reap_diagnostic_name_from_environment,
            args=(self.display_name, self.before_names, str(self.lease_file), 2.0),
            daemon=False,
        )
        self.process.start()


class CrossModelStatic:
    """Candidate-first runner.  It deletes and proves terminal before Tinker."""
    def __init__(self, transport: Any, config: StaticConfig, clock: Callable[[], float] = time.time):
        config.incumbent.validate(); config.fullweight.validate()
        if config.incumbent.model_id == config.fullweight.model_id:
            raise SmokeBlocked("model identities must differ")
        if not math.isfinite(config.tinker_projected_usd) or config.tinker_projected_usd < 0 or config.tinker_projected_usd > TINKER_REMAINING_USD:
            raise SmokeBlocked("projected Tinker spend must leave $4 under the $15 cap")
        self.transport, self.config, self.clock = transport, config, clock
        self.run_id = config.resume_run_id or uuid.uuid4().hex
        self.root = config.output_dir / "cross_model_static" / self.run_id
        self.deployment_id: str | None = None
        self.teardown_verified = False
        self.teardown_proof = None
        self.started: float | None = None
        self.watchdog: StaticDeploymentWatchdog | None = None
        self.creation_watchdog: StaticCreationWatchdog | None = None
        self.stop = threading.Event()
        self.heartbeat_thread: threading.Thread | None = None
        self.tinker_reserved_usd = 0.0

    def _record_path(self, model: ModelIdentity, position: Mapping[str, Any]) -> Path:
        return self.root / "vectors" / model.name / f"{position['sample_id']}.json"

    def _compatible(self, value: Mapping[str, Any], model: ModelIdentity, p: Mapping[str, Any]) -> bool:
        actions = p["legal_actions"]
        return (value.get("sample_id") == p["sample_id"] and value.get("model_id") == model.model_id
                and value.get("model_identity_sha256") == model.identity_sha256
                and value.get("seal_sha256") == self.config.seal_sha256
                and value.get("prompt_sha256") == _hash_text(p["prompt"])
                and value.get("legal_actions_sha256") == hashlib.sha256(_canonical(actions)).hexdigest()
                and value.get("candidates") == actions)

    def _prior_smoke(self, model: ModelIdentity, p: Mapping[str, Any]) -> dict[str, Any] | None:
        # Never map by index: old smoke records without sample_id are deliberately unusable.
        base = self.config.output_dir / "cross_model_smoke"
        if not base.is_dir(): return None
        for candidate in base.glob(f"*/states/{model.name}/*.json"):
            try: value = _read_json(candidate)
            except Exception: continue
            if self._compatible(value, model, p): return dict(value)
        return None

    def _delete_and_verify(self) -> None:
        if not self.deployment_id: return
        deployed = self.deployment_id
        self.teardown_proof = _delete_transport_and_verify(self.transport, deployed)
        self.deployment_id = None
        self.teardown_verified = True

    def _finish_watchdogs(self) -> None:
        if self.teardown_proof is not None:
            if self.watchdog:
                self.watchdog.finish(self.teardown_proof)
            if self.creation_watchdog:
                self.creation_watchdog.finish(self.teardown_proof)

    def _heartbeat(self) -> None:
        while not self.stop.wait(max(1.0, self.config.lease_seconds / 4)):
            if self.watchdog: self.watchdog.renew()
            if self.creation_watchdog: self.creation_watchdog.renew()

    def _start_heartbeat(self) -> None:
        if self.heartbeat_thread is None:
            self.heartbeat_thread = threading.Thread(target=self._heartbeat, daemon=True)
            self.heartbeat_thread.start()

    def _stop_heartbeat(self) -> None:
        self.stop.set()
        if self.heartbeat_thread: self.heartbeat_thread.join(timeout=2)

    def _teardown_receipt(self) -> Path:
        return self.root / "teardown.json"

    def _candidate_complete_after_teardown(
        self, positions: Sequence[Mapping[str, Any]],
    ) -> bool:
        receipt_path = self._teardown_receipt()
        if not receipt_path.is_file():
            return False
        receipt = _read_json(receipt_path)
        if (receipt.get("provider_terminal_state") != "DELETED"
                or receipt.get("teardown_verified") is not True):
            return False
        return all(
            self._record_path(self.config.fullweight, p).is_file()
            and self._compatible(
                _read_json(self._record_path(self.config.fullweight, p)),
                self.config.fullweight, p,
            )
            for p in positions
        )

    def _wait_ready(self) -> None:
        assert self.deployment_id is not None
        deadline = self.clock() + 1800
        expected_name = f"diagnostic-cross-model-static-{self.run_id}"
        while self.clock() < deadline:
            current = self.transport.get(self.deployment_id)
            if current.get("baseModel") not in (None, "", self.config.fullweight.model_id):
                raise SmokeBlocked("created deployment serves the wrong model")
            if current.get("displayName") not in (None, "", expected_name):
                raise SmokeBlocked("created deployment lost diagnostic ownership name")
            state = current.get("state")
            if state == "READY":
                return
            if state in ("FAILED", "DELETED", "DELETING"):
                raise SmokeBlocked(f"diagnostic deployment entered {state}")
            if self.clock() - self.started >= NEW_REQUEST_CUTOFF_SECONDS:
                raise SmokeBlocked("BLOCKED_COST: endpoint was not ready before 60-minute cutoff")
            time.sleep(10)
        raise SmokeBlocked("diagnostic deployment was not READY within 30 minutes")

    def _score(self, model: ModelIdentity, p: Mapping[str, Any], deployment: bool) -> dict[str, Any]:
        own = self._record_path(model, p)
        if own.exists():
            prior = _read_json(own)
            if self._compatible(prior, model, p):
                if self.watchdog: self.watchdog.renew()
                return prior
            raise SmokeBlocked("experiment-owned vector identity mismatch")
        smoke = self._prior_smoke(model, p)
        if smoke is not None:
            _atomic_json(own, smoke)
            if self.watchdog: self.watchdog.renew()
            return smoke
        guards = dict(p["guards"])
        if deployment: guards["deployment_id"] = self.deployment_id
        if not deployment and hasattr(self.transport, "project_tinker_request_usd"):
            request_reserve = float(self.transport.project_tinker_request_usd(
                prompt=p["prompt"], legal_actions=list(p["legal_actions"])
            )) * (self.config.retries + 1)
            if self.tinker_reserved_usd + request_reserve > TINKER_REMAINING_USD:
                raise SmokeBlocked("BLOCKED_COST: next Tinker request exceeds reserved cap")
            self.tinker_reserved_usd += request_reserve
        error = None
        for _ in range(self.config.retries + 1):
            try:
                value = self.transport.score(model_id=model.model_id, prompt=p["prompt"],
                    legal_actions=list(p["legal_actions"]), history=p["history"], guards=guards, board=p["board"])
                error = None; break
            except Exception as exc: error = exc
        if error is not None: raise SmokeBlocked(f"scoring failed after bounded retries: {error}") from error
        scores, actions = value.get("scores"), p["legal_actions"]
        if value.get("candidates") != actions or not isinstance(scores, list) or len(scores) != len(actions) or not all(isinstance(x, (int, float)) and math.isfinite(x) for x in scores):
            raise SmokeBlocked("scorer did not return a full finite sorted legal vector")
        record = {"namespace": "diagnostic.cross_model_static", "run_id": self.run_id,
                  "sample_id": p["sample_id"], "population": p["population"], "split": p["split"], "source": p["source"],
                  "seal_sha256": self.config.seal_sha256, "model_id": model.model_id,
                  "model_identity_sha256": model.identity_sha256, "fen": p["fen"], "history": p["history"],
                  "prompt": p["prompt"], "prompt_sha256": _hash_text(p["prompt"]),
                  "legal_actions": actions, "legal_actions_sha256": hashlib.sha256(_canonical(actions)).hexdigest(),
                  "guards": guards, "candidates": value["candidates"], "scores": scores,
                  "provenance": value.get("provenance"), "timing": value.get("timing"),
                  "token_usage": value.get("token_usage"), "checkpoint": model.model_id,
                  "deployment_id": self.deployment_id if deployment else None}
        _atomic_json(own, record)
        if self.watchdog: self.watchdog.renew()
        return record

    def run(self, positions: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
        if len(positions) != REPRESENTATIVE_COUNT + CHALLENGE_COUNT:
            raise SmokeBlocked("runner requires exactly 798 frozen positions")
        self.started = self.clock()
        name = f"diagnostic-cross-model-static-{self.run_id}"
        try:
            results = []
            resumed = self._candidate_complete_after_teardown(positions)
            if self.config.resume_after_teardown and not resumed:
                raise SmokeBlocked(
                    "resume cannot create a second endpoint; candidate completion "
                    "and terminal teardown proof are required"
                )
            if resumed:
                self.teardown_verified = True
                for p in positions:
                    results.append({
                        "sample_id": p["sample_id"],
                        "fullweight": _read_json(
                            self._record_path(self.config.fullweight, p)
                        ),
                    })
                elapsed = float(_read_json(self._teardown_receipt()).get("endpoint_seconds", 0))
            else:
                before = [x.get("name") for x in self.transport.list() if x.get("name")]
                self.creation_watchdog = StaticCreationWatchdog(name, before, self.root / "creation-lease.json", self.config.lease_seconds)
                self.creation_watchdog.start(); self._start_heartbeat()
                created = self.transport.create(model_id=self.config.fullweight.model_id, gpu_type="H100",
                    replicas=1, price_usd_per_hour=FW_H100_USD_PER_HOUR, name=name)
                self.deployment_id = created.get("id")
                self.creation_watchdog.deployment_id = self.deployment_id
                if not isinstance(self.deployment_id, str) or created.get("model_id") != self.config.fullweight.model_id or created.get("gpu_type") != "H100" or created.get("replicas") != 1:
                    raise SmokeBlocked("provider did not create exactly one owned H100")
                self.watchdog = StaticDeploymentWatchdog(self.transport, self.deployment_id, self.root / "lease.json", self.config.lease_seconds)
                self.watchdog.start()
                self._wait_ready()
                for p in positions:
                    if self.clock() - self.started >= NEW_REQUEST_CUTOFF_SECONDS:
                        raise SmokeBlocked("BLOCKED_COST: no new Fireworks call after 45 minutes")
                    results.append({"sample_id": p["sample_id"], "fullweight": self._score(self.config.fullweight, p, True)})
                deployed = self.deployment_id
                self._delete_and_verify()
                elapsed = self.clock() - self.started
                if elapsed > MAX_BILLED_ENDPOINT_SECONDS:
                    raise SmokeBlocked("BLOCKED_COST: endpoint exceeded one-hour billed limit")
                _atomic_json(self._teardown_receipt(), {
                    "schema": "cross-model-correction-static-teardown/1",
                    "deployment": deployed, "provider_terminal_state": "DELETED",
                    "teardown_verified": True, "endpoint_seconds": elapsed,
                    "billing_stopped": True,
                })
                self._stop_heartbeat()
                self._finish_watchdogs()
            for result, p in zip(results, positions):
                result["incumbent"] = self._score(self.config.incumbent, p, False)
            tinker_actual = float(self.transport.metered_usd())
            if tinker_actual > TINKER_REMAINING_USD:
                raise SmokeBlocked("BLOCKED_COST: exact Tinker tokens exceeded its $4 allocation")
            actual = elapsed * FW_H100_USD_PER_HOUR / 3600 + tinker_actual + PRIOR_SMOKE_USD
            if actual > CAP_USD: raise SmokeBlocked("BLOCKED_COST: actual static spend exceeds $15")
            output = {"namespace": "diagnostic.cross_model_static", "run_id": self.run_id, "results": results,
                    "endpoint_seconds": elapsed, "projected_tinker_usd": self.config.tinker_projected_usd,
                    "actual_accounted_usd": actual, "teardown_verified": True}
            _atomic_json(self.root / "result.json", output)
            _atomic_json(self.root / "status.json", {
                "namespace": "diagnostic.cross_model_static", "run_id": self.run_id,
                "state": "COMPLETE_TEARDOWN_VERIFIED", "positions": len(results),
                "actual_accounted_usd": actual, "games_authorized": False,
            })
            return output
        finally:
            try:
                if self.deployment_id:
                    self._delete_and_verify()
            finally:
                # A failed teardown must stop lease renewal too: let the
                # independent reapers take over instead of postponing them.
                self._stop_heartbeat()
                self._finish_watchdogs()


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--execute", action="store_true"); parser.add_argument("--approved-usd", type=float)
    parser.add_argument("--approval-json", type=Path, default=DEFAULT_APPROVAL); parser.add_argument("--seal-json", type=Path, default=DEFAULT_SEAL)
    parser.add_argument("--seal-sha256"); parser.add_argument("--arm-json", type=Path); parser.add_argument("--arm-sha256")
    parser.add_argument("--pack-json", type=Path, default=DEFAULT_PACK); parser.add_argument("--challenge-json", type=Path, default=DEFAULT_CHALLENGE)
    parser.add_argument("--resume-after-teardown", action="store_true")
    args = parser.parse_args(argv)
    if not args.execute:
        print(json.dumps({"mode": "dry-run", "provider_calls": 0, "cap_usd": CAP_USD})); return 0
    if args.approved_usd != CAP_USD:
        raise SystemExit("paid execution requires --execute --approved-usd 15")
    if not args.seal_sha256 or _digest(args.seal_json) != args.seal_sha256:
        raise SystemExit("paid execution requires exact current --seal-sha256")
    current_evidence_seal(args.seal_json)
    if not args.arm_json or not args.arm_sha256: raise SystemExit("paid execution requires one-use static arm")
    arm = verify_arm(args.approval_json, args.seal_json, Path(__file__), args.arm_json, args.arm_sha256)
    consume_arm_once(
        args.arm_sha256, arm["run_id"],
        allow_resume=args.resume_after_teardown,
    )
    positions = load_static_positions(args.pack_json, args.challenge_json)
    config = StaticConfig(ModelIdentity("incumbent", INCUMBENT, _hash_text(INCUMBENT)),
        ModelIdentity("fullweight", FULLWEIGHT_MODEL, _hash_text(FULLWEIGHT_MODEL)),
        ROOT / "artifacts", args.seal_sha256, TINKER_RESERVED_USD,
        resume_run_id=arm["run_id"],
        resume_after_teardown=args.resume_after_teardown)
    CrossModelStatic(WorkspaceTransport(INCUMBENT, FULLWEIGHT_MODEL), config).run(positions)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())