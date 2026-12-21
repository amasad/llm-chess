"""Fail-closed, metered readiness smoke for the cross-model diagnostic.

This module deliberately has no provider imports and makes no network request on
import.  A caller supplies a small transport adapter only after the CLI's
separate approval gates have been satisfied.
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
from functools import partial
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

CAP_USD = 10.0
MAX_POSITIONS = 10
FW_H100_USD_PER_HOUR = 8.0
TEARDOWN_RESERVE_USD = 0.10
# The watchdog begins deletion at 50 minutes. Even if terminal propagation
# consumes another 15 minutes, H100 time is ~$8.67 at the approved $8/hour,
# leaving >$1 for Tinker and retry/accounting uncertainty under the $10 cap.
MAX_ENDPOINT_SECONDS = 3000.0
NEW_REQUEST_CUTOFF_SECONDS = 2400.0
INCUMBENT = (
    "tinker://sample-6e8185402d17:train:0/"
    "sampler_weights/chess-sft-sampler-e73ece06"
)
FULLWEIGHT_MODEL = (
    "accounts/example-account/models/sample-3e5739e8739f"
)
PACK_SHA256 = "c577e1b8053699280aef75b5a4f738cbdbfda290913ca8415af7848eb53287b8"
ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SEAL = ROOT / "docs/research/cross_model_correction_seal.json"
DEFAULT_APPROVAL = ROOT / "docs/research/cross_model_correction_smoke_approval.json"


class SmokeBlocked(RuntimeError):
    """A safety precondition failed; no further paid work may be admitted."""


def _digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _canonical(value: Any) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def _read_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text())
    if not isinstance(value, dict):
        raise SmokeBlocked(f"{path} must contain an object")
    return value


def _seal_path(name: str) -> Path:
    """Resolve seals made both from workspace root and project root."""
    path = ROOT.parent / name
    if path.exists():
        return path
    prefix = "chess-trainer/"
    return ROOT / (name[len(prefix):] if name.startswith(prefix) else name)


def current_seal(seal_path: Path = DEFAULT_SEAL) -> dict[str, Any]:
    """Verify every file named by the seal, not merely its self-declared date."""
    seal = _read_json(seal_path)
    if seal.get("schema") != "cross-model-correction-seal/1":
        raise SmokeBlocked("wrong cross-model seal schema")
    if seal.get("state") != "APPROVED_10_USD_SMOKE_ONLY":
        raise SmokeBlocked("cross-model seal is not the current approved smoke seal")
    files = seal.get("files")
    if not isinstance(files, dict) or not files:
        raise SmokeBlocked("seal has no identity hashes")
    for name, expected in files.items():
        path = _seal_path(name)
        if not isinstance(expected, str) or len(expected) != 64 or not path.is_file():
            raise SmokeBlocked(f"sealed identity missing: {name}")
        if _digest(path) != expected:
            raise SmokeBlocked(f"sealed identity changed: {name}")
    return seal


def verify_arm(
    approval_path: Path, seal_path: Path, runner_path: Path,
    arm_path: Path, arm_sha256: str,
) -> dict[str, Any]:
    """Require an independently created exact arm object and its supplied hash."""
    if len(arm_sha256) != 64 or _digest(arm_path) != arm_sha256:
        raise SmokeBlocked("arm JSON SHA-256 does not match --arm-sha256")
    approval = _read_json(approval_path)
    arm = _read_json(arm_path)
    if approval.get("schema") != "cross-model-correction-smoke-approval/1":
        raise SmokeBlocked("wrong approval schema")
    if approval.get("approved_usd") != CAP_USD or approval.get("maximum_representative_discovery_positions") != MAX_POSITIONS:
        raise SmokeBlocked("approval is not the exact $10/10-position approval")
    if arm.get("schema") != "cross-model-correction-smoke-arm/1":
        raise SmokeBlocked("arm schema must be cross-model-correction-smoke-arm/1")
    if arm.get("approval_sha256") != _digest(approval_path):
        raise SmokeBlocked("arm does not bind this exact approval JSON")
    if arm.get("seal_sha256") != _digest(seal_path):
        raise SmokeBlocked("arm does not bind the current evidence seal")
    if arm.get("runner_sha256") != _digest(runner_path):
        raise SmokeBlocked("arm does not bind the reviewed smoke runner")
    if arm.get("approved_usd") != CAP_USD or arm.get("max_positions") != MAX_POSITIONS:
        raise SmokeBlocked("arm is not limited to the approved smoke")
    run_id = arm.get("run_id")
    if not isinstance(run_id, str) or not run_id.replace("-", "").isalnum():
        raise SmokeBlocked("arm requires one opaque diagnostic run_id")
    return arm


def consume_arm_once(arm_sha256: str, output_dir: Path, run_id: str) -> Path:
    """Durably refuse a second paid create under the same approval arm."""
    consumed = output_dir / "cross_model_smoke" / "consumed" / f"{arm_sha256}.json"
    consumed.parent.mkdir(parents=True, exist_ok=True)
    payload = _canonical({
        "schema": "cross-model-correction-smoke-arm-consumption/1",
        "arm_sha256": arm_sha256, "run_id": run_id,
        "consumed_before_provider_create": True,
    })
    try:
        fd = os.open(consumed, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    except FileExistsError as exc:
        raise SmokeBlocked("approval arm was already consumed; paid retry is not authorized") from exc
    with os.fdopen(fd, "wb") as handle:
        handle.write(payload)
        handle.flush()
        os.fsync(handle.fileno())
    return consumed


@dataclass
class AdmissionBudget:
    """Cash admission accounting: every request reserves its worst case first."""
    cap_usd: float = CAP_USD
    spent_usd: float = 0.0
    reserved_usd: float = 0.0
    teardown_reserve_usd: float = TEARDOWN_RESERVE_USD

    def __post_init__(self) -> None:
        if self.cap_usd != CAP_USD:
            raise SmokeBlocked("the paid cap is hard-coded at $10")

    def admit(self, worst_case_usd: float) -> None:
        if not math.isfinite(worst_case_usd) or worst_case_usd <= 0:
            raise SmokeBlocked("a finite positive worst-case request cost is required")
        if self.spent_usd + self.reserved_usd + worst_case_usd + self.teardown_reserve_usd > self.cap_usd:
            raise SmokeBlocked("BLOCKED_COST: request plus in-flight and teardown reserve exceeds $10")
        self.reserved_usd += worst_case_usd

    def settle(self, actual_usd: float, reserved_usd: float) -> None:
        if reserved_usd <= 0 or reserved_usd > self.reserved_usd or not math.isfinite(actual_usd):
            raise SmokeBlocked("invalid budget settlement")
        if actual_usd > reserved_usd:
            raise SmokeBlocked("BLOCKED_COST: provider charge exceeded admitted worst-case reservation")
        self.reserved_usd -= reserved_usd
        self.spent_usd += max(0.0, actual_usd)
        if self.spent_usd + self.reserved_usd + self.teardown_reserve_usd > self.cap_usd:
            raise SmokeBlocked("BLOCKED_COST: metered spend exhausted cap")


@dataclass(frozen=True)
class ModelIdentity:
    name: str
    model_id: str
    identity_sha256: str

    def validate(self) -> None:
        if not self.name or not self.model_id or len(self.identity_sha256) != 64:
            raise SmokeBlocked("model identity must include exact model ID and SHA-256")


@dataclass
class SmokeConfig:
    incumbent: ModelIdentity
    fullweight: ModelIdentity
    output_dir: Path
    seal_sha256: str
    request_worst_case_usd: float
    lease_seconds: float = 120.0
    retries: int = 1
    # Supplying this opaque identifier is the sole way to resume a diagnostic.
    # It cannot point at production status/output paths.
    resume_run_id: str | None = None


def _atomic_json(path: Path, value: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_bytes(_canonical(value))
    os.replace(temp, path)


def _delete_transport_and_verify(transport: Any, deployment_id: str):
    """Never trust a transport's DELETE acknowledgement as teardown proof."""
    from chess_trainer.fireworks_io import verify_deployment_teardown
    transport.delete(deployment_id)
    return verify_deployment_teardown(
        deployment_id, get=transport.get, list_deployments=transport.list,
    )


def _watchdog_delete(delete: Callable, deployment_id: str, lease_file: str,
                     poll_seconds: float) -> None:
    """Independent process: delete if worker disappears or stops renewing lease."""
    from chess_trainer.fireworks_io import DeploymentTeardownProof, require_teardown_proof
    while True:
        try:
            lease = json.loads(Path(lease_file).read_text())
            # ``done`` means the parent has completed its own idempotent
            # DELETE/poll proof; it is explicitly not a deletion signal.
            if lease.get("done"):
                require_teardown_proof(
                    DeploymentTeardownProof(**lease["proof"]), deployment_id,
                )
                return
            if (float(lease["expires_at"]) < time.time()
                    or float(lease["hard_expires_at"]) < time.time()):
                try:
                    require_teardown_proof(delete(deployment_id), deployment_id)
                    return
                except Exception:
                    time.sleep(max(1.0, poll_seconds))
        except Exception:
            try:
                require_teardown_proof(delete(deployment_id), deployment_id)
                return
            except Exception:
                time.sleep(max(1.0, poll_seconds))
        time.sleep(poll_seconds)


class DeploymentWatchdog:
    def __init__(self, transport: Any, deployment_id: str, lease_file: Path,
                 lease_seconds: float, poll_seconds: float = 1.0):
        self.transport, self.deployment_id, self.lease_file = transport, deployment_id, lease_file
        self.lease_seconds, self.poll_seconds = lease_seconds, poll_seconds
        self.process: multiprocessing.Process | None = None
        self.finished = False

    def _delete_target(self) -> Callable:
        from chess_trainer.fireworks_io import teardown_deployment
        if isinstance(self.transport, WorkspaceTransport):
            return teardown_deployment
        return partial(_delete_transport_and_verify, self.transport)

    def start(self) -> None:
        self.hard_expires_at = time.time() + MAX_ENDPOINT_SECONDS
        self.renew()
        # Production watchdog owns only the raw endpoint identifier and obtains
        # credentials afresh in its process; it never inherits a copied SDK
        # client.  Fakes retain their local callable for offline tests.
        target = self._delete_target()
        self.process = multiprocessing.Process(
            target=_watchdog_delete, args=(target, self.deployment_id, str(self.lease_file), self.poll_seconds),
            daemon=False)
        self.process.start()

    def renew(self) -> None:
        if self.finished:
            return
        hard = getattr(self, "hard_expires_at", time.time() + MAX_ENDPOINT_SECONDS)
        _atomic_json(self.lease_file, {
            "expires_at": min(time.time() + self.lease_seconds, hard),
            "hard_expires_at": hard,
            "done": False,
        })

    def finish(self, proof) -> None:
        from chess_trainer.fireworks_io import require_teardown_proof
        require_teardown_proof(proof, self.deployment_id)
        self.finished = True
        _atomic_json(self.lease_file, {
            "expires_at": time.time(), "hard_expires_at": time.time(), "done": True,
            "proof": {"deployment_id": proof.deployment_id, "terminal_state": proof.terminal_state},
        })
        if self.process:
            self.process.join(timeout=max(2.0, self.poll_seconds * 3))


def _reap_diagnostic_name_from_environment(
    display_name: str, before_names: list[str], lease_file: str, poll_seconds: float,
) -> None:
    """Cover ambiguous POST outcomes before a deployment ID reaches the parent."""
    from chess_trainer import fireworks_io as fw
    before = set(before_names)
    empty_since: float | None = None
    while True:
        try:
            lease = _read_json(Path(lease_file))
            if lease.get("done"):
                try:
                    proof = fw.DeploymentTeardownProof(**lease["proof"])
                    fw.require_teardown_proof(proof, lease["deployment_id"])
                    if proof.deployment_id in before:
                        raise ValueError("creation proof belongs to a pre-existing deployment")
                except (KeyError, TypeError, ValueError):
                    # A bare/invalid done marker is not permission to exit,
                    # nor may it postpone reaping forever.
                    lease = {"expires_at": 0, "hard_expires_at": 0}
                else:
                    return
            now = time.time()
            if now < min(float(lease["expires_at"]), float(lease["hard_expires_at"])):
                time.sleep(poll_seconds)
                continue
            owned = [
                row.get("name") for row in fw.list_deployments()
                if row.get("displayName") == display_name and row.get("name") not in before
            ]
            if not owned:
                # A successful empty list is not immediate proof after an
                # ambiguous create; allow delayed control-plane visibility.
                empty_since = empty_since or now
                if now - empty_since >= 1800:
                    return
            else:
                empty_since = None
                for deployment in owned:
                    try:
                        fw.teardown_deployment(deployment)
                    except Exception:
                        pass
        except Exception:
            # Auth/network/list failures never disarm the only reaper capable of
            # discovering a remotely successful POST whose response was lost.
            empty_since = None
        time.sleep(poll_seconds)


class CreationWatchdog:
    """Independent reaper armed before the non-idempotent create request."""

    def __init__(self, display_name: str, before_names: list[str], lease_file: Path,
                 lease_seconds: float):
        self.display_name, self.before_names = display_name, before_names
        self.lease_file, self.lease_seconds = lease_file, lease_seconds
        self.hard_expires_at = time.time() + MAX_ENDPOINT_SECONDS
        self.process: multiprocessing.Process | None = None
        self.deployment_id: str | None = None
        self.finished = False

    def renew(self) -> None:
        if self.finished:
            return
        _atomic_json(self.lease_file, {
            "expires_at": min(time.time() + self.lease_seconds, self.hard_expires_at),
            "hard_expires_at": self.hard_expires_at, "done": False,
        })

    def start(self) -> None:
        self.renew()
        self.process = multiprocessing.Process(
            target=_reap_diagnostic_name_from_environment,
            args=(self.display_name, self.before_names, str(self.lease_file), 2.0),
            daemon=False,
        )
        self.process.start()

    def finish(self, proof) -> None:
        from chess_trainer.fireworks_io import require_teardown_proof
        if not self.deployment_id or self.deployment_id in self.before_names:
            raise ValueError("creation watchdog has no freshly owned deployment")
        require_teardown_proof(proof, self.deployment_id)
        self.finished = True
        _atomic_json(self.lease_file, {
            "expires_at": time.time(), "hard_expires_at": time.time(), "done": True,
            "deployment_id": self.deployment_id,
            "proof": {"deployment_id": proof.deployment_id, "terminal_state": proof.terminal_state},
        })
        if self.process:
            self.process.join(timeout=5)


class WorkspaceTransport:
    """Concrete adapter used only by the explicitly armed CLI.

    It purposely creates a new diagnostic deployment and never calls
    ``ensure_deployment`` (whose warm-deployment reuse is unsafe for a paid
    diagnostic).  Tests inject a fake transport instead.
    """
    def __init__(self, incumbent_model: str, fullweight_model: str):
        self.incumbent_model, self.fullweight_model = incumbent_model, fullweight_model
        self._tinker = None
        self._fw_client = None
        self._token_count = 0
        self.display_name: str | None = None

    def list(self) -> list[dict[str, Any]]:
        from chess_trainer import fireworks_io as fw
        return fw.list_deployments()

    def create(self, *, model_id: str, gpu_type: str, replicas: int, price_usd_per_hour: float,
               name: str) -> dict[str, Any]:
        if model_id != self.fullweight_model or gpu_type != "H100" or replicas != 1 or price_usd_per_hour != 8:
            raise SmokeBlocked("refusing a non-exact Fireworks H100 diagnostic create")
        from chess_trainer import fireworks_io as fw
        account = fw.get_account()
        self.display_name = name
        before = {row.get("name") for row in self.list()}
        deployment = None
        try:
            response = fw._post(f"/v1/{account}/deployments", {
                "baseModel": model_id, "displayName": name, "minReplicaCount": 1,
                "maxReplicaCount": 1, "acceleratorType": "NVIDIA_H100_80GB",
                "acceleratorCount": 1, "precision": "BF16"})
            deployment = response.get("name")
            if not deployment or deployment in before:
                raise SmokeBlocked("provider did not return a fresh diagnostic deployment")
            return {"id": deployment, "model_id": model_id, "gpu_type": "H100",
                    "replicas": 1, "display_name": name}
        except BaseException:
            # A POST may succeed remotely and fail locally. Discover only this
            # unique diagnostic display name and delete it, never a warm/foreign
            # deployment.
            candidates = []
            try:
                candidates = [
                    row.get("name") for row in self.list()
                    if row.get("displayName") == name and row.get("name") not in before
                ]
            except Exception:
                pass
            for owned in {deployment, *candidates} - {None}:
                try:
                    self.delete(owned)
                except Exception:
                    pass
            raise

    def get(self, deployment_id: str) -> dict[str, Any]:
        from chess_trainer import fireworks_io as fw
        return fw._get(f"/v1/{deployment_id}")

    def delete(self, deployment_id: str):
        from chess_trainer.fireworks_io import teardown_deployment
        return teardown_deployment(deployment_id)

    def metered_usd(self) -> float:
        # Billing is endpoint wall time in the runner; Tinker is exact local
        # input-token accounting exposed through ``token_usage`` records.
        return self._token_count * 0.195 / 1_000_000

    def project_tinker_request_usd(self, *, prompt: str,
                                   legal_actions: list[str]) -> float:
        """Exact local pre-admission for one full legal-action request."""
        from chess_trainer import chess_core
        from chess_trainer.tinker_io import make_service_client
        if self._tinker is None:
            self._tinker = make_service_client().create_sampling_client(
                model_path=self.incumbent_model
            )
        tokenizer = self._tinker.get_tokenizer()
        prompt_tokens = len(tokenizer.encode(prompt, add_special_tokens=False))
        tokens = sum(
            prompt_tokens + len(tokenizer.encode(
                chess_core.render_completion(
                    __import__("chess").Move.from_uci(action)
                ),
                add_special_tokens=False,
            ))
            for action in legal_actions
        )
        return tokens * 0.195 / 1_000_000

    def score(self, *, model_id: str, prompt: str, legal_actions: list[str], history: Any,
              guards: Any, board: Any = None) -> dict[str, Any]:
        if board is None:
            raise SmokeBlocked("WorkspaceTransport requires reconstructed board")
        from chess_trainer import evaluate
        started = time.monotonic()
        if model_id == self.fullweight_model:
            from chess_trainer.fireworks_io import FireworksSamplingClient
            if self._fw_client is None:
                # Binding includes the dedicated deployment, never a global env default.
                self._fw_client = FireworksSamplingClient(model=f"{model_id}#{guards['deployment_id']}")
            candidates, scores = evaluate.score_legal_moves(
                self._fw_client, board, perception=False
            )
            tokens = 0
        elif model_id == self.incumbent_model:
            from chess_trainer.tinker_io import make_service_client
            if self._tinker is None:
                self._tinker = make_service_client().create_sampling_client(model_path=model_id)
            candidates, scores = evaluate.score_legal_moves(
                self._tinker, board, tokenizer=self._tinker.get_tokenizer(),
                perception=False,
            )
            tokenizer = self._tinker.get_tokenizer()
            from chess_trainer import chess_core
            tokens = sum(
                len(tokenizer.encode(prompt, add_special_tokens=False))
                + len(tokenizer.encode(
                    chess_core.render_completion(__import__("chess").Move.from_uci(action)),
                    add_special_tokens=False,
                ))
                for action in legal_actions
            )
            self._token_count += tokens
        else:
            raise SmokeBlocked("transport rejected an unapproved model identity")
        return {"candidates": candidates, "scores": scores, "provenance": "evaluate.score_legal_moves",
                "timing": {"seconds": time.monotonic() - started}, "token_usage": {"input_tokens": tokens}}


def _validate_position(position: Mapping[str, Any]) -> tuple[str, list[str], Any, Any]:
    prompt, actions = position.get("prompt"), position.get("legal_actions")
    if not isinstance(prompt, str) or not isinstance(actions, list) or not actions or not all(isinstance(x, str) for x in actions):
        raise SmokeBlocked("each state requires prompt and its complete finite legal_actions vector")
    # A vector must be a set: duplicate actions make a complete ranking ambiguous.
    if len(set(actions)) != len(actions):
        raise SmokeBlocked("legal action vector contains duplicate candidates")
    return prompt, actions, position.get("history"), position.get("guards")


def load_frozen_discovery_positions(pack_path: Path) -> list[dict[str, Any]]:
    """Select the first ten deterministic discovery rows and derive all inputs."""
    import chess
    from chess_trainer import chess_core
    if _digest(pack_path) != PACK_SHA256:
        raise SmokeBlocked("frozen representative pack hash changed")
    pack = _read_json(pack_path)
    if pack.get("schema") != "cross-model-correction-pack/1":
        raise SmokeBlocked("wrong frozen cross-model pack")
    rows = pack.get("positions")
    if not isinstance(rows, list):
        raise SmokeBlocked("frozen pack has no positions")
    selected = [r for r in rows if r.get("split") == "discovery"][:MAX_POSITIONS]
    if len(selected) != MAX_POSITIONS:
        raise SmokeBlocked("frozen pack does not contain ten discovery states")
    output = []
    for row in selected:
        board = chess.Board(row.get("root_fen", chess.STARTING_FEN))
        history = row.get("history_uci")
        if not isinstance(history, list):
            raise SmokeBlocked("frozen state has no complete move history")
        for move in history:
            board.push_uci(move)
        if board.fen() != row.get("fen"):
            raise SmokeBlocked("frozen state history does not reconstruct its FEN")
        actions = chess_core.legal_moves_sorted(board)
        prompt = chess_core.render_prompt(board, cot=False, perception=False)
        output.append({"sample_id": row["sample_id"], "fen": board.fen(),
                        "board": board, "history": history,
                       "prompt": prompt, "legal_actions": actions,
                        "guards": {"policy": "terse/teacher-forced/full-legal/sorted",
                                   "perception": False}})
    return output


class CrossModelSmoke:
    """Transport contract: create, delete, get, list, score(model_id,...).

    The transport is intentionally injected.  This keeps import/dry-run
    incapable of calling a provider and makes all lifecycle paths testable.
    """
    def __init__(self, transport: Any, config: SmokeConfig, clock: Callable[[], float] = time.time):
        config.incumbent.validate(); config.fullweight.validate()
        if config.incumbent.model_id == config.fullweight.model_id:
            raise SmokeBlocked("incumbent and fullweight exact model identities must differ")
        if config.request_worst_case_usd <= 0:
            raise SmokeBlocked("request worst-case cost is required")
        self.transport, self.config, self.clock = transport, config, clock
        self.budget = AdmissionBudget()
        self.run_id = config.resume_run_id or uuid.uuid4().hex
        if not self.run_id.replace("-", "").isalnum():
            raise SmokeBlocked("resume run ID must be an opaque alphanumeric diagnostic ID")
        self.root = config.output_dir / "cross_model_smoke" / self.run_id
        self.deployment_id: str | None = None
        self.watchdog: DeploymentWatchdog | None = None
        self.fw_started_at: float | None = None
        self.fw_elapsed_seconds: float | None = None
        self.teardown_verified = False
        self.teardown_proof = None
        self._heartbeat_stop: threading.Event | None = None
        self._heartbeat_thread: threading.Thread | None = None
        self.creation_watchdog: CreationWatchdog | None = None

    def _status(self, state: str, **extra: Any) -> None:
        _atomic_json(self.root / "status.json", {"namespace": "diagnostic.cross_model_smoke", "state": state,
                      "run_id": self.run_id, "budget": self.budget.__dict__, **extra})

    def _delete_and_verify(self) -> None:
        if not self.deployment_id:
            return
        deployment = self.deployment_id
        self.teardown_proof = _delete_transport_and_verify(self.transport, deployment)
        self.deployment_id = None
        self.teardown_verified = True

    def _wait_ready(self) -> None:
        assert self.deployment_id
        deadline = self.clock() + 1800
        while self.clock() < deadline:
            current = self.transport.get(self.deployment_id)
            expected_name = f"diagnostic-cross-model-smoke-{self.run_id}"
            if current.get("baseModel") not in (None, "", self.config.fullweight.model_id):
                raise SmokeBlocked("created deployment serves the wrong model")
            if current.get("displayName") not in (None, "", expected_name):
                raise SmokeBlocked("created deployment lost diagnostic ownership name")
            state = current.get("state")
            if state == "READY":
                return
            if state in ("FAILED", "DELETED", "DELETING"):
                raise SmokeBlocked(f"diagnostic deployment entered {state}")
            time.sleep(10)
        raise SmokeBlocked("diagnostic deployment was not READY within 30 minutes")

    def _start_heartbeat(self) -> None:
        assert self.watchdog is not None or self.creation_watchdog is not None
        self._heartbeat_stop = threading.Event()

        def beat() -> None:
            while not self._heartbeat_stop.wait(max(1.0, self.config.lease_seconds / 4)):
                if self.watchdog:
                    self.watchdog.renew()
                if self.creation_watchdog:
                    self.creation_watchdog.renew()

        self._heartbeat_thread = threading.Thread(target=beat, daemon=True)
        self._heartbeat_thread.start()

    def _stop_heartbeat(self) -> None:
        if self._heartbeat_stop:
            self._heartbeat_stop.set()
        if self._heartbeat_thread:
            self._heartbeat_thread.join(timeout=2)

    def _record(self, model: ModelIdentity, index: int, record: Mapping[str, Any]) -> None:
        path = self.root / "states" / model.name / f"{index}.json"
        prior = _read_json(path) if path.exists() else None
        if prior and (prior.get("seal_sha256") != self.config.seal_sha256 or
                      prior.get("model_identity_sha256") != model.identity_sha256):
            raise SmokeBlocked("resume identity/seal mismatch")
        _atomic_json(path, record)

    def run(self, positions: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
        if len(positions) > MAX_POSITIONS:
            raise SmokeBlocked("at most 10 representative discovery positions")
        self._status("VALIDATING")
        try:
            self.budget.admit(self.config.request_worst_case_usd)  # create/reactivate + mandatory teardown
            self.fw_started_at = self.clock()
            display_name = f"diagnostic-cross-model-smoke-{self.run_id}"
            if isinstance(self.transport, WorkspaceTransport):
                before = [
                    row.get("name") for row in self.transport.list() if row.get("name")
                ]
                self.creation_watchdog = CreationWatchdog(
                    display_name, before, self.root / "creation-lease.json",
                    self.config.lease_seconds,
                )
                self.creation_watchdog.start()
                self._start_heartbeat()
            created = self.transport.create(model_id=self.config.fullweight.model_id, gpu_type="H100",
                                            replicas=1, price_usd_per_hour=FW_H100_USD_PER_HOUR,
                                            name=display_name)
            self.deployment_id = created.get("id")
            if not isinstance(self.deployment_id, str):
                raise SmokeBlocked("provider did not return an owned deployment identity")
            if self.creation_watchdog:
                self.creation_watchdog.deployment_id = self.deployment_id
            if created.get("model_id") != self.config.fullweight.model_id or created.get("gpu_type") != "H100" or created.get("replicas") != 1:
                raise SmokeBlocked("Fireworks did not create exactly one H100 of the retained model")
            self.watchdog = DeploymentWatchdog(self.transport, self.deployment_id, self.root / "lease.json",
                                                self.config.lease_seconds)
            self.watchdog.start()
            if not self._heartbeat_thread:
                self._start_heartbeat()
            self._status("STARTING", deployment_id=self.deployment_id)
            self._wait_ready()
            self._status("RUNNING", deployment_id=self.deployment_id)
            by_position: list[dict[str, Any]] = [
                {"position": index, "sample_id": p.get("sample_id")}
                for index, p in enumerate(positions)
            ]
            # Score the paid endpoint first and tear it down. Incumbent scoring
            # never keeps Fireworks billing while a Tinker request is blocked.
            for model in (self.config.fullweight,):
                for index, position in enumerate(positions):
                    if self.clock() - self.fw_started_at > NEW_REQUEST_CUTOFF_SECONDS:
                        raise SmokeBlocked(
                            "BLOCKED_COST: no new Fireworks request after 40 minutes"
                        )
                    prompt, actions, history, guards = _validate_position(position)
                    cached = self.root / "states" / model.name / f"{index}.json"
                    if cached.exists():
                        value = _read_json(cached)
                        if value.get("seal_sha256") == self.config.seal_sha256 and value.get("model_identity_sha256") == model.identity_sha256:
                            by_position[index][model.name] = value
                            continue
                    error: Exception | None = None
                    for _attempt in range(self.config.retries + 1):
                        try:
                            guarded = dict(guards or {})
                            if self.deployment_id:
                                guarded["deployment_id"] = self.deployment_id
                            value = self.transport.score(model_id=model.model_id, prompt=prompt,
                                                         legal_actions=list(actions), history=history, guards=guarded,
                                                         board=position.get("board"))
                            error = None
                            break
                        except Exception as exc:  # retry is bounded and remains inside reserved admission
                            error = exc
                            self.watchdog.renew()
                    if error is not None:
                        raise SmokeBlocked(f"scoring failed after bounded retries: {error}") from error
                    candidates, scores = value.get("candidates"), value.get("scores")
                    if candidates != actions or not isinstance(scores, list) or len(scores) != len(actions) or not all(isinstance(x, (int, float)) and math.isfinite(x) for x in scores):
                        raise SmokeBlocked("scorer failed to return the full finite legal-action vector")
                    record = {"namespace": "diagnostic.cross_model_smoke", "seal_sha256": self.config.seal_sha256,
                              "model_id": model.model_id, "model_identity_sha256": model.identity_sha256,
                              "position": index, "fen": position.get("fen"), "prompt": prompt,
                              "prompt_sha256": hashlib.sha256(prompt.encode()).hexdigest(),
                              "history": history, "guards": guarded,
                              "legal_actions_sha256": hashlib.sha256(_canonical(actions)).hexdigest(),
                              "candidates": candidates, "scores": scores, "provenance": value.get("provenance"),
                              "timing": value.get("timing"), "token_usage": value.get("token_usage")}
                    self._record(model, index, record)
                    by_position[index][model.name] = record
                    self.watchdog.renew()
            self._delete_and_verify()
            self._stop_heartbeat()
            self._finish_watchdogs()
            self.fw_elapsed_seconds = max(0.0, self.clock() - self.fw_started_at)
            if self.fw_elapsed_seconds > MAX_ENDPOINT_SECONDS:
                raise SmokeBlocked("BLOCKED_COST: endpoint exceeded one-hour safety limit")
            # Baseline-only work follows confirmed endpoint deletion.
            model = self.config.incumbent
            for index, position in enumerate(positions):
                prompt, actions, history, guards = _validate_position(position)
                cached = self.root / "states" / model.name / f"{index}.json"
                if cached.exists():
                    value = _read_json(cached)
                    if (value.get("seal_sha256") == self.config.seal_sha256
                            and value.get("model_identity_sha256") == model.identity_sha256):
                        by_position[index][model.name] = value
                        continue
                value = self.transport.score(
                    model_id=model.model_id, prompt=prompt,
                    legal_actions=list(actions), history=history, guards=dict(guards or {}),
                    board=position.get("board"),
                )
                candidates, scores = value.get("candidates"), value.get("scores")
                if (candidates != actions or not isinstance(scores, list)
                        or len(scores) != len(actions)
                        or not all(isinstance(x, (int, float)) and math.isfinite(x) for x in scores)):
                    raise SmokeBlocked("incumbent scorer failed to return full finite vector")
                record = {
                    "namespace": "diagnostic.cross_model_smoke",
                    "seal_sha256": self.config.seal_sha256,
                    "model_id": model.model_id,
                    "model_identity_sha256": model.identity_sha256,
                    "position": index, "fen": position.get("fen"), "prompt": prompt,
                    "prompt_sha256": hashlib.sha256(prompt.encode()).hexdigest(),
                    "history": history, "guards": dict(guards or {}),
                    "legal_actions_sha256": hashlib.sha256(_canonical(actions)).hexdigest(),
                    "candidates": candidates, "scores": scores,
                    "provenance": value.get("provenance"), "timing": value.get("timing"),
                    "token_usage": value.get("token_usage"),
                }
                self._record(model, index, record)
                by_position[index][model.name] = record
            endpoint_usd = self.fw_elapsed_seconds * FW_H100_USD_PER_HOUR / 3600
            self.budget.settle(endpoint_usd + float(self.transport.metered_usd()),
                               self.config.request_worst_case_usd)
            self._status("DELETED", positions=len(by_position), teardown_verified=True)
            return {"namespace": "diagnostic.cross_model_smoke", "run_id": self.run_id,
                    "results": by_position}
        except Exception:
            self._status("TEARING_DOWN")
            self._delete_and_verify()
            raise
        finally:
            self._stop_heartbeat()
            # Never tell the independent watchdog to exit unless terminal
            # deletion was positively verified. On an unverified exception it
            # remains a non-daemon process retrying DELETE.
            self._finish_watchdogs()

    def _finish_watchdogs(self) -> None:
        if self.teardown_proof is not None:
            if self.watchdog:
                self.watchdog.finish(self.teardown_proof)
            if self.creation_watchdog:
                self.creation_watchdog.finish(self.teardown_proof)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--approved-usd", type=float)
    parser.add_argument("--approval-json", type=Path, default=DEFAULT_APPROVAL)
    parser.add_argument("--seal-json", type=Path, default=DEFAULT_SEAL)
    parser.add_argument("--seal-sha256")
    parser.add_argument("--arm-json", type=Path)
    parser.add_argument("--arm-sha256")
    parser.add_argument("--pack-json", type=Path, default=ROOT / "docs/research/cross_model_correction_pack.json")
    args = parser.parse_args(argv)
    if not args.execute:
        print(json.dumps({"mode": "dry-run", "provider_calls": 0, "cap_usd": CAP_USD}))
        return 0
    if args.approved_usd != CAP_USD:
        raise SystemExit("paid execution requires --execute --approved-usd 10")
    if not args.seal_sha256 or _digest(args.seal_json) != args.seal_sha256:
        raise SystemExit("paid execution requires the exact current --seal-sha256")
    current_seal(args.seal_json)
    approval = _read_json(args.approval_json)
    if approval.get("approved_usd") != CAP_USD or approval.get("maximum_representative_discovery_positions") != MAX_POSITIONS:
        raise SystemExit("paid execution requires the exact $10/10-position approval JSON")
    if not args.arm_json or not args.arm_sha256:
        raise SystemExit("paid execution requires a one-use --arm-json and --arm-sha256")
    arm = verify_arm(
        args.approval_json, args.seal_json, Path(__file__),
        args.arm_json, args.arm_sha256,
    )
    fixed_output_dir = ROOT / "artifacts"
    consume_arm_once(args.arm_sha256, fixed_output_dir, arm["run_id"])
    positions = load_frozen_discovery_positions(args.pack_json)
    transport = WorkspaceTransport(INCUMBENT, FULLWEIGHT_MODEL)
    config = SmokeConfig(
        ModelIdentity("incumbent", INCUMBENT, hashlib.sha256(INCUMBENT.encode()).hexdigest()),
        ModelIdentity("fullweight", FULLWEIGHT_MODEL,
                      hashlib.sha256(FULLWEIGHT_MODEL.encode()).hexdigest()),
        fixed_output_dir, args.seal_sha256, request_worst_case_usd=9.0,
        resume_run_id=arm["run_id"])
    CrossModelSmoke(transport, config).run(positions)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())