"""Frozen, resumable infrastructure for the 270M head-to-head experiment.

This is deliberately an *unarmed* runner.  It has no provider construction,
does not load a checkpoint at import time, and refuses the zero-cap evaluation
plan until a separately-created, hash-bound execution authorization is passed.
The lane may inject already-approved candidate/incumbent policies later.
"""

from __future__ import annotations

import hashlib
import itertools
import json
import math
import os
import platform
import argparse
import concurrent.futures
import contextlib
import random
import socket
import subprocess
import threading
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

from chess_trainer.chess_native_reference_plan import (
    DEFAULT_PLAN_PATH, PlanIntegrityError, canonical_sha256, load_plan,
    materialize_suites,
)
from chess_trainer.pointer_file import file_lock, write_json_atomic
from chess_trainer.provider_parity_bench import GameRecord, play_matched_game


SCHEMA = "chess-native-reference-head-to-head/1"
DEFAULT_EXECUTION_PLAN_PATH = DEFAULT_PLAN_PATH.with_name("execution_plan.frozen.json")
TINKER_PREFILL_USD_PER_MILLION = .195
TOTAL_CAP_USD = 100.0
SCREEN_CAP_USD = 15.0
TOTAL_WALL_SECONDS = 120 * 3600
SCREEN_WALL_SECONDS = 15 * 3600
PLANNED_EXTERNAL_COST_RESERVE_USD = 35.48
A10_HOST_MAX_RESERVE_USD = 15.48


class ExecutionRefused(RuntimeError):
    """A call would exceed an approved resource boundary or is not authorized."""


class ResumeIdentityError(RuntimeError):
    """Existing progress belongs to a different frozen experiment."""


def runtime_fingerprint() -> dict[str, str]:
    """Small reproducible runtime/image identity; contains no credentials."""
    image = os.environ.get("REPL_IMAGE_DIGEST") or os.environ.get("IMAGE_DIGEST") or ""
    return {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "image_digest": image,
    }


def authorization_hash(document: dict) -> str:
    return canonical_sha256({k: v for k, v in document.items() if k != "authorization_hash"})


def validate_execution_authorization(document: dict, *, plan: dict,
                                     trusted_records: dict[str, dict] | None = None,
                                     run_id: str | None = None, phase: str | None = None) -> dict:
    """Validate an explicit authorization made for this exact frozen plan.

    The frozen plan itself remains zero-cap.  An authorization is intentionally
    a separate document so changing a dollar/time cap cannot mutate its pins.
    """
    if document.get("schema") != "chess-native-reference-execution-authorization/1":
        raise ExecutionRefused("missing hash-bound execution authorization")
    digest = authorization_hash(document)
    if document.get("authorization_hash") != digest:
        raise ExecutionRefused("execution authorization hash mismatch")
    # A self-hash only detects accidental edits.  The trust root is a hash of
    # exact bytes in an independently reviewed, tracked approval registry.
    trusted = (trusted_records or {}).get(digest)
    if trusted is None or trusted != document:
        raise ExecutionRefused("authorization is not an exact trusted approval record")
    if document.get("plan_sha256") != plan.get("plan_sha256"):
        raise ExecutionRefused("authorization was not made for this frozen plan")
    if not document.get("approved") or not document.get("provider_calls_authorized"):
        raise ExecutionRefused("provider execution is not explicitly authorized")
    if float(document.get("hard_budget_usd", 0)) <= 0:
        raise ExecutionRefused("authorization has no positive hard budget")
    if float(document.get("wall_seconds", 0)) <= 0:
        raise ExecutionRefused("authorization has no positive wall-time bound")
    if not document.get("issuer") or not document.get("expires_at"):
        raise ExecutionRefused("authorization lacks issuer or expiry")
    if time.time() >= float(document["expires_at"]):
        raise ExecutionRefused("execution authorization has expired")
    if run_id is not None and document.get("run_id") != run_id:
        raise ExecutionRefused("authorization is bound to another run")
    if phase is not None and phase not in document.get("phases", []):
        raise ExecutionRefused("authorization does not approve this phase")
    return document


@dataclass
class HardBudget:
    """Reservation accounting.  Reserve happens before each injected call."""

    ceiling_usd: float
    deadline: float
    reserved_usd: float = 0.0
    spent_usd: float = 0.0
    calls: int = 0
    tokens: int = 0
    latency_seconds: float = 0.0

    def reserve(self, estimate_usd: float) -> str:
        if time.monotonic() >= self.deadline:
            raise ExecutionRefused("wall-time boundary reached before provider call")
        estimate_usd = float(estimate_usd)
        if (not math.isfinite(estimate_usd) or estimate_usd < 0
                or not math.isfinite(float(self.ceiling_usd))
                or self.reserved_usd + estimate_usd > self.ceiling_usd):
            raise ExecutionRefused("hard budget refusal before provider call")
        self.reserved_usd += estimate_usd
        return ""

    def settle(self, _reservation="", *, cost_usd: float = 0, tokens: int = 0, latency_seconds: float = 0) -> None:
        if not math.isfinite(float(cost_usd)) or float(cost_usd) < 0:
            raise ExecutionRefused("reported provider cost must be finite and nonnegative")
        self.calls += 1
        self.spent_usd += float(cost_usd)
        self.tokens += int(tokens)
        self.latency_seconds += float(latency_seconds)
        if self.spent_usd > self.ceiling_usd:
            raise ExecutionRefused("reported provider cost exceeded hard budget")

    def metrics(self) -> dict[str, float | int]:
        return {"calls": self.calls, "tokens": self.tokens, "cost_usd": self.spent_usd,
                "reserved_usd": self.reserved_usd, "latency_seconds": self.latency_seconds}


class DurableBudgetLedger:
    """Authorization-wide, crash-safe pre-call reservations shared by phases."""
    def __init__(self, path: str, authorization: dict, *,
                 external_cost_reserve_usd: float = 0,
                 host_attempt_ids: tuple[str, ...] = ()):
        self.path, self.auth = path, authorization
        self.external_cost_reserve_usd = float(external_cost_reserve_usd)
        self.host_attempt_ids = tuple(dict.fromkeys(str(x) for x in host_attempt_ids))
        if (not math.isfinite(self.external_cost_reserve_usd)
                or self.external_cost_reserve_usd < 0):
            raise ExecutionRefused("external cost reserve must be finite and nonnegative")
        requested_ceiling = float(authorization["hard_budget_usd"])
        if not math.isfinite(requested_ceiling):
            raise ExecutionRefused("authorization budget ceiling must be finite")
        authorization_ceiling = min(requested_ceiling, TOTAL_CAP_USD)
        # The authorization may be more restrictive, never less restrictive
        # than the reviewed operation cap. Fixed costs outside this ledger
        # (prior GPU work plus the current candidate host's maximum rental)
        # are reserved before computing the remaining Tinker ceiling.
        self.ceiling = (
            authorization_ceiling
            - self.external_cost_reserve_usd
        )
        if self.ceiling < 0:
            raise ExecutionRefused("external cost reserve exceeds the total authorization cap")
        self.deadline = min(float(authorization["expires_at"]),
                            time.time() + min(float(authorization["wall_seconds"]),
                                              TOTAL_WALL_SECONDS))
        self.phase_deadline: float | None = None
        self._init()

    def _init(self):
        with file_lock(self.path):
            if os.path.exists(self.path):
                raw = Path(self.path).read_bytes()
                doc = json.loads(raw)
                if doc.get("authorization_hash") != self.auth["authorization_hash"]:
                    raise ResumeIdentityError("budget ledger belongs to another authorization")
                # Legacy ledgers retained every settled call forever, making
                # each subsequent reserve/settle rewrite an ever-growing file.
                # Preserve one byte-identical audit snapshot, then keep only
                # crash-relevant outstanding reservations. Aggregate counters
                # already contain every settled call and remain untouched.
                reservations = doc.get("reservations", {})
                if any(row.get("state") == "settled"
                       for row in reservations.values()):
                    archive = self.path + ".legacy-settled.json"
                    try:
                        fd = os.open(archive, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
                    except FileExistsError:
                        pass
                    else:
                        with os.fdopen(fd, "wb") as stream:
                            stream.write(raw)
                            stream.flush()
                            os.fsync(stream.fileno())
                    doc["reservations"] = {
                        token: row for token, row in reservations.items()
                        if row.get("state") == "reserved"
                    }
                    write_json_atomic(self.path, doc)
                saved_reserve = float(doc.get("external_cost_reserve_usd", 0))
                if not math.isfinite(saved_reserve) or saved_reserve < 0:
                    raise ExecutionRefused(
                        "persisted external cost reserve must be finite and nonnegative"
                    )
                for row in doc.get("reservations", {}).values():
                    estimate = float(row.get("estimate_usd", float("nan")))
                    if not math.isfinite(estimate) or estimate < 0:
                        raise ExecutionRefused(
                            "persisted reservation estimate must be finite and nonnegative"
                        )
                saved_hosts = tuple(str(x) for x in doc.get("host_attempt_ids", []))
                new_hosts = set(self.host_attempt_ids) - set(saved_hosts)
                required_reserve = (
                    saved_reserve + A10_HOST_MAX_RESERVE_USD * len(new_hosts)
                    if saved_hosts else
                    PLANNED_EXTERNAL_COST_RESERVE_USD
                    + A10_HOST_MAX_RESERVE_USD * max(0, len(self.host_attempt_ids) - 1)
                )
                if self.host_attempt_ids and self.external_cost_reserve_usd < required_reserve:
                    raise ExecutionRefused(
                        "a new A10 host attempt requires at least an additional "
                        f"${A10_HOST_MAX_RESERVE_USD:.2f} external reserve"
                    )
                if self.external_cost_reserve_usd < saved_reserve:
                    raise ExecutionRefused(
                        "external cost reserve cannot decrease across resume"
                    )
                if self.external_cost_reserve_usd > saved_reserve:
                    doc["external_cost_reserve_usd"] = self.external_cost_reserve_usd
                    available = (
                        min(float(self.auth["hard_budget_usd"]), TOTAL_CAP_USD)
                        - self.external_cost_reserve_usd
                    )
                    outstanding = sum(
                        x["estimate_usd"] for x in doc["reservations"].values()
                        if x["state"] == "reserved"
                    )
                    if available < 0 or float(doc["spent_usd"]) + outstanding > available:
                        raise ExecutionRefused(
                            "increased external reserve exceeds remaining authorization budget"
                        )
                    write_json_atomic(self.path, doc)
                if new_hosts or (self.host_attempt_ids and not saved_hosts):
                    doc["host_attempt_ids"] = list(dict.fromkeys(
                        (*saved_hosts, *self.host_attempt_ids)
                    ))
                    write_json_atomic(self.path, doc)
                self.deadline = float(doc["deadline"])
            else:
                required_reserve = (
                    PLANNED_EXTERNAL_COST_RESERVE_USD
                    + A10_HOST_MAX_RESERVE_USD
                    * max(0, len(self.host_attempt_ids) - 1)
                )
                if (self.host_attempt_ids
                        and self.external_cost_reserve_usd < required_reserve):
                    raise ExecutionRefused(
                        "A10 host attempts exceed the persisted external reserve"
                    )
                write_json_atomic(self.path, {"authorization_hash": self.auth["authorization_hash"],
                    "deadline": self.deadline, "reservations": {}, "spent_usd": 0, "calls": 0,
                    "tokens": 0, "latency_seconds": 0, "phases": {},
                    "external_cost_reserve_usd": self.external_cost_reserve_usd,
                    "host_attempt_ids": list(self.host_attempt_ids)})

    def reserve(self, estimate: float) -> str:
        with file_lock(self.path):
            doc = json.loads(Path(self.path).read_text())
            if time.time() >= min(float(doc["deadline"]), self.phase_deadline or float("inf")):
                raise ExecutionRefused("authorization-wide wall-time boundary reached before call")
            outstanding = sum(x["estimate_usd"] for x in doc["reservations"].values()
                              if x["state"] == "reserved")
            estimate = float(estimate)
            if (not math.isfinite(estimate) or estimate < 0
                    or not math.isfinite(self.ceiling)
                    or doc["spent_usd"] + outstanding + estimate > self.ceiling):
                raise ExecutionRefused("hard budget refusal before provider call")
            token = uuid.uuid4().hex
            doc["reservations"][token] = {"state": "reserved", "estimate_usd": estimate,
                                           "reserved_at": time.time()}
            write_json_atomic(self.path, doc)
            return token

    def begin_phase(self, phase: str, *, ceiling_usd: float, wall_seconds: float) -> None:
        """Atomically freeze a phase deadline on first entry; resumes reuse it."""
        if not math.isfinite(float(ceiling_usd)) or float(ceiling_usd) < 0:
            raise ExecutionRefused("phase budget ceiling must be finite and nonnegative")
        with file_lock(self.path):
            doc = json.loads(Path(self.path).read_text())
            phases = doc.setdefault("phases", {})
            if phase not in phases:
                phases[phase] = {
                    "started_at": time.time(),
                    "deadline": min(float(doc["deadline"]), float(self.auth["expires_at"]),
                                    time.time() + float(wall_seconds)),
                    "ceiling_usd": float(ceiling_usd),
                }
                write_json_atomic(self.path, doc)
            saved = phases[phase]
            if (not math.isfinite(float(saved["ceiling_usd"]))
                    or float(saved["ceiling_usd"]) < 0):
                raise ExecutionRefused("persisted phase budget ceiling is invalid")
            self.phase_deadline = float(saved["deadline"])
            self.ceiling = min(self.ceiling, float(saved["ceiling_usd"]))

    def settle(self, token: str, *, cost_usd=0, tokens=0, latency_seconds=0):
        with file_lock(self.path):
            doc = json.loads(Path(self.path).read_text())
            item = doc["reservations"].get(token)
            if not item or item["state"] != "reserved":
                raise ExecutionRefused("unknown or reconciled budget reservation")
            # Keep the reservation's maximum charged on absent/under-reported
            # provider billing; never silently release a paid-call reserve.
            reported_cost = float(cost_usd)
            if not math.isfinite(reported_cost) or reported_cost < 0:
                raise ExecutionRefused("reported provider cost must be finite and nonnegative")
            charged = max(reported_cost, float(item["estimate_usd"]))
            if doc["spent_usd"] + charged > self.ceiling:
                raise ExecutionRefused("settlement would exceed hard budget")
            # Aggregate accounting is durable in the same atomic replacement
            # that removes the outstanding token. A reboot sees either the
            # pending reservation or the incremented totals, never neither.
            doc["reservations"].pop(token)
            doc["spent_usd"] += charged; doc["calls"] += 1; doc["tokens"] += int(tokens)
            doc["latency_seconds"] += float(latency_seconds)
            write_json_atomic(self.path, doc)

    def metrics(self) -> dict[str, float | int]:
        with file_lock(self.path):
            doc = json.loads(Path(self.path).read_text())
        outstanding = sum(
            row["estimate_usd"] for row in doc["reservations"].values()
            if row["state"] == "reserved"
        )
        return {
            "calls": int(doc["calls"]),
            "tokens": int(doc["tokens"]),
            "cost_usd": float(doc["spent_usd"]),
            "reserved_usd": float(outstanding),
            "latency_seconds": float(doc["latency_seconds"]),
        }


class _SettlingFuture:
    """Settle only after the SDK future has produced a provider response."""
    def __init__(self, future, ledger, reservation, token_count, started):
        self._future, self._ledger, self._reservation = future, ledger, reservation
        self._tokens, self._started, self._done = token_count, started, False
    def result(self, *args, **kwargs):
        try:
            out = self._future.result(*args, **kwargs)
        except BaseException:
            # A dispatched request is conservatively charged its reservation.
            if not self._done:
                self._ledger.settle(self._reservation, tokens=self._tokens,
                                    latency_seconds=time.monotonic() - self._started)
                self._done = True
            raise
        if not self._done:
            usage = getattr(self._future, "usage", {}) or {}
            self._ledger.settle(self._reservation, cost_usd=usage.get("cost_usd", 0),
                                tokens=usage.get("tokens", self._tokens),
                                latency_seconds=time.monotonic() - self._started)
            self._done = True
        return out


class CostCappedSamplingClient:
    """Transparent Tinker proxy: inspect ModelInput token ids before every call."""
    def __init__(self, client, ledger: DurableBudgetLedger):
        self._client, self._ledger = client, ledger
    def __getattr__(self, name):
        return getattr(self._client, name)
    def compute_logprobs(self, model_input):
        # Tinker ModelInput exposes token ids as ``tokens`` in current SDKs;
        # accept its documented iterable representation too, but never price
        # an uninspectable input.
        length = getattr(model_input, "length", None)
        if isinstance(length, int) and length >= 0:
            n = length
        else:
            ids = getattr(model_input, "tokens", None)
            if ids is None:
                ids = getattr(model_input, "token_ids", None)
            if ids is None:
                ids = getattr(model_input, "input_ids", None)
            if ids is None and hasattr(model_input, "to_ints"):
                ids = model_input.to_ints()
            if ids is None:
                try:
                    ids = list(model_input)
                except TypeError as exc:
                    raise ExecutionRefused("cannot inspect tokenized compute_logprobs input") from exc
            n = len(ids)
        if n < 0:
            # Defensive for third-party ModelInput impostors.
            raise ExecutionRefused("invalid tokenized compute_logprobs input length")
        reservation = self._ledger.reserve(
            n * TINKER_PREFILL_USD_PER_MILLION / 1_000_000
        )
        started = time.monotonic()
        try:
            future = self._client.compute_logprobs(model_input)
        except BaseException:
            self._ledger.settle(reservation, tokens=n, latency_seconds=time.monotonic() - started)
            raise
        return _SettlingFuture(future, self._ledger, reservation, n, started)


class CandidateTCPPolicy:
    """One JSON request per new localhost TCP connection to the SSH tunnel."""
    def __init__(self, host="127.0.0.1", port=8765, timeout=120):
        self.host, self.port, self.timeout = host, int(port), timeout
        self.budget_managed = True  # remote candidate has no Tinker billing call
    def __call__(self, board):
        import chess
        history = [m.uci() for m in board.move_stack]
        fen = board.fen(en_passant="fen")
        payload = {"fen": fen, "uci_history": history}
        with socket.create_connection((self.host, self.port), self.timeout) as conn:
            conn.sendall(json.dumps(payload, separators=(",", ":")).encode() + b"\n")
            stream = conn.makefile("rb")
            raw = stream.readline(65537)
        if not raw or len(raw) > 65536:
            raise ExecutionRefused("candidate service returned no bounded response")
        answer = json.loads(raw)
        history_hash = hashlib.sha256(json.dumps(history, separators=(",", ":")).encode()).hexdigest()
        if (answer.get("ok") is not True or answer.get("fen") != fen
                or answer.get("uci_history") != history
                or answer.get("history_sha256") != history_hash):
            raise ExecutionRefused("candidate service rejected or failed canonical FEN/history attestation")
        return chess.Move.from_uci(answer.get("uci") or answer["move_uci"])

    def attest(self) -> dict:
        with socket.create_connection((self.host, self.port), self.timeout) as conn:
            conn.sendall(b'{"op":"attest"}\n')
            raw = conn.makefile("rb").readline(65537)
        if not raw or len(raw) > 65536:
            raise ExecutionRefused("candidate attestation missing")
        answer = json.loads(raw)
        if answer.get("ok") is not True or answer.get("kind") != "attestation":
            raise ExecutionRefused("candidate attestation rejected")
        return answer


class SSHTunnel:
    """Mandatory local tunnel; caller must close it before provider cleanup."""
    def __init__(self, target: str, remote_port: int, local_port: int,
                 identity_file: str | None = None,
                 known_hosts_file: str | None = None):
        self.target, self.remote_port, self.local_port = target, remote_port, local_port
        self.identity_file, self.known_hosts_file = identity_file, known_hosts_file
        self.process = None
    def open(self):
        cmd = ["ssh", "-N", "-o", "ExitOnForwardFailure=yes", "-L",
               f"127.0.0.1:{self.local_port}:127.0.0.1:{self.remote_port}"]
        if self.identity_file: cmd += ["-i", self.identity_file]
        if self.known_hosts_file:
            if not Path(self.known_hosts_file).is_file():
                raise ExecutionRefused("pinned SSH known-hosts file is missing")
            cmd += ["-o", "StrictHostKeyChecking=yes",
                    "-o", f"UserKnownHostsFile={self.known_hosts_file}"]
        self.process = subprocess.Popen(
            cmd + [self.target], stdout=subprocess.DEVNULL, stderr=subprocess.PIPE
        )
        deadline = time.monotonic() + 30
        while time.monotonic() < deadline:
            code = self.process.poll()
            if code is not None:
                error = self.process.stderr.read().decode("utf-8", "replace").strip()
                raise ExecutionRefused(f"SSH tunnel exited before readiness: {error}")
            try:
                with socket.create_connection(("127.0.0.1", self.local_port), timeout=.5):
                    return self
            except OSError:
                time.sleep(.1)
        self.close()
        raise ExecutionRefused("SSH tunnel did not become ready within 30 seconds")
    def close(self):
        if self.process is not None:
            self.process.terminate()
            self.process.wait(timeout=30)

class MeteredPolicy:
    """Policy wrapper which enforces budget/time before—not after—each call.

    A policy may expose ``estimate_cost(board)`` and ``last_usage`` containing
    ``cost_usd``, ``tokens``, and ``latency_seconds``.  Unknown pricing is
    rejected: a hard budget cannot safely reserve an unpriced provider call.
    """
    def __init__(self, policy, budget):
        self.policy, self.budget = policy, budget

    def __call__(self, board):
        if getattr(self.policy, "budget_managed", False):
            return self.policy(board)
        estimate = getattr(self.policy, "estimate_cost", None)
        if estimate is None:
            raise ExecutionRefused("policy has no pre-call cost estimate")
        reservation = self.budget.reserve(estimate(board))
        started = time.monotonic()
        move = self.policy(board)
        usage = getattr(self.policy, "last_usage", {}) or {}
        self.budget.settle(reservation, cost_usd=usage.get("cost_usd", 0), tokens=usage.get("tokens", 0),
                           latency_seconds=usage.get("latency_seconds", time.monotonic() - started))
        return move


class EvaluationInfrastructureError(RuntimeError):
    """A policy/provider failure that must not be scored as chess evidence."""


class _PropagateInfrastructureFailure(BaseException):
    """Escapes the frozen instrument's broad ``except Exception`` locally."""

    def __init__(self, error: Exception):
        super().__init__(str(error))
        self.error = error


class _InfrastructureStrictPolicy:
    """Make policy exceptions fatal without changing the frozen play function."""

    def __init__(self, policy, stop: threading.Event, call_gate: threading.Lock):
        self.policy, self.stop, self.call_gate = policy, stop, call_gate

    def __call__(self, board):
        # Gate admission only, not inference itself: calls admitted before a
        # failure may remain concurrent, while no call can be admitted after
        # the failure atomically closes the gate.
        with self.call_gate:
            if self.stop.is_set():
                raise _PropagateInfrastructureFailure(
                    EvaluationInfrastructureError(
                        "evaluation stopped after another worker's infrastructure failure"
                    )
                )
        try:
            return self.policy(board)
        except Exception as exc:
            with self.call_gate:
                self.stop.set()
            raise _PropagateInfrastructureFailure(exc) from exc


def native_loader_options(*, use_gpu: bool = False) -> dict[str, str]:
    """Native loader environment. CPU is the safe default, GPU is opt-in."""
    return {"JAX_PLATFORMS": "gpu" if use_gpu else "cpu"}


def production_binding_unavailable() -> None:
    """Fail closed until reviewed provider wiring is supplied.

    In particular this module must not guess a Tinker client from environment
    variables.  The eventual binding must load exactly model ``270M`` through
    ``load_native(..., model="270M")``, bind the plan's incumbent snapshot, and
    enter ``open_frozen_opponent(plan_path)`` *per game* as a context manager
    so Stockfish is always quit.  No such binding is safe to synthesize here.
    """
    raise ExecutionRefused(
        "production provider binding is intentionally unavailable: inject reviewed "
        "270M/native, frozen-incumbent, and open_frozen_opponent context bindings"
    )


def gpu_parity_preflight(cpu_loader: Callable[[], Any], gpu_loader: Callable[[], Any],
                         boards: list, *, fingerprint: dict | None = None,
                         checkpoint_sha256: str | None = None) -> dict:
    """Two-board CPU/GPU move parity and timing check; loaders are injected."""
    if len(boards) != 2:
        raise ValueError("GPU parity preflight requires exactly two boards")
    results = []
    cpu, gpu = cpu_loader(), gpu_loader()
    for board in boards:
        def analyse(policy):
            if hasattr(policy, "analyse"):
                score = policy.analyse(board)
                return score.move, getattr(score, "log_probs", None)
            return policy(board), None
        t0 = time.perf_counter(); cm, cd = analyse(cpu); cpu_s = time.perf_counter() - t0
        t0 = time.perf_counter(); gm, gd = analyse(gpu); gpu_s = time.perf_counter() - t0
        if cm != gm:
            raise PlanIntegrityError("CPU/GPU native selected-move parity failed")
        # Avoid an optional numpy dependency at module import; ndarray equality
        # is delegated to its documented allclose method when present.
        if cd is not None and (gd is None or not __import__("numpy").allclose(cd, gd, atol=1e-6, rtol=1e-6)):
            raise PlanIntegrityError("CPU/GPU native distribution parity failed")
        repeat, rd = analyse(gpu)
        if repeat != gm or (gd is not None and not __import__("numpy").allclose(gd, rd, atol=1e-6, rtol=1e-6)):
            raise PlanIntegrityError("GPU native deterministic replay failed")
        results.append({"fen": board.fen(), "move": cm.uci(), "cpu_seconds": cpu_s, "gpu_seconds": gpu_s,
                        "distribution_parity": cd is not None})
    return {"schema": "chess-native-reference-gpu-preflight/1", "passed": True,
            "runtime": fingerprint or runtime_fingerprint(), "checkpoint_sha256": checkpoint_sha256,
            "records": results}


def clustered_bootstrap(records: list[dict], *, samples: int = 10_000, seed: int = 0) -> dict:
    """95% bootstrap over opening clusters, never over repeated games alone."""
    import random
    clusters: dict[str, list[float]] = {}
    for row in records:
        clusters.setdefault(str(row["opening_cluster_id"]), []).append(float(row["paired_score"]))
    if not clusters:
        return {"clusters": 0, "lower_95": None, "mean": None}
    means = [sum(v) / len(v) for v in clusters.values()]
    rng = random.Random(seed)
    draws = sorted(sum(rng.choice(means) for _ in means) / len(means) for _ in range(samples))
    return {"clusters": len(means), "mean": sum(means) / len(means),
            "lower_95": draws[max(0, int(.025 * samples) - 1)], "samples": samples}


def _score(record: GameRecord) -> float:
    return {"win": 1.0, "draw": .5, "loss": 0.0, "illegal": 0.0}[record.result]


@dataclass
class FrozenHeadToHeadRunner:
    """Experiment-local atomic runner; all executable dependencies are injected."""
    plan_path: str | Path = DEFAULT_EXECUTION_PLAN_PATH
    progress_path: str | Path = "chess-trainer/artifacts/native_reference_270m.progress.json"
    status: Any = None
    run_id: str = "native-reference-270m"
    trusted_authorizations: dict[str, dict] = field(default_factory=dict)
    stop_requested: Callable[[], bool] = lambda: False
    cleanup_hooks: tuple[Callable[[], None], ...] = ()
    workers: int = 8
    external_cost_reserve_usd: float = 0
    host_attempt_ids: tuple[str, ...] = ()
    _plan: dict = field(init=False)

    def __post_init__(self):
        self._plan = load_plan(self.plan_path)

    def _identity(self, phase: str, authorization: dict, native_runtime: dict) -> dict:
        suites = materialize_suites(self.plan_path)
        scenarios = suites[phase]
        return {"schema": SCHEMA, "phase": phase, "plan_sha256": self._plan["plan_sha256"],
                "scenario_sha256": canonical_sha256(scenarios),
                "authorization_hash": authorization["authorization_hash"],
                "native_runtime": native_runtime}

    def _load(self, identity: dict) -> dict[str, dict]:
        path = self._phase_path(identity["phase"])
        if not os.path.exists(path):
            return {}
        def no_duplicates(pairs):
            out = {}
            for key, value in pairs:
                if key in out:
                    raise ResumeIdentityError(f"duplicate JSON key in progress: {key}")
                out[key] = value
            return out
        doc = json.loads(Path(path).read_text(), object_pairs_hook=no_duplicates)
        if doc.get("identity") != identity:
            raise ResumeIdentityError("progress identity differs; refusing resume")
        games = doc.get("games", {})
        if not isinstance(games, dict) or len(games) != len(set(games)):
            raise ResumeIdentityError("invalid or duplicate completed-game records")
        for key, value in games.items():
            if (not isinstance(value, dict) or value.get("side") not in ("candidate", "incumbent")
                    or key != f"{value.get('scenario_id')}:{value.get('side')}"):
                raise ResumeIdentityError("completed game binding is malformed")
            allowed = {s["id"]: s for s in materialize_suites(self.plan_path)[identity["phase"]]}
            scenario = allowed.get(value["scenario_id"])
            result = value.get("result")
            if (scenario is None or value.get("opening_cluster_id") != scenario["opening_cluster_id"]
                    or not isinstance(result, dict) or result.get("result") not in ("win", "draw", "loss")
                    or not isinstance(result.get("plies"), int) or result["plies"] < 0
                    or not isinstance(result.get("move_uci"), list)):
                # Illegal and exception forfeits never become reusable evidence.
                raise ResumeIdentityError("persisted result fails frozen-suite validation")
        return games

    def _persist(self, identity: dict, games: dict[str, dict]) -> None:
        path = self._phase_path(identity["phase"])
        with file_lock(path):
            write_json_atomic(path, {"schema": SCHEMA, "identity": identity, "games": games})

    def _phase_path(self, phase: str) -> str:
        """Screen and confirmation are distinct resumable artifacts."""
        path = Path(self.progress_path)
        return str(path.with_name(f"{path.stem}.{phase}{path.suffix}"))

    def _claim_path(self) -> str:
        return str(Path(self.progress_path).with_suffix(".claim.json"))

    def _claim(self) -> None:
        """Exclusive paid-run claim, retained across writes but released cleanly."""
        path = self._claim_path()
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        try:
            fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
        except FileExistsError:
            try:
                old = json.loads(Path(path).read_text())
                os.kill(int(old["pid"]), 0)
            except (OSError, ValueError, KeyError, json.JSONDecodeError):
                os.unlink(path)                 # dead/reaped owner only
                return self._claim()
            raise ExecutionRefused("another live process owns this paid experiment")
        with os.fdopen(fd, "w") as stream:
            json.dump({"pid": os.getpid(), "run_id": self.run_id, "claimed_at": time.time()}, stream)

    def _release_claim(self) -> None:
        try:
            old = json.loads(Path(self._claim_path()).read_text())
            if old.get("pid") == os.getpid():
                os.unlink(self._claim_path())
        except (OSError, ValueError, json.JSONDecodeError):
            pass

    def run(self, *, phase: str, authorization: dict, native_runtime: dict,
            candidate_policy, incumbent_policy, opponent_factory) -> dict:
        if phase not in ("screen", "confirmation"):
            raise ValueError("phase must be screen or confirmation")
        auth = validate_execution_authorization(authorization, plan=self._plan,
                                                trusted_records=self.trusted_authorizations,
                                                run_id=self.run_id, phase=phase)
        owned_status = False
        if self.status is None:
            from chess_trainer.run_status import RunStatus
            self.status = RunStatus(self.run_id, "native-reference", total_steps=(
                self._plan["suite_design"].get(phase, {}).get("matched_pairs")),
                phase=f"native-270m-{phase}")
            owned_status = True
        claimed = False
        try:
            self._claim()
            claimed = True
            self.status.update(phase=f"native-270m-{phase}", force=True)
            return self._run_claimed(phase=phase, auth=auth, native_runtime=native_runtime,
                                     candidate_policy=candidate_policy, incumbent_policy=incumbent_policy,
                                     opponent_factory=opponent_factory, owned_status=owned_status)
        except BaseException as exc:
            self.status.fail(str(exc), phase=f"native-270m-{phase}")
            raise
        finally:
            if claimed:
                self._release_claim()

    def _run_claimed(self, *, phase, auth, native_runtime, candidate_policy, incumbent_policy,
                     opponent_factory, owned_status):
        identity = self._identity(phase, auth, native_runtime)
        games = self._load(identity)
        suites = materialize_suites(self.plan_path)
        self.status.update(
            step=len(self._complete_pairs(games)),
            total_steps=len(suites[phase]), phase=f"native-270m-{phase}",
            done=False, finished_at=None, note=None, force=True,
        )
        if phase == "confirmation":
            # Confirmation is gated by a completed, separately persisted screen.
            screen_identity = self._identity("screen", auth, native_runtime)
            old = self._load(screen_identity)
            if len(self._complete_pairs(old)) != len(suites["screen"]):
                raise ExecutionRefused("confirmation refused until frozen screen completes")
            if any(r["result"]["result"] == "illegal" for r in old.values()):
                raise ExecutionRefused("confirmation refused: screen contained an illegal forfeit")
            screen_pairs = self._complete_pairs(old)
            if len(screen_pairs) != len(suites["screen"]) or sum(
                p["paired_score"] for p in screen_pairs
            ) / len(screen_pairs) <= -.20:
                raise ExecutionRefused("confirmation refused: screen gross paired collapse")
        budget = DurableBudgetLedger(
            str(Path(self.progress_path).with_suffix(".budget.json")), auth,
            external_cost_reserve_usd=self.external_cost_reserve_usd,
            host_attempt_ids=self.host_attempt_ids,
        )
        stop = threading.Event()
        call_gate = threading.Lock()
        candidate = _InfrastructureStrictPolicy(
            MeteredPolicy(candidate_policy, budget), stop, call_gate
        )
        incumbent = _InfrastructureStrictPolicy(
            MeteredPolicy(incumbent_policy, budget), stop, call_gate
        )
        max_plies = self._plan["suite_design"]["max_plies_after_history"]
        persist_lock = threading.Lock()
        def one_scenario(scenario):
            """A scenario owns both fresh engine contexts and atomic side rows."""
            nonlocal games
            if stop.is_set() or self.stop_requested():
                return
            ckey, ikey = f"{scenario['id']}:candidate", f"{scenario['id']}:incumbent"
            # Reading is safe while only this runner has the paid-run claim.
            # Writes are serialised so a JSON replacement can never discard a
            # different worker's durable game.
            if ckey not in games:
                started = time.monotonic()
                with contextlib.ExitStack() as stack:
                    opponent = opponent_factory()
                    if hasattr(opponent, "__enter__"):
                        opponent = stack.enter_context(opponent)
                    elif hasattr(opponent, "close"):
                        stack.callback(opponent.close)
                    try:
                        c = play_matched_game(candidate, opponent, scenario, max_plies=max_plies)
                    except _PropagateInfrastructureFailure as exc:
                        stop.set()
                        raise EvaluationInfrastructureError(
                            f"candidate policy/provider failure in {scenario['id']}: {exc}"
                        ) from exc.error
                elapsed = time.monotonic() - started
                with persist_lock:
                    if ckey not in games:
                        games[ckey] = {"scenario_id": scenario["id"], "side": "candidate",
                                       "opening_cluster_id": scenario["opening_cluster_id"],
                                       "result": c.to_dict(), "budget": budget.metrics(),
                                       "game_seconds": elapsed}
                        self._persist(identity, games)
                if c.result == "illegal":
                    stop.set()
                    return
            if ikey not in games and not stop.is_set():
                if hasattr(incumbent_policy, "start_game"):
                    incumbent_policy.start_game(int(scenario["incumbent_rng_seed"]))
                started = time.monotonic()
                with contextlib.ExitStack() as stack:
                    opponent = opponent_factory()
                    if hasattr(opponent, "__enter__"):
                        opponent = stack.enter_context(opponent)
                    elif hasattr(opponent, "close"):
                        stack.callback(opponent.close)
                    try:
                        i = play_matched_game(incumbent, opponent, scenario, max_plies=max_plies)
                    except _PropagateInfrastructureFailure as exc:
                        stop.set()
                        raise EvaluationInfrastructureError(
                            f"incumbent policy/provider failure in {scenario['id']}: {exc}"
                        ) from exc.error
                elapsed = time.monotonic() - started
                with persist_lock:
                    if ikey not in games:
                        games[ikey] = {"scenario_id": scenario["id"], "side": "incumbent",
                                       "opening_cluster_id": scenario["opening_cluster_id"],
                                       "result": i.to_dict(), "budget": budget.metrics(),
                                       "game_seconds": elapsed}
                        self._persist(identity, games)
                if i.result == "illegal":
                    stop.set()
            if self.status:
                self.status.update(step=len(self._complete_pairs(games)), phase=f"native-270m-{phase}",
                                   metrics=budget.metrics(), force=True)
        try:
            # A worker never shares an opponent: every arm enters a fresh
            # open_frozen_opponent context.  Ledger and persistence each lock
            # their own critical section.
            max_workers = max(1, self.workers)
            scenarios = iter(suites[phase])
            with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as pool:
                pending = {
                    pool.submit(one_scenario, scenario)
                    for scenario in itertools.islice(scenarios, max_workers)
                }
                while pending:
                    done, pending = concurrent.futures.wait(
                        pending, return_when=concurrent.futures.FIRST_COMPLETED
                    )
                    try:
                        for future in done:
                            future.result()
                    except BaseException:
                        stop.set()
                        for future in pending:
                            future.cancel()
                        raise
                    for scenario in itertools.islice(scenarios, len(done)):
                        pending.add(pool.submit(one_scenario, scenario))
        finally:
            for cleanup in self.cleanup_hooks:
                cleanup()
        pairs = self._complete_pairs(games)
        report = {"schema": SCHEMA, "identity": identity, "phase": phase,
                  "completed_pairs": len(pairs), "expected_pairs": len(suites[phase]),
                  "budget": budget.metrics(), "bootstrap": clustered_bootstrap(pairs),
                  "records": games}
        if phase == "confirmation" and len(pairs) == len(suites[phase]):
            lower, mean = report["bootstrap"]["lower_95"], report["bootstrap"]["mean"]
            report["decision"] = {
                "recommend_candidate": bool(mean >= .03 and lower is not None and lower > 0),
                "criterion": "mean >= 0.03 and clustered 95% lower bound > 0",
                "limitation": "Inference is limited to the frozen 16 conventional opening clusters; repetitions are not independent openings.",
            }
        else:
            report["decision"] = {"recommend_candidate": False, "reason": "not a complete confirmation"}
        report["report_hash"] = canonical_sha256(report)
        if owned_status:
            self.status.finish("native 270M head-to-head invocation completed",
                               report_hash=report["report_hash"], metrics=budget.metrics())
        return report

    @staticmethod
    def _complete_pairs(games: dict[str, dict]) -> list[dict]:
        """Join independently durable side records into cluster bootstrap units."""
        by_scenario: dict[str, dict] = {}
        for record in games.values():
            by_scenario.setdefault(record["scenario_id"], {})[record["side"]] = record
        out = []
        for row in by_scenario.values():
            if set(row) == {"candidate", "incumbent"}:
                out.append({"opening_cluster_id": row["candidate"]["opening_cluster_id"],
                            "paired_score": _score(GameRecord(**row["candidate"]["result"]))
                            - _score(GameRecord(**row["incumbent"]["result"]))})
        return out


def _file_sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


class FrozenIncumbentPolicy:
    """Thread-local RNG wrapper for the exact frozen Tinker argmax policy."""
    def __init__(self, sampling_client, tokenizer):
        self.client, self.tokenizer, self.local = sampling_client, tokenizer, threading.local()
        self.budget_managed = True
    def start_game(self, seed: int):
        self.local.rng = random.Random(seed)
    def __call__(self, board):
        from chess_trainer.evaluate import constrained_terse_argmax
        return constrained_terse_argmax(
            self.client, board, tokenizer=self.tokenizer, opening_variance=True,
            rng=getattr(self.local, "rng", random.Random(0)),
        )


def run_production(*, authorization: dict, trusted_authorizations: dict[str, dict],
                   ssh_target: str, remote_port: int, local_port: int,
                   progress_path: str, workers: int = 8,
                   plan_path=DEFAULT_EXECUTION_PLAN_PATH,
                   identity_file: str | None = None,
                   known_hosts_file: str | None = None,
                   lambda_instance_ids: tuple[str, ...] = (),
                   external_cost_reserve_usd: float = 0) -> dict:
    """Concrete, armed binding.  It deliberately performs no launch itself."""
    from chess_trainer import checkpoints
    from chess_trainer.engine_policy import config_stamp, shipped_config
    from chess_trainer.evaluate import finishing_guard_report
    from chess_trainer.chess_native_reference_plan import open_frozen_opponent
    from chess_trainer.run_status import RunStatus

    plan = load_plan(plan_path)
    # Authorization is the first executable boundary: no tunnel, native host,
    # or provider object may be touched before this exact-record validation.
    auth = validate_execution_authorization(
        authorization, plan=plan, trusted_records=trusted_authorizations,
        run_id="native-reference-270m", phase="screen")
    if "confirmation" not in auth.get("phases", []):
        raise ExecutionRefused("authorization does not approve automatic confirmation phase")
    if not auth.get("native_gpu_execution_authorized"):
        raise ExecutionRefused("authorization does not approve native GPU candidate execution")
    if (not math.isfinite(float(external_cost_reserve_usd))
            or float(external_cost_reserve_usd) < PLANNED_EXTERNAL_COST_RESERVE_USD):
        raise ExecutionRefused(
            "production external cost reserve must be at least "
            f"${PLANNED_EXTERNAL_COST_RESERVE_USD:.2f} ($20 historical GPU "
            "+ $15.48 current A10 host maximum)"
        )
    if not lambda_instance_ids:
        raise ExecutionRefused("Lambda instance ids are mandatory for owned cleanup")
    # RunStatus is the ownership boundary. Nothing below may contact the
    # candidate host or construct/contact a provider until this lease succeeds.
    # A duplicate launcher therefore owns no supplied resources and performs
    # zero tunnel, provider, or teardown calls.
    status = RunStatus("native-reference-270m", "native-reference",
                       total_steps=32, phase="native-270m-screen")
    tunnel = None
    try:
        entry = checkpoints.get_checkpoint(plan["arms"]["incumbent"]["registry_default_id"])
        if entry is None or canonical_sha256(entry) != plan["arms"]["incumbent"]["registry_entry_canonical_sha256"]:
            raise ExecutionRefused("incumbent registry entry does not match frozen canonical hash")
        snapshot_path = Path(plan_path).parent / "policy_snapshot.json"
        pinned = next((x["sha256"] for x in plan["file_pins"]
                       if x["path"].endswith("policy_snapshot.json")), None)
        if not pinned or _file_sha256(snapshot_path) != pinned:
            raise ExecutionRefused("frozen incumbent policy snapshot hash mismatch")
        snapshot = json.loads(snapshot_path.read_text())["incumbent"]
        actual = {**config_stamp(shipped_config()), **finishing_guard_report()}
        unknown = set(snapshot) - set(actual) - {"policy"}
        expected_policy = "full-legal-set sequence-logprob scoring with opening variance and finishing guards"
        if (snapshot.get("policy") != expected_policy or unknown
                or any(actual[k] != v for k, v in snapshot.items() if k != "policy")):
            raise ExecutionRefused("environment guards/policy differ from frozen snapshot")
        if os.environ.get("CHESS_PROVIDER", "tinker").lower() != "tinker":
            raise ExecutionRefused("frozen incumbent requires the Tinker sampling client")
        # Candidate service is reachable only through an explicit SSH forward.
        if not known_hosts_file:
            raise ExecutionRefused("pinned SSH known-hosts file is mandatory")
        # Bind this A10 attempt durably before contacting it. This CLI's fixed
        # increment is reviewed only for the planned A10 price/time maximum;
        # more expensive host types require a different authorization path.
        ledger = DurableBudgetLedger(
            str(Path(progress_path).with_suffix(".budget.json")), authorization,
            external_cost_reserve_usd=external_cost_reserve_usd,
            host_attempt_ids=lambda_instance_ids,
        )
        tunnel = SSHTunnel(ssh_target, remote_port, local_port, identity_file,
                           known_hosts_file)
        tunnel.open()
        candidate = CandidateTCPPolicy(port=local_port)
        attestation = candidate.attest()
        # These values must be reviewed into the authorization because the
        # frozen plan predates candidate tree hashes.  Never infer a remote
        # identity from a host name or a mutable local path.
        required = ("candidate_source_tree_sha256", "candidate_checkpoint_tree_sha256",
                    "candidate_service_sha256", "gpu_preflight_sha256",
                    "candidate_gpu_runtime_sha256")
        if any(not authorization.get(k) for k in required):
            raise ExecutionRefused("authorization lacks candidate tree/preflight attestation pins")
        if (attestation.get("model") != "270M"
                or int(attestation.get("checkpoint_step", -1)) != 6400000
                or attestation.get("service_sha256") != authorization["candidate_service_sha256"]
                or attestation.get("source_tree_sha256") != authorization["candidate_source_tree_sha256"]
                or attestation.get("checkpoint_tree_sha256") != authorization["candidate_checkpoint_tree_sha256"]
                or attestation.get("gpu_preflight_sha256") != authorization["gpu_preflight_sha256"]
                or canonical_sha256({"jax_backend": attestation.get("jax_backend"),
                                     "jax_devices": attestation.get("jax_devices"),
                                     "model_config": attestation.get("model_config")})
                != authorization["candidate_gpu_runtime_sha256"]):
            raise ExecutionRefused("remote candidate identity does not match authorization attestation pins")
        evidence = Path(authorization["gpu_preflight_evidence"])
        if not evidence.is_file() or _file_sha256(evidence) != authorization["gpu_preflight_sha256"]:
            raise ExecutionRefused("candidate GPU preflight evidence hash mismatch")
        from chess_trainer.provider_io import make_service_client
        service = make_service_client()
        raw_client = service.create_sampling_client(model_path=entry["sampler_path"])
        runner = FrozenHeadToHeadRunner(
            plan_path=plan_path, progress_path=progress_path, workers=1,
            trusted_authorizations=trusted_authorizations,
            status=status,
            external_cost_reserve_usd=external_cost_reserve_usd,
            host_attempt_ids=lambda_instance_ids,
        )
        # This process-wide ledger is also used by the Tinker proxy.  The
        # screen has its own stricter cap; confirmation restores the reviewed
        # authorization-wide cap while preserving all settled/restart state.
        screen_cap = min(SCREEN_CAP_USD, float(authorization.get("screen_budget_usd", SCREEN_CAP_USD)))
        ledger.begin_phase("screen", ceiling_usd=screen_cap,
                           wall_seconds=min(float(authorization.get("screen_wall_seconds", SCREEN_WALL_SECONDS)),
                                            SCREEN_WALL_SECONDS))
        incumbent = FrozenIncumbentPolicy(CostCappedSamplingClient(raw_client, ledger),
                                          raw_client.get_tokenizer())
        opponent = lambda: open_frozen_opponent(plan_path)
        screen = runner.run(phase="screen", authorization=authorization,
                            native_runtime=runtime_fingerprint(), candidate_policy=candidate,
                            incumbent_policy=incumbent, opponent_factory=opponent)
        # Fail closed for adapter/history failures represented by illegal rows.
        if screen["completed_pairs"] == screen["expected_pairs"] and not any(
            r["result"]["result"] == "illegal" for r in screen["records"].values()
        ) and screen["bootstrap"]["mean"] is not None and screen["bootstrap"]["mean"] > -.20:
            ledger.ceiling = (
                min(float(authorization["hard_budget_usd"]), TOTAL_CAP_USD)
                - float(external_cost_reserve_usd)
            )
            ledger.begin_phase("confirmation", ceiling_usd=ledger.ceiling,
                               wall_seconds=TOTAL_WALL_SECONDS)
            runner.workers = max(1, workers)
            report = runner.run(phase="confirmation", authorization=authorization,
                                native_runtime=runtime_fingerprint(), candidate_policy=candidate,
                                incumbent_policy=incumbent, opponent_factory=opponent)
        else:
            report = screen
    except BaseException as exc:
        status.fail(str(exc), phase="native-270m-failed")
        raise
    finally:
        cleanup_errors = []
        if tunnel is not None:
            try:
                tunnel.close()
            except BaseException as exc:
                cleanup_errors.append(exc)
        # The runner is intentionally not a launcher, but a paid Lambda
        # candidate host supplied to it must be terminated on every exit.
        # A POST acknowledgement alone is not enough: provider listing
        # must confirm that these ids are gone.
        try:
            from chess_trainer import lambda_lab
            teardown_deadline = time.monotonic() + 180
            last_cleanup_error = None
            while True:
                # Terminate is idempotent. Even if its response is ambiguous,
                # always reconcile inventory; while an id remains visible,
                # retry termination within the same bounded window.
                try:
                    lambda_lab._api(
                        "POST", "/instance-operations/terminate",
                        {"instance_ids": list(lambda_instance_ids)}, retries=0,
                    )
                except BaseException as exc:
                    last_cleanup_error = exc
                try:
                    inventory = lambda_lab._api(
                        "GET", "/instances", retries=0
                    ).get("data") or []
                    visible = {
                        row.get("id") or row.get("instance_id")
                        for row in inventory if isinstance(row, dict)
                    }
                    if not set(lambda_instance_ids) & visible:
                        break
                except BaseException as exc:
                    last_cleanup_error = exc
                # POST + GET each have a 60-second socket timeout. Do not
                # begin another pair unless it can remain inside 3 minutes.
                if time.monotonic() >= teardown_deadline - 120:
                    raise ExecutionRefused(
                        "Lambda absence was not confirmed within the 3-minute "
                        f"teardown boundary: {last_cleanup_error or 'instance still visible'}"
                    )
                time.sleep(min(5, max(0, teardown_deadline - 120 - time.monotonic())))
        except BaseException as exc:
            cleanup_errors.append(exc)
        if cleanup_errors:
            message = "; ".join(str(exc) for exc in cleanup_errors)
            status.fail(message, phase="native-270m-cleanup-failed")
            raise cleanup_errors[0]
    status.finish("native 270M frozen comparison completed",
                  report_hash=report["report_hash"], metrics=report["budget"])
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Authorized frozen native 270M comparison")
    parser.add_argument("--authorization", required=True)
    parser.add_argument("--approval-registry", required=True,
                        help="tracked JSON mapping authorization hashes to exact documents")
    parser.add_argument("--ssh-target", required=True, help="user@Lambda-IP; tunnel is mandatory")
    parser.add_argument("--remote-port", type=int, required=True)
    parser.add_argument("--local-port", type=int, default=8765)
    parser.add_argument("--identity-file")
    parser.add_argument("--known-hosts-file", required=True,
                        help="pinned SSH host keys used for strict noninteractive resume")
    parser.add_argument("--lambda-instance-id", action="append", required=True,
                        help="candidate Lambda instance id; always terminated and provider-confirmed")
    parser.add_argument("--progress-path", default="artifacts/native_reference_270m.progress.json")
    parser.add_argument("--plan", default=str(DEFAULT_EXECUTION_PLAN_PATH))
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument(
        "--external-cost-reserve-usd", type=float, default=0,
        help=("fixed prior-GPU plus current-host maximum cost reserved from the "
              f"$100 all-in cap (A10-only planned run floor: "
              f"{PLANNED_EXTERNAL_COST_RESERVE_USD:.2f})"),
    )
    args = parser.parse_args(argv)
    authorization = json.loads(Path(args.authorization).read_text())
    approvals = json.loads(Path(args.approval_registry).read_text())
    # Permit a registry shaped either as a direct map or {"approvals": map}.
    trusted = approvals.get("approvals", approvals)
    try:
        report = run_production(authorization=authorization, trusted_authorizations=trusted,
                                ssh_target=args.ssh_target, remote_port=args.remote_port,
                                local_port=args.local_port, identity_file=args.identity_file,
                                known_hosts_file=args.known_hosts_file,
                                progress_path=args.progress_path, workers=args.workers,
                                plan_path=args.plan,
                                lambda_instance_ids=tuple(args.lambda_instance_id),
                                external_cost_reserve_usd=args.external_cost_reserve_usd)
    except Exception as exc:
        from chess_trainer.run_status import LeaseHeldError
        if isinstance(exc, LeaseHeldError):
            print(str(exc), file=__import__("sys").stderr, flush=True)
            return 3
        raise
    print(json.dumps({"report_hash": report["report_hash"], "phase": report["phase"],
                      "decision": report["decision"]}, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())