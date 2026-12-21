import chess
import hashlib
import pytest
import time
import json
import socketserver
import threading
import concurrent.futures
from pathlib import Path

from chess_trainer.chess_native_reference_plan import canonical_sha256
from chess_trainer.chess_native_reference_run import (
    ExecutionRefused, FrozenHeadToHeadRunner, HardBudget, ResumeIdentityError,
    clustered_bootstrap, gpu_parity_preflight, native_loader_options,
    CandidateTCPPolicy, CostCappedSamplingClient, DurableBudgetLedger,
    EvaluationInfrastructureError,
)


class Policy:
    def __init__(self):
        self.calls = 0
    def estimate_cost(self, board):
        return .01
    def __call__(self, board):
        self.calls += 1
        self.last_usage = {"cost_usd": .01, "tokens": 1}
        return next(iter(board.legal_moves))


def _runner(tmp_path):
    runner = object.__new__(FrozenHeadToHeadRunner)
    runner.plan_path = "ignored"
    runner.progress_path = tmp_path / "progress.json"
    class Status:
        def update(self, **kwargs): pass
        def fail(self, *args, **kwargs): pass
    runner.status = Status()
    runner.stop_requested = lambda: False
    runner.cleanup_hooks = ()
    runner._plan = {"plan_sha256": "plan", "suite_design": {"max_plies_after_history": 1}}
    runner.run_id = "native-reference-270m"
    runner.trusted_authorizations = {}
    return runner


def test_cpu_is_native_loader_default():
    assert native_loader_options() == {"JAX_PLATFORMS": "cpu"}
    assert native_loader_options(use_gpu=True)["JAX_PLATFORMS"] == "gpu"


def test_runner_defaults_to_archived_execution_plan_and_detects_default_drift():
    import chess_trainer.chess_native_reference_run as subject

    frozen_path = Path(subject.DEFAULT_EXECUTION_PLAN_PATH)
    current_path = frozen_path.with_name("evaluation_plan.json")
    authorization_path = frozen_path.with_name("execution_authorization.json")
    frozen_bytes = frozen_path.read_bytes()
    frozen = json.loads(frozen_bytes)
    current = json.loads(current_path.read_bytes())
    authorization = json.loads(authorization_path.read_bytes())

    assert hashlib.sha256(frozen_bytes).hexdigest() == (
        "85c57ea82955dd51f2343adce270491e309b419c7a933bb3477e8e03a63cde35"
    )
    assert frozen["plan_sha256"] == authorization["plan_sha256"] == (
        "b97037be6636200156db3740c4afc5168515b3f2419854f8ef36eefad726a9a1"
    )
    assert current["plan_sha256"] == (
        "875452e19477a83509afd9399594cd1f6b8ece8a8d1766d09e0ea40caba2c5b7"
    )
    assert current["plan_sha256"] != authorization["plan_sha256"]
    assert authorization["authorization_hash"] == canonical_sha256({
        key: value for key, value in authorization.items()
        if key != "authorization_hash"
    })
    approvals = json.loads(
        frozen_path.with_name("approval_registry.json").read_bytes()
    )["approvals"]
    assert approvals[authorization["authorization_hash"]] == authorization
    assert (
        subject.FrozenHeadToHeadRunner.__dataclass_fields__["plan_path"].default
        == subject.DEFAULT_EXECUTION_PLAN_PATH
    )


def test_optional_local_progress_has_frozen_phase_identity():
    import chess_trainer.chess_native_reference_run as subject

    frozen_path = Path(subject.DEFAULT_EXECUTION_PLAN_PATH)
    root = frozen_path.parents[3]
    progress_paths = {
        phase: root / "artifacts/chess_native_reference"
        / f"native_270m.progress.{phase}.json"
        for phase in ("screen", "confirmation")
    }
    if not all(path.is_file() for path in progress_paths.values()):
        pytest.skip("raw progress is restored separately from immutable evidence")
    frozen = json.loads(frozen_path.read_bytes())
    authorization = json.loads(
        frozen_path.with_name("execution_authorization.json").read_bytes()
    )
    for phase, expected_games in (("screen", 64), ("confirmation", 512)):
        progress = json.loads(progress_paths[phase].read_bytes())
        assert progress["identity"] == {
            "authorization_hash": authorization["authorization_hash"],
            "native_runtime": progress["identity"]["native_runtime"],
            "phase": phase,
            "plan_sha256": frozen["plan_sha256"],
            "scenario_sha256": frozen["suite_design"][phase]["scenario_sha256"],
            "schema": progress["identity"]["schema"],
        }
        assert len(progress["games"]) == expected_games


def test_budget_refuses_before_call():
    budget = HardBudget(.001, 10**12)
    with pytest.raises(ExecutionRefused, match="budget"):
        budget.reserve(.01)
    assert budget.calls == 0


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), float("-inf")])
def test_budget_refuses_nonfinite_estimates_and_ceilings(tmp_path, bad):
    with pytest.raises(ExecutionRefused, match="budget"):
        HardBudget(1, 10**12).reserve(bad)
    with pytest.raises(ExecutionRefused, match="budget ceiling"):
        DurableBudgetLedger(
            str(tmp_path / "bad-ceiling.json"),
            {"authorization_hash": "a", "hard_budget_usd": bad,
             "expires_at": time.time()+60, "wall_seconds": 60},
        )
    with pytest.raises(ExecutionRefused, match="finite"):
        DurableBudgetLedger(
            str(tmp_path / "bad-reserve.json"),
            {"authorization_hash": "a", "hard_budget_usd": 100,
             "expires_at": time.time()+60, "wall_seconds": 60},
            external_cost_reserve_usd=bad,
        )

    ledger = DurableBudgetLedger(
        str(tmp_path / "estimate.json"),
        {"authorization_hash": "a", "hard_budget_usd": 100,
         "expires_at": time.time()+60, "wall_seconds": 60},
    )
    with pytest.raises(ExecutionRefused, match="budget"):
        ledger.reserve(bad)


def test_cluster_bootstrap_resamples_opening_clusters():
    result = clustered_bootstrap([
        {"opening_cluster_id": "a", "paired_score": 1},
        {"opening_cluster_id": "a", "paired_score": -1},
        {"opening_cluster_id": "b", "paired_score": 0},
    ], samples=100, seed=1)
    assert result["clusters"] == 2
    assert result["mean"] == 0


def test_gpu_preflight_requires_two_boards_and_matches_moves():
    with pytest.raises(ValueError):
        gpu_parity_preflight(lambda: None, lambda: None, [chess.Board()])
    move = chess.Move.from_uci("e2e4")
    out = gpu_parity_preflight(lambda: lambda b: move, lambda: lambda b: move,
                               [chess.Board(), chess.Board()])
    assert out["passed"] and len(out["records"]) == 2


def test_resume_and_drift_rejection(tmp_path, monkeypatch):
    import chess_trainer.chess_native_reference_run as subject
    scenario = {"id": "one", "moves_uci": [], "model_is_white": True,
                "opening_cluster_id": "cluster"}
    monkeypatch.setattr(subject, "materialize_suites",
                        lambda path: {"screen": [scenario], "confirmation": [scenario]})
    runner = _runner(tmp_path)
    auth = {"schema": "chess-native-reference-execution-authorization/1",
            "plan_sha256": "plan", "approved": True, "provider_calls_authorized": True,
            "hard_budget_usd": 1, "wall_seconds": 100, "issuer": "reviewer",
            "expires_at": time.time() + 1000, "run_id": "native-reference-270m",
            "phases": ["screen", "confirmation"]}
    auth["authorization_hash"] = canonical_sha256(auth)
    runner.trusted_authorizations = {auth["authorization_hash"]: dict(auth)}
    first, second = Policy(), Policy()
    report = runner.run(phase="screen", authorization=auth, native_runtime={"image": "a"},
                        candidate_policy=first, incumbent_policy=second,
                        opponent_factory=lambda: lambda b: next(iter(b.legal_moves)))
    assert report["completed_pairs"] == 1
    before = first.calls + second.calls
    runner.run(phase="screen", authorization=auth, native_runtime={"image": "a"},
               candidate_policy=first, incumbent_policy=second,
               opponent_factory=lambda: lambda b: next(iter(b.legal_moves)))
    assert first.calls + second.calls == before
    with pytest.raises(ResumeIdentityError):
        runner.run(phase="screen", authorization=auth, native_runtime={"image": "drift"},
                   candidate_policy=first, incumbent_policy=second,
                   opponent_factory=lambda: lambda b: next(iter(b.legal_moves)))


def test_candidate_socket_attestation_and_canonical_echo():
    class Handler(socketserver.StreamRequestHandler):
        def handle(self):
            req = json.loads(self.rfile.readline())
            if req.get("op") == "attest":
                out = {"ok": True, "kind": "attestation"}
            else:
                hist = req["uci_history"]
                import hashlib
                out = {"ok": True, "uci": "e2e4", "fen": req["fen"],
                       "uci_history": hist, "history_sha256": hashlib.sha256(
                           json.dumps(hist, separators=(",", ":")).encode()).hexdigest()}
            self.wfile.write(json.dumps(out).encode() + b"\n")
    server = socketserver.TCPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.handle_request); thread.start()
    policy = CandidateTCPPolicy(port=server.server_address[1])
    assert policy.attest()["kind"] == "attestation"
    thread.join()
    thread = threading.Thread(target=server.handle_request); thread.start()
    assert policy(chess.Board()) == chess.Move.from_uci("e2e4")
    thread.join(); server.server_close()


def test_tinker_modelinput_length_is_reserved_before_forward(tmp_path):
    from tinker import types
    class Future:
        def result(self): return [0.0]
    class Client:
        called = 0
        def compute_logprobs(self, value):
            self.called += 1
            return Future()
    auth = {"authorization_hash": "a", "hard_budget_usd": 1, "expires_at": time.time()+60,
            "wall_seconds": 60}
    ledger = DurableBudgetLedger(str(tmp_path/"ledger.json"), auth)
    client = Client()
    wrapped = CostCappedSamplingClient(client, ledger)
    wrapped.compute_logprobs(types.ModelInput.from_ints([1, 2, 3])).result()
    assert client.called == 1 and ledger.metrics()["tokens"] == 3


def test_screen_phase_deadline_is_frozen_on_restart(tmp_path):
    auth = {"authorization_hash": "a", "hard_budget_usd": 100, "expires_at": time.time()+99999,
            "wall_seconds": 99999}
    path = str(tmp_path/"ledger.json")
    first = DurableBudgetLedger(path, auth)
    first.begin_phase("screen", ceiling_usd=15, wall_seconds=1)
    deadline = first.phase_deadline
    second = DurableBudgetLedger(path, auth)
    second.begin_phase("screen", ceiling_usd=15, wall_seconds=999)
    assert second.phase_deadline == deadline and second.ceiling == 15


def test_external_cost_reserve_is_persisted_and_cannot_decrease(tmp_path):
    auth = {"authorization_hash": "a", "hard_budget_usd": 100,
            "expires_at": time.time()+99999, "wall_seconds": 99999}
    path = str(tmp_path/"ledger.json")
    first = DurableBudgetLedger(path, auth, external_cost_reserve_usd=35.48)
    assert first.ceiling == pytest.approx(64.52)
    saved_deadline = first.deadline

    resumed = DurableBudgetLedger(path, auth, external_cost_reserve_usd=35.48)
    assert resumed.deadline == saved_deadline
    with pytest.raises(ExecutionRefused, match="cannot decrease"):
        DurableBudgetLedger(path, auth, external_cost_reserve_usd=20)


def test_legacy_ledger_compacts_to_pending_only_with_byte_exact_archive(tmp_path):
    auth = {"authorization_hash": "a", "hard_budget_usd": 100,
            "expires_at": time.time()+99999, "wall_seconds": 99999}
    path = tmp_path / "ledger.json"
    pending = {"state": "reserved", "estimate_usd": .25,
               "reserved_at": 123.0}
    legacy = {
        "authorization_hash": "a", "deadline": time.time() + 500,
        "reservations": {
            "done": {"state": "settled", "estimate_usd": .1,
                     "charged_usd": .1, "reserved_at": 100,
                     "settled_at": 101},
            "pending": pending,
        },
        "spent_usd": 3.5, "calls": 7, "tokens": 70,
        "latency_seconds": 8.5, "phases": {},
        "external_cost_reserve_usd": 35.48,
    }
    raw = json.dumps(legacy, indent=2).encode() + b"\n"
    path.write_bytes(raw)

    ledger = DurableBudgetLedger(
        str(path), auth, external_cost_reserve_usd=35.48
    )
    assert (tmp_path / "ledger.json.legacy-settled.json").read_bytes() == raw
    compact = json.loads(path.read_text())
    assert compact["reservations"] == {"pending": pending}
    assert {k: compact[k] for k in (
        "spent_usd", "calls", "tokens", "latency_seconds", "deadline"
    )} == {k: legacy[k] for k in (
        "spent_usd", "calls", "tokens", "latency_seconds", "deadline"
    )}

    # A reboot/reconstruction preserves the pending reservation exactly.
    resumed = DurableBudgetLedger(
        str(path), auth, external_cost_reserve_usd=35.48
    )
    assert json.loads(path.read_text())["reservations"]["pending"] == pending
    resumed.settle("pending", cost_usd=.2, tokens=2, latency_seconds=1.5)
    settled = json.loads(path.read_text())
    assert settled["reservations"] == {}
    assert settled["calls"] == 8
    assert settled["spent_usd"] == pytest.approx(3.75)
    assert settled["tokens"] == 72
    assert settled["latency_seconds"] == pytest.approx(10)
    with pytest.raises(ExecutionRefused, match="unknown or reconciled"):
        resumed.settle("pending")


def test_host_attempt_ids_require_incremental_a10_reserve(tmp_path):
    auth = {"authorization_hash": "a", "hard_budget_usd": 100,
            "expires_at": time.time()+99999, "wall_seconds": 99999}
    path = str(tmp_path / "ledger.json")
    host = "sample-2f0634457d95"
    first = DurableBudgetLedger(
        path, auth, external_cost_reserve_usd=35.48,
        host_attempt_ids=(host,),
    )
    deadline = first.deadline
    same = DurableBudgetLedger(
        path, auth, external_cost_reserve_usd=35.48,
        host_attempt_ids=(host,),
    )
    assert same.deadline == deadline
    with pytest.raises(ExecutionRefused, match="new A10 host attempt"):
        DurableBudgetLedger(
            path, auth, external_cost_reserve_usd=35.48,
            host_attempt_ids=("different-host",),
        )
    DurableBudgetLedger(
        path, auth, external_cost_reserve_usd=50.96,
        host_attempt_ids=("different-host",),
    )
    assert json.loads(open(path).read())["host_attempt_ids"] == [
        host, "different-host"
    ]


def test_production_rejects_reserve_below_reviewed_floor(monkeypatch):
    import chess_trainer.chess_native_reference_run as subject
    monkeypatch.setattr(subject, "load_plan", lambda path: {})
    monkeypatch.setattr(subject, "validate_execution_authorization",
                        lambda *args, **kwargs: {
                            "phases": ["screen", "confirmation"],
                            "native_gpu_execution_authorized": True,
                        })
    with pytest.raises(ExecutionRefused, match=r"at least \$35\.48"):
        subject.run_production(
            authorization={}, trusted_authorizations={},
            ssh_target="host", remote_port=1, local_port=2,
            progress_path="unused", known_hosts_file="known-hosts",
            lambda_instance_ids=("gpu-1",), external_cost_reserve_usd=.01,
        )


def test_transport_failure_is_failed_and_resumable_not_illegal(tmp_path, monkeypatch):
    import chess_trainer.chess_native_reference_run as subject
    scenario = {"id": "one", "moves_uci": [], "model_is_white": True,
                "opening_cluster_id": "cluster"}
    monkeypatch.setattr(subject, "materialize_suites",
                        lambda path: {"screen": [scenario], "confirmation": [scenario]})
    runner = _runner(tmp_path)

    class Status:
        def __init__(self):
            self.state = None
            self.error = None
        def update(self, **kwargs):
            self.state = "running"
        def fail(self, error, **kwargs):
            self.state, self.error = "failed", error
    runner.status = Status()
    auth = {"schema": "chess-native-reference-execution-authorization/1",
            "plan_sha256": "plan", "approved": True, "provider_calls_authorized": True,
            "hard_budget_usd": 1, "wall_seconds": 100, "issuer": "reviewer",
            "expires_at": time.time() + 1000, "run_id": "native-reference-270m",
            "phases": ["screen"]}
    auth["authorization_hash"] = canonical_sha256(auth)
    runner.trusted_authorizations = {auth["authorization_hash"]: dict(auth)}

    candidate = Policy()
    class BrokenPolicy(Policy):
        def __call__(self, board):
            self.calls += 1
            raise ConnectionError("provider transport dropped")
    broken = BrokenPolicy()
    with pytest.raises(EvaluationInfrastructureError, match="transport dropped"):
        runner.run(phase="screen", authorization=auth, native_runtime={"image": "a"},
                   candidate_policy=candidate, incumbent_policy=broken,
                   opponent_factory=lambda: lambda b: next(iter(b.legal_moves)))
    assert runner.status.state == "failed"

    progress = json.loads(
        (tmp_path / "progress.screen.json").read_text()
    )
    assert set(progress["games"]) == {"one:candidate"}
    assert progress["games"]["one:candidate"]["result"]["result"] == "draw"
    assert "game_seconds" in progress["games"]["one:candidate"]
    before = candidate.calls

    report = runner.run(
        phase="screen", authorization=auth, native_runtime={"image": "a"},
        candidate_policy=candidate, incumbent_policy=Policy(),
        opponent_factory=lambda: lambda b: next(iter(b.legal_moves)),
    )
    assert report["completed_pairs"] == 1
    assert candidate.calls == before


def test_live_lease_refusal_has_no_remote_provider_or_teardown_calls(
        tmp_path, monkeypatch):
    import chess_trainer.chess_native_reference_run as subject
    from chess_trainer import checkpoints, lambda_lab, provider_io, run_status

    snapshot = tmp_path / "policy_snapshot.json"
    snapshot.write_text(json.dumps({"incumbent": {
        "policy": "full-legal-set sequence-logprob scoring with opening variance and finishing guards"
    }}))
    entry = {"sampler_path": "tinker://frozen"}
    plan = {
        "arms": {"incumbent": {"registry_default_id": "inc",
                                "registry_entry_canonical_sha256": canonical_sha256(entry)}},
        "file_pins": [{"path": "policy_snapshot.json",
                       "sha256": subject._file_sha256(snapshot)}],
    }
    auth = {"phases": ["screen", "confirmation"],
            "native_gpu_execution_authorized": True, "hard_budget_usd": 100}
    monkeypatch.setattr(subject, "load_plan", lambda path: plan)
    monkeypatch.setattr(subject, "validate_execution_authorization",
                        lambda *args, **kwargs: auth)
    monkeypatch.setattr(checkpoints, "get_checkpoint", lambda checkpoint_id: entry)
    monkeypatch.setenv("CHESS_PROVIDER", "tinker")

    calls = {"remote": 0, "provider": 0, "teardown": 0}
    def refuse(*args, **kwargs):
        raise run_status.LeaseHeldError("live owner")
    monkeypatch.setattr(run_status, "RunStatus", refuse)
    monkeypatch.setattr(subject.SSHTunnel, "open",
                        lambda self: calls.__setitem__("remote", calls["remote"] + 1))
    monkeypatch.setattr(provider_io, "make_service_client",
                        lambda: calls.__setitem__("provider", calls["provider"] + 1))
    monkeypatch.setattr(lambda_lab, "_api",
                        lambda *args, **kwargs: calls.__setitem__(
                            "teardown", calls["teardown"] + 1))

    with pytest.raises(run_status.LeaseHeldError):
        subject.run_production(
            authorization=auth, trusted_authorizations={},
            ssh_target="host", remote_port=1, local_port=2,
            progress_path=str(tmp_path / "progress.json"),
            plan_path=tmp_path / "plan.json", known_hosts_file="known-hosts",
            lambda_instance_ids=("gpu-1",), external_cost_reserve_usd=35.48,
        )
    assert calls == {"remote": 0, "provider": 0, "teardown": 0}


def test_owned_startup_validation_failure_sets_failed_and_confirms_teardown(
        tmp_path, monkeypatch):
    import chess_trainer.chess_native_reference_run as subject
    from chess_trainer import checkpoints, lambda_lab, run_status

    events = []
    class Status:
        def __init__(self, *args, **kwargs):
            events.append("lease")
        def fail(self, error, **kwargs):
            events.append(("failed", error))
        def finish(self, *args, **kwargs):
            events.append("done")
    plan = {"arms": {"incumbent": {"registry_default_id": "missing",
                                    "registry_entry_canonical_sha256": "x"}}}
    auth = {"phases": ["screen", "confirmation"],
            "native_gpu_execution_authorized": True}
    monkeypatch.setattr(subject, "load_plan", lambda path: plan)
    monkeypatch.setattr(subject, "validate_execution_authorization",
                        lambda *args, **kwargs: auth)
    monkeypatch.setattr(run_status, "RunStatus", Status)
    monkeypatch.setattr(checkpoints, "get_checkpoint",
                        lambda checkpoint_id: events.append("checkpoint") or None)
    def api(method, path, payload=None, **kwargs):
        events.append((method, path))
        if method == "POST":
            raise TimeoutError("ambiguous terminate response")
        return {"data": []}
    monkeypatch.setattr(lambda_lab, "_api", api)

    with pytest.raises(ExecutionRefused, match="registry entry"):
        subject.run_production(
            authorization=auth, trusted_authorizations={},
            ssh_target="host", remote_port=1, local_port=2,
            progress_path=str(tmp_path / "progress.json"),
            plan_path=tmp_path / "plan.json", known_hosts_file="known-hosts",
            lambda_instance_ids=("gpu-1",), external_cost_reserve_usd=35.48,
        )
    assert events[:2] == ["lease", "checkpoint"]
    assert any(isinstance(event, tuple) and event[0] == "failed" for event in events)
    assert ("POST", "/instance-operations/terminate") in events
    assert ("GET", "/instances") in events
    assert "done" not in events


def test_cleanup_retries_terminate_while_instance_remains_visible(
        tmp_path, monkeypatch):
    import chess_trainer.chess_native_reference_run as subject
    from chess_trainer import checkpoints, lambda_lab, run_status

    class Status:
        def __init__(self, *args, **kwargs): pass
        def fail(self, *args, **kwargs): pass
    monkeypatch.setattr(subject, "load_plan", lambda path: {
        "arms": {"incumbent": {"registry_default_id": "missing",
                                "registry_entry_canonical_sha256": "x"}}
    })
    monkeypatch.setattr(subject, "validate_execution_authorization",
                        lambda *args, **kwargs: {
                            "phases": ["screen", "confirmation"],
                            "native_gpu_execution_authorized": True,
                        })
    monkeypatch.setattr(run_status, "RunStatus", Status)
    monkeypatch.setattr(checkpoints, "get_checkpoint", lambda checkpoint_id: None)
    monkeypatch.setattr(subject.time, "sleep", lambda seconds: None)
    posts = 0
    inventories = iter([
        [{"id": "gpu-1"}],
        [],
    ])
    def api(method, path, payload=None, **kwargs):
        nonlocal posts
        if method == "POST":
            posts += 1
            return {"data": {}}
        return {"data": next(inventories)}
    monkeypatch.setattr(lambda_lab, "_api", api)

    with pytest.raises(ExecutionRefused, match="registry entry"):
        subject.run_production(
            authorization={}, trusted_authorizations={},
            ssh_target="host", remote_port=1, local_port=2,
            progress_path=str(tmp_path / "progress.json"),
            lambda_instance_ids=("gpu-1",), external_cost_reserve_usd=35.48,
        )
    assert posts == 2


def test_confirmation_transport_failure_stops_queued_scenarios(
        tmp_path, monkeypatch):
    import chess_trainer.chess_native_reference_run as subject
    scenarios = [
        {"id": f"s{i}", "moves_uci": [], "model_is_white": True,
         "opening_cluster_id": f"c{i}"}
        for i in range(5)
    ]
    monkeypatch.setattr(subject, "materialize_suites",
                        lambda path: {"screen": scenarios, "confirmation": scenarios})
    runner = _runner(tmp_path)
    runner.workers = 4
    draw = {"result": "draw", "plies": 1, "model_moves": 1,
            "fallback_moves": 0, "move_uci": ["e2e4"],
            "scored_moves": 0, "blunders": 0, "severe_blunders": 0}
    screen_games = {}
    for scenario in scenarios:
        for side in ("candidate", "incumbent"):
            screen_games[f"{scenario['id']}:{side}"] = {
                "scenario_id": scenario["id"], "side": side,
                "opening_cluster_id": scenario["opening_cluster_id"],
                "result": draw,
            }
    monkeypatch.setattr(
        runner, "_load",
        lambda identity: screen_games if identity["phase"] == "screen" else {},
    )
    auth = {"schema": "chess-native-reference-execution-authorization/1",
            "plan_sha256": "plan", "approved": True, "provider_calls_authorized": True,
            "hard_budget_usd": 1, "wall_seconds": 100, "issuer": "reviewer",
            "expires_at": time.time() + 1000, "run_id": "native-reference-270m",
            "phases": ["screen", "confirmation"]}
    auth["authorization_hash"] = canonical_sha256(auth)
    runner.trusted_authorizations = {auth["authorization_hash"]: dict(auth)}

    class Broken(Policy):
        def __call__(self, board):
            self.calls += 1
            raise ConnectionError("confirmation transport dropped")
    broken = Broken()
    with pytest.raises(EvaluationInfrastructureError, match="transport dropped"):
        runner.run(
            phase="confirmation", authorization=auth,
            native_runtime={"image": "a"}, candidate_policy=broken,
            incumbent_policy=Policy(),
            opponent_factory=lambda: lambda b: next(iter(b.legal_moves)),
        )
    # At most the initially admitted worker set can already be in flight; the
    # fifth queued scenario must never fan out after the failure.
    assert 1 <= broken.calls <= runner.workers


def test_infrastructure_admission_gate_does_not_serialize_inference():
    import chess_trainer.chess_native_reference_run as subject
    entered = threading.Barrier(2, timeout=2)
    stop = threading.Event()
    gate = threading.Lock()

    class ConcurrentPolicy:
        def __call__(self, board):
            entered.wait()
            return "ok"

    strict = subject._InfrastructureStrictPolicy(ConcurrentPolicy(), stop, gate)
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
        futures = [pool.submit(strict, None) for _ in range(2)]
        assert [future.result(timeout=2) for future in futures] == ["ok", "ok"]


def test_main_returns_three_when_live_owner_holds_lease(tmp_path, monkeypatch):
    import chess_trainer.chess_native_reference_run as subject
    from chess_trainer.run_status import LeaseHeldError

    captured = {}
    authorization = tmp_path / "authorization.json"
    approvals = tmp_path / "approvals.json"
    authorization.write_text("{}")
    approvals.write_text("{}")
    def lease_held(**kwargs):
        captured.update(kwargs)
        raise LeaseHeldError("live owner")

    monkeypatch.setattr(subject, "run_production", lease_held)
    code = subject.main([
        "--authorization", str(authorization),
        "--approval-registry", str(approvals),
        "--ssh-target", "host",
        "--remote-port", "1",
        "--known-hosts-file", "known-hosts",
        "--lambda-instance-id", "gpu-1",
    ])
    assert code == 3
    assert captured["plan_path"] == str(subject.DEFAULT_EXECUTION_PLAN_PATH)