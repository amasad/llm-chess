"""Guard tests for provider-client failure holes.

All offline: stub models/futures, no River or Tinker network calls. These
lock in the fail-loud contracts:

- base-model resolution raises on catalog outage / missing expected base
  (no silent hard-coded fallback),
- River training-session calls run under a wall clock and tear down the
  poisoned session on wedge (same lesson the eval sampler already had),
- training operations are resolved-or-asserted before status can advance,
- the RL smoke FAILS on missing logprobs instead of skip-and-continue,
- Tinker trainer futures resolve through ``await_future`` (deadline helper),
- trainer worker pools only come from ``procpool.spawn_pool`` (fork inherits
  provider/grpc state and deadlocks).
"""
import time
from pathlib import Path
from types import SimpleNamespace

import pytest


class _Tok:
    def encode(self, text, add_special_tokens=False):
        return [1, 2, 3]

    def decode(self, ids):
        return "x"


# ---------------------------------------------------------------------------
# get_base_model: fail loud, never guess
# ---------------------------------------------------------------------------
def test_get_base_model_catalog_outage_raises(monkeypatch):
    from chess_trainer import river_io as rio

    monkeypatch.delenv("RIVER_BASE_MODEL", raising=False)

    def _boom():
        raise ConnectionError("catalog down")

    monkeypatch.setattr(rio, "get_client", _boom)
    with pytest.raises(RuntimeError, match="RIVER_BASE_MODEL"):
        rio.get_base_model()


def test_get_base_model_missing_expected_base_raises(monkeypatch):
    from chess_trainer import river_io as rio

    monkeypatch.delenv("RIVER_BASE_MODEL", raising=False)
    fake = SimpleNamespace(
        get_capabilities=lambda: {"models": ["other/model-a", "other/model-b"]}
    )
    monkeypatch.setattr(rio, "get_client", lambda: fake)
    # Must raise and name what it saw -- not silently pick models[0].
    with pytest.raises(RuntimeError, match="model-a"):
        rio.get_base_model()


def test_get_base_model_env_override_unaffected(monkeypatch):
    from chess_trainer import river_io as rio

    monkeypatch.setenv("RIVER_BASE_MODEL", "pinned/base")
    assert rio.get_base_model() == "pinned/base"


# ---------------------------------------------------------------------------
# River training sampler: wall clock + session teardown on wedge
# ---------------------------------------------------------------------------
def test_session_sample_batch_wedge_raises_and_resets(monkeypatch):
    from chess_trainer import river_io as rio

    monkeypatch.setenv("RIVER_SAMPLE_TIMEOUT", "0.15")
    monkeypatch.setenv("RIVER_SAMPLE_WATCHDOG_GRACE", "0")
    resets = []
    monkeypatch.setattr(
        rio, "reset_session", lambda reason="", gen=None: resets.append(reason)
    )

    class _Handle:
        def result(self):
            time.sleep(5)  # dead channel: never returns within the wall

    class _Model:
        def submit_sample(self, **kwargs):
            return _Handle()

    params = SimpleNamespace(max_tokens=4, temperature=0.0, stop=None)
    with pytest.raises(rio.RiverSampleWedgeError):
        rio.session_sample_batch(_Model(), _Tok(), ["prompt"], params, num_samples=1)
    assert resets, "a training-sampler wedge must tear down the poisoned session"


# ---------------------------------------------------------------------------
# resolve-or-assert on training operations
# ---------------------------------------------------------------------------
def test_resolve_training_op_accepts_resolved_result():
    from chess_trainer import river_io as rio

    op = SimpleNamespace(metrics={"loss:sum": 1.0})
    assert rio.resolve_training_op(op, "forward_backward") is op


def test_resolve_training_op_resolves_pending_handle(monkeypatch):
    from chess_trainer import river_io as rio

    monkeypatch.setenv("RIVER_TRAIN_STEP_TIMEOUT", "5")
    resolved = SimpleNamespace(metrics={"loss:sum": 2.0})
    pending = SimpleNamespace(result=lambda: resolved)
    assert rio.resolve_training_op(pending, "forward_backward") is resolved


def test_resolve_training_op_rejects_missing_metrics():
    from chess_trainer import river_io as rio

    with pytest.raises(RuntimeError, match="refusing"):
        rio.resolve_training_op(SimpleNamespace(), "forward_backward")


def test_resolve_training_op_propagates_server_failure(monkeypatch):
    from chess_trainer import river_io as rio

    monkeypatch.setenv("RIVER_TRAIN_STEP_TIMEOUT", "5")

    def _fail():
        raise ValueError("operation failed server-side")

    with pytest.raises(ValueError):
        rio.resolve_training_op(SimpleNamespace(result=_fail), "optim_step")


def test_forward_backward_wedge_resets_and_raises(monkeypatch):
    from chess_trainer import river_io as rio

    monkeypatch.setenv("RIVER_TRAIN_STEP_TIMEOUT", "0.15")
    resets = []
    monkeypatch.setattr(
        rio, "reset_session", lambda reason="", gen=None: resets.append(reason)
    )

    class _Model:
        def forward_backward(self, data, loss_fn):
            time.sleep(5)  # dead channel

    with pytest.raises(rio.RiverSampleWedgeError):
        rio.forward_backward(_Model(), [{"input_ids": [1]}])
    assert resets, "a training wedge must tear down the poisoned session"


def test_optim_step_rejects_unresolved_result(monkeypatch):
    from chess_trainer import river_io as rio

    monkeypatch.setenv("RIVER_TRAIN_STEP_TIMEOUT", "5")

    class _Model:
        def optim_step(self, lr):
            return object()  # neither pending handle nor resolved result

    with pytest.raises(RuntimeError, match="refusing"):
        rio.optim_step(_Model(), 1e-5)


# ---------------------------------------------------------------------------
# Checkpoint saves: resolve-or-refuse, and a real path or nothing
# ---------------------------------------------------------------------------
def test_save_checkpoint_resolves_pending_op(monkeypatch):
    from chess_trainer import river_io as rio

    monkeypatch.setenv("RIVER_TRAIN_STEP_TIMEOUT", "5")
    resolved = SimpleNamespace(path="river://run/weights/x")

    class _Model:
        def save_weights(self, name, mode):
            return SimpleNamespace(result=lambda: resolved)  # pending handle

    assert rio.save_training_checkpoint(_Model(), "x") == "river://run/weights/x"
    assert rio.save_inference_checkpoint(_Model(), "x") == "river://run/weights/x"


def test_save_checkpoint_refuses_pathless_result(monkeypatch):
    """An unresolved/failed save must never be stringified into a pointer."""
    from chess_trainer import river_io as rio

    monkeypatch.setenv("RIVER_TRAIN_STEP_TIMEOUT", "5")

    class _Model:
        def save_weights(self, name, mode):
            return object()  # no path, no result(): not a checkpoint

    with pytest.raises(RuntimeError, match="refusing"):
        rio.save_training_checkpoint(_Model(), "x")


def test_save_checkpoint_refuses_empty_path(monkeypatch):
    from chess_trainer import river_io as rio

    monkeypatch.setenv("RIVER_TRAIN_STEP_TIMEOUT", "5")

    class _Model:
        def save_weights(self, name, mode):
            return SimpleNamespace(path="   ")

    with pytest.raises(RuntimeError, match="refusing"):
        rio.save_inference_checkpoint(_Model(), "x")


def test_save_checkpoint_propagates_failed_save(monkeypatch):
    from chess_trainer import river_io as rio

    monkeypatch.setenv("RIVER_TRAIN_STEP_TIMEOUT", "5")

    def _fail():
        raise ValueError("save failed server-side")

    class _Model:
        def save_weights(self, name, mode):
            return SimpleNamespace(result=_fail)

    with pytest.raises(ValueError):
        rio.save_inference_checkpoint(_Model(), "x")


# ---------------------------------------------------------------------------
# RL smoke: missing logprobs must FAIL the run, not shrink it
# ---------------------------------------------------------------------------
def test_run_rl_smoke_fails_on_missing_logprobs(monkeypatch):
    from chess_trainer import river_io as rio

    group = [
        rio.Sample(text="e2e4", token_ids=[5, 6], logprobs=None),
        rio.Sample(text="zzzz9", token_ids=[7, 8], logprobs=None),
    ]
    monkeypatch.setattr(rio, "session_sample_batch", lambda *a, **k: [group])
    fb_calls = []
    monkeypatch.setattr(rio, "forward_backward", lambda *a, **k: fb_calls.append(1))
    cfg = SimpleNamespace(
        rl_steps=1,
        rl_learning_rate=1e-5,
        max_move_tokens=8,
        rl_temperature=0.7,
        rl_group_size=2,
    )
    with pytest.raises(RuntimeError):
        rio.run_rl_smoke(object(), _Tok(), config=cfg)
    assert not fb_calls, "no training step may run when logprobs are missing"


# ---------------------------------------------------------------------------
# Tinker await_future: the shared raw-future deadline
# ---------------------------------------------------------------------------
def test_await_future_deadline_raises_with_label():
    from chess_trainer import tinker_io as tio

    class _Fut:
        def result(self):
            time.sleep(5)

    with pytest.raises(tio.TinkerSampleWedgeError, match="save_state"):
        tio.await_future(_Fut(), "save_state(final)", wall_secs=0.15)


def test_await_future_zero_disables_watchdog():
    from chess_trainer import tinker_io as tio

    fut = SimpleNamespace(result=lambda: "ok")
    assert tio.await_future(fut, "anything", wall_secs=0) == "ok"


def test_await_future_passthrough_result_and_errors():
    from chess_trainer import tinker_io as tio

    assert tio.await_future(SimpleNamespace(result=lambda: 42), "x", wall_secs=5) == 42

    def _boom():
        raise ValueError("provider failure")

    with pytest.raises(ValueError):
        tio.await_future(SimpleNamespace(result=_boom), "x", wall_secs=5)


def test_run_resilient_bare_client_gets_fail_loud_wall_clock(monkeypatch):
    """Bare sampling clients (no sampler path to rebuild from) must still hit
    a deadline -- fail loud instead of hanging forever on a dead transport."""
    from chess_trainer import tinker_io as tio

    monkeypatch.setenv("TINKER_SAMPLE_TIMEOUT", "0.15")

    class _BareClient:
        pass

    def _hang(client):
        time.sleep(5)

    with pytest.raises(tio.TinkerSampleWedgeError, match="bare"):
        tio.run_resilient(_BareClient(), _hang, label="batch_sample_moves")


def test_run_resilient_bare_client_passthrough_result(monkeypatch):
    from chess_trainer import tinker_io as tio

    monkeypatch.setenv("TINKER_SAMPLE_TIMEOUT", "5")
    assert tio.run_resilient(object(), lambda c: 7, label="x") == 7


# ---------------------------------------------------------------------------
# Worker pools: spawn context only, via the shared helper
# ---------------------------------------------------------------------------
def test_trainer_pools_route_through_spawn_helper():
    root = Path(__file__).resolve().parents[1] / "chess_trainer"
    offenders = []
    for path in sorted(root.rglob("*.py")):
        if path.name == "procpool.py":
            continue
        if "ProcessPoolExecutor(" in path.read_text(encoding="utf-8"):
            offenders.append(path.name)
    assert not offenders, (
        "direct ProcessPoolExecutor construction (fork inherits provider/grpc "
        f"state and deadlocks; use procpool.spawn_pool): {offenders}"
    )


def test_spawn_pool_uses_spawn_context():
    from chess_trainer.procpool import spawn_pool

    pool = spawn_pool(1)
    try:
        ctx = getattr(pool, "_mp_context", None)
        assert ctx is not None and ctx.get_start_method() == "spawn"
    finally:
        pool.shutdown(wait=False, cancel_futures=True)
