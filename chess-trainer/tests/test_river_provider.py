"""Smoke tests for the River provider seam.

These run offline: no River API key or network calls are needed.
The river package does not need to be installed for these tests to pass --
they only exercise the routing logic, datum builders, and evaluate plumbing.
"""
import os

import pytest


# ---------------------------------------------------------------------------
# provider_io routing
# ---------------------------------------------------------------------------
def test_provider_routes_to_river(monkeypatch):
    monkeypatch.setenv("CHESS_PROVIDER", "river")
    import importlib
    from chess_trainer import provider_io
    importlib.reload(provider_io)
    assert provider_io.PROVIDER == "river"
    # restore
    monkeypatch.setenv("CHESS_PROVIDER", "tinker")
    importlib.reload(provider_io)


def test_is_river_path():
    from chess_trainer.provider_io import is_river_path
    assert is_river_path("river://some/path")
    assert not is_river_path("fireworks://some/path")
    assert not is_river_path("tinker://some/path")
    assert not is_river_path(None)
    assert not is_river_path("")


def test_resolve_river_inference_model():
    from chess_trainer.provider_io import resolve_river_inference_model
    assert resolve_river_inference_model("river://my/checkpoint") == "my/checkpoint"
    assert resolve_river_inference_model("tinker://something") is None
    assert resolve_river_inference_model(None) is None


# ---------------------------------------------------------------------------
# river_io datum builders (pure Python, no SDK)
# ---------------------------------------------------------------------------
def test_sft_datum_shift_and_mask():
    """River SFT datum: same shift/mask convention as Tinker."""
    from chess_trainer.river_io import build_sft_datum_from_ids

    datum = build_sft_datum_from_ids(prompt_ids=[10, 11, 12], completion_ids=[20, 21])
    # input_ids = full[:-1] = [10, 11, 12, 20]
    assert datum["input_ids"] == [10, 11, 12, 20]
    # target_tokens = full[1:] = [11, 12, 20, 21]
    assert datum["target_tokens"] == [11, 12, 20, 21]
    # weights = [0, 0, 1, 1]  (prompt masked, completion active)
    assert datum["weights"] == [0.0, 0.0, 1.0, 1.0]
    assert len(datum["input_ids"]) == len(datum["target_tokens"]) == len(datum["weights"])


def test_sft_datum_custom_weight():
    from chess_trainer.river_io import build_sft_datum_from_ids

    datum = build_sft_datum_from_ids([1, 2], [3], weight=0.5)
    assert datum["weights"] == [0.0, 0.5]


def test_rl_datum_alignment():
    """River RL datum: completion-aligned at prompt_len-1, trailing 0.0."""
    from chess_trainer.river_io import build_rl_datum

    datum = build_rl_datum(
        prompt_ids=[10, 11, 12],
        action_ids=[20, 21],
        action_logprobs=[-0.5, -0.9],
        advantage=1.5,
    )
    # input_ids = full, NOT shifted
    assert datum["input_ids"] == [10, 11, 12, 20, 21]
    assert datum["attention_mask"] == [1, 1, 1, 1, 1]
    # pad = prompt_len - 1 = 2; then action logprobs; then trailing 0.0
    import math
    lp = datum["old_logprobs"]
    assert lp == [0.0, 0.0, -0.5, -0.9, 0.0], lp
    adv = datum["advantages"]
    assert adv == [0.0, 0.0, 1.5, 1.5, 0.0], adv
    assert len(datum["input_ids"]) == len(lp) == len(adv)


def test_rl_datum_rejects_empty_logprobs():
    """build_rl_datum must raise, not silently zero-fill, when logprobs are missing."""
    from chess_trainer.river_io import build_rl_datum

    with pytest.raises(RuntimeError, match="action_logprobs"):
        build_rl_datum([1, 2], [3], action_logprobs=[], advantage=1.0)


def test_require_action_logprobs_raises_on_none():
    from chess_trainer.river_io import require_action_logprobs, Sample

    with pytest.raises(RuntimeError):
        require_action_logprobs(Sample(text="e2e4", token_ids=[1, 2], logprobs=None))


def test_require_action_logprobs_raises_on_length_mismatch():
    from chess_trainer.river_io import require_action_logprobs, Sample

    with pytest.raises(RuntimeError):
        require_action_logprobs(Sample(text="e2e4", token_ids=[1, 2], logprobs=[-0.1]))


def test_require_action_logprobs_ok():
    from chess_trainer.river_io import require_action_logprobs, Sample

    lp = require_action_logprobs(Sample(text="e2e4", token_ids=[1, 2], logprobs=[-0.3, -0.7]))
    assert lp == [-0.3, -0.7]


# ---------------------------------------------------------------------------
# Thinking-token stripping
# ---------------------------------------------------------------------------
def test_strip_thinking_removes_block():
    from chess_trainer.river_io import _strip_thinking

    assert _strip_thinking("<think>lots of reasoning</think>e2e4") == "e2e4"


def test_strip_thinking_passthrough():
    from chess_trainer.river_io import _strip_thinking

    assert _strip_thinking("e2e4") == "e2e4"


def test_strip_thinking_truncated_open_tag():
    """Model started <think> but never closed it (truncated); drop from open tag."""
    from chess_trainer.river_io import _strip_thinking

    assert _strip_thinking("<think>unfinished reasoning") == ""


def test_strip_thinking_multiline():
    from chess_trainer.river_io import _strip_thinking

    result = _strip_thinking("<think>\nline 1\nline 2\n</think>d2d4")
    assert result == "d2d4"


# ---------------------------------------------------------------------------
# evaluate.load_sampling_client under CHESS_PROVIDER=river
# ---------------------------------------------------------------------------
def _reload_river_env(monkeypatch):
    """Set up River provider environment for evaluate tests."""
    monkeypatch.setenv("CHESS_PROVIDER", "river")
    # Bypass API call in get_base_model()
    monkeypatch.setenv("RIVER_BASE_MODEL", "Qwen/Qwen3.6-35B-A3B-FP8")
    import importlib
    from chess_trainer import provider_io
    importlib.reload(provider_io)
    return importlib


def test_load_sampling_client_river_checkpoint(monkeypatch):
    """river:// checkpoint path -> RiverSamplingClient pinned to that checkpoint."""
    importlib = _reload_river_env(monkeypatch)
    from chess_trainer import checkpoints, evaluate

    monkeypatch.setattr(
        checkpoints, "resolve_sampler_path",
        lambda prefer: ("river://my/checkpoint/abc", "river_sft_sampler"),
    )

    client, service = evaluate.load_sampling_client()
    assert service is None
    # The full river:// URI is kept -- that is what session.sample accepts.
    assert client.checkpoint == "river://my/checkpoint/abc"
    assert hasattr(client, "get_tokenizer")

    monkeypatch.setenv("CHESS_PROVIDER", "tinker")
    importlib.reload(evaluate.__spec__.parent and __import__(evaluate.__spec__.parent))


def test_load_sampling_client_river_no_checkpoint(monkeypatch):
    """No checkpoint in registry -> base model fallback, checkpoint=None."""
    importlib = _reload_river_env(monkeypatch)
    from chess_trainer import checkpoints, evaluate

    monkeypatch.setattr(
        checkpoints, "resolve_sampler_path",
        lambda prefer: (None, None),
    )

    client, service = evaluate.load_sampling_client()
    assert service is None
    assert client.checkpoint is None


def test_load_sampling_client_river_non_river_path(monkeypatch):
    """Non-river:// path in registry (e.g. legacy tinker://) -> base model fallback."""
    importlib = _reload_river_env(monkeypatch)
    from chess_trainer import checkpoints, evaluate

    monkeypatch.setattr(
        checkpoints, "resolve_sampler_path",
        lambda prefer: ("tinker://run:train:0/sampler_weights/abc", "sft_sampler"),
    )

    client, service = evaluate.load_sampling_client()
    assert service is None
    # Non-river path must NOT be forwarded to the River client as a checkpoint.
    assert client.checkpoint is None


def test_load_sampling_client_river_service_is_none(monkeypatch):
    """River is stateless REST; the second return value must always be None."""
    _reload_river_env(monkeypatch)
    from chess_trainer import checkpoints, evaluate

    monkeypatch.setattr(
        checkpoints, "resolve_sampler_path",
        lambda prefer: ("river://any/path", "test"),
    )

    _, service = evaluate.load_sampling_client()
    assert service is None


# ---------------------------------------------------------------------------
# get_base_model: env override works offline; no silent fallback otherwise
# ---------------------------------------------------------------------------
def test_get_base_model_env_var_no_sdk(monkeypatch):
    """RIVER_BASE_MODEL is honoured without importing the river SDK."""
    monkeypatch.setenv("RIVER_BASE_MODEL", "some/custom-model")
    from chess_trainer import river_io
    model = river_io.get_base_model()
    assert model == "some/custom-model"


def test_get_base_model_fails_loud_when_catalog_unreachable(monkeypatch):
    """No env override + unreachable catalog must raise, not silently return a
    hard-coded default -- a transient outage once meant 'train the wrong base'
    for an entire run."""
    monkeypatch.delenv("RIVER_BASE_MODEL", raising=False)
    import chess_trainer.river_io as rio

    rio._client = None  # clear any cached client

    def _raise():
        raise ImportError("No module named 'river'")

    monkeypatch.setattr(rio, "get_client", _raise)
    with pytest.raises(RuntimeError, match="RIVER_BASE_MODEL"):
        rio.get_base_model()


def test_provider_io_routes_symbols_to_river(monkeypatch):
    """CHESS_PROVIDER=river must wire provider_io symbols to river_io
    (regression: a bad merge once let river fall through to tinker_io)."""
    monkeypatch.setenv("CHESS_PROVIDER", "river")
    import importlib
    from chess_trainer import provider_io, river_io
    importlib.reload(provider_io)

    assert provider_io.PROVIDER == "river"
    for name in ("make_service_client", "make_training_client", "sample_moves",
                 "batch_sample_moves", "make_sampling_params",
                 "require_action_logprobs", "encode", "decode",
                 "build_sft_datum", "build_sft_datum_from_ids", "build_rl_datum"):
        assert getattr(provider_io, name) is getattr(river_io, name), name

    sentinel = object()
    monkeypatch.setattr(provider_io, "_rv_get_tokenizer", lambda name=None: sentinel)
    monkeypatch.setattr(river_io, "get_base_model", lambda: "base")
    assert provider_io.get_tokenizer() is sentinel

    monkeypatch.setenv("CHESS_PROVIDER", "tinker")
    importlib.reload(provider_io)


def test_provider_io_tinker_default_routes_to_tinker(monkeypatch):
    monkeypatch.setenv("CHESS_PROVIDER", "tinker")
    import importlib
    from chess_trainer import provider_io, tinker_io
    importlib.reload(provider_io)
    assert provider_io.sample_moves is tinker_io.sample_moves
    assert provider_io.make_service_client is tinker_io.make_service_client


# ---------------------------------------------------------------------------
# make_sampling_params: terse-path thinking-token budget (regression)
# ---------------------------------------------------------------------------
def test_river_terse_sampling_budget_clears_thinking_trace(monkeypatch):
    """River models always emit a <think>...</think> prefix; the global
    max_move_tokens=8 is exhausted inside the trace, silently producing no
    move (the 12.5%-legality speed-bench bug). The terse River path must use
    a budget plausibly larger than a thinking trace opening."""
    monkeypatch.delenv("RIVER_MAX_MOVE_TOKENS", raising=False)
    from chess_trainer.config import Config
    from chess_trainer.river_io import make_sampling_params

    cfg = Config()
    assert not cfg.rl_cot and not cfg.native_thinking
    sp = make_sampling_params(cfg, temperature=0.0)
    assert sp.max_tokens >= 100, (
        f"terse River budget {sp.max_tokens} would be exhausted inside a "
        "thinking trace (original bug: max_move_tokens=8)"
    )
    # And it must NOT silently inherit the global terse budget.
    assert sp.max_tokens > cfg.max_move_tokens


def test_river_terse_sampling_has_no_stop_sequences(monkeypatch):
    """stop=["\\n"] fires on the first newline *inside* the thinking block,
    leaving an unclosed <think> that strips to an empty move. The terse
    River path must rely on max_tokens only."""
    monkeypatch.delenv("RIVER_MAX_MOVE_TOKENS", raising=False)
    from chess_trainer.config import Config
    from chess_trainer.river_io import make_sampling_params

    sp = make_sampling_params(Config(), temperature=0.0)
    assert not sp.stop, f"terse River path must have empty stop, got {sp.stop!r}"


# ---------------------------------------------------------------------------
# transport-wedge recovery: watchdog + session reset (the sampled-bench stalls)
# ---------------------------------------------------------------------------
def test_watchdog_call_raises_on_wedge():
    import threading
    from chess_trainer import river_io

    with pytest.raises(river_io.RiverSampleWedgeError):
        river_io._watchdog_call(lambda: threading.Event().wait(30), wall_secs=0.1)


def test_watchdog_call_passes_result_and_error_through():
    from chess_trainer import river_io

    assert river_io._watchdog_call(lambda: 42, wall_secs=5) == 42

    def _boom():
        raise ValueError("boom")

    with pytest.raises(ValueError, match="boom"):
        river_io._watchdog_call(_boom, wall_secs=5)


def test_reset_session_generation_guard(monkeypatch):
    """Only the first complaint about a generation tears it down; stale
    complaints (a peer already reset it) must be no-ops."""
    import time as _time
    from chess_trainer import river_io

    exits = []

    class _Ctx:
        def __exit__(self, *a):
            exits.append(1)

    monkeypatch.setattr(river_io, "_session", object())
    monkeypatch.setattr(river_io, "_session_ctx", _Ctx())
    monkeypatch.setattr(river_io, "_session_gen", 7)
    monkeypatch.setattr(river_io, "_client", None)

    river_io.reset_session("stale complaint", gen=6)  # not current -> no-op
    assert river_io._session is not None

    river_io.reset_session("current complaint", gen=7)
    assert river_io._session is None
    assert river_io._session_gen == 8
    for _ in range(100):  # teardown is async (daemon thread)
        if exits:
            break
        _time.sleep(0.02)
    assert exits


def test_sample_one_resets_and_retries_on_wedge(monkeypatch):
    """A wedged sample call must NOT be retried on the same session: the
    retry resets (with the failed generation) and runs on a fresh session."""
    import threading
    from types import SimpleNamespace
    from chess_trainer import river_io

    monkeypatch.setenv("RIVER_SAMPLE_TIMEOUT", "0.2")
    monkeypatch.setenv("RIVER_SAMPLE_WATCHDOG_GRACE", "0")
    monkeypatch.setenv("RIVER_SAMPLE_ATTEMPTS", "2")
    monkeypatch.delenv("RIVER_TEXT_PROMPT_MODELS", raising=False)

    calls: list[str] = []

    class _WedgedSession:
        def sample(self, **kw):
            calls.append("wedged")
            threading.Event().wait(30)  # never returns inside the budget

    class _GoodSession:
        def sample(self, **kw):
            calls.append("good")
            sample = SimpleNamespace(tokens=[1], logprobs=[0.0], text="e2e4")
            return [[sample]]

    resets: list = []
    sessions = [(_WedgedSession(), 1), (_GoodSession(), 2)]

    monkeypatch.setattr(
        river_io, "_acquire_session", lambda: sessions[min(len(resets), 1)]
    )
    monkeypatch.setattr(
        river_io,
        "reset_session",
        lambda reason="", gen=None: resets.append(gen),
    )

    params = SimpleNamespace(max_tokens=8, temperature=1.0, stop=None)
    out = river_io._sample_one(
        params, [1, 2, 3], 1, tokenizer=None, base_model="test-model", checkpoint=None
    )

    assert [s.text for s in out] == ["e2e4"]
    assert calls == ["wedged", "good"]
    assert resets == [1], "reset must carry the failed session's generation"
