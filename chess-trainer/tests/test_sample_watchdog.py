"""Hung-session watchdog: a wedged Tinker sampling call must trip a wall-clock
timeout, recreate the sampling session, and retry (bounded) instead of
freezing a wide bench mid-half for hours."""

import time

import pytest

from chess_trainer import tinker_io
from chess_trainer.tinker_io import (
    ResilientSamplingClient,
    TinkerSampleWedgeError,
    _watchdog_call,
    run_resilient,
    save_sampler_and_get_resilient_client,
)


class FakeResilient(ResilientSamplingClient):
    """Resilient client whose raw clients are cheap stubs (no network)."""

    def __init__(self):
        super().__init__(model_path="tinker://fake/sampler_weights/x")
        self.makes = 0

    def _make(self):
        self.makes += 1
        return object()


def test_watchdog_trips_on_hang():
    with pytest.raises(TinkerSampleWedgeError):
        _watchdog_call(lambda: time.sleep(5), 0.2)


def test_watchdog_passes_result_and_errors():
    assert _watchdog_call(lambda: 42, 5) == 42
    with pytest.raises(ValueError):
        _watchdog_call(lambda: (_ for _ in ()).throw(ValueError("boom")), 5)


def test_run_resilient_recovers_with_fresh_session(monkeypatch):
    monkeypatch.setenv("TINKER_SAMPLE_TIMEOUT", "0.2")
    monkeypatch.setenv("TINKER_SAMPLE_RETRIES", "3")
    client = FakeResilient()
    calls = {"n": 0}

    def fn(raw):
        calls["n"] += 1
        if calls["n"] == 1:
            time.sleep(5)  # first attempt wedges
        return "recovered"

    assert run_resilient(client, fn) == "recovered"
    assert calls["n"] == 2
    assert client.makes == 2  # session was recreated after the wedge


def test_run_resilient_bounded_retries(monkeypatch):
    monkeypatch.setenv("TINKER_SAMPLE_TIMEOUT", "0.2")
    monkeypatch.setenv("TINKER_SAMPLE_RETRIES", "2")
    client = FakeResilient()

    def always_wedged(raw):
        time.sleep(5)

    with pytest.raises(TinkerSampleWedgeError, match="after 2 fresh-session"):
        run_resilient(client, always_wedged)
    assert client.makes == 2


def test_run_resilient_passthrough_for_plain_clients(monkeypatch):
    monkeypatch.setenv("TINKER_SAMPLE_TIMEOUT", "0.2")

    class Plain:
        pass

    plain = Plain()
    # Non-resilient clients are called directly (no watchdog, no behavior
    # change for Fireworks/River or bare Tinker clients).
    assert run_resilient(plain, lambda raw: raw) is plain


def test_reset_is_generation_guarded():
    client = FakeResilient()
    _, gen = client.client()
    assert client.reset(gen) is True
    # A stale complaint (same old generation) must not tear down the fresh one.
    assert client.reset(gen) is False
    _, gen2 = client.client()
    assert gen2 == gen + 1
    assert client.makes == 2


def test_zero_timeout_disables_watchdog(monkeypatch):
    monkeypatch.setenv("TINKER_SAMPLE_TIMEOUT", "0")
    client = FakeResilient()
    seen = {}

    def fn(raw):
        seen["raw"] = raw
        return "direct"

    assert run_resilient(client, fn) == "direct"
    assert seen["raw"] is client.client()[0]


def test_batch_sample_moves_routes_through_watchdog(monkeypatch):
    """batch_sample_moves on a resilient client must survive a wedged first
    attempt (submission or collection blocking forever)."""
    monkeypatch.setenv("TINKER_SAMPLE_TIMEOUT", "0.2")
    monkeypatch.setenv("TINKER_SAMPLE_RETRIES", "2")

    class Seq:
        tokens = [1, 2]
        logprobs = [-0.1, -0.2]

    class Resp:
        sequences = [Seq()]

    class Fut:
        def result(self):
            return Resp()

    class WedgedThenFineClient(ResilientSamplingClient):
        def __init__(self):
            super().__init__(model_path="tinker://fake")
            self.makes = 0

        def _make(self):
            self.makes += 1
            first = self.makes == 1

            class Raw:
                def sample(self, prompt, num_samples, sampling_params):
                    if first:
                        time.sleep(5)  # hung session
                    return Fut()

            return Raw()

    class Tok:
        def encode(self, text, add_special_tokens=False):
            return [7]

        def decode(self, ids):
            return "e2e4"

    client = WedgedThenFineClient()
    out = tinker_io.batch_sample_moves(
        client, Tok(), ["p"], 1,
        sampling_params=None,
    )
    assert out[0][0].text == "e2e4"
    assert client.makes == 2


def test_save_sampler_and_get_resilient_client():
    """The trainer-side helper snapshots the sampler and returns a resilient
    client bound to that path (so RL rollouts survive a hung session)."""

    class Fut:
        def result(self):
            class R:
                path = "tinker://fake/sampler_weights/rl"

            return R()

    class TC:
        def __init__(self):
            self.names = []

        def save_weights_for_sampler(self, name):
            self.names.append(name)
            return Fut()

    tc = TC()
    client = save_sampler_and_get_resilient_client(tc, "rollout-abc")
    assert isinstance(client, ResilientSamplingClient)
    assert client._model_path == "tinker://fake/sampler_weights/rl"
    assert tc.names == ["rollout-abc"]
