"""Smoke tests for the Fireworks provider seam.

These run offline: no Fireworks API key or network calls are needed.
"""
import os

import pytest


def test_provider_defaults_to_tinker(monkeypatch):
    monkeypatch.delenv("CHESS_PROVIDER", raising=False)
    import importlib
    from chess_trainer import provider_io
    importlib.reload(provider_io)
    assert provider_io.PROVIDER == "tinker"


def test_fireworks_sampling_client_pins_model():
    from chess_trainer.fireworks_io import FireworksSamplingClient, _client_model

    c = FireworksSamplingClient(model="accounts/acct/models/ft-abc")
    assert c.model == "accounts/acct/models/ft-abc"
    assert _client_model(c) == "accounts/acct/models/ft-abc"
    # None client -> no pinned model (falls back to env default at request time)
    assert _client_model(None) is None


def test_fireworks_client_model_isolated_between_clients():
    """Loading checkpoint B must not redirect checkpoint A's requests."""
    from chess_trainer.fireworks_io import FireworksSamplingClient

    a = FireworksSamplingClient(model="accounts/acct/models/ft-a")
    b = FireworksSamplingClient(model="accounts/acct/models/ft-b")
    assert a.model == "accounts/acct/models/ft-a"
    assert b.model == "accounts/acct/models/ft-b"


def test_load_sampling_client_fireworks_returns_client_with_tokenizer(monkeypatch):
    """CHESS_PROVIDER=fireworks eval startup: the returned client must expose
    get_tokenizer() (evaluate.main calls it unconditionally)."""
    monkeypatch.setenv("CHESS_PROVIDER", "fireworks")
    import importlib
    from chess_trainer import provider_io
    importlib.reload(provider_io)

    from chess_trainer import checkpoints, evaluate
    from chess_trainer import fireworks_io

    monkeypatch.setattr(
        checkpoints, "resolve_sampler_path",
        lambda prefer: ("fireworks://accounts/acct/models/ft-abc", "test"),
    )
    # Avoid the HuggingFace download in the smoke test.
    monkeypatch.setattr(fireworks_io, "get_tokenizer", lambda *a, **k: object())

    client, service = evaluate.load_sampling_client()
    assert client is not None
    assert client.model == "accounts/acct/models/ft-abc"
    assert hasattr(client, "get_tokenizer")
    assert client.get_tokenizer() is not None
    assert service is None

    # Restore the tinker default for other tests.
    monkeypatch.setenv("CHESS_PROVIDER", "tinker")
    importlib.reload(provider_io)


def test_resolve_model_for_path_schemes(monkeypatch):
    """Only fireworks:// paths pin a checkpoint; other schemes fall back."""
    from chess_trainer.fireworks_io import resolve_model_for_path

    monkeypatch.setenv("FIREWORKS_MODEL", "accounts/acct/deployments/dep-1")
    # fireworks:// pins the checkpoint
    assert resolve_model_for_path(
        "fireworks://accounts/acct/models/ft-x"
    ) == "accounts/acct/models/ft-x"
    # tinker:// must NOT be passed through as a Fireworks model
    assert resolve_model_for_path(
        "tinker://run:train:0/sampler_weights/abc"
    ) == "accounts/acct/deployments/dep-1"
    # absent path -> configured default
    assert resolve_model_for_path(None) == "accounts/acct/deployments/dep-1"


def test_load_sampling_client_fireworks_with_tinker_checkpoint(monkeypatch):
    """Mixed registry: provider=fireworks + tinker:// checkpoint must fall back
    to the configured Fireworks model, never pin the tinker path."""
    monkeypatch.setenv("CHESS_PROVIDER", "fireworks")
    monkeypatch.setenv("FIREWORKS_MODEL", "accounts/acct/deployments/dep-1")
    import importlib
    from chess_trainer import provider_io
    importlib.reload(provider_io)

    from chess_trainer import checkpoints, evaluate, fireworks_io

    monkeypatch.setattr(
        checkpoints, "resolve_sampler_path",
        lambda prefer: ("tinker://run:train:0/sampler_weights/abc", "legacy"),
    )
    monkeypatch.setattr(fireworks_io, "get_tokenizer", lambda *a, **k: object())

    client, service = evaluate.load_sampling_client()
    assert client.model == "accounts/acct/deployments/dep-1"
    assert service is None

    monkeypatch.setenv("CHESS_PROVIDER", "tinker")
    importlib.reload(provider_io)


def test_server_engine_client_fireworks_with_tinker_checkpoint(monkeypatch):
    """Server client loading: a legacy tinker:// registry entry under
    provider=fireworks pins the configured default model, not the tinker path."""
    monkeypatch.setenv("FIREWORKS_MODEL", "accounts/acct/deployments/dep-1")
    from chess_trainer.fireworks_io import (
        FireworksSamplingClient,
        resolve_model_for_path,
    )

    # This mirrors exactly what server._get_engine_client does on the
    # fireworks branch for a legacy entry.
    client = FireworksSamplingClient(
        model=resolve_model_for_path("tinker://run:train:0/sampler_weights/abc")
    )
    assert client.model == "accounts/acct/deployments/dep-1"


def test_convert_dataset_format(tmp_path):
    import json
    from chess_trainer.fireworks_io import convert_dataset_to_fireworks_format

    src = tmp_path / "src.jsonl"
    src.write_text(json.dumps({"prompt": "P", "completion": " e2e4\n"}) + "\n")
    dst = tmp_path / "dst.jsonl"
    n = convert_dataset_to_fireworks_format(str(src), str(dst))
    assert n == 1
    row = json.loads(dst.read_text())
    msgs = row["messages"]
    assert [m["role"] for m in msgs] == ["system", "user", "assistant"]
    assert msgs[1]["content"] == "P"
    assert msgs[2]["content"] == " e2e4\n"


def test_provider_get_tokenizer_routes_to_fireworks(monkeypatch):
    """CHESS_PROVIDER=fireworks: provider_io.get_tokenizer must call the
    Fireworks tokenizer path (regression: a bad merge once routed it to
    undefined River symbols, raising NameError at runtime)."""
    monkeypatch.setenv("CHESS_PROVIDER", "fireworks")
    import importlib
    from chess_trainer import provider_io, fireworks_io
    importlib.reload(provider_io)

    sentinel = object()
    monkeypatch.setattr(provider_io, "_fw_get_tokenizer", lambda name=None: sentinel)
    assert provider_io.get_tokenizer() is sentinel
    assert provider_io.get_tokenizer(training_client=object(), model_name="Qwen/Qwen3-8B") is sentinel

    monkeypatch.setenv("CHESS_PROVIDER", "tinker")
    importlib.reload(provider_io)
