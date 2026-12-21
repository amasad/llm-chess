from __future__ import annotations

import hashlib

import pytest

from chess_trainer import chess_native_ceiling_store as ceiling_store


class MemoryStore:
    def __init__(self):
        self.objects: dict[str, bytes] = {}
        self.timeouts: list[float] = []

    def put_if_absent(self, key: str, data: bytes, *, timeout: float) -> None:
        self.timeouts.append(timeout)
        self.objects.setdefault(key, data)

    def get_bytes(self, key: str, *, timeout: float) -> bytes:
        self.timeouts.append(timeout)
        return self.objects[key]


def test_put_roundtrips_and_returns_content_pointer():
    store = MemoryStore()
    data = b'{"game":"1. e4 e5 2. Nf3"}\n'
    digest = hashlib.sha256(data).hexdigest()

    receipt = ceiling_store.put_bytes(data, "candidate-eval/games", store=store)

    assert receipt == {
        "key": f"candidate-eval/games/{digest}",
        "sha": digest,
        "bytes": len(data),
    }
    assert ceiling_store.get_bytes(receipt["key"], store=store) == data
    assert store.timeouts == [30.0, 30.0, 30.0]


def test_repeated_put_cannot_replace_existing_object():
    store = MemoryStore()
    data = b"same immutable game"

    first = ceiling_store.put_bytes(data, "pergame/run-1", store=store)
    second = ceiling_store.put_bytes(data, "pergame/run-1", store=store)

    assert second == first
    assert store.objects[first["key"]] == data


def test_existing_wrong_object_fails_roundtrip_verification():
    store = MemoryStore()
    data = b"authentic"
    digest = hashlib.sha256(data).hexdigest()
    store.objects[f"games/{digest}"] = b"corrupt"

    with pytest.raises(ceiling_store.CeilingStoreIntegrityError,
                       match="content digest mismatch"):
        ceiling_store.put_bytes(data, "games", store=store)


def test_get_rejects_corrupt_content_addressed_object():
    store = MemoryStore()
    expected = hashlib.sha256(b"expected").hexdigest()
    store.objects[f"bundles/{expected}"] = b"not expected"

    with pytest.raises(ceiling_store.CeilingStoreIntegrityError):
        ceiling_store.get_bytes(f"bundles/{expected}", store=store)


@pytest.mark.parametrize("namespace", ["", "/../../escape", "games//run", "games/a b"])
def test_namespace_must_be_safe(namespace):
    with pytest.raises(ValueError):
        ceiling_store.put_bytes(b"x", namespace, store=MemoryStore())


def test_module_has_no_eager_default_client(monkeypatch):
    monkeypatch.delenv("DEFAULT_OBJECT_STORAGE_BUCKET_ID", raising=False)
    # An injected store remains usable without credentials or a bucket.  This
    # also demonstrates that importing the module did not resolve either.
    receipt = ceiling_store.put_bytes(b"offline", "tests", store=MemoryStore())
    assert receipt["bytes"] == 7