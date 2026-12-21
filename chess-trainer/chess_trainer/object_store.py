"""
object_store -- optional Replit object storage backend for dataset caches
=========================================================================

Weights already live remotely: Tinker keeps the actual bytes and
``checkpoints.json`` stores only ``tinker://`` *pointers* to them (see
:mod:`checkpoints`). The built training data had no such home -- the multi-GB
cache slices live under ``artifacts/cache/`` which is gitignored, so a fresh
workspace (a new task) had to rebuild them from scratch by re-streaming the
~20GB public evaluations DB or re-probing the Syzygy tablebases.

This module gives the datasets the same treatment: a thin wrapper over Replit's
object storage (App Storage) so a cache slice can be uploaded once and pulled
back in any later workspace. It is deliberately *optional* -- every function
degrades to a no-op / ``False`` when object storage is not provisioned or is
turned off (``DATASET_OBJECT_STORAGE=0``), so the local-only cache path keeps
working unchanged.

The higher-level pull/push logic and the ``datasets.json`` pointer file live in
:mod:`dataset_registry`; this module only knows how to move bytes.
"""

from __future__ import annotations

import os
from functools import lru_cache

# Values that read as "off" for a boolean-ish environment variable.
_OFF = ("0", "false", "False", "no", "No", "")


def _bucket_id() -> str | None:
    """The object-storage bucket to use, or ``None`` if none is configured.

    ``DEFAULT_OBJECT_STORAGE_BUCKET_ID`` is set by Replit when object storage is
    provisioned for the repl; ``DATASET_OBJECT_STORAGE_BUCKET`` lets a caller
    point the dataset cache at a different bucket if they want to.
    """
    return (
        os.environ.get("DATASET_OBJECT_STORAGE_BUCKET")
        or os.environ.get("DEFAULT_OBJECT_STORAGE_BUCKET_ID")
        or None
    )


@lru_cache(maxsize=1)
def _client():
    """Return a cached object-storage client, or ``None`` if unavailable.

    Never raises: a missing package or an un-provisioned bucket simply means the
    dataset cache stays local-only. The client is cached because constructing it
    authenticates through the Replit sidecar.
    """
    bucket_id = _bucket_id()
    if not bucket_id:
        return None
    try:
        from replit.object_storage import Client
    except ImportError:
        return None
    try:
        return Client(bucket_id=bucket_id)
    except Exception as e:  # pragma: no cover - environment dependent
        print(f"  (object storage unavailable: {e})")
        return None


def reset_client_cache() -> None:
    """Drop the cached client (used by tests that swap env/credentials)."""
    _client.cache_clear()


def is_enabled() -> bool:
    """True when dataset slices should be mirrored to object storage.

    Off when ``DATASET_OBJECT_STORAGE`` is set to a falsey value, or when no
    bucket/client is available (so the caller transparently falls back to the
    local-only cache).
    """
    if os.environ.get("DATASET_OBJECT_STORAGE", "1") in _OFF:
        return False
    return _client() is not None


def has_client() -> bool:
    """True when a bucket is provisioned and a client could be built.

    Unlike :func:`is_enabled` this ignores ``DATASET_OBJECT_STORAGE``: callers
    that mirror something other than dataset slices (e.g. finished-game
    records) own their own opt-out switch and must not be silenced by the
    dataset one.
    """
    return _client() is not None


def exists(key: str) -> bool:
    """True if object ``key`` is present in the bucket (False on any error)."""
    client = _client()
    if client is None:
        return False
    try:
        return bool(client.exists(key))
    except Exception:
        return False


def upload_file(local_path: str, key: str) -> bool:
    """Upload ``local_path`` to object ``key``. Returns whether it succeeded."""
    client = _client()
    if client is None:
        return False
    try:
        client.upload_from_filename(key, local_path)
        return True
    except Exception as e:
        print(f"  (object storage upload failed for {key}: {e})")
        return False


def upload_text(key: str, text: str) -> bool:
    """Upload a small text/JSON body to object ``key``. Returns success."""
    client = _client()
    if client is None:
        return False
    try:
        client.upload_from_text(key, text)
        return True
    except Exception as e:
        print(f"  (object storage text upload failed for {key}: {e})")
        return False


class ObjectStoreReadError(Exception):
    """A text read failed for a reason OTHER than the object being absent.

    Callers that use small objects as coordination state (e.g. the Lichess
    bridge lease) must be able to tell "missing" from "unknown": treating a
    transient storage error as "no lease" would let a second bridge steal a
    live account."""


def download_text(key: str) -> str | None:
    """Download object ``key`` as text.

    Tri-state: the text on success, ``None`` when the object does not exist,
    and :class:`ObjectStoreReadError` on any other failure (including no
    client -- callers that can no-op should check :func:`is_enabled` first).
    """
    client = _client()
    if client is None:
        raise ObjectStoreReadError("object storage client unavailable")
    try:
        return client.download_as_text(key)
    except Exception as e:
        if type(e).__name__ == "ObjectNotFoundError":
            return None
        raise ObjectStoreReadError(f"read of {key} failed: {e}") from e


def list_keys(prefix: str) -> list[str]:
    """List object keys under ``prefix``.

    Raises :class:`ObjectStoreReadError` when the listing cannot be performed
    (no client, or a transport failure). A merge that treats an error as "no
    objects" would silently report zero new records while data sits in the
    bucket, so this failure is never swallowed.
    """
    client = _client()
    if client is None:
        raise ObjectStoreReadError("object storage client unavailable")
    try:
        return [obj.name for obj in client.list(prefix=prefix)]
    except Exception as e:
        raise ObjectStoreReadError(f"list of {prefix} failed: {e}") from e


def download_file(key: str, local_path: str) -> bool:
    """Download object ``key`` to ``local_path``. Returns whether it succeeded."""
    client = _client()
    if client is None:
        return False
    try:
        os.makedirs(os.path.dirname(local_path) or ".", exist_ok=True)
        client.download_to_filename(key, local_path)
        return True
    except Exception as e:
        print(f"  (object storage download failed for {key}: {e})")
        return False
