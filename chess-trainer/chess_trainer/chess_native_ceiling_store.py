"""Immutable object storage for chess-native ceiling game evidence.

Objects are named by their SHA-256 digest and are created with GCS's
``if_generation_match=0`` precondition.  A successful put is not reported until
the stored bytes have been downloaded again and verified.

The Replit/GCS imports and credential lookup are deliberately lazy: importing
this module never contacts the network.  Default operations run in a disposable
child process as a final deadline guard in addition to disabling GCS retries and
passing a request timeout.
"""

from __future__ import annotations

import hashlib
import multiprocessing
import os
import re
from typing import Protocol, TypedDict

TIMEOUT_SECONDS = 30.0
_DIGEST_RE = re.compile(r"^[0-9a-f]{64}$")
_NAMESPACE_PART_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")


class Receipt(TypedDict):
    key: str
    sha: str
    bytes: int


class CeilingStoreError(RuntimeError):
    """The evidence object could not be durably stored or read."""


class CeilingStoreTimeout(CeilingStoreError):
    """A storage operation exceeded its hard deadline."""


class CeilingStoreIntegrityError(CeilingStoreError):
    """Stored bytes did not match the content-addressed key."""


class ByteStore(Protocol):
    """Small injectable interface used by the hermetic tests."""

    def put_if_absent(self, key: str, data: bytes, *, timeout: float) -> None:
        """Create ``key`` without replacing an existing object."""

    def get_bytes(self, key: str, *, timeout: float) -> bytes:
        """Read the complete object at ``key``."""


def _bucket_id() -> str:
    bucket = (
        os.environ.get("CHESS_NATIVE_CEILING_BUCKET")
        or os.environ.get("DEFAULT_OBJECT_STORAGE_BUCKET_ID")
    )
    if not bucket:
        raise CeilingStoreError(
            "Replit object storage is not provisioned "
            "(DEFAULT_OBJECT_STORAGE_BUCKET_ID is unset)"
        )
    return bucket


def _gcs_child(connection, operation: str, bucket_id: str, key: str,
               data: bytes | None) -> None:
    """Perform one direct GCS operation and return a pickle-safe result."""
    try:
        # This is the same sidecar credential configuration used by
        # replit.object_storage, but direct Blob calls let us set retry,
        # precondition, and timeout controls that its wrapper does not expose.
        from google.auth import identity_pool
        from google.cloud import storage
        from google.api_core.exceptions import PreconditionFailed
        from replit.object_storage._config import REPLIT_ADC

        credentials = identity_pool.Credentials(**REPLIT_ADC)
        client = storage.Client(credentials=credentials, project="")
        blob = client.bucket(bucket_id).blob(key)
        if operation == "put":
            assert data is not None
            try:
                blob.upload_from_string(
                    data,
                    if_generation_match=0,
                    retry=None,
                    timeout=TIMEOUT_SECONDS,
                )
                connection.send(("ok", None))
            except PreconditionFailed:
                # Content-addressed keys make an existing object a normal,
                # idempotent case.  The caller's mandatory read-back proves it
                # is in fact the same content.
                connection.send(("ok", None))
        elif operation == "get":
            body = blob.download_as_bytes(
                retry=None,
                timeout=TIMEOUT_SECONDS,
            )
            connection.send(("ok", body))
        else:  # pragma: no cover - internal programming error
            raise ValueError(f"unknown storage operation: {operation}")
    except BaseException as exc:
        # Never include credentials or request headers in errors.  Exception
        # class + message provides actionable HTTP status information without
        # serializing an exception carrying a live request.
        connection.send(("error", f"{type(exc).__name__}: {exc}"))
    finally:
        connection.close()


def _bounded_gcs(operation: str, key: str, data: bytes | None = None):
    """Run a direct sidecar-authenticated GCS request with a hard deadline."""
    bucket = _bucket_id()
    context = multiprocessing.get_context("fork")
    parent, child = context.Pipe(duplex=False)
    process = context.Process(
        target=_gcs_child,
        args=(child, operation, bucket, key, data),
        daemon=True,
    )
    process.start()
    child.close()
    try:
        if not parent.poll(TIMEOUT_SECONDS):
            process.terminate()
            process.join(1.0)
            if process.is_alive():  # pragma: no cover - terminate is enough on Linux
                process.kill()
                process.join(1.0)
            raise CeilingStoreTimeout(
                f"object storage {operation} exceeded {TIMEOUT_SECONDS:.0f}s"
            )
        try:
            status, result = parent.recv()
        except EOFError as exc:
            raise CeilingStoreError(
                f"object storage {operation} worker exited without a result"
            ) from exc
        if status != "ok":
            raise CeilingStoreError(f"object storage {operation} failed: {result}")
        return result
    finally:
        parent.close()
        if process.is_alive():
            process.join(0.1)
        if process.is_alive():
            process.terminate()
            process.join(1.0)


class _ReplitGCSStore:
    def put_if_absent(self, key: str, data: bytes, *, timeout: float) -> None:
        if timeout != TIMEOUT_SECONDS:
            raise ValueError("the Replit backend uses the fixed hard timeout")
        _bounded_gcs("put", key, data)

    def get_bytes(self, key: str, *, timeout: float) -> bytes:
        if timeout != TIMEOUT_SECONDS:
            raise ValueError("the Replit backend uses the fixed hard timeout")
        return _bounded_gcs("get", key)


_DEFAULT_STORE = _ReplitGCSStore()


def _namespace(value: str) -> str:
    if not isinstance(value, str):
        raise TypeError("namespace must be a string")
    parts = value.strip("/").split("/")
    if not parts or any(not _NAMESPACE_PART_RE.fullmatch(part) for part in parts):
        raise ValueError(
            "namespace must be slash-separated letters, digits, '.', '_' or '-'"
        )
    return "/".join(parts)


def _expected_digest(key: str) -> str:
    digest = key.rsplit("/", 1)[-1]
    if not _DIGEST_RE.fullmatch(digest):
        raise ValueError("key is not a content-addressed SHA-256 object key")
    return digest


def get_bytes(key: str, *, store: ByteStore | None = None) -> bytes:
    """Fetch and integrity-check an object produced by :func:`put_bytes`."""
    expected = _expected_digest(key)
    backend = store or _DEFAULT_STORE
    body = backend.get_bytes(key, timeout=TIMEOUT_SECONDS)
    if not isinstance(body, bytes):
        raise CeilingStoreIntegrityError("object store returned a non-bytes body")
    actual = hashlib.sha256(body).hexdigest()
    if actual != expected:
        raise CeilingStoreIntegrityError(
            f"content digest mismatch for {key}: expected {expected}, got {actual}"
        )
    return body


def put_bytes(data: bytes, namespace: str, *,
              store: ByteStore | None = None) -> Receipt:
    """Put bytes immutably and return their portable pointer receipt.

    The key is ``<namespace>/<sha256>``.  Repeating a put is idempotent; neither
    it nor a digest collision can overwrite an existing object.
    """
    if not isinstance(data, bytes):
        raise TypeError("data must be bytes")
    digest = hashlib.sha256(data).hexdigest()
    key = f"{_namespace(namespace)}/{digest}"
    backend = store or _DEFAULT_STORE
    backend.put_if_absent(key, data, timeout=TIMEOUT_SECONDS)
    roundtrip = get_bytes(key, store=backend)
    if roundtrip != data:
        # Digest verification above is normally sufficient, but exact equality
        # makes the round-trip contract explicit even under a SHA collision.
        raise CeilingStoreIntegrityError(f"round-trip bytes mismatch for {key}")
    return {"key": key, "sha": digest, "bytes": len(data)}
