"""
pointer_file -- crash-safe read/write for the small JSON pointer files
======================================================================

``checkpoints.json`` and ``datasets.json`` are tiny but *load-bearing*: every
trainer, the benchmark, and the live web server read them. During one 19-hour
value-lane run, a shorter rewrite over a longer file left trailing "extra
data" after the valid JSON document, and every subsequent read crashed with
``JSONDecodeError`` -- killing the SFT finalizer and the benchmark right after
the training had finished.

Two defenses live here so both pointer files share them:

* :func:`write_json_atomic` -- write to a temp file in the same directory,
  flush + fsync, **re-read and parse that temp file**, and only then
  ``os.replace``. Readers see either the old file or the new one, never a torn
  mix; a crash mid-write cannot destroy the old contents; and a document that
  does not parse back can never reach the destination (so a torn write can
  never be committed to git).

* :func:`read_json_lenient` -- if a file *does* end up with a valid JSON
  prefix followed by garbage (the historical failure mode), recover the prefix
  with ``json.JSONDecoder().raw_decode``, keep a ``.corrupt`` copy of the
  original bytes, and warn loudly instead of crashing. Truly unparseable files
  still raise: silently returning ``{}`` would let a later save wipe the
  registry.
"""

from __future__ import annotations

import fcntl
import json
import math
import os
import sys
import tempfile
from contextlib import contextmanager


@contextmanager
def file_lock(path: str):
    """Serialize read-modify-write cycles on a pointer file across processes.

    Parallel dataset workers (and trainer lanes) each do a read -> modify ->
    write cycle on the same small JSON file. Each *write* is atomic, but two
    unlocked cycles can interleave and silently drop each other's entries.
    Hold this advisory ``flock`` (a ``.lock`` sibling of ``path``) for the
    whole cycle; the kernel releases it if the process dies while holding it.
    """
    directory = os.path.dirname(path)
    if directory:
        os.makedirs(directory, exist_ok=True)
    with open(path + ".lock", "w") as lock_f:
        fcntl.flock(lock_f, fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(lock_f, fcntl.LOCK_UN)


def read_json_lenient(path: str, *, label: str | None = None) -> dict:
    """Read a JSON object file, tolerating a valid-prefix-plus-garbage tail.

    Returns ``{}`` if the file does not exist. If the file starts with a valid
    JSON document but has trailing junk (e.g. remnants of a longer previous
    version after a non-truncating write), the valid prefix is returned, the
    original bytes are preserved beside the file as ``<path>.corrupt`` (so the
    dropped tail can still be inspected/recovered by hand), and a loud warning
    is printed. If not even a prefix parses, the original ``JSONDecodeError``
    is raised -- that file needs human attention, and pretending it is empty
    could erase the registry on the next write.
    """
    if not os.path.exists(path):
        return {}
    with open(path) as f:
        text = f.read()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass
    try:
        obj, end = json.JSONDecoder().raw_decode(text)
    except json.JSONDecodeError:
        # Not even a prefix parses: mid-document syntax damage (a stray brace,
        # a missing comma between entries). Refuse loudly -- returning {} here
        # would let the next write silently drop every entry in a git-tracked
        # pointer file.
        backup = _preserve_corrupt(path, text)
        print(
            f"ERROR: {label or path} is not parseable JSON and no valid prefix "
            f"could be recovered; refusing to read it as empty (that would drop "
            f"every entry on the next write). Original bytes preserved at "
            f"{backup}; repair the file by hand.",
            file=sys.stderr,
            flush=True,
        )
        raise
    tail = text[end:]
    backup = _preserve_corrupt(path, text)
    print(
        f"WARNING: {label or path} contained {len(tail)} bytes of trailing "
        f"garbage after a valid JSON document; recovered the valid prefix "
        f"(original bytes kept at {backup}). "
        f"(Likely a non-atomic/racing write from an older version.)",
        file=sys.stderr,
        flush=True,
    )
    if not isinstance(obj, dict):
        raise ValueError(f"{label or path}: recovered JSON prefix is not an object")
    return obj


def _preserve_corrupt(path: str, text: str) -> str:
    """Keep a copy of unparseable pointer-file bytes next to the file.

    Best-effort and never fatal: the point is that a lenient recovery (or a
    hand repair after a hard failure) can never be the *only* copy of what was
    on disk. The name is stable per corruption so repeated reads do not litter
    the directory.
    """
    backup = f"{path}.corrupt"
    try:
        if os.path.exists(backup):
            with open(backup) as f:
                if f.read() == text:
                    return backup
            backup = f"{path}.corrupt.{int(os.stat(path).st_mtime)}"
        with open(backup, "w") as f:
            f.write(text)
    except OSError:
        return "<could not write backup>"
    return backup


def _sanitize_json(obj):
    """Replace non-finite floats (NaN/Infinity) with None, recursively."""
    if isinstance(obj, float) and not math.isfinite(obj):
        return None
    if isinstance(obj, dict):
        return {k: _sanitize_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize_json(v) for v in obj]
    return obj


def sanitize_json(obj):
    """Public NaN/Infinity -> ``None`` sanitizer (recursive; tuples become lists).

    For callers that need the sanitized *object* (e.g. to keep an in-memory
    row consistent with what :func:`dumps_safe` will serialize)."""
    return _sanitize_json(obj)


def dumps_safe(obj, **kwargs) -> str:
    """``json.dumps`` for durable artifacts: non-finite floats become ``null``.

    Python's default ``json.dumps`` happily emits bare ``NaN``/``Infinity``,
    which is not JSON: ``JSON.parse`` (the learn artifact, any Node tooling)
    rejects the whole document, and lenient readers silently fall back to
    empty. Any writer of a durable JSON artifact -- jsonl record rows,
    mirrored objects, report lines -- should serialize through this (or
    :func:`write_json_atomic` for whole files) so one stray non-finite metric
    cannot poison a file that outlives the process. ``allow_nan=False`` is the
    backstop: if something non-finite survives sanitization, the write fails
    loudly instead of emitting invalid JSON.

    Keyword arguments (``sort_keys``, ``default``, ``indent`` ...) pass
    through to ``json.dumps``; sanitization happens first, so a ``default=``
    hook never sees the raw NaN.
    """
    return json.dumps(_sanitize_json(obj), allow_nan=False, **kwargs)


class PointerFileWriteError(RuntimeError):
    """A pointer-file write did not survive a parse-back check."""


def write_json_atomic(path: str, data: dict) -> None:
    """Atomically replace ``path`` with ``data`` (temp file, fsync, rename).

    The temp file name is unique per write (``tempfile.mkstemp`` in the same
    directory): with a shared ``.tmp`` name, two concurrent writers can race --
    one renames the temp file away and the other's ``os.replace`` crashes with
    ``FileNotFoundError``. The pointer-file callers additionally serialize via
    an flock, but this helper must be safe on its own.

    Non-finite floats are sanitized to ``null``: Python happily serializes
    ``NaN``/``Infinity``, but they are not valid JSON -- a Node reader
    (``JSON.parse``) chokes and the learn-site content pipeline silently drops
    the whole registry. A stray NaN metric must not poison the file (or crash
    a 19h run's final write), so it becomes ``null``; ``allow_nan=False`` is
    the backstop.

    The rename is *gated on the bytes parsing back*: the serialized document is
    validated in memory, written, fsynced, and then re-read from disk and
    parsed before ``os.replace`` runs. ``datasets.json``/``checkpoints.json``
    are git-tracked, and a torn document has reached a commit before (a stray
    brace, a missing comma between entries); if anything about this write is
    not a complete, parseable document the destination is left untouched and
    :class:`PointerFileWriteError` is raised instead.
    """
    data = _sanitize_json(data)
    # Serialize first: a document that cannot be produced at all must not
    # truncate the existing file.
    text = json.dumps(data, indent=2, allow_nan=False)
    try:
        json.loads(text)
    except json.JSONDecodeError as e:  # pragma: no cover - json.dumps is sane
        raise PointerFileWriteError(
            f"refusing to write {path}: serialized document does not parse back ({e})"
        ) from e

    directory = os.path.dirname(path)
    os.makedirs(directory, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=directory, prefix=os.path.basename(path) + ".", suffix=".tmp")
    try:
        with os.fdopen(fd, "w") as f:
            f.write(text)
            f.flush()
            os.fsync(f.fileno())
        # Verify what actually landed on disk (short write, full disk, bad
        # filesystem) BEFORE it becomes the pointer file.
        with open(tmp) as f:
            written = f.read()
        if written != text:
            raise PointerFileWriteError(
                f"refusing to publish {path}: temp file is {len(written)} bytes, "
                f"expected {len(text)} (short/torn write)"
            )
        try:
            json.loads(written)
        except json.JSONDecodeError as e:
            raise PointerFileWriteError(
                f"refusing to publish {path}: written document does not parse ({e})"
            ) from e
        os.replace(tmp, path)
    except BaseException:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise


def update_json_atomic(path: str, mutate, *, label: str | None = None) -> dict:
    """Read-modify-write a JSON object file under the cross-process lock.

    ``mutate(doc) -> dict | None`` receives the document currently on disk (a
    fresh read inside the lock; ``{}`` when the file is absent) and either
    mutates it in place or returns a replacement. The result is published with
    :func:`write_json_atomic`, so the whole cycle is both *serialized* (no
    lost updates when several lanes touch one campaign doc) and *atomic* (no
    torn document ever becomes the file). Returns the published document.

    This is the missing half of the pointer-file contract: ``write_json_atomic``
    alone makes each write safe, but two unlocked read-modify-write cycles can
    still interleave and drop each other's fields -- which is exactly what
    parallel arm lanes do to a campaign document.
    """
    with file_lock(path):
        doc = read_json_lenient(path, label=label)
        out = mutate(doc)
        if out is None:
            out = doc
        if not isinstance(out, dict):
            raise PointerFileWriteError(
                f"refusing to write {path}: mutate() produced "
                f"{type(out).__name__}, not a JSON object")
        write_json_atomic(path, out)
        return out


def append_marked_text_once(path: str, record_key: str, text: str) -> None:
    """Atomically append a marker-keyed text block at most once.

    A process may be interrupted after publishing a human-readable run note
    but before committing its state transition.  Replaying finalization must
    not duplicate the note, and readers should never observe a torn rewrite.
    """
    marker = f"<!-- {record_key} -->"
    current = ""
    if os.path.exists(path):
        with open(path) as f:
            current = f.read()
        if marker in current:
            return
    directory = os.path.dirname(path) or "."
    os.makedirs(directory, exist_ok=True)
    fd, tmp = tempfile.mkstemp(
        dir=directory,
        prefix=os.path.basename(path) + ".",
        suffix=".tmp",
    )
    try:
        with os.fdopen(fd, "w") as f:
            f.write(current)
            f.write(f"{marker}\n{text}")
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    except BaseException:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise
