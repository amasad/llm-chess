"""
dataset_registry -- remembering where our built training data lives
===================================================================

The mirror image of :mod:`checkpoints`, for *data* instead of *weights*.

``checkpoints.json`` maps a friendly name to a ``tinker://`` pointer so any
later process can load weights it did not train. ``datasets.json`` does the same
for cache slices: it maps a cache *key* -- the same ``(source, min_depth)`` /
``(seed, win_bias)`` identity the local cache is already keyed on -- to a copy in
object storage, plus the metadata a rebuild needs to decide whether that copy is
usable (row count, whether the source was exhausted, and the generating params).

With this in place a fresh workspace does not re-stream the ~20GB public DB or
re-probe the Syzygy tablebases: it :func:`pull`\\ s the slice from object storage
into the local cache, and the existing local-cache logic takes over. When a
build extends a slice it :func:`push`\\ es the larger version back so the next
workspace benefits too.

Like the checkpoint pointer file, ``datasets.json`` is small and *tracked in
git*, while the large slices themselves live in object storage (keyed
deterministically from the cache key, so :func:`pull` works even if a stale
registry is missing the entry). Everything here is optional: when object storage
is disabled the functions no-op and the local-only cache path is unchanged.
"""

from __future__ import annotations

import json
import os
import sys
from datetime import datetime, timezone

from chess_trainer import object_store
from chess_trainer.config import CONFIG
from chess_trainer.pointer_file import file_lock, read_json_lenient, write_json_atomic

# The small, git-tracked pointer file (sibling of checkpoints.json).
_REGISTRY_FILE = os.path.join(CONFIG.data_dir, "datasets.json")

# All dataset slices live under this prefix in the bucket, keeping them clear of
# any web/app assets that may share the same object-storage bucket.
_OBJECT_PREFIX = "chess-trainer/datasets"


def _data_key(key: str) -> str:
    """Object-storage key for a slice's JSONL body."""
    return f"{_OBJECT_PREFIX}/{key}.jsonl"


def _meta_key(key: str) -> str:
    """Object-storage key for a slice's ``.meta.json`` sidecar."""
    return f"{_OBJECT_PREFIX}/{key}.meta.json"


# --------------------------------------------------------------------------- #
# Pointer file (datasets.json)
# --------------------------------------------------------------------------- #
def get_entry(key: str) -> dict | None:
    """Return the registry entry for ``key``, or ``None``."""
    return _read_all().get(key)


def list_datasets() -> list[dict]:
    """Return every registry entry (copies, safe to mutate)."""
    return [dict(v) for v in _read_all().values()]


def _put_entry(key: str, *, rows: int, exhausted: bool, params: dict) -> dict:
    """Record/refresh the pointer for ``key`` and return the stored entry.

    Parallel dataset workers (e.g. several endgame seeds pushing at once) each
    run this read-modify-write cycle on the shared ``datasets.json``; the whole
    cycle holds a cross-process file lock so concurrent pushes cannot drop each
    other's entries.
    """
    with file_lock(_REGISTRY_FILE):
        data = _read_all()
        entry = {
            "key": key,
            "object_key": _data_key(key),
            "meta_object_key": _meta_key(key),
            "rows": rows,
            "exhausted": exhausted,
            "params": params,
            "updated": datetime.now(timezone.utc).isoformat(),
        }
        data[key] = entry
        _write_all(data)
    return entry


# --------------------------------------------------------------------------- #
# Sync (the two operations the pipelines call)
# --------------------------------------------------------------------------- #
def pull(key: str, jsonl_path: str, meta_path: str) -> bool:
    """Download a cached slice from object storage if we don't already have one.

    Acts only when object storage is enabled and the local ``jsonl_path`` is
    missing (an existing local cache is authoritative for this workspace, so we
    never clobber it). The object key is derived deterministically from ``key``,
    so this works even if the registry pointer is absent or stale; the object's
    existence is verified before downloading. The ``.meta.json`` sidecar is
    pulled too when present, and the local registry pointer is refreshed from it.

    The downloaded body is verified against the expected row count (from the
    meta sidecar, falling back to the registry pointer): a truncated/corrupted
    remote copy is deleted locally and the pull reports failure, so the caller
    regenerates instead of silently training on a bad slice. Returns ``True``
    if a (verified) slice was pulled.
    """
    if not object_store.is_enabled():
        return False
    if os.path.exists(jsonl_path):
        return False
    data_key = _data_key(key)
    if not object_store.exists(data_key):
        return False
    if not object_store.download_file(data_key, jsonl_path):
        return False

    # Best-effort: bring the meta sidecar down too (records rows/exhausted).
    exhausted = False
    meta_rows: int | None = None
    if object_store.exists(_meta_key(key)):
        object_store.download_file(_meta_key(key), meta_path)
    if os.path.exists(meta_path):
        try:
            with open(meta_path) as f:
                meta = json.load(f)
            exhausted = bool(meta.get("exhausted"))
            if isinstance(meta.get("rows"), int):
                meta_rows = meta["rows"]
        except (OSError, json.JSONDecodeError):
            pass

    rows = _count_rows(jsonl_path)

    # Verify the body we actually got against the row count the meta sidecar
    # (or, failing that, the registry pointer) promised. A mismatch means the
    # remote copy was truncated/corrupted during an earlier upload: refuse it
    # so the caller regenerates instead of training on a bad slice.
    entry = get_entry(key)
    expected = meta_rows
    if expected is None and entry is not None and isinstance(entry.get("rows"), int):
        expected = entry["rows"]
    if expected is not None and rows != expected:
        print(
            f"WARNING: pulled dataset slice {key} is corrupted "
            f"({rows} rows, expected {expected}); discarding the remote copy "
            f"and regenerating locally."
        )
        for p in (jsonl_path, meta_path):
            try:
                os.remove(p)
            except OSError:
                pass
        return False
    # Keep the local pointer honest even when it was discovered purely from
    # object storage (e.g. datasets.json wasn't committed alongside).
    if entry is None:
        _put_entry(key, rows=rows, exhausted=exhausted, params={})
    print(f"Pulled dataset slice from object storage: {key} ({rows} rows) -> {jsonl_path}")
    return True


def push(
    key: str,
    jsonl_path: str,
    meta_path: str,
    *,
    rows: int,
    exhausted: bool,
    params: dict,
) -> bool:
    """Upload a (grown) cache slice to object storage and update the pointer.

    No-op when object storage is disabled or the local slice is missing.
    Returns ``True`` only when the body and meta sidecar are both uploaded and
    the pointer is recorded.

    The push is *validated* and *ordered* so neither a bad local file nor a
    crash between uploads can leave an authoritative pointer to a missing or
    truncated remote object (task #503):

    * the local body is counted and must match the caller-claimed ``rows`` --
      a truncated local file (or broken caller row accounting) is refused
      loudly instead of mirrored behind a confident pointer;
    * the ``.meta.json`` sidecar must parse and agree with the body's row
      count (a torn meta is refused); when the sidecar is missing entirely, a
      minimal one is written via
      :func:`~chess_trainer.pointer_file.write_json_atomic` so the remote pair
      is always self-checking;
    * uploads run **meta -> body -> pointer**: any prefix of that sequence
      leaves a remote state :func:`pull` either ignores (no/old body) or
      refuses (meta and body row counts disagree). The git-tracked pointer is
      written last, only after both uploads succeeded.
    """
    if not object_store.is_enabled():
        return False
    if not os.path.exists(jsonl_path):
        return False

    actual = _count_rows(jsonl_path)
    if actual != rows:
        print(
            f"ERROR: refusing to push dataset slice {key}: local body has "
            f"{actual} rows but the caller claims {rows} ({jsonl_path}). "
            f"The file is truncated or the caller's row accounting is wrong; "
            f"mirroring it would poison every future pull.",
            file=sys.stderr,
            flush=True,
        )
        return False

    if os.path.exists(meta_path):
        try:
            with open(meta_path) as f:
                meta = json.load(f)
        except (OSError, ValueError) as e:
            print(
                f"ERROR: refusing to push dataset slice {key}: meta sidecar "
                f"{meta_path} does not parse ({e}). Torn metas must never be "
                f"mirrored; rewrite it (writers should use "
                f"pointer_file.write_json_atomic).",
                file=sys.stderr,
                flush=True,
            )
            return False
        meta_rows = meta.get("rows") if isinstance(meta, dict) else None
        if isinstance(meta_rows, int) and meta_rows != actual:
            print(
                f"ERROR: refusing to push dataset slice {key}: meta sidecar "
                f"{meta_path} says rows={meta_rows} but the body has "
                f"{actual}; that pair would refuse every future pull.",
                file=sys.stderr,
                flush=True,
            )
            return False
    else:
        # No sidecar: synthesize one so the remote pair is self-checking
        # (pull cross-checks the body against the meta's row count).
        write_json_atomic(
            meta_path, {"rows": actual, "exhausted": exhausted, "params": params}
        )

    # Meta first: it is the small file carrying the row count pull verifies
    # the body against. A crash anywhere after this upload leaves a remote
    # state pull refuses or ignores -- conservative, never authoritative.
    if not object_store.upload_file(meta_path, _meta_key(key)):
        print(
            f"WARNING: could not upload meta sidecar for dataset slice {key}; "
            f"not uploading the body or touching the pointer."
        )
        return False
    if not object_store.upload_file(jsonl_path, _data_key(key)):
        print(
            f"WARNING: could not upload dataset slice {key}; pointer left "
            f"untouched (the fresh remote meta cannot be mistaken for data -- "
            f"pull refuses on it until a later push completes)."
        )
        return False
    _put_entry(key, rows=actual, exhausted=exhausted, params=params)
    print(
        f"Pushed dataset slice to object storage: {key} "
        f"({actual} rows, exhausted={exhausted})"
    )
    return True


def ensure_pushed(key: str, jsonl_path: str, meta_path: str, *, params: dict) -> bool:
    """Verify the local slice is mirrored in object storage; push it if not.

    The regeneration path pushes as a side effect of writing the cache, but a
    run that finds the cache already complete (e.g. after an environment
    restart interrupted the previous run between finishing the cache and
    uploading it) serves from cache and would otherwise finish without ever
    pushing. Call this after serving from cache: it is a no-op when the remote
    copy exists, the registry pointer matches the local row count, *and* the
    remote body actually contains that many rows (a truncated/corrupted upload
    can leave a short body behind an accurate pointer), and a full
    :func:`push` otherwise. Returns ``True`` when the slice is known to be in
    object storage (already synced, or pushed just now).
    """
    if not object_store.is_enabled():
        return False
    if not os.path.exists(jsonl_path):
        return False
    rows = _count_rows(jsonl_path)
    entry = get_entry(key)
    if (
        entry is not None
        and entry.get("rows") == rows
        and object_store.exists(_data_key(key))
        and _remote_rows(key) == rows
    ):
        return True  # already mirrored and the remote body row count agrees

    exhausted = False
    if os.path.exists(meta_path):
        try:
            with open(meta_path) as f:
                exhausted = bool(json.load(f).get("exhausted"))
        except (OSError, json.JSONDecodeError):
            pass
    print(
        f"Dataset slice {key} missing or stale in object storage "
        f"(local rows={rows}); pushing now."
    )
    pushed = push(key, jsonl_path, meta_path, rows=rows, exhausted=exhausted, params=params)
    if not pushed:
        print(f"WARNING: could not push dataset slice {key} to object storage; it remains local-only.")
    return pushed


# --------------------------------------------------------------------------- #
# Append-only log mirroring (crawl/graded logs, not dataset slices)
# --------------------------------------------------------------------------- #
# Harvest pipelines keep restart-proof progress in gitignored append-only JSONL
# logs (e.g. the Lichess crawl log). A task merge wipes them, forcing the next
# run to redo everything already logged. These helpers mirror such logs to
# object storage: pull-on-start when missing locally, push at phase boundaries.
# The pointer entry (``log:<name>`` in datasets.json) records the mirrored line
# count so a push can never replace a longer remote copy with a shorter one.

def _log_key(name: str) -> str:
    """Object-storage key for a mirrored append-only log."""
    return f"{_OBJECT_PREFIX}/logs/{name}"


# --------------------------------------------------------------------------- #
# Corpus-build provenance (no object body, pointer entry only)
# --------------------------------------------------------------------------- #
def record_blend(name: str, report: dict) -> dict:
    """Record how a corpus's CoT blend was filled, under ``blend:<name>``.

    The CoT slice is a *scarce* input: once the blend budget outgrows the
    unique supply the builder has to repeat, shrink, or pad, and which one it
    did is not recoverable from the corpus bytes afterwards. This writes that
    decision (unique supply vs budget, fill strategy, repeats) into the
    git-tracked registry so a corpus can be explained months later without the
    build log. Entries carry no object body -- they are provenance, not data.
    """
    key = f"blend:{name}"
    with file_lock(_REGISTRY_FILE):
        data = _read_all()
        entry = {
            "key": key,
            "blend": True,
            "rows": report.get("total_rows"),
            "params": dict(report),
            "updated": datetime.now(timezone.utc).isoformat(),
        }
        data[key] = entry
        _write_all(data)
    return entry


def pull_log(name: str, path: str) -> bool:
    """Download the mirrored log ``name`` to ``path`` if missing locally.

    An existing local log is authoritative (never clobbered). Returns ``True``
    when a copy was pulled. Logs are append-only resume state, so unlike
    :func:`pull` there is no row-count rejection: even a stale/short copy only
    means a little redundant work, while discarding it would mean redoing all
    of it.
    """
    if not object_store.is_enabled():
        return False
    if os.path.exists(path):
        return False
    key = _log_key(name)
    if not object_store.exists(key):
        return False
    if not object_store.download_file(key, path):
        return False
    rows = _count_rows(path)
    entry = get_entry(f"log:{name}")
    if entry is not None and isinstance(entry.get("rows"), int) and rows < entry["rows"]:
        print(
            f"WARNING: pulled log {name} has {rows} lines but the pointer "
            f"recorded {entry['rows']}; resuming from the shorter copy anyway."
        )
    print(f"Pulled log from object storage: {name} ({rows} lines) -> {path}")
    return True


def push_log(name: str, path: str) -> bool:
    """Mirror the local append-only log at ``path`` to object storage.

    No-op when object storage is disabled or the local log is missing.
    Refuses to overwrite a remote copy that the pointer says is *longer* than
    the local file (that would destroy progress from another environment).
    Skips the upload when the pointer already records exactly this line count
    and the remote object exists. Returns ``True`` when the remote copy is
    known to be current.
    """
    if not object_store.is_enabled():
        return False
    if not os.path.exists(path):
        return False
    rows = _count_rows(path)
    key = _log_key(name)
    entry = get_entry(f"log:{name}")
    if entry is not None and isinstance(entry.get("rows"), int):
        if rows < entry["rows"] and object_store.exists(key):
            print(
                f"WARNING: refusing to push log {name}: local has {rows} lines "
                f"but the mirrored copy has {entry['rows']}; pull it first."
            )
            return False
        if rows == entry["rows"] and object_store.exists(key):
            return True  # already mirrored at this length
    if not object_store.upload_file(path, key):
        print(f"WARNING: could not push log {name} to object storage; it remains local-only.")
        return False
    with file_lock(_REGISTRY_FILE):
        data = _read_all()
        data[f"log:{name}"] = {
            "key": f"log:{name}",
            "object_key": key,
            "rows": rows,
            "log": True,
            "updated": datetime.now(timezone.utc).isoformat(),
        }
        _write_all(data)
    print(f"Pushed log to object storage: {name} ({rows} lines)")
    return True


# --------------------------------------------------------------------------- #
# Internal helpers
# --------------------------------------------------------------------------- #
def _remote_rows(key: str) -> int | None:
    """Row count of the remote JSONL body for ``key``, or ``None`` on failure.

    Downloads the body to a temp file and counts non-blank lines. This is how
    a truncated/corrupted earlier upload is caught even when the registry
    pointer records the right row count.
    """
    import tempfile

    fd, tmp = tempfile.mkstemp(suffix=".jsonl")
    os.close(fd)
    try:
        if not object_store.download_file(_data_key(key), tmp):
            return None
        return _count_rows(tmp)
    finally:
        try:
            os.remove(tmp)
        except OSError:
            pass


def _count_rows(path: str) -> int:
    """Count rows without letting the page cache OOM the container.

    Verifying a freshly pulled slice means reading every byte of it, and the
    general eval cache is ~27GB: on a 16GB cgroup the kernel cannot reclaim
    clean page cache as fast as a tight read loop dirties it, and the counting
    process is SIGKILLed while holding almost no memory of its own.
    POSIX_FADV_DONTNEED hands back the pages we are done with.
    """
    if not os.path.exists(path):
        return 0
    n = 0
    with open(path, "rb") as f:
        fd = f.fileno()
        pos = dropped = 0
        for line in f:
            pos += len(line)
            if line.strip():
                n += 1
            if pos - dropped >= 256 * 1024 * 1024:
                try:
                    os.posix_fadvise(fd, 0, pos, os.POSIX_FADV_DONTNEED)
                except OSError:
                    pass
                dropped = pos
    return n


def _read_all() -> dict:
    """Read datasets.json, recovering a valid-prefix-plus-garbage file.

    Unrecoverable corruption raises (rather than silently returning ``{}``):
    the file is git-tracked, so wiping it on the next write would quietly
    drop every dataset pointer.
    """
    return read_json_lenient(_REGISTRY_FILE, label="datasets.json")


def _write_all(data: dict) -> None:
    """Replace datasets.json only if the new bytes parse back (temp, fsync,
    verify, rename). A write that would land torn raises instead."""
    write_json_atomic(_REGISTRY_FILE, data)
