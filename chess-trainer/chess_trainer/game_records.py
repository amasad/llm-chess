"""
game_records -- durable record of real games, across environments
=================================================================

Finished *real* games (a human against the web app, task #391) are training
data we can never re-create: unlike self-play, the opponent distribution is
gone the moment the row is lost. :func:`chess_trainer.run_status.append_bench`
writes those rows to a local append-only jsonl, which is enough in the
workspace and useless in a deployment -- the published app runs on a VM whose
filesystem the workspace cannot see and which is wiped on every redeploy. The
games that matter most (played by actual visitors, not by us in the preview)
were exactly the ones being thrown away.

This module gives each finished game a second home in object storage, so the
record survives redeploys and can be merged into the workspace before a
harvest:

* :func:`record` appends the row locally *and* mirrors it remotely;
* :func:`pull` lists the mirrored rows and merges the ones the local jsonl is
  missing.

**One object per game, never one shared file.** There are at least two writers
(the deployed VM and the dev workspace, plus briefly two VMs during a rolling
redeploy) and they never see each other's local jsonl. Mirroring the whole log
-- the ``dataset_registry.push_log`` pattern -- would make the last writer
clobber the other's games. Individual immutable objects under a per-run prefix
make concurrent writers merge instead of race.

Mirroring is best-effort and off the request path: a failed or slow upload must
never affect a game in progress. ``GAME_RECORDS_OBJECT_STORAGE=0`` turns the
remote copy off and leaves the local jsonl untouched.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import sys
import threading

from chess_trainer import object_store
from chess_trainer import pointer_file
from chess_trainer import run_status

# Keys look like ``game_records/<run>/<ts>-<digest8>.json``. The timestamp
# prefix keeps a listing in rough chronological order; the digest makes the key
# unique without a counter (which two writers could not agree on).
OBJECT_PREFIX = "game_records"

_OFF = ("0", "false", "False", "no", "No", "")


def is_enabled() -> bool:
    """True when finished games should be mirrored to object storage."""
    if os.environ.get("GAME_RECORDS_OBJECT_STORAGE", "1") in _OFF:
        return False
    return object_store.has_client()


def row_digest(row: dict) -> str:
    """Stable content id for a record row.

    Identity is the row's own content, not its object key: the process that
    mirrors a game also wrote it to the local jsonl, so a later :func:`pull` in
    that same workspace has to recognise the row it already has. Both sides
    hash the same canonical form -- the NaN-sanitized safe dump -- so the
    comparison holds across environments *and* across the NaN->null rewrite
    (a row that carried a bare NaN hashes the same as its mirrored null form;
    finite rows hash exactly as they did before sanitization existed).
    """
    return hashlib.sha1(
        pointer_file.dumps_safe(row, sort_keys=True, default=str).encode()
    ).hexdigest()


def _object_key(run: str, row: dict) -> str:
    ts = re.sub(r"[^0-9A-Za-z]", "", str(row.get("ts") or ""))[:20] or "unknown"
    return f"{OBJECT_PREFIX}/{run}/{ts}-{row_digest(row)[:8]}.json"


def mirror(run: str, row: dict) -> bool:
    """Upload one already-appended row. Returns whether it was stored."""
    if not is_enabled():
        return False
    try:
        # Safe dump: a NaN metric in one game row must not make the mirrored
        # object unreadable to JSON.parse (the learn artifact reads these).
        return object_store.upload_text(
            _object_key(run, row), pointer_file.dumps_safe(row, sort_keys=True, default=str)
        )
    except Exception as exc:  # never propagate into a live game
        print(f"[game_records] mirror failed: {exc}", file=sys.stderr, flush=True)
        return False


def mirror_async(run: str, row: dict) -> threading.Thread | None:
    """Mirror ``row`` on a daemon thread so no move waits on the network.

    Returns the thread (tests join it) or ``None`` when mirroring is off. A
    game finishing at the exact moment of a redeploy can lose its remote copy;
    that is the deliberate trade against making the final move of every game
    wait on an upload.
    """
    if not is_enabled():
        return None
    t = threading.Thread(
        target=mirror, args=(run, dict(row)), name="game-record-mirror", daemon=True
    )
    t.start()
    return t


def record(run: str, row: dict) -> dict:
    """Append one finished-game row locally and mirror it remotely.

    Returns the stored row (with the ``ts``/``run`` fields ``append_bench``
    fills in). The local append is authoritative; the mirror is best-effort.
    """
    stored = run_status.append_bench(run, row)
    mirror_async(run, stored)
    return stored


def fallback_info(row: dict) -> dict | None:
    """Fallback provenance of one recorded game row, or ``None`` when unknown.

    Rows written since task #501 always carry the provenance fields --
    ``fallback_fired`` (did serving's random-legal fallback ever play a move
    in this game), ``fallback_count`` and ``fallback_plies`` (0-based indices
    into the row's ``moves`` list) -- including explicit zeros for a clean
    game. Rows from before the fields existed, and games whose tracking chain
    was interrupted mid-game (e.g. a server restart), omit them entirely.

    ``None`` therefore means **provenance unknown**, never "fallback-free":
    consumers (the on-policy harvest, strength attribution) must decide what
    to do with unknown games explicitly instead of treating them as clean.
    A non-``None`` result is ``{"fired": bool, "count": int, "plies": [int]}``
    and can be trusted from the record alone, with no inference.
    """
    if "fallback_count" not in row and "fallback_plies" not in row:
        return None
    try:
        plies = sorted(int(p) for p in (row.get("fallback_plies") or []))
        count = int(row.get("fallback_count") or 0)
    except (TypeError, ValueError):
        return None  # malformed row: unknown beats a wrong answer
    return {
        "fired": bool(row.get("fallback_fired", count > 0 or bool(plies))),
        "count": max(count, len(plies)),
        "plies": plies,
    }


# --------------------------------------------------------------------------- #
# Merge side (run in the workspace before a harvest)
# --------------------------------------------------------------------------- #
def pull(run: str, dir: str | None = None) -> dict:
    """Merge mirrored rows for ``run`` into the local bench jsonl.

    Rows already present locally (by :func:`row_digest`) are skipped, so this
    is idempotent and safe to run repeatedly. Returns a summary dict with the
    number of remote objects seen, rows merged, and objects that could not be
    read.

    Raises :class:`object_store.ObjectStoreReadError` if the bucket cannot be
    listed -- reporting "0 new games" because the network was down would be
    worse than failing.
    """
    if not is_enabled():
        raise RuntimeError(
            "object storage is unavailable or GAME_RECORDS_OBJECT_STORAGE=0; "
            "cannot pull mirrored game records"
        )
    have = {row_digest(r) for r in run_status.load_bench(run, dir)}
    keys = sorted(object_store.list_keys(f"{OBJECT_PREFIX}/{run}/"))
    merged = 0
    unreadable = 0
    path = run_status.bench_log_path(run, dir)
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "a") as f:
        for key in keys:
            try:
                text = object_store.download_text(key)
            except object_store.ObjectStoreReadError as exc:
                print(f"WARNING: could not read {key}: {exc}")
                unreadable += 1
                continue
            if not text:
                continue
            try:
                row = json.loads(text)
            except json.JSONDecodeError:
                print(f"WARNING: skipping unparseable record {key}")
                unreadable += 1
                continue
            digest = row_digest(row)
            if digest in have:
                continue
            have.add(digest)
            # Written straight through rather than via append_bench: these rows
            # were already annotated when they were first recorded, and
            # re-annotating would change their content (and thus their digest,
            # breaking dedup on the next pull). The safe dump only rewrites
            # bare NaN (from legacy mirrored objects) to null -- which is
            # digest-neutral, because row_digest hashes the sanitized form.
            f.write(pointer_file.dumps_safe(row) + "\n")
            merged += 1
    return {"objects": len(keys), "merged": merged, "unreadable": unreadable}


def main(argv: list[str] | None = None) -> int:
    import argparse

    ap = argparse.ArgumentParser(
        description="Merge mirrored real-game records into the local bench log."
    )
    ap.add_argument("command", choices=["pull"])
    ap.add_argument(
        "--run",
        default="webapp_games",
        help="run id to merge (default: webapp_games)",
    )
    args = ap.parse_args(argv)
    summary = pull(args.run)
    print(
        f"{args.run}: {summary['merged']} new row(s) merged from "
        f"{summary['objects']} mirrored object(s)"
        + (f", {summary['unreadable']} unreadable" if summary["unreadable"] else "")
    )
    print(f"local log: {run_status.bench_log_path(args.run)}")
    return 0


if __name__ == "__main__":  # pragma: no cover - CLI entry
    raise SystemExit(main())
