"""
consumption_ledger -- what training has already consumed
========================================================

Nothing in this project used to record what a training run *ate*. Freshness
was reconstructed by hand from verdict documents and registry metadata before
every campaign, and it kept being reconstructed wrong:

* the terse cache offset went stale three times over (a constant documented as
  "past every row consumed by all prior lineages" was true the day it was
  written and rotted silently afterwards);
* the commentary and raw-text slice keys are *cumulative supersets* of their
  predecessors, so pointing a build at the newest key re-serves rows earlier
  runs already trained on -- one planned corpus reached write-up before anyone
  noticed it repeated 35,632 already-trained rows;
* answering "how much of this key has ever been trained on?" cost an audit of
  four verdict documents and a dozen registry entries.

This module is the single answer to that question, for both shapes consumption
takes here:

**Positional lanes** -- the append-only, FEN-deduplicated general cache. A run
consumes a half-open row interval ``[start, end)``; freshness is the maximum
``end`` across all consumers (the *high-water mark*).

**Set lanes** -- the commentary and raw-text slices. A run consumes a *subset*
of rows, identified by an identity the pipelines already compute: the canonical
FEN for structured commentary rows (:data:`SCHEME_FEN`) and the normalised
completion hash for raw prose chunks (:data:`SCHEME_RAWKEY`). Because the slice
keys are cumulative supersets, consumption is accounted against a *lane*
(``commentary_cot_cp15``, ``rawtext_chunks``) rather than the individual key it
was recorded under -- see :func:`set_lane`.

Design rules, and why
---------------------

**Recorded at the training boundary, not the build boundary.** A corpus that
gets built and then discarded must not burn supply. The builders *declare* what
a corpus will consume into a sidecar manifest (:func:`declare`); the trainers
promote that declaration into a ledger record only when a run actually finishes
(:func:`record_training_run`).

**Append-only, one immutable record per run, union on read.** Campaigns run
concurrent lanes, and a whole-file push clobbers between writers (the reason
:mod:`chess_trainer.game_records` mirrors one object per game rather than one
log). Records are appended to a small git-tracked JSONL and mirrored as one
immutable object each; :func:`pull` merges anything the local file is missing.
Row-identity blobs are large and stay out of git, alongside the datasets they
describe (object storage + a small git-tracked pointer, the ``datasets.json``
pattern).

**Default deny, declaration permits.** :func:`assert_fresh` refuses a build
that would emit an already-consumed row. Repeating rows is sometimes correct --
the CoT fill deliberately repeats up to 4x when supply is short, because
shrinking the slice damages the CoT interface -- so a caller may *declare and
quantify* the repeat, which is then recorded and surfaced in the corpus report.
The goal is not "never repeat"; it is "never repeat unknowingly".

**Two limbs to the gate, because history is only partly provable.** Runs from
before this module recorded aggregate counts, not row identities. So freshness
is proved two ways and the worse answer wins: by *identity* (the emitted ids
intersect the recorded consumed ids) and by *pigeonhole* (the lane's unique
supply minus everything recorded as consumed is smaller than the number of
unique rows about to be emitted). The count limb is what catches a
cumulative-superset key even when no id was ever recorded.

Entry points
------------

* ``high_water(lane)`` / ``next_offset(lane)`` -- where a positional build may
  start; :func:`resolve_offset` is the builder-facing form that can never
  return a value below the mark.
* ``unused_rows(key)`` -- "how many rows of this dataset key have never been
  trained on?", in one call.
* ``declare(corpus_path, ...)`` at build time, ``record_training_run(...)`` at
  the trainer boundary.
* ``python -m chess_trainer.consumption_ledger --help`` for the CLI.
"""

from __future__ import annotations

import glob
import hashlib
import json
import os
import re
import sys
from datetime import datetime, timezone

from chess_trainer import object_store
from chess_trainer.pointer_file import file_lock

ART = "chess-trainer/artifacts"

# Small and git-tracked, like checkpoints.json / datasets.json: the ledger has
# to survive a fresh clone, and an empty ledger reports everything as fresh --
# which is worse than having no ledger at all.
DEFAULT_LEDGER_PATH = f"{ART}/consumption_ledger.jsonl"
# Row-identity blobs are megabytes; they live beside the datasets they describe
# (object storage), with the local copy acting as a cache.
DEFAULT_IDS_DIRNAME = "consumption_ids"
OBJECT_PREFIX = "chess-trainer/consumption"

MANIFEST_SUFFIX = ".consumption.json"

_OFF = ("0", "false", "False", "no", "No", "")

# ---- row-identity schemes -------------------------------------------------- #
# Both already exist in the pipelines; this module only borrows them so that a
# freshness answer and a build use the *same* notion of "the same row".
SCHEME_FEN = "fen"          # structured CoT rows: python-chess canonical FEN
SCHEME_RAWKEY = "rawkey"    # raw prose chunks: normalised-completion hash
SCHEME_OPAQUE = "opaque"    # caller supplies ids directly

# Kinds of consumer, for reporting only.
KIND_SFT = "sft"
KIND_RL = "rl"
KIND_LEGAL_POLICY = "legal_policy"
KIND_BACKFILL = "backfill"


# --------------------------------------------------------------------------- #
# paths / switches
# --------------------------------------------------------------------------- #
def ledger_path() -> str:
    """Read at call time: tests redirect it with ``CONSUMPTION_LEDGER``."""
    return os.environ.get("CONSUMPTION_LEDGER", DEFAULT_LEDGER_PATH)


def ids_dir() -> str:
    """Local cache directory for row-identity blobs."""
    explicit = os.environ.get("CONSUMPTION_LEDGER_IDS_DIR")
    if explicit:
        return explicit
    return os.path.join(os.path.dirname(ledger_path()) or ".", DEFAULT_IDS_DIRNAME)


def is_mirroring() -> bool:
    """True when records should also be written to object storage."""
    if os.environ.get("CONSUMPTION_LEDGER_OBJECT_STORAGE", "1") in _OFF:
        return False
    return object_store.has_client()


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


# --------------------------------------------------------------------------- #
# lanes
# --------------------------------------------------------------------------- #
def general_lane() -> str:
    """Cache key of the append-only general pool -- the positional lane.

    The lane *is* the cache key every campaign's ``GENERAL_OFFSET_ROWS``
    indexes into, so an interval recorded here can never be confused with an
    interval into a differently-parameterised pool.
    """
    override = os.environ.get("CONSUMPTION_GENERAL_LANE")
    if override:
        return override
    try:
        from chess_trainer import public_data_pipeline as pdp

        source = os.environ.get("PUBLIC_SOURCE_URL") or pdp.DEFAULT_PUBLIC_URL
        depth = int(os.environ.get("PUBLIC_MIN_DEPTH", "20"))
        return pdp._cache_key(source, depth)
    except Exception:  # pragma: no cover - only when the pipeline cannot import
        return "general_cache"


# Version / subset suffixes that name a *slice of* a lane rather than a
# different lane. ``_cp15`` (the grading threshold) and ``_mp40`` are part of
# the pool's identity and are deliberately NOT stripped.
_SET_LANE_SUFFIX_RE = re.compile(
    r"_(?:all|v\d+|s\d+|sub\d+|shufsub\d+|shufmix\d+|seed\d+)$"
)


def set_lane(key: str) -> str:
    """Group cumulative-superset dataset keys into one consumption lane.

    ``commentary_cot_cp15_v5_shufsub102400_seed20260731`` and
    ``commentary_cot_cp15_all`` are both slices of ``commentary_cot_cp15``;
    ``rawtext_chunks_v1`` and ``rawtext_chunks_v4`` are both slices of
    ``rawtext_chunks``. Each new version is a deduplicated *superset* of its
    predecessor, so rows a run consumed under the old key are still sitting in
    the new one: accounting per key would call them fresh.
    """
    lane = key
    prev = None
    while prev != lane:
        prev = lane
        lane = _SET_LANE_SUFFIX_RE.sub("", lane)
    return lane


# --------------------------------------------------------------------------- #
# row identity
# --------------------------------------------------------------------------- #
def identity(row: dict, scheme: str) -> str | None:
    """The pipeline's own identity for one row, or ``None`` when unavailable."""
    if scheme == SCHEME_FEN:
        fen = row.get("fen")
        return str(fen).strip() or None if fen else None
    if scheme == SCHEME_RAWKEY:
        from chess_trainer import raw_freshness

        return raw_freshness.row_key(row) or None
    if scheme == SCHEME_OPAQUE:
        val = row.get("id") or row.get("key")
        return str(val) if val else None
    raise ValueError(f"unknown identity scheme {scheme!r}")


def row_id(row: dict, scheme: str) -> str | None:
    """Storable form of :func:`identity`: a short, scheme-qualified hash.

    Truncating to 16 hex chars keeps a 160k-row blob under 3MB while leaving
    collision probability negligible at these set sizes (~1e-9 at 1e6 rows).
    """
    ident = identity(row, scheme)
    if not ident:
        return None
    return hashlib.sha1(f"{scheme}:{ident}".encode()).hexdigest()[:16]


def row_ids(rows, scheme: str) -> list[str]:
    """Ids for an iterable of rows (dicts or raw JSONL lines), skipping unusable ones."""
    out: list[str] = []
    for row in rows:
        if isinstance(row, (str, bytes)):
            try:
                row = json.loads(row)
            except (ValueError, TypeError):
                continue
        if not isinstance(row, dict):
            continue
        rid = row_id(row, scheme)
        if rid:
            out.append(rid)
    return out


# --------------------------------------------------------------------------- #
# build-time declaration (the sidecar manifest)
# --------------------------------------------------------------------------- #
def manifest_path(corpus_path: str) -> str:
    """Where a corpus' consumption declaration lives."""
    return corpus_path + MANIFEST_SUFFIX


def load_manifest(corpus_path: str) -> dict | None:
    """Read a corpus' declaration, or ``None`` when it has none."""
    path = manifest_path(corpus_path)
    try:
        with open(path) as f:
            doc = json.load(f)
    except (OSError, ValueError):
        return None
    return doc if isinstance(doc, dict) else None


def declare(corpus_path: str, *, intervals=(), sets=(), note: str | None = None) -> dict:
    """Declare what training on ``corpus_path`` will consume.

    Called by the *builders*, merged across calls: a campaign declares the
    positional interval it read from the general cache, and the blend declares
    the set-lane rows it swapped in. Intervals accumulate (deduplicated);
    set entries are keyed by dataset key, so a rebuilt slice replaces rather
    than double-counts its predecessor.

    Declaring costs nothing if the run never happens -- only
    :func:`record_training_run` turns a declaration into consumption.

    ``intervals``: ``{"lane", "start", "rows"}`` (or ``"end"``).
    ``sets``: ``{"key", "scheme", "rows", "ids"?, "declared_repeats"?, "note"?}``.
    """
    doc = load_manifest(corpus_path) or {
        "corpus_path": corpus_path,
        "intervals": [],
        "sets": [],
        "declared_at": _now(),
    }
    doc["corpus_path"] = corpus_path
    doc["updated"] = _now()
    if note:
        notes = doc.setdefault("notes", [])
        if note not in notes:
            notes.append(note)

    seen = {(iv.get("lane"), iv.get("start"), iv.get("end"))
            for iv in doc.get("intervals", [])}
    for iv in intervals:
        entry = _normalise_interval(iv)
        sig = (entry["lane"], entry["start"], entry["end"])
        if sig not in seen:
            seen.add(sig)
            doc.setdefault("intervals", []).append(entry)

    by_key = {s.get("key"): s for s in doc.get("sets", [])}
    for st in sets:
        entry = _normalise_set(st)
        by_key[entry["key"]] = entry
    doc["sets"] = [by_key[k] for k in sorted(by_key)]

    path = manifest_path(corpus_path)
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(doc, f, indent=2, sort_keys=True, allow_nan=False)
    os.replace(tmp, path)
    return doc


def _normalise_interval(iv: dict) -> dict:
    lane = iv.get("lane") or general_lane()
    start = int(iv["start"])
    end = int(iv["end"]) if iv.get("end") is not None else start + int(iv.get("rows") or 0)
    if end < start:
        raise ValueError(f"interval end {end} < start {start}")
    out = {"lane": lane, "start": start, "end": end, "rows": end - start}
    if iv.get("note"):
        out["note"] = str(iv["note"])
    return out


def _normalise_set(st: dict) -> dict:
    key = str(st["key"])
    scheme = st.get("scheme") or SCHEME_OPAQUE
    ids = list(st.get("ids") or ())
    rows = int(st["rows"]) if st.get("rows") is not None else len(ids)
    out = {
        "key": key,
        "lane": st.get("lane") or set_lane(key),
        "scheme": scheme,
        "rows": rows,
        "declared_repeats": int(st.get("declared_repeats") or 0),
    }
    if ids:
        out["ids"] = ids
    if st.get("note"):
        out["note"] = str(st["note"])
    return out


# --------------------------------------------------------------------------- #
# records
# --------------------------------------------------------------------------- #
def _record_id(payload: dict) -> str:
    """Content id: re-recording identical consumption dedups on read.

    ``at`` is excluded deliberately -- a resumed campaign, a re-run backfill and
    a mirror replay all describe the *same* consumption event and must collapse
    to one record, which they cannot do if the wall clock is part of the id.
    """
    body = {k: v for k, v in payload.items() if k != "at"}
    return hashlib.sha1(
        json.dumps(body, sort_keys=True, default=str).encode()
    ).hexdigest()[:16]


def _ids_blob_path(record_id: str, key: str) -> str:
    safe = re.sub(r"[^0-9A-Za-z._-]", "_", key)
    return os.path.join(ids_dir(), f"{record_id}-{safe}.txt")


def _ids_object_key(record_id: str, key: str) -> str:
    safe = re.sub(r"[^0-9A-Za-z._-]", "_", key)
    return f"{OBJECT_PREFIX}/ids/{record_id}-{safe}.txt"


def _record_object_key(rec: dict) -> str:
    ts = re.sub(r"[^0-9A-Za-z]", "", str(rec.get("at") or ""))[:20] or "unknown"
    run = re.sub(r"[^0-9A-Za-z._-]", "_", str(rec.get("run") or "unknown"))
    return f"{OBJECT_PREFIX}/records/{run}/{ts}-{rec['record_id']}.json"


def record(
    *,
    run: str,
    kind: str,
    dataset_path: str | None = None,
    rows: int | None = None,
    checkpoint_id: str | None = None,
    intervals=(),
    sets=(),
    note: str | None = None,
    source: str = "trainer",
    lower_bound: bool = False,
    at: str | None = None,
    extra: dict | None = None,
) -> dict:
    """Append one immutable consumption record and mirror it.

    Returns the stored record. Row identities are written to a side blob (local
    file + object) and referenced by digest, so the git-tracked ledger stays
    small no matter how many rows a run consumed.
    """
    payload: dict = {
        "run": str(run),
        "kind": kind,
        "at": at or _now(),
        "source": source,
        "intervals": [_normalise_interval(iv) for iv in intervals],
        "sets": [_normalise_set(st) for st in sets],
    }
    if dataset_path:
        payload["dataset_path"] = dataset_path
    if rows is not None:
        payload["rows"] = int(rows)
    if checkpoint_id:
        payload["checkpoint_id"] = checkpoint_id
    if note:
        payload["note"] = note
    if extra:
        payload["extra"] = extra
    # A record whose sets carry no identities can only ever be a lower bound on
    # what was consumed; say so rather than letting a count masquerade as proof.
    if not lower_bound:
        lower_bound = any(len(s.get("ids") or ()) < s["rows"] for s in payload["sets"])
    payload["lower_bound"] = bool(lower_bound)

    rid = _record_id(payload)
    payload["record_id"] = rid

    for st in payload["sets"]:
        ids = st.pop("ids", None)
        if not ids:
            st["id_rows"] = 0
            continue
        st["id_rows"] = len(ids)
        st["ids_digest"] = hashlib.sha1(
            "\n".join(sorted(ids)).encode()
        ).hexdigest()[:16]
        st["ids_object"] = _ids_object_key(rid, st["key"])
        blob = _ids_blob_path(rid, st["key"])
        os.makedirs(os.path.dirname(blob) or ".", exist_ok=True)
        tmp = blob + ".tmp"
        with open(tmp, "w") as f:
            f.write("\n".join(ids) + "\n")
        os.replace(tmp, blob)
        if is_mirroring():
            try:
                object_store.upload_file(blob, st["ids_object"])
            except Exception as exc:  # pragma: no cover - network
                print(f"[consumption_ledger] id blob mirror failed: {exc}",
                      file=sys.stderr, flush=True)

    _append(payload)
    _mirror(payload)
    _RECORD_CACHE.clear()
    return payload


def _append(rec: dict) -> None:
    """Append one record to the local JSONL, skipping an exact duplicate.

    ``O_APPEND`` writes of a single short line are atomic, so concurrent lanes
    interleave rather than clobber -- the reason this is a log and not a
    read-modify-write document. The lock only serialises the duplicate check.
    """
    path = ledger_path()
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with file_lock(path):
        if any(r.get("record_id") == rec["record_id"] for r in _read_local(path)):
            return
        with open(path, "a") as f:
            f.write(json.dumps(rec, sort_keys=True, allow_nan=False) + "\n")


def _mirror(rec: dict) -> bool:
    if not is_mirroring():
        return False
    try:
        return object_store.upload_text(
            _record_object_key(rec), json.dumps(rec, sort_keys=True, default=str)
        )
    except Exception as exc:  # pragma: no cover - network
        print(f"[consumption_ledger] mirror failed: {exc}", file=sys.stderr, flush=True)
        return False


def _read_local(path: str | None = None) -> list[dict]:
    path = path or ledger_path()
    out: list[dict] = []
    try:
        with open(path) as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    rec = json.loads(line)
                except ValueError:
                    # A torn line is one lost record, not a lost ledger.
                    print(f"[consumption_ledger] skipping unparseable line in {path}",
                          file=sys.stderr, flush=True)
                    continue
                if isinstance(rec, dict) and rec.get("record_id"):
                    out.append(rec)
    except OSError:
        return []
    return out


_RECORD_CACHE: dict[str, list[dict]] = {}
_PULLED: set[str] = set()


def reset_cache() -> None:
    """Drop the per-process read cache (tests, and after a manual pull)."""
    _RECORD_CACHE.clear()
    _PULLED.clear()


def pull() -> int:
    """Merge mirrored records the local ledger is missing. Returns how many."""
    if not is_mirroring():
        return 0
    have = {r["record_id"] for r in _read_local()}
    added = 0
    try:
        keys = object_store.list_keys(f"{OBJECT_PREFIX}/records/")
    except Exception as exc:  # pragma: no cover - network
        print(f"[consumption_ledger] remote listing failed: {exc}",
              file=sys.stderr, flush=True)
        return 0
    for key in keys:
        rid = os.path.basename(key).rsplit("-", 1)[-1].removesuffix(".json")
        if rid in have:
            continue
        try:
            body = object_store.download_text(key)
        except Exception as exc:  # pragma: no cover - network
            print(f"[consumption_ledger] {key}: {exc}", file=sys.stderr, flush=True)
            continue
        if not body:
            continue
        try:
            rec = json.loads(body)
        except ValueError:
            continue
        if isinstance(rec, dict) and rec.get("record_id") not in have:
            _append(rec)
            have.add(rec["record_id"])
            added += 1
    if added:
        _RECORD_CACHE.clear()
    return added


def records(*, remote: bool | None = None) -> list[dict]:
    """Every consumption record: the local log unioned with the mirror.

    The remote merge happens once per process (and never blocks a read when the
    network is down): the local JSONL converges to the union, so subsequent
    reads are local and fast.
    """
    path = ledger_path()
    if remote is None:
        remote = is_mirroring()
    if remote and path not in _PULLED:
        _PULLED.add(path)
        try:
            pull()
        except Exception as exc:  # pragma: no cover - network
            print(f"[consumption_ledger] remote merge skipped: {exc}",
                  file=sys.stderr, flush=True)
    if path not in _RECORD_CACHE:
        seen: set[str] = set()
        uniq: list[dict] = []
        for rec in _read_local(path):
            if rec["record_id"] in seen:
                continue
            seen.add(rec["record_id"])
            uniq.append(rec)
        _RECORD_CACHE[path] = uniq
    return list(_RECORD_CACHE[path])


# --------------------------------------------------------------------------- #
# the trainer boundary
# --------------------------------------------------------------------------- #
def record_training_run(
    run: str,
    *,
    kind: str,
    dataset_path: str | None = None,
    rows: int | None = None,
    checkpoint_id: str | None = None,
    note: str | None = None,
    extra: dict | None = None,
) -> dict | None:
    """Record what a *completed* run consumed. Never raises.

    Called from the trainers themselves, so a campaign author does not have to
    remember anything: whatever the builder declared in the corpus' sidecar
    manifest is promoted into an immutable ledger record. A corpus with no
    manifest still gets an honest record -- path, row count, ``lower_bound`` --
    because "we trained on this file and cannot say which rows" is information,
    and silence is not.

    A ledger failure must never fail a run that already finished training: the
    weights exist either way, and raising here would only destroy the record of
    a run whose cost is already sunk. Failures print and return ``None``.
    """
    try:
        manifest = load_manifest(dataset_path) if dataset_path else None
        intervals = list((manifest or {}).get("intervals") or ())
        sets = list((manifest or {}).get("sets") or ())
        for st in sets:
            blob = st.get("ids_path")
            if blob and not st.get("ids"):
                try:
                    with open(blob) as f:
                        st["ids"] = [ln.strip() for ln in f if ln.strip()]
                except OSError:
                    pass
        notes = [n for n in ((manifest or {}).get("notes") or ()) if n]
        if note:
            notes.append(note)
        rec = record(
            run=run,
            kind=kind,
            dataset_path=dataset_path,
            rows=rows,
            checkpoint_id=checkpoint_id,
            intervals=intervals,
            sets=sets,
            note="; ".join(notes) or None,
            source="trainer",
            lower_bound=manifest is None,
            extra=extra,
        )
        what = []
        for iv in rec["intervals"]:
            what.append(f"{iv['lane']}[{iv['start']:,}, {iv['end']:,})")
        for st in rec["sets"]:
            what.append(f"{st['key']}x{st['rows']:,}")
        print(f"[consumption_ledger] recorded {rec['record_id']} ({kind}, run "
              f"{run}): " + (", ".join(what) if what else
                             f"{dataset_path or 'no dataset'} "
                             f"({rows or 0:,} rows, provenance undeclared)"))
        return rec
    except Exception as exc:
        print(f"[consumption_ledger] FAILED to record run {run}: "
              f"{type(exc).__name__}: {exc}", file=sys.stderr, flush=True)
        return None


# --------------------------------------------------------------------------- #
# positional freshness
# --------------------------------------------------------------------------- #
def _walk_offsets(obj, src: str, out: list[dict]) -> None:
    """Collect every recorded general-cache consumption from a JSON tree.

    Corpus reports record ``general_offset`` + ``general_rows``; pool scans
    record ``scan_end_row``. Either way what matters is the last cache row a
    prior run touched.
    """
    if isinstance(obj, dict):
        end = None
        if isinstance(obj.get("scan_end_row"), int):
            end = obj["scan_end_row"]
        elif isinstance(obj.get("our_end_row"), int):
            end = obj["our_end_row"]
        elif isinstance(obj.get("general_offset"), int):
            end = obj["general_offset"] + int(
                obj.get("general_rows_consumed") or obj.get("general_rows") or 0)
        elif isinstance(obj.get("general_offset_rows"), int):
            end = obj["general_offset_rows"] + int(obj.get("general_rows") or 0)
        if end is not None:
            out.append({"source": src, "end_row": end})
        for k, v in obj.items():
            _walk_offsets(v, f"{src}:{k}", out)
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            _walk_offsets(v, f"{src}[{i}]", out)


def _read_json(path: str):
    try:
        with open(path) as f:
            return json.load(f)
    except (OSError, ValueError):
        return None


def scan_reports() -> tuple[list[dict], int]:
    """Legacy evidence: every consumption a report JSON has ever declared.

    The ledger is authoritative going forward, but it cannot invent history and
    a campaign can still write a report without ever completing a run. Scanning
    the reports keeps the pre-ledger record -- and any future campaign that
    forgets to declare -- inside the high-water mark. Scanning only the
    checkpoint registry once under-counted (a pool scan recorded its mark in a
    results JSON, not in a corpus report), so every artifact/report JSON is
    scanned.
    """
    if os.environ.get("CONSUMPTION_SCAN_REPORTS", "1") in _OFF:
        # The scan reaches into the real artifacts tree by design, which is
        # exactly wrong under test: the ledger itself is redirected to a temp
        # file, so leaving the scan on would resolve every synthetic corpus
        # build to production's 60M-row mark.
        return [], 0
    found: list[dict] = []
    paths = (
        [f"{ART}/checkpoints.json"]
        + sorted(glob.glob(f"{ART}/*corpus_report*.json"))
        + sorted(glob.glob(f"{ART}/*campaign*.json"))
        + sorted(glob.glob("chess-trainer/docs/research/*.json"))
    )
    for p in paths:
        doc = _read_json(p)
        if doc is not None:
            _walk_offsets(doc, os.path.basename(p), found)
    return [f for f in found if f["end_row"] > 0], len(paths)


def high_water(lane: str | None = None, *, include_reports: bool = True) -> dict:
    """The first row of ``lane`` no completed run has consumed.

    The maximum ``end`` over ledger intervals for the lane, unioned with the
    legacy report scan. Returns ``{"lane", "end_row", "source", "consumers",
    "ledger_end_row", "report_end_row", "scanned_files"}``.
    """
    lane = lane or general_lane()
    consumers: list[dict] = []
    for rec in records():
        for iv in rec.get("intervals") or ():
            if iv.get("lane") != lane:
                continue
            consumers.append({
                "source": f"ledger:{rec['record_id']}:{rec.get('run')}",
                "end_row": int(iv["end"]),
                "start_row": int(iv["start"]),
            })
    ledger_end = max((c["end_row"] for c in consumers), default=0)

    report_end, scanned = 0, 0
    # Reports only ever describe the general pool -- ``general_offset`` names no
    # lane -- so their evidence must not be read as consumption of some other
    # lane that merely happens to be asked about.
    if include_reports and lane == general_lane():
        found, scanned = scan_reports()
        consumers.extend(found)
        report_end = max((f["end_row"] for f in found), default=0)

    consumers.sort(key=lambda c: -c["end_row"])
    end_row = max(ledger_end, report_end)
    return {
        "lane": lane,
        "end_row": end_row,
        "source": consumers[0]["source"] if consumers else None,
        "consumers": consumers[:8],
        "ledger_end_row": ledger_end,
        "report_end_row": report_end,
        "scanned_files": scanned,
    }


def next_offset(lane: str | None = None) -> int:
    """The row a fresh positional build should start at."""
    return high_water(lane)["end_row"]


def disjointness_evidence(offset: int, total: int, *, lane: str | None = None,
                          raise_on_overlap: bool = True) -> dict:
    """Machine-checked proof that ``[offset, offset+total)`` is untrained.

    The general cache is append-only and deduplicated by FEN, so those rows are
    new to the model *iff* no prior run consumed past ``offset``.
    """
    hw = high_water(lane)
    mark = hw["end_row"]
    ev = {
        "lane": hw["lane"],
        "high_water_mark": mark,
        "high_water_source": hw["source"],
        "our_offset": offset,
        "our_end_row": offset + total,
        "margin_rows": offset - mark,
        "top_prior_consumers": hw["consumers"],
        "scanned_files": hw["scanned_files"],
        "ledger_end_row": hw["ledger_end_row"],
        "report_end_row": hw["report_end_row"],
    }
    if raise_on_overlap and mark > offset:
        raise SystemExit(
            f"Disjointness FAILED: a prior run consumed cache rows up to "
            f"{mark:,} ({hw['source']}) but this run starts at {offset:,}. "
            "Raise GENERAL_OFFSET_ROWS -- training on rows the parent already "
            "saw would make the result meaningless."
        )
    return ev


def resolve_offset(requested: int | None, *, rows: int = 0,
                   lane: str | None = None, label: str = "",
                   pin: bool | None = None) -> tuple[int, dict]:
    """Where a build may actually start. Never below the high-water mark.

    ``requested`` is a campaign's ``GENERAL_OFFSET_ROWS`` constant: a *floor*
    hint, not an authority. Every one of those constants was correct the day it
    was written and rotted afterwards, which is the failure this whole module
    exists to end -- so when the ledger's mark is higher, the ledger wins and
    says so loudly.

    Reproducing a historical build is the one case where starting below the
    mark is correct. ``GENERAL_OFFSET_PIN=1`` (or ``pin=True``) permits it, and
    the overlap is quantified and recorded as a declared repeat rather than
    happening quietly.
    """
    if pin is None:
        pin = os.environ.get("GENERAL_OFFSET_PIN", "0") not in _OFF
    hw = high_water(lane)
    mark = hw["end_row"]
    tag = f"[{label}] " if label else ""

    if requested is None:
        offset, why = mark, "ledger high-water mark (no offset requested)"
    elif int(requested) >= mark:
        offset, why = int(requested), "requested offset (at or past the mark)"
    elif pin:
        offset = int(requested)
        why = "PINNED below the mark -- declared repeat"
    else:
        offset = mark
        why = "ledger high-water mark (raised: the requested constant is stale)"

    declared_repeat_rows = max(0, min(mark, offset + rows) - offset)
    ev = {
        "lane": hw["lane"],
        "offset": offset,
        "requested_offset": None if requested is None else int(requested),
        "high_water_mark": mark,
        "high_water_source": hw["source"],
        "rule": why,
        "pinned": bool(pin and requested is not None and int(requested) < mark),
        "declared_repeat_rows": declared_repeat_rows,
        "margin_rows": offset - mark,
        "ledger_end_row": hw["ledger_end_row"],
        "report_end_row": hw["report_end_row"],
        "scanned_files": hw["scanned_files"],
    }
    if ev["pinned"]:
        print(f"{tag}[consumption_ledger] PINNED offset {offset:,} is BELOW the "
              f"high-water mark {mark:,} ({hw['source']}): "
              f"{declared_repeat_rows:,} rows will be re-trained. Declared via "
              "GENERAL_OFFSET_PIN and recorded in the corpus report.",
              file=sys.stderr, flush=True)
    elif requested is not None and int(requested) < mark:
        print(f"{tag}[consumption_ledger] offset raised {int(requested):,} -> "
              f"{offset:,}: the ledger records consumption through {mark:,} "
              f"({hw['source']}). The campaign constant is stale.")
    else:
        print(f"{tag}[consumption_ledger] terse tail starts at {offset:,} "
              f"({why}; mark {mark:,} from {hw['source']}).")
    return offset, ev


def declare_general(corpora, offset: int, rows: int, *, lane: str | None = None,
                    note: str | None = None) -> list[str]:
    """Declare ``[offset, offset + rows)`` of the positional lane on each corpus.

    The one mechanism every general-pool builder uses. Resolving an offset is
    not recording it: unless the interval reaches the corpus' sidecar manifest,
    the completed trainer has nothing to promote and the ledger never learns
    the rows were spent -- so the next campaign is free to read them again.
    Report scanning is not a substitute; it is not the training boundary, and
    it counts a corpus that was built and thrown away as consumed.

    ``corpora`` is one path or many. Arms that are trained separately each get
    the interval they read; arms cut from the *same* block get the same
    interval, which is correct -- positional consumption unions by maximum end
    row, so recording it twice cannot double-count. Where an arm's exact slice
    is not separable, declaring the campaign's whole block is the safe
    direction: over-declaring can only withhold rows, never re-serve them.
    """
    if isinstance(corpora, str):
        corpora = [corpora]
    paths = [p for p in corpora if p]
    if rows <= 0 or not paths:
        return []
    iv = {"lane": lane or general_lane(), "start": int(offset), "rows": int(rows)}
    for path in paths:
        declare(path, intervals=[dict(iv)], note=note)
    return paths


def declare_reused(corpora, report, *, rows: int, lane: str | None = None,
                   label: str = "") -> int | None:
    """Declare what an *already-built* corpus consumed, from its own report.

    The resume path is where a freshness gate quietly stops working: the corpus
    exists, the builder returns early, nothing is declared, and the completed
    trainer has only a lower-bound record to write -- so the rows the corpus
    really holds never advance the mark and the next campaign reads them again.

    The interval declared is the one the report *recorded*, never a freshly
    resolved one: the rows in that file were read at the old offset, and
    declaring today's mark would both mis-state history and burn fresh supply
    the corpus never touched. Returns the recovered offset, or ``None`` when the
    report predates offset recording (nothing provable, so nothing claimed).
    """
    offset = (report or {}).get("general_offset")
    if not isinstance(offset, int) or rows <= 0:
        return None
    declare_general(corpora, offset, rows, lane=lane,
                    note=f"{label or 'campaign'} resumed: interval recovered "
                         "from the existing corpus report")
    return offset


def campaign_offset(requested: int, *, rows: int = 0, label: str = "",
                    corpora=None, lane: str | None = None,
                    report: dict | None = None) -> int:
    """Resolve a campaign's offset against the ledger and declare what it reads.

    Every campaign driver keeps its own ``GENERAL_OFFSET_ROWS`` default, and
    every one of them is a snapshot of what had been consumed on the day it was
    written. Rewriting those numbers is what produced the rot in the first
    place -- the constant goes stale again the moment the next run finishes --
    so they stay as historical floors and this call reconciles them against the
    ledger at build time. ``reconcile_constants`` reports the drift.

    Pass ``corpora`` (the file(s) the trainer will be pointed at) so the
    resolved interval is declared as well as resolved; see
    :func:`declare_general` for why resolving alone is not enough.

    Pass ``report`` (the campaign's existing corpus report, if any) to make the
    call resume-aware. A campaign with a report has already built at a recorded
    offset, and that is the offset it must keep using -- whether it reuses the
    file or rebuilds it byte-for-byte. Re-resolving to today's mark would
    declare rows the corpus never held; see :func:`declare_reused`.
    """
    resumed = declare_reused(corpora if corpora is not None else [], report,
                             rows=rows, lane=lane, label=label)
    if resumed is not None:
        mark = high_water(lane)["end_row"]
        print(f"[{label or 'campaign'}] [consumption_ledger] resuming an "
              f"existing build at its recorded offset {resumed:,} "
              f"(today's mark is {mark:,}).")
        return resumed
    offset, ev = resolve_offset(requested, rows=rows, label=label, lane=lane)
    if corpora is not None:
        declare_general(corpora, offset, rows, lane=ev["lane"],
                        note=f"{label or 'campaign'} general tail; {ev['rule']}")
    return offset


# --------------------------------------------------------------------------- #
# set-lane freshness
# --------------------------------------------------------------------------- #
def _load_ids(rec: dict, st: dict) -> set[str]:
    """Row identities for one set entry: local blob, else the mirror."""
    if not st.get("id_rows"):
        return set()
    blob = _ids_blob_path(rec["record_id"], st["key"])
    if not os.path.exists(blob) and st.get("ids_object") and is_mirroring():
        try:
            os.makedirs(os.path.dirname(blob) or ".", exist_ok=True)
            object_store.download_file(st["ids_object"], blob)
        except Exception as exc:  # pragma: no cover - network
            print(f"[consumption_ledger] id blob {st['ids_object']}: {exc}",
                  file=sys.stderr, flush=True)
    try:
        with open(blob) as f:
            return {ln.strip() for ln in f if ln.strip()}
    except OSError:
        return set()


def consumed(key: str) -> dict:
    """Everything ever trained on from ``key``'s lane.

    Counts and identities are combined the only honest way: identities union
    (the same row recorded twice is one row), count-only records add (a record
    that cannot say *which* rows can only be believed about *how many*). A
    record whose ids cover part of its rows contributes both.

    A repeat is not supply. A record's ``rows`` counts rows *emitted*, and the
    deliberate fill repeats rows on purpose, so the emitted total overshoots
    the supply consumed by exactly the repeats. Charging that overshoot to the
    lane as unidentified consumption would exhaust the lane on paper while the
    rows are still there -- so declared repeats, and duplicates the record's
    own identities prove, are deducted before anything is treated as
    count-only.
    """
    lane = set_lane(key)
    ids: set[str] = set()
    count_only = 0
    repeats = 0
    contributors: list[dict] = []
    for rec in records():
        for st in rec.get("sets") or ():
            if (st.get("lane") or set_lane(st["key"])) != lane:
                continue
            got = _load_ids(rec, st)
            ids |= got
            emitted = int(st.get("rows") or 0)
            # Repeats within this record: what it declared, and -- when it
            # recorded identities -- what those identities prove outright.
            declared = int(st.get("declared_repeats") or 0)
            proven = max(0, emitted - len(got)) if got else 0
            repeated = min(emitted, max(declared, proven) if got else declared)
            repeats += repeated
            missing = max(0, emitted - repeated - len(got))
            count_only += missing
            contributors.append({
                "record_id": rec["record_id"],
                "run": rec.get("run"),
                "key": st["key"],
                "rows": emitted,
                "identified_rows": len(got),
                "declared_repeats": declared,
                "repeated_rows": repeated,
                "lower_bound": missing > 0,
            })
    return {
        "key": key,
        "lane": lane,
        "consumed_rows": len(ids) + count_only,
        "identified_rows": len(ids),
        "aggregate_only_rows": count_only,
        "repeated_rows": repeats,
        "exact": count_only == 0,
        "contributors": contributors,
    }


def consumed_ids(key: str) -> set[str]:
    """The row identities recorded as consumed from ``key``'s lane."""
    lane = set_lane(key)
    ids: set[str] = set()
    for rec in records():
        for st in rec.get("sets") or ():
            if (st.get("lane") or set_lane(st["key"])) != lane:
                continue
            ids |= _load_ids(rec, st)
    return ids


def _pool_rows(key: str) -> int | None:
    from chess_trainer import dataset_registry

    entry = dataset_registry.get_entry(key)
    rows = (entry or {}).get("rows")
    return int(rows) if isinstance(rows, int) else None


def unused_rows(key: str, *, pool_rows: int | None = None) -> dict:
    """How many rows of ``key`` have never been trained on. One call.

    Answering this used to mean auditing four verdict documents and a dozen
    registry entries. ``pool_rows`` defaults to the dataset registry's row
    count for ``key``; consumption is taken across the whole lane, because the
    slice keys are cumulative supersets of each other.
    """
    if pool_rows is None:
        pool_rows = _pool_rows(key)
    info = consumed(key)
    out = {
        **info,
        "pool_rows": pool_rows,
        "unused_rows": None if pool_rows is None else max(0, pool_rows - info["consumed_rows"]),
        "over_subscribed": bool(pool_rows is not None
                                and info["consumed_rows"] > pool_rows),
    }
    if pool_rows is not None:
        out["consumed_fraction"] = round(info["consumed_rows"] / max(1, pool_rows), 4)
    return out


def check_fresh(key: str, ids, *, declared_repeats: int = 0,
                pool_rows: int | None = None, label: str = "") -> dict:
    """How many of ``ids`` are fresh, how many repeat, and how we know.

    Two limbs, worse answer wins:

    * *identity* -- ids that intersect the lane's recorded consumed ids, plus
      ids repeated inside this emission itself;
    * *pigeonhole* -- if the lane's unused supply is smaller than the number of
      unique rows being emitted, the difference must be repeats, whether or not
      any identity was ever recorded. This is the limb that catches a
      cumulative-superset key against aggregate-only history.
    """
    ids = list(ids)
    emitted = len(ids)
    unique = set(ids)
    internal = emitted - len(unique)

    already = consumed_ids(key)
    identity_hits = len(unique & already)

    usage = unused_rows(key, pool_rows=pool_rows)
    unused = usage["unused_rows"]
    pigeonhole = 0 if unused is None else max(0, len(unique) - unused)

    repeats = internal + max(identity_hits, pigeonhole)
    return {
        "key": key,
        "lane": usage["lane"],
        "label": label,
        "emitted_rows": emitted,
        "unique_emitted_rows": len(unique),
        "internal_repeat_rows": internal,
        "identity_repeat_rows": identity_hits,
        "pigeonhole_repeat_rows": pigeonhole,
        "repeated_rows": repeats,
        "fresh_rows": max(0, emitted - repeats),
        "declared_repeats": int(declared_repeats),
        "pool_rows": usage["pool_rows"],
        "unused_rows_before": unused,
        "consumed_rows_before": usage["consumed_rows"],
        "consumption_exact": usage["exact"],
        "ok": repeats <= int(declared_repeats),
    }


def assert_fresh(key: str, ids, *, declared_repeats: int = 0,
                 pool_rows: int | None = None, label: str = "") -> dict:
    """:func:`check_fresh`, but an undeclared repeat stops the build.

    Declaring is always available and always recorded -- the gate exists for
    repetition nobody asked for, not for repetition someone chose.
    """
    rep = check_fresh(key, ids, declared_repeats=declared_repeats,
                      pool_rows=pool_rows, label=label)
    where = f"{label} " if label else ""
    if rep["ok"]:
        print(f"[consumption_ledger] {where}{key}: {rep['fresh_rows']:,} fresh "
              f"rows, {rep['repeated_rows']:,} repeated "
              f"(declared {rep['declared_repeats']:,}); lane "
              f"{rep['lane']} had {rep['consumed_rows_before']:,} rows consumed"
              + ("" if rep["consumption_exact"] else " (partly aggregate-only)")
              + ".")
        return rep
    raise SystemExit(
        f"[consumption_ledger] REFUSING to re-train on {rep['repeated_rows']:,} "
        f"already-consumed rows from {key}.\n"
        f"  lane                 {rep['lane']}\n"
        f"  rows to emit         {rep['emitted_rows']:,} "
        f"({rep['unique_emitted_rows']:,} unique)\n"
        f"  lane supply          {rep['pool_rows']}\n"
        f"  already consumed     {rep['consumed_rows_before']:,}"
        + ("" if rep["consumption_exact"] else " (lower bound: some prior runs "
           "recorded counts, not row identities)") + "\n"
        f"  unused before this   {rep['unused_rows_before']}\n"
        f"  repeats by identity  {rep['identity_repeat_rows']:,}\n"
        f"  repeats by supply    {rep['pigeonhole_repeat_rows']:,} "
        "(unique rows to emit exceed the lane's unused supply)\n"
        f"  repeats within slice {rep['internal_repeat_rows']:,}\n"
        f"  declared             {rep['declared_repeats']:,}\n"
        "\nA silent repeat makes the run's result unreadable: a data effect and "
        "a repetition effect are the same number. Options, in order of "
        "preference:\n"
        "  1. harvest more supply and point the build at the bigger slice;\n"
        "  2. shrink the dose so the budget fits the unused supply;\n"
        "  3. fill the shortfall from another lane (COT_FILL=raw);\n"
        "  4. accept it deliberately -- declare the repeat "
        "(CONSUMPTION_DECLARE_REPEATS=<n>, or the caller's own declaration), "
        "which is recorded in the ledger and printed in the corpus report."
    )


def declared_repeats_from_env(default: int = 0) -> int:
    """Operator-declared repeat allowance for this build."""
    try:
        return max(0, int(os.environ.get("CONSUMPTION_DECLARE_REPEATS", default)))
    except ValueError:
        return default


# --------------------------------------------------------------------------- #
# backfill
# --------------------------------------------------------------------------- #
def _backfill_intervals() -> list[dict]:
    """Positional consumption reconstructed from the verdict documents."""
    found, _ = scan_reports()
    by_source: dict[str, int] = {}
    for f in found:
        src = f["source"].split(":")[0]
        by_source[src] = max(by_source.get(src, 0), f["end_row"])
    # One record per source document: that is one campaign's consumption. The
    # start row is unknown for most (only the end was ever written down), so
    # every interval is anchored at the previous campaign's end -- which is how
    # the lineage actually ran, and is a lower bound either way.
    #
    # checkpoints.json aggregates every campaign's metrics, so it duplicates
    # each results doc's mark; it loses ties so the record is attributed to the
    # campaign that actually consumed the rows.
    ordered = sorted(by_source.items(),
                     key=lambda kv: (kv[1], kv[0] == "checkpoints.json"))
    out: list[dict] = []
    prev = 0
    for src, end in ordered:
        if end <= prev:
            continue
        out.append({"source": src, "start": prev, "end": end})
        prev = end
    return out


def _backfill_raw() -> list[dict]:
    """Raw-prose consumption: the A/B (exact) and the fresh-2M slice (counted)."""
    out: list[dict] = []
    try:
        from chess_trainer import raw_freshness

        ab = raw_freshness.ab_consumed()
        out.append({
            "run": "rawtext-ab",
            "note": (f"{ab['label']}: replayed and verified against "
                     "docs/research/rawtext_results.json"),
            "set": {
                "key": ab["pool_key"],
                "scheme": SCHEME_RAWKEY,
                "rows": ab["rows"],
                "ids": sorted(
                    hashlib.sha1(f"{SCHEME_RAWKEY}:{k}".encode()).hexdigest()[:16]
                    for k in ab["keys"]),
            },
        })
    except SystemExit as exc:
        print(f"[consumption_ledger] raw A/B replay unavailable ({exc}); "
              "recording its documented count as a lower bound instead.",
              file=sys.stderr, flush=True)
        out.append({
            "run": "rawtext-ab",
            "note": ("rawtext A/B raw arm; row identities not replayable in "
                     "this environment -- count only (lower bound)"),
            "set": {"key": "rawtext_chunks_v1", "scheme": SCHEME_RAWKEY,
                    "rows": 19134},
        })
    doc = _read_json("chess-trainer/docs/research/fresh2m_results.json") or {}
    fr = ((doc.get("corpus_report") or {}).get("fresh_raw") or {})
    if fr.get("fresh_rows"):
        out.append({
            "run": "fresh2m",
            "note": ("fresh-only 2M continuation raw slice; selected as the "
                     "complement of the A/B's consumed set at source-document "
                     "level -- count recorded, identities not re-derivable "
                     "without the pool (lower bound)"),
            "set": {"key": fr.get("pool_key", "rawtext_chunks_v4"),
                    "scheme": SCHEME_RAWKEY,
                    "rows": int(fr["fresh_rows"])},
        })
    return out


def _backfill_structured() -> list[dict]:
    """Structured-commentary consumption, unioned rather than summed.

    Every campaign drew its dose from the *head* of the same seeded shuffle of
    the same cumulative slice, so the doses overlap almost completely: summing
    them would claim ~700k rows consumed from a lane that only ever held
    ~163k. The union is therefore bounded below by the largest single dose,
    which is what gets recorded -- with the doses themselves in the note, so
    the reasoning is auditable rather than a bare number.
    """
    doses: dict[str, int] = {}
    seen: list[dict] = []

    def walk(obj, src):
        if isinstance(obj, dict):
            key = obj.get("cot_key")
            rows = obj.get("campaign_structured_rows")
            if not isinstance(rows, int):
                rows = obj.get("cot_rows")
            if isinstance(key, str) and isinstance(rows, int) and rows > 0:
                lane = set_lane(key)
                if doses.get(lane, 0) < rows:
                    doses[lane] = rows
                    seen.append({"lane": lane, "key": key, "rows": rows, "source": src})
            for k, v in obj.items():
                walk(v, src)
        elif isinstance(obj, list):
            for v in obj:
                walk(v, src)

    for p in sorted(glob.glob("chess-trainer/docs/research/*.json")) + [
            f"{ART}/checkpoints.json"]:
        d = _read_json(p)
        if d is not None:
            walk(d, os.path.basename(p))

    out = []
    for lane, rows in sorted(doses.items()):
        src = max((s for s in seen if s["lane"] == lane), key=lambda s: s["rows"])
        out.append({
            "run": lane,
            "note": (f"largest recorded single-campaign dose from {lane} "
                     f"({src['rows']:,} rows via {src['key']}, {src['source']}); "
                     "campaigns drew overlapping head-of-shuffle slices, so the "
                     "union is bounded below by the largest dose, not their sum"),
            "set": {"key": src["key"], "scheme": SCHEME_FEN, "rows": rows},
        })
    return out


def backfill(*, dry_run: bool = False) -> list[dict]:
    """Reconstruct pre-ledger consumption so the first answers are correct.

    An empty ledger reports everything as fresh, which is worse than no ledger
    at all. History is reconstructed once, from the verdict documents and
    registry metadata that were the manual source of truth before this module
    existed. Where only aggregate counts survive, the record says so
    (``lower_bound``) rather than pretending to a precision it does not have.

    Idempotent: records are content-addressed, so re-running adds nothing.
    """
    planned: list[dict] = []
    lane = general_lane()
    for iv in _backfill_intervals():
        planned.append({
            "run": f"pre-ledger-{iv['source'].removesuffix('.json')}",
            "kind": KIND_BACKFILL,
            "source": "backfill",
            "lower_bound": True,
            "note": (f"positional consumption reconstructed from {iv['source']}; "
                     "the end row was recorded, the start is inferred from the "
                     "previous campaign's end (lower bound)"),
            "intervals": [{"lane": lane, "start": iv["start"], "end": iv["end"]}],
        })
    for item in _backfill_raw() + _backfill_structured():
        planned.append({
            "run": f"pre-ledger-{item['run']}",
            "kind": KIND_BACKFILL,
            "source": "backfill",
            "lower_bound": "ids" not in item["set"],
            "note": item["note"],
            "sets": [item["set"]],
        })

    if dry_run:
        for p in planned:
            ivs = ", ".join(f"{i['lane']}[{i['start']:,}, {i['end']:,})"
                            for i in p.get("intervals", ()))
            sts = ", ".join(f"{s['key']} x{s['rows']:,}"
                            f"{' (ids)' if s.get('ids') else ''}"
                            for s in p.get("sets", ()))
            print(f"  {p['run']}: {ivs or sts}")
        return planned

    written = []
    for p in planned:
        written.append(record(
            run=p["run"], kind=p["kind"], source=p["source"],
            lower_bound=p["lower_bound"], note=p["note"],
            intervals=p.get("intervals", ()), sets=p.get("sets", ()),
        ))
    return written


# --------------------------------------------------------------------------- #
# reconciling the campaign constants
# --------------------------------------------------------------------------- #
_OFFSET_CONST_RE = re.compile(
    r'"GENERAL_OFFSET_ROWS"\s*:\s*"(\d+)"')


def reconcile_constants() -> list[dict]:
    """Every campaign's hardcoded start offset, checked against the ledger.

    The constants are historical facts (what that campaign actually used) and
    are deliberately not rewritten -- rewriting them is how they rotted in the
    first place. Safety comes from :func:`resolve_offset`, which the shared
    builders call; this report makes a stale constant visible in one call
    instead of after a wasted run.
    """
    mark = high_water()["end_row"]
    out = []
    for path in sorted(glob.glob("chess-trainer/chess_trainer/*_run.py")):
        try:
            with open(path) as f:
                text = f.read()
        except OSError:
            continue
        m = _OFFSET_CONST_RE.search(text)
        if not m:
            continue
        value = int(m.group(1))
        out.append({
            "module": os.path.basename(path).removesuffix(".py"),
            "default_offset": value,
            "high_water_mark": mark,
            "stale": value < mark,
            "resolved_offset": max(value, mark),
        })
    return sorted(out, key=lambda r: r["default_offset"])


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def main(argv: list[str] | None = None) -> int:
    import argparse

    ap = argparse.ArgumentParser(
        prog="python -m chess_trainer.consumption_ledger",
        description="What has training already consumed?")
    sub = ap.add_subparsers(dest="cmd")

    hw = sub.add_parser("high-water", help="first unconsumed row of a positional lane")
    hw.add_argument("--lane", default=None)

    un = sub.add_parser("unused", help="unused rows of a dataset key")
    un.add_argument("key")
    un.add_argument("--pool-rows", type=int, default=None)

    sub.add_parser("records", help="list every consumption record")
    sub.add_parser("pull", help="merge mirrored records into the local ledger")
    sub.add_parser("reconcile", help="campaign offset constants vs the ledger")
    bf = sub.add_parser("backfill", help="reconstruct pre-ledger consumption")
    bf.add_argument("--dry-run", action="store_true")

    args = ap.parse_args(argv)
    cmd = args.cmd or "records"

    if cmd == "high-water":
        info = high_water(args.lane)
        print(f"lane          {info['lane']}")
        print(f"high water    {info['end_row']:,}  ({info['source']})")
        print(f"  from ledger {info['ledger_end_row']:,}")
        print(f"  from reports{info['report_end_row']:,}  "
              f"({info['scanned_files']} files scanned)")
        for c in info["consumers"][:8]:
            print(f"    {c['end_row']:>12,}  {c['source']}")
    elif cmd == "unused":
        info = unused_rows(args.key, pool_rows=args.pool_rows)
        pool = info["pool_rows"]
        print(f"key           {info['key']}")
        print(f"lane          {info['lane']}")
        print(f"pool rows     {pool if pool is None else f'{pool:,}'}")
        print(f"consumed      {info['consumed_rows']:,}"
              + ("" if info["exact"] else "  (LOWER BOUND: "
                 f"{info['aggregate_only_rows']:,} rows recorded as counts only)"))
        unused = info["unused_rows"]
        print(f"unused        {'unknown' if unused is None else format(unused, ',')}")
        for c in info["contributors"]:
            print(f"    {c['rows']:>9,}  {c['key']:<45} {c['run']}"
                  + ("  (lower bound)" if c["lower_bound"] else ""))
    elif cmd == "records":
        recs = records()
        print(f"{len(recs)} record(s) in {ledger_path()}")
        for r in sorted(recs, key=lambda r: str(r.get("at"))):
            bits = [f"{iv['lane']}[{iv['start']:,},{iv['end']:,})"
                    for iv in r.get("intervals", ())]
            bits += [f"{s['key']}x{s['rows']:,}" for s in r.get("sets", ())]
            print(f"  {r.get('at','')[:19]}  {r['record_id']}  {r.get('kind'):<13} "
                  f"{r.get('run','')[:34]:<34} {'; '.join(bits)}"
                  + ("  [lower bound]" if r.get("lower_bound") else ""))
    elif cmd == "pull":
        print(f"merged {pull()} mirrored record(s)")
    elif cmd == "reconcile":
        rows = reconcile_constants()
        mark = rows[0]["high_water_mark"] if rows else high_water()["end_row"]
        print(f"high-water mark {mark:,}\n")
        for r in rows:
            flag = "STALE -> resolves to %s" % f"{r['resolved_offset']:,}" if r["stale"] else "ok"
            print(f"  {r['module']:<24} {r['default_offset']:>12,}  {flag}")
    elif cmd == "backfill":
        written = backfill(dry_run=args.dry_run)
        if args.dry_run:
            print(f"{len(written)} record(s) would be written")
        else:
            print(f"wrote/confirmed {len(written)} record(s); high water now "
                  f"{high_water()['end_row']:,}")
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
