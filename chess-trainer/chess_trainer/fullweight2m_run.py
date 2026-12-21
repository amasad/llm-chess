"""Full-weight 2M offline campaign machinery — campaign fullweight2m.

One 2,000,000-row full-parameter SFT run on Qwen/Qwen3-8B: 1,840,000 fresh
terse rows + 160,000 unique structured-reasoning rows. No LoRA; one arm only.

CLI phases (mutually exclusive, ordered):

  python -m chess_trainer.fullweight2m_run prepare
      Build and seal the corpus offline. Does NOT require approval, Lambda
      TTL, or completed prereg placeholders. Produces corpus sha256, source
      interval, and exact token counts that must then be pinned in the prereg.

  python -m chess_trainer.fullweight2m_run preflight
      Require: completed prereg (no PLACEHOLDER), explicit approval receipt,
      exact smoke evidence, mirrored corpus (bytes+hash match), serving-
      default snapshot, budget forecast under stop threshold; acquire run
      lease; seal the run plan immutably. Does NOT launch anything and does
      NOT consume the arm.

  python -m chess_trainer.fullweight2m_run run [--dry-run] --region <r>
      Arm-guarded, exactly-once launch controller. Revalidates the sealed plan
      + gates + live inventory, consumes the arm atomically, launches a paid
      Lambda box, polls to active IP, binds+confirms the relay, restores the
      latest relayed checkpoint (exact resume), bootstraps gpu_box/train_fp.py,
      and runs the monitor loop. Reboot-safe: never relaunches an already-
      recorded instance. --dry-run revalidates + prints the real trainer
      command WITHOUT consuming the arm or launching.

  python -m chess_trainer.fullweight2m_run evaluate
      Consume explicit result files / registered metrics in gate order.
      Calls real runner functions (injectable for tests). Writes verdict.

No 'main' alias that misleadingly claims to perform all gates then only
prepares. Each phase is individually idempotent on resume.

Design invariants
-----------------
* Serving default is NEVER changed. register_checkpoint_once is used under a
  default-safety check; verdict never promotes.
* Budget: spent=external cost to-date; accrued_unbilled=instance burn not yet
  billed; committed_interval=minimum burn to next safe terminate point;
  upload_eval_reserve=fixed; contingency=fixed buffer; projected=sum. All
  fields non-negative/finite. Checked before preflight and during monitoring.
* Freshness: offset resolved without declaring; rows_read (including backfill)
  is the declared interval width; live-guarded with raise_on_overlap before
  declaring; declare_reused on resume.
* Corpus construction: streaming to temp file (no large in-memory lists).
* Token counts: real tokenizer (configurable revision), per-slice
  prompt+completion+EOS breakdowns, truncated counted separately.
* Run plan sealed as immutable JSON; preflight refuses if it already exists
  and its sha256 would change.
"""
from __future__ import annotations

import argparse
import glob
import hashlib
import json
import math
import os
import re
import shutil
import sys
import time
from pathlib import Path
from typing import Callable, Iterator

# ── Env defaults BEFORE any chess_trainer import ─────────────────────────── #
NAME = "fullweight2m"

_DEFAULTS: dict[str, str] = {
    "CKPT_PREFIX":              f"{NAME}_",
    "RUN_ID":                   NAME,
    # Corpus composition (frozen by prereg)
    "FW2M_TOTAL_ROWS":          "2000000",
    "FW2M_COT_ROWS":            "160000",
    # Model identity
    "FW2M_BASE_MODEL":          "Qwen/Qwen3-8B",
    "FW2M_BASE_REVISION":       "b968826d9c46dd6066d109eabc6255188de91218",
    # Training hyperparameters (frozen)
    "FW2M_BATCH_SIZE":          "128",
    "FW2M_LR":                  "2e-5",
    "FW2M_MAX_SEQ_LEN":         "2048",
    "FW2M_CHECKPOINT_STEPS":    "250",
    # Budget
    "FW2M_BUDGET_HARD_CAP":     "2000.0",
    "FW2M_BUDGET_STOP_THRESH":  "1900.0",
    "FW2M_BUDGET_UPLOAD_EVAL":  "75.0",   # fixed upload+eval reserve
    "FW2M_BUDGET_CONTINGENCY":  "25.0",   # fixed contingency buffer
    # Structured reasoning slice key
    "FW2M_STRUCTURED_KEY":      "fullweight2m_structured_s160000_sha470bcb16d18643a6",
    "FW2M_STRUCTURED_ROWS":     "160000",
    # Evaluation
    "FW2M_WIDE_BENCH_GAMES":    "150",
    "FW2M_ELO_GAMES":           "50",
    "FW2M_ELO_BAND":            "50",     # Elo points above shipped default to RECOMMEND
    # Lambda TTL (hours; 0 means not set)
    "FW2M_LAMBDA_TTL_HOURS":    "0",
    # Freshness monitoring thresholds (seconds)
    "FW2M_HEARTBEAT_STALE_SECS": "1800",
    "FW2M_RELAY_STALE_SECS":    "3600",
    # Paths
    "FW2M_APPROVAL_RECEIPT":    f"chess-trainer/artifacts/{NAME}_approval.json",
    "FW2M_SMOKE_EVIDENCE":      f"chess-trainer/artifacts/{NAME}_smoke.json",
    "FW2M_SMOKE_FAILURES_DIR":  f"chess-trainer/artifacts/{NAME}_smoke_failures",
    "FW2M_RUN_PLAN":            f"chess-trainer/artifacts/{NAME}_run_plan.json",
}
for _k, _v in _DEFAULTS.items():
    os.environ.setdefault(_k, _v)

# ── Now import chess_trainer modules ─────────────────────────────────────── #
from chess_trainer import checkpoints                       # noqa: E402
from chess_trainer import consumption_ledger                # noqa: E402
from chess_trainer import conversion_gate                   # noqa: E402
from chess_trainer import dataset_registry                  # noqa: E402
from chess_trainer import fullweight2m_structured           # noqa: E402
from chess_trainer import public_data_pipeline as general   # noqa: E402
from chess_trainer import verdict_tables                    # noqa: E402
from chess_trainer.pointer_file import write_json_atomic    # noqa: E402
from chess_trainer.run_status import acquire_lease, LeaseHeldError  # noqa: E402

# ── Frozen constants ─────────────────────────────────────────────────────── #
TOTAL: int         = int(os.environ["FW2M_TOTAL_ROWS"])
COT_ROWS: int      = int(os.environ["FW2M_COT_ROWS"])
TERSE_ROWS: int    = TOTAL - COT_ROWS               # 1,840,000
BASE_MODEL: str    = os.environ["FW2M_BASE_MODEL"]
BASE_REVISION: str = os.environ["FW2M_BASE_REVISION"]
BATCH: int         = int(os.environ["FW2M_BATCH_SIZE"])
LR: float          = float(os.environ["FW2M_LR"])
MAX_SEQ: int       = int(os.environ["FW2M_MAX_SEQ_LEN"])
CKPT_STEPS: int    = int(os.environ["FW2M_CHECKPOINT_STEPS"])
HARD_CAP: float    = float(os.environ["FW2M_BUDGET_HARD_CAP"])
STOP_THRESH: float = float(os.environ["FW2M_BUDGET_STOP_THRESH"])
UPLOAD_EVAL_RES: float = float(os.environ["FW2M_BUDGET_UPLOAD_EVAL"])
CONTINGENCY: float = float(os.environ["FW2M_BUDGET_CONTINGENCY"])
STRUCT_KEY: str    = os.environ["FW2M_STRUCTURED_KEY"]
STRUCT_ROWS: int   = int(os.environ["FW2M_STRUCTURED_ROWS"])
LAMBDA_TTL: float  = float(os.environ["FW2M_LAMBDA_TTL_HOURS"])
HEARTBEAT_STALE: int = int(os.environ["FW2M_HEARTBEAT_STALE_SECS"])
RELAY_STALE: int   = int(os.environ["FW2M_RELAY_STALE_SECS"])
DEGRADATION_RELATIVE: float = 0.20
DEGRADATION_CHECKPOINTS: int = 3
APPROVAL_PATH: str = os.environ["FW2M_APPROVAL_RECEIPT"]
SMOKE_PATH: str    = os.environ["FW2M_SMOKE_EVIDENCE"]
SMOKE_FAILURES_DIR: str = os.environ["FW2M_SMOKE_FAILURES_DIR"]
RUN_PLAN_PATH: str = os.environ["FW2M_RUN_PLAN"]
ELO_BAND: float    = float(os.environ["FW2M_ELO_BAND"])

assert TERSE_ROWS + COT_ROWS == TOTAL
assert TERSE_ROWS == 1_840_000
assert COT_ROWS == 160_000
assert STRUCT_ROWS == COT_ROWS
assert HARD_CAP > STOP_THRESH > 0

TOTAL_STEPS: int = (TOTAL + BATCH - 1) // BATCH   # = 15_625

# ── Paths ─────────────────────────────────────────────────────────────────── #
ART           = "chess-trainer/artifacts"
ARM_FILE      = f"{ART}/.arm-{NAME}"
CAMPAIGN_PATH = f"{ART}/{NAME}_campaign.json"
REPORT_PATH   = f"{ART}/{NAME}_corpus_report.json"
CORPUS_PATH   = f"{ART}/{NAME}_dataset.jsonl"
PREREG_PATH   = "chess-trainer/docs/research/FULLWEIGHT2M_PREREG.md"
OPSLOG_PATH   = "chess-trainer/docs/research/FULLWEIGHT2M_OPSLOG.md"
VERDICT_PATH  = "chess-trainer/docs/research/FULLWEIGHT2M_VERDICT.md"
GPU_DIR       = os.path.join(os.path.dirname(os.path.dirname(__file__)), "gpu_box")

# ── Four holdout identity categories from conversion_gate ────────────────── #
_HOLDOUT_CATS = ("game_id", "position", "exact_game", "opponent_line")

# ─────────────────────────────────────────────────────────────────────────────
# §0  Tiny IO helpers
# ─────────────────────────────────────────────────────────────────────────────

def _read_json(path: str) -> dict | None:
    try:
        with open(path) as f:
            return json.load(f)
    except (OSError, json.JSONDecodeError):
        return None


def _write_json(path: str, obj: dict) -> None:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    write_json_atomic(path, obj)


def _update_campaign(**fields) -> dict:
    doc = _read_json(CAMPAIGN_PATH) or {}
    doc.update(fields)
    _write_json(CAMPAIGN_PATH, doc)
    return doc


def _count_rows(path: str) -> int:
    if not os.path.exists(path):
        return 0
    n = 0
    with open(path, "rb") as f:
        for line in f:
            if line.strip():
                n += 1
    return n


def _sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _now_iso() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def _walk_end_rows(obj: object, src: str, out: list[dict]) -> None:
    if isinstance(obj, dict):
        end = None
        if isinstance(obj.get("our_end_row"), int):
            end = obj["our_end_row"]
        elif isinstance(obj.get("general_offset"), int):
            consumed = obj.get("general_rows_consumed") or obj.get("general_rows")
            if isinstance(consumed, int):
                end = obj["general_offset"] + consumed
        if end is not None and end > 0:
            out.append({"source": src, "end_row": end})
        for k, v in obj.items():
            _walk_end_rows(v, f"{src}:{k}", out)
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            _walk_end_rows(v, f"{src}[{i}]", out)


# ─────────────────────────────────────────────────────────────────────────────
# §1  Run-status lease
# ─────────────────────────────────────────────────────────────────────────────

def _acquire_run_lease() -> None:
    """Claim the single-writer lease for the campaign run. Raises on conflict."""
    try:
        acquire_lease(NAME)
    except LeaseHeldError as exc:
        raise SystemExit(f"[{NAME}] Cannot acquire run lease: {exc}") from exc


# ─────────────────────────────────────────────────────────────────────────────
# §2  Freshness: offset resolution, disjointness, declaration
# ─────────────────────────────────────────────────────────────────────────────

def _resolve_terse_offset_no_declare() -> tuple[int, dict]:
    """Resolve offset without declaring consumption.

    Uses max(scanner high-water, declared end rows from reports, ledger
    next_offset). Live-guards disjointness against rows_read (TERSE_ROWS +
    a 5%-headroom buffer for holdout backfill). Declaration happens AFTER
    streaming completes and we know the actual source_end.
    """
    from chess_trainer import scale5x_run

    scale5x_run.GEN_OFFSET, scale5x_run.TOTAL = 1 << 62, 0
    probe = scale5x_run._disjointness_evidence()
    scanner_mark = int(probe["high_water_mark"])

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
            _walk_end_rows(doc, os.path.basename(p), found)
    found.sort(key=lambda x: -x["end_row"])
    declared_mark = found[0]["end_row"] if found else 0

    ledger_mark = consumption_ledger.next_offset()
    offset = max(scanner_mark, declared_mark, ledger_mark)

    if offset <= 0:
        raise SystemExit(
            "No prior consumption found by any scanner. "
            "Not credible for this lineage — refusing to start at offset 0.")

    # Live-guard against TERSE_ROWS rows starting at offset.
    # We do NOT declare here; declaration waits for the actual source_end.
    ledger_ev = consumption_ledger.disjointness_evidence(
        offset, TERSE_ROWS, raise_on_overlap=True)

    # Also live-guard scale5x scanner
    scale5x_run.GEN_OFFSET, scale5x_run.TOTAL = offset, TERSE_ROWS
    scanner_ev = scale5x_run._disjointness_evidence()

    ev = {
        "scanner_high_water_mark": scanner_mark,
        "declared_mark": declared_mark,
        "declared_source": found[0]["source"] if found else None,
        "ledger_next_offset": ledger_mark,
        "resolved_offset": offset,
        "ledger_evidence": ledger_ev,
        "scanner_evidence": scanner_ev,
        "offset_rule": (
            "max(scale5x scanner high-water, max declared our_end_row/"
            "general_offset+consumed, consumption_ledger.next_offset); "
            "live-guarded; declared after streaming completes"),
    }
    print(f"[{NAME}] terse tail offset: {offset:,} "
          f"(scanner={scanner_mark:,}, declared={declared_mark:,}, "
          f"ledger={ledger_mark:,})")
    return offset, ev


def _declare_consumption(offset: int, rows_read: int) -> None:
    """Declare the full source interval after streaming completes.

    rows_read is the width of the actual interval consumed from the cache,
    including any rows excluded for holdout backfill. This is what advances
    the high-water mark for future campaigns.
    """
    consumption_ledger.declare_general(
        [CORPUS_PATH], offset, rows_read,
        note=f"{NAME} terse tail + holdout backfill; interval [{offset:,}, {offset+rows_read:,})")
    print(f"[{NAME}] consumption declared: [{offset:,}, {offset + rows_read:,})")


def _declare_reused_on_resume(report: dict) -> int:
    """On resume, re-declare consumption from the existing report.

    Returns the recorded offset.
    """
    offset = consumption_ledger.declare_reused(
        [CORPUS_PATH], report,
        rows=report.get("general_rows_consumed", TERSE_ROWS),
        label=NAME)
    if offset is None:
        raise SystemExit(
            "Resume: corpus report exists but predates offset recording. "
            "Cannot safely determine freshness; refuse to continue.")
    print(f"[{NAME}] resume: declared reused interval from report "
          f"(offset {offset:,})")
    return offset


# ─────────────────────────────────────────────────────────────────────────────
# §3  General cache helpers
# ─────────────────────────────────────────────────────────────────────────────

def _require_general_cache(offset: int, need_through: int) -> str:
    """Return verified general cache path with enough rows."""
    source = os.environ.get("PUBLIC_DATA_URL", general.DEFAULT_PUBLIC_URL)
    min_depth = int(os.environ.get("PUBLIC_MIN_DEPTH", "20"))
    cache_path, meta_path = general._cache_paths(source, min_depth)
    cache_key = general._cache_key(source, min_depth)
    dataset_registry.pull(cache_key, cache_path, meta_path)
    if not os.path.exists(cache_path):
        raise SystemExit(
            f"General cache {cache_path} missing and not recoverable "
            f"(key {cache_key!r}). Refusing to build blind.")
    rows = _count_rows(cache_path)
    if rows < offset:
        raise SystemExit(
            f"General cache has {rows:,} rows < offset {offset:,}.")
    if rows < need_through:
        raise SystemExit(
            f"General cache has {rows:,} rows but we need through {need_through:,} "
            f"(offset {offset:,} + terse rows {TERSE_ROWS:,} + backfill headroom).")
    print(f"[{NAME}]   general cache: {rows:,} rows (need through ~{need_through:,})")
    return cache_path


# ─────────────────────────────────────────────────────────────────────────────
# §4  Conversion pack and holdout sets
# ─────────────────────────────────────────────────────────────────────────────

def _load_pack_safe() -> dict:
    """Load and validate the frozen conversion pack. Raises on failure."""
    try:
        pack = conversion_gate.load_pack()
    except conversion_gate.PackError as e:
        raise SystemExit(f"[{NAME}] Conversion pack load failed: {e}") from e
    print(f"[{NAME}] conversion pack: {len(pack.get('positions', []))} positions, "
          f"sha {pack.get('positions_sha256', '?')[:12]}..")
    return pack


def _holdout_sets(pack: dict) -> tuple[set, set, set, set]:
    """Return (game_ids, position_fingerprints, source_game_fps, opponent_line_fps)."""
    h = pack.get("holdout") or {}
    return (
        set(h.get("game_ids") or []),
        set(h.get("position_fingerprints") or []),
        set(h.get("source_game_fingerprints") or []),
        set(h.get("opponent_line_fingerprints") or []),
    )


def _holdout_exclude_row(row: dict, game_ids: set, positions: set,
                         games: set, lines: set) -> str | None:
    """Return the category name if row must be excluded, else None.

    Raises SystemExit on unparseable/malformed rows — do not silently skip.
    Applies position_fingerprint only when the positions holdout set is
    non-empty and the row has no pre-computed fingerprint.
    """
    if row.get("game_id") in game_ids:
        return "game_id"
    if positions:
        pfp = row.get("position_fingerprint")
        if not pfp and row.get("fen"):
            try:
                pfp = conversion_gate.position_fingerprint(row["fen"])
            except conversion_gate.PackError as e:
                # A row with an invalid FEN that has no pre-computed fingerprint
                # and the position holdout set is non-empty is malformed:
                # we cannot verify it is not a holdout — fail loudly.
                raise SystemExit(
                    f"[{NAME}] Malformed row: FEN {row.get('fen')!r} is invalid "
                    f"and position holdout set is non-empty ({len(positions)} fps). "
                    f"Error: {e}. Cannot guarantee holdout safety.") from e
        if pfp and pfp in positions:
            return "position"
    if row.get("source_game_fingerprint") in games:
        return "exact_game"
    if row.get("opponent_line_fingerprint") in lines:
        return "opponent_line"
    return None


# ─────────────────────────────────────────────────────────────────────────────
# §5  Structured reasoning slice validation
# ─────────────────────────────────────────────────────────────────────────────

def verify_structured_slice(slice_path: str) -> dict:
    """Verify identity of the structured slice: row count + unique FENs.

    Uses conversion_gate.position_fingerprint (via position_key) to normalise
    FEN identity, consistent with exclude_holdouts. Requires valid FEN on every
    row — malformed rows fail loudly. Returns provenance dict.
    """
    if not os.path.exists(slice_path):
        raise SystemExit(
            f"Structured slice not found: {slice_path}. "
            "Pull from dataset_registry or provide path before prepare.")

    seen_positions: set[str] = set()
    count = 0
    malformed = 0
    with open(slice_path, "rb") as f:
        for lineno, raw in enumerate(f, 1):
            raw = raw.strip()
            if not raw:
                continue
            try:
                row = json.loads(raw.decode("utf-8"))
            except (json.JSONDecodeError, UnicodeDecodeError) as e:
                malformed += 1
                raise SystemExit(
                    f"[{NAME}] Malformed JSON on line {lineno} of structured "
                    f"slice {slice_path}: {e}") from e
            if not isinstance(row, dict):
                malformed += 1
                raise SystemExit(
                    f"[{NAME}] Line {lineno} of structured slice is not a JSON "
                    f"object: {type(row)}")
            fen = row.get("fen")
            if not fen:
                raise SystemExit(
                    f"[{NAME}] Structured row on line {lineno} has no 'fen' field. "
                    "Fullweight2m requires valid FEN for exact positional identity.")
            try:
                # Use the canonical position identity, which deliberately
                # ignores FEN counters. Two rows that differ only by move
                # counters are the same chess position and are not unique.
                position = conversion_gate.position_key(fen)
            except conversion_gate.PackError as e:
                raise SystemExit(
                    f"[{NAME}] Invalid FEN on line {lineno} of structured slice: "
                    f"{fen!r}: {e}") from e
            seen_positions.add(position)
            count += 1

    if count != STRUCT_ROWS:
        raise SystemExit(
            f"[{NAME}] Structured slice has {count:,} rows, expected {STRUCT_ROWS:,}.")
    if len(seen_positions) != STRUCT_ROWS:
        dups = count - len(seen_positions)
        raise SystemExit(
            f"[{NAME}] Structured slice has {dups:,} duplicate canonical positions. "
            f"Requires {STRUCT_ROWS:,} unique positional identities.")

    sha = _sha256_file(slice_path)
    prov = {
        "key": STRUCT_KEY,
        "path": slice_path,
        "rows": count,
        "unique_positions": len(seen_positions),
        "duplicates": 0,
        "sha256": sha,
        "lineage_note": (
            f"Canonical-unique sealed union (key {STRUCT_KEY!r}): 156,708 "
            "agreement-filtered rows plus 3,292 legal human-commentary "
            "backfills. NOT claimed unseen; only terse rows are declared fresh."),
    }
    print(f"[{NAME}] structured slice: {count:,} rows, "
          f"{len(seen_positions):,} unique canonical positions, sha {sha[:12]}..")
    return prov


# ─────────────────────────────────────────────────────────────────────────────
# §6  Tokenizer counts
# ─────────────────────────────────────────────────────────────────────────────

def count_tokens_exact(
    corpus_path: str,
    *,
    model_name: str = "",
    revision: str = "",
    max_seq: int = 2048,
    sample_rows: int | None = None,
) -> dict:
    """Count tokens as the trainer sees them using the real base tokenizer.

    For each row: encode prompt+completion+EOS, truncate to max_seq. Report
    prompt_tokens, completion_tokens, total_tokens, truncated_rows by slice
    type (terse vs structured, detected by is_cot_row).

    If ``sample_rows`` is given, count only that many rows (for smoke tests).
    Returns counts dict. Raises on tokenizer load failure.
    """
    try:
        from transformers import AutoTokenizer
        from chess_trainer.cot_placement import is_cot_row
    except ImportError as e:
        raise SystemExit(
            f"[{NAME}] Cannot count tokens: {e}. "
            "Install transformers before running prepare.") from e

    tok_kwargs: dict = {"use_fast": True}
    if revision:
        tok_kwargs["revision"] = revision
    tok = AutoTokenizer.from_pretrained(model_name or BASE_MODEL, **tok_kwargs)
    # Pin tokenizer identity
    tok_hash = hashlib.sha256(
        json.dumps(tok.get_vocab(), sort_keys=True).encode()
    ).hexdigest()
    tok_fingerprint = {
        "model_name": model_name or BASE_MODEL,
        "revision": revision or "HEAD",
        "vocab_size": tok.vocab_size,
        "vocab_sha256": tok_hash[:16],
    }

    eos_id = tok.eos_token_id

    stats = {
        "terse":      {"prompt": 0, "completion": 0, "total": 0, "truncated": 0, "rows": 0},
        "structured": {"prompt": 0, "completion": 0, "total": 0, "truncated": 0, "rows":0},
    }

    rows_counted = 0
    with open(corpus_path, "rb") as f:
        for lineno, raw in enumerate(f, 1):
            raw = raw.strip()
            if not raw:
                continue
            try:
                row = json.loads(raw.decode("utf-8"))
            except (json.JSONDecodeError, UnicodeDecodeError) as e:
                raise SystemExit(
                    f"[{NAME}] Token count: malformed JSON line {lineno}: {e}") from e
            if not isinstance(row, dict):
                raise SystemExit(
                    f"[{NAME}] Token count: line {lineno} is not a JSON object")

            # Reconstruct prompt/completion the same way the trainer does
            prompt = row.get("prompt") or ""
            completion = row.get("completion") or row.get("response") or ""
            # Match gpu_box/train_fp.py exactly: prompt and completion are
            # encoded independently before concatenation. Encoding their
            # concatenated text can merge a boundary token and is not exact.
            prompt_ids = tok.encode(prompt, add_special_tokens=False)
            completion_ids = tok.encode(completion, add_special_tokens=False)
            if eos_id is not None:
                completion_ids = completion_ids + [eos_id]
            ids = prompt_ids + completion_ids

            n_prompt = len(prompt_ids)
            n_completion = len(completion_ids)

            truncated = 0
            if len(ids) > max_seq:
                truncated = 1
                ids = ids[:max_seq]
                # Re-derive split after truncation
                n_prompt = min(n_prompt, max_seq)
                n_completion = max(0, len(ids) - n_prompt)

            slice_type = "structured" if is_cot_row(raw.decode("utf-8")) else "terse"
            s = stats[slice_type]
            s["prompt"] += n_prompt
            s["completion"] += n_completion
            s["total"] += len(ids)
            s["truncated"] += truncated
            s["rows"] += 1

            rows_counted += 1
            if sample_rows is not None and rows_counted >= sample_rows:
                break

    total_tokens = stats["terse"]["total"] + stats["structured"]["total"]
    return {
        "tokenizer": tok_fingerprint,
        "terse": dict(stats["terse"]),
        "structured": dict(stats["structured"]),
        "total_tokens": total_tokens,
        "total_rows_counted": rows_counted,
        "max_seq": max_seq,
        "note": ("prompt+completion+EOS, truncated to max_seq; "
                 "prompt/completion split is approximate when truncated"),
    }


# ─────────────────────────────────────────────────────────────────────────────
# §7  Corpus construction (streaming; no large in-memory lists)
# ─────────────────────────────────────────────────────────────────────────────

def _stream_terse_with_exclusion(
    cache_path: str,
    offset: int,
    need_terse: int,
    game_ids: set,
    positions: set,
    games: set,
    lines: set,
) -> tuple[int, dict]:
    """Stream terse rows to CORPUS_PATH.tmp (partial), applying holdout exclusion.

    Writes directly to a temp file as rows are accepted to avoid buffering 1.84M
    dicts in memory. Returns (rows_read_from_cache, stats_dict) so callers know
    the full declared interval.

    Fails loudly on malformed rows. Reports counts per holdout category.
    """
    tmp_terse = CORPUS_PATH + ".terse.tmp"
    os.makedirs(os.path.dirname(CORPUS_PATH) or ".", exist_ok=True)

    removed: dict[str, int] = {cat: 0 for cat in _HOLDOUT_CATS}
    rows_read = 0      # rows read from cache past offset
    rows_kept = 0      # clean terse rows written
    source_end = offset

    with open(cache_path, "rb") as cache_f, open(tmp_terse, "wb") as out_f:
        abs_pos = 0
        for lineno, raw in enumerate(cache_f, 1):
            if abs_pos < offset:
                abs_pos += 1
                continue

            raw_stripped = raw.strip()
            if not raw_stripped:
                abs_pos += 1
                continue

            # Fail loudly on malformed JSON — do not silently skip
            try:
                row = json.loads(raw_stripped.decode("utf-8"))
            except (json.JSONDecodeError, UnicodeDecodeError) as e:
                raise SystemExit(
                    f"[{NAME}] Malformed JSON at cache line {lineno} "
                    f"(abs pos {abs_pos}): {e}") from e
            if not isinstance(row, dict):
                raise SystemExit(
                    f"[{NAME}] Cache line {lineno} is not a JSON object: "
                    f"{type(row)}")

            rows_read += 1
            source_end = abs_pos + 1  # exclusive end of what we've read

            cat = _holdout_exclude_row(row, game_ids, positions, games, lines)
            if cat is not None:
                removed[cat] += 1
            else:
                # Canonical JSON with compact separators for determinism
                out_f.write(
                    json.dumps(row, separators=(",", ":"), sort_keys=False).encode()
                    + b"\n"
                )
                rows_kept += 1
                if rows_kept >= need_terse:
                    abs_pos += 1
                    break

            abs_pos += 1

    if rows_kept < need_terse:
        raise SystemExit(
            f"[{NAME}] Terse stream came up short after holdout exclusion: "
            f"{rows_kept:,} < {need_terse:,}. "
            f"Rows read: {rows_read:,}, excluded: {sum(removed.values()):,}.")

    stats = {
        "source_interval_start": offset,
        "source_interval_end": source_end,
        "rows_read_from_cache": rows_read,
        "holdout_removed": removed,
        "total_excluded": sum(removed.values()),
        "rows_kept": rows_kept,
    }
    return rows_read, stats


def _stream_structured_with_exclusion(
    slice_path: str,
    game_ids: set,
    positions: set,
    games: set,
    lines: set,
) -> tuple[str, dict]:
    """Filter structured slice for holdouts, write to temp file.

    Returns (tmp_path, stats). Fails if exclusion leaves fewer than COT_ROWS rows.
    """
    tmp_struct = CORPUS_PATH + ".struct.tmp"
    removed: dict[str, int] = {cat: 0 for cat in _HOLDOUT_CATS}
    kept = 0

    with open(slice_path, "rb") as in_f, open(tmp_struct, "wb") as out_f:
        for lineno, raw in enumerate(in_f, 1):
            raw_stripped = raw.strip()
            if not raw_stripped:
                continue
            try:
                row = json.loads(raw_stripped.decode("utf-8"))
            except (json.JSONDecodeError, UnicodeDecodeError) as e:
                raise SystemExit(
                    f"[{NAME}] Malformed JSON on line {lineno} of structured "
                    f"slice: {e}") from e
            if not isinstance(row, dict):
                raise SystemExit(
                    f"[{NAME}] Structured slice line {lineno} is not a JSON object")

            cat = _holdout_exclude_row(row, game_ids, positions, games, lines)
            if cat is not None:
                removed[cat] += 1
            else:
                out_f.write(
                    json.dumps(row, separators=(",", ":"), sort_keys=False).encode()
                    + b"\n"
                )
                kept += 1

    total_removed = sum(removed.values())
    if kept < COT_ROWS:
        raise SystemExit(
            f"[{NAME}] Structured slice: after holdout exclusion only {kept:,} rows "
            f"remain (removed {total_removed:,}); need {COT_ROWS:,}. "
            "Regenerate slice with a larger pool.")

    stats = {"holdout_removed": removed, "total_excluded": total_removed, "rows_kept": kept}
    return tmp_struct, stats


def _interleave_to_final(tmp_terse: str, tmp_struct: str) -> str:
    """Interleave terse and structured rows into final corpus temp file.

    Deterministic: terse rows at positions i where (i+1) % period != 0;
    structured rows at evenly spaced positions. Returns path of final temp file.

    Uses streaming (no in-memory row lists).
    """
    tmp_final = CORPUS_PATH + ".final.tmp"

    # Period: every ~11.5 terse rows, one structured row
    # Exact period: TERSE_ROWS / COT_ROWS = 1840000 / 160000 = 11.5
    # Place structured row at position floor((k + 0.5) * 11.5) for k=0..COT_ROWS-1
    # Equivalently: after every 11 or 12 terse rows.
    # We use a counter-based approach for exact reproducibility.
    terse_per_struct = TERSE_ROWS / COT_ROWS  # = 11.5 exactly
    next_struct_at = terse_per_struct  # next terse-row count at which to emit struct

    terse_rows = 0
    struct_rows = 0
    total_written = 0

    with open(tmp_terse, "rb") as t_f, \
         open(tmp_struct, "rb") as s_f, \
         open(tmp_final, "wb") as out_f:

        t_line = t_f.readline()
        s_line = s_f.readline()

        while t_line or s_line:
            # Decide whether to emit a structured row now
            emit_struct = (
                s_line and
                terse_rows >= math.floor(next_struct_at) and
                struct_rows < COT_ROWS
            )
            if emit_struct:
                out_f.write(s_line.rstrip(b"\n") + b"\n")
                struct_rows += 1
                next_struct_at += terse_per_struct
                s_line = s_f.readline()
                total_written += 1
            elif t_line:
                out_f.write(t_line.rstrip(b"\n") + b"\n")
                terse_rows += 1
                t_line = t_f.readline()
                total_written += 1
            else:
                # No more terse; flush remaining struct
                while s_line:
                    out_f.write(s_line.rstrip(b"\n") + b"\n")
                    struct_rows += 1
                    total_written += 1
                    s_line = s_f.readline()
                break

        # Flush any remaining terse after all struct placed
        while t_line:
            out_f.write(t_line.rstrip(b"\n") + b"\n")
            terse_rows += 1
            total_written += 1
            t_line = t_f.readline()
        # Flush remaining struct
        while s_line and s_line.strip():
            out_f.write(s_line.rstrip(b"\n") + b"\n")
            struct_rows += 1
            total_written += 1
            s_line = s_f.readline()

    if total_written != TOTAL:
        raise SystemExit(
            f"[{NAME}] Interleaved corpus has {total_written:,} rows, "
            f"expected {TOTAL:,} ({terse_rows:,} terse + {struct_rows:,} structured).")
    return tmp_final


def build_corpus(pack: dict, structured_slice_path: str) -> dict:
    """Build the 2M corpus. Idempotent: skip rebuild if corpus/report valid.

    Streams to temp files; never holds the full corpus in memory.
    Declares the full source interval only after streaming completes.
    On resume, re-hashes existing file and validates report counts.
    Returns the corpus report dict.
    """
    # ── Idempotent resume check ──────────────────────────────────────────── #
    report = _read_json(REPORT_PATH)
    if report and os.path.exists(CORPUS_PATH):
        existing_rows = _count_rows(CORPUS_PATH)
        if existing_rows == TOTAL:
            # Validate composition matches report
            if (report.get("total_rows") != TOTAL or
                    report.get("terse_rows") != TERSE_ROWS or
                    report.get("structured_rows") != COT_ROWS):
                raise SystemExit(
                    f"[{NAME}] Resume: corpus has {existing_rows:,} rows but "
                    "report composition mismatch. Corrupt resume state.")
            # Re-hash to verify
            actual_sha = _sha256_file(CORPUS_PATH)
            if report.get("corpus_sha256") and actual_sha != report["corpus_sha256"]:
                raise SystemExit(
                    f"[{NAME}] Resume: corpus sha256 mismatch "
                    f"(file={actual_sha[:12]}.., report={report['corpus_sha256'][:12]}..). "
                    "File may be corrupt.")
            # Declare reused interval from report
            _declare_reused_on_resume(report)
            print(f"[{NAME}] corpus already built ({TOTAL:,} rows); resuming.")
            return report

    # ── Fresh build ──────────────────────────────────────────────────────── #
    print(f"[{NAME}] building corpus: "
          f"{TERSE_ROWS:,} terse + {COT_ROWS:,} structured = {TOTAL:,} rows ...")

    # Resolve offset (no declaration yet)
    offset, disjointness_ev = _resolve_terse_offset_no_declare()

    # Validate general cache has enough rows (include backfill headroom)
    backfill_headroom = max(1000, int(TERSE_ROWS * 0.05))
    cache_path = _require_general_cache(offset, offset + TERSE_ROWS + backfill_headroom)

    # Verify structured slice
    struct_prov = verify_structured_slice(structured_slice_path)

    # Load holdout sets
    game_ids, pos_fps, game_fps, line_fps = _holdout_sets(pack)

    # Stream terse rows to temp file
    rows_read, terse_stats = _stream_terse_with_exclusion(
        cache_path, offset, TERSE_ROWS, game_ids, pos_fps, game_fps, line_fps)

    # Filter structured slice
    tmp_struct, struct_stats = _stream_structured_with_exclusion(
        structured_slice_path, game_ids, pos_fps, game_fps, line_fps)

    # Interleave to final corpus
    tmp_final = _interleave_to_final(CORPUS_PATH + ".terse.tmp", tmp_struct)

    # Atomic rename
    os.replace(tmp_final, CORPUS_PATH)

    # Clean up terse temp
    for tmp in (CORPUS_PATH + ".terse.tmp", CORPUS_PATH + ".struct.tmp"):
        try:
            os.remove(tmp)
        except OSError:
            pass

    # Declare the full source interval now that we know rows_read
    _declare_consumption(offset, rows_read)

    corpus_sha = _sha256_file(CORPUS_PATH)

    report = {
        "total_rows": TOTAL,
        "terse_rows": TERSE_ROWS,
        "structured_rows": COT_ROWS,
        "general_offset": offset,
        "general_rows_consumed": rows_read,
        "our_end_row": terse_stats["source_interval_end"],
        "source_interval": {
            "start": terse_stats["source_interval_start"],
            "end": terse_stats["source_interval_end"],
        },
        "terse_holdout_removed": terse_stats["holdout_removed"],
        "terse_total_excluded": terse_stats["total_excluded"],
        "structured_holdout_removed": struct_stats["holdout_removed"],
        "structured_total_excluded": struct_stats["total_excluded"],
        "structured_provenance": struct_prov,
        "disjointness": disjointness_ev,
        "corpus_sha256": corpus_sha,
        "token_totals": None,   # filled by count_tokens_exact in prepare phase
        "base_model": BASE_MODEL,
        "base_revision": BASE_REVISION,
        "hyperparameters": {
            "batch_size": BATCH,
            "learning_rate": LR,
            "max_seq_len": MAX_SEQ,
            "checkpoint_steps": CKPT_STEPS,
            "full_param": True,
            "lora": False,
            "epochs": 1,
        },
        "freshness": (
            f"terse = general-cache [{offset:,}, {terse_stats['source_interval_end']:,}) "
            f"live-guarded; structured = sealed slice {STRUCT_KEY!r} NOT claimed "
            "unseen (freshcont trained on it); holdout exclusion applied to both."),
        "steps": TOTAL_STEPS,
        "built_at": _now_iso(),
    }

    # Mirror through dataset_registry with content-addressed key
    meta_path = CORPUS_PATH.replace(".jsonl", ".meta.json")
    _write_json(meta_path, {"rows": TOTAL, "params": report})
    ds_key = f"{NAME}_dataset_s{TOTAL}_sha{corpus_sha[:16]}"
    pushed = dataset_registry.push(
        ds_key, CORPUS_PATH, meta_path, rows=TOTAL, exhausted=False, params=report)
    report["dataset_key"] = ds_key
    report["dataset_mirrored"] = pushed

    _write_json(REPORT_PATH, report)
    _update_campaign(
        corpus_report_path=REPORT_PATH,
        general_offset=offset,
        our_end_row=terse_stats["source_interval_end"],
        corpus_sha256=corpus_sha,
        corpus_ds_key=ds_key,
    )
    print(f"[{NAME}] corpus built: {TOTAL:,} rows, sha {corpus_sha[:12]}..")
    return report


# ─────────────────────────────────────────────────────────────────────────────
# §8  Serving default snapshot/guard
# ─────────────────────────────────────────────────────────────────────────────

def snapshot_serving_default() -> dict:
    """Record current serving default. Never mutates it."""
    default_id = checkpoints.get_default_id()
    default_ckpt = checkpoints.get_default_checkpoint() or {}
    snap = {
        "snapshot_at": _now_iso(),
        "default_id": default_id,
        "default_sampler_path": default_ckpt.get("sampler_path"),
        "default_label": default_ckpt.get("label"),
    }
    _update_campaign(serving_default_snapshot=snap)
    print(f"[{NAME}] serving default snapshot: {default_id!r}")
    return snap


def verify_default_unchanged(snapshot: dict) -> None:
    """Assert serving default matches pre-launch snapshot. Fails loudly."""
    current_id = checkpoints.get_default_id()
    expected_id = snapshot.get("default_id")
    if current_id != expected_id:
        raise SystemExit(
            f"[{NAME}] INTEGRITY VIOLATION: serving default changed! "
            f"Expected {expected_id!r}, current {current_id!r}. "
            "Investigation required.")


# ─────────────────────────────────────────────────────────────────────────────
# §9  Checkpoint registration (idempotent, default-safe)
# ─────────────────────────────────────────────────────────────────────────────

def register_trained_checkpoint(
    sampler_path: str,
    label: str,
    metrics: dict,
    snapshot: dict,
) -> str:
    """Register checkpoint idempotently without changing the serving default.

    Uses register_checkpoint_once for crash-window idempotency. Verifies
    default has not changed before and after registration.
    """
    expected_id = snapshot.get("default_id")
    if expected_id is None:
        raise SystemExit(
            f"[{NAME}] Pre-launch snapshot missing default_id. "
            "Cannot safely register checkpoint.")

    verify_default_unchanged(snapshot)

    # Registration is URI-idempotent and safe across crash windows.
    # We layer the expected_default guard on top via pre/post check since
    # register_checkpoint_once does not accept expected_default.
    with checkpoints._file_lock():
        data = checkpoints._read_all()
        reg = data.get(checkpoints.REGISTRY, {})
        current_default = reg.get("default")
        if current_default != expected_id:
            raise RuntimeError(
                f"checkpoint registration observed a different serving default: "
                f"{current_default!r} != {expected_id!r}; "
                "refusing experiment registration")

    ckpt_id = checkpoints.register_checkpoint_once(
        stage=f"{NAME}_sft",
        sampler_path=sampler_path,
        label=label,
        metrics=metrics,
        modes=["play"],
    )

    # Post-registration default guard
    verify_default_unchanged(snapshot)
    print(f"[{NAME}] checkpoint registered: {ckpt_id} (default unchanged: {expected_id!r})")
    return ckpt_id


# ─────────────────────────────────────────────────────────────────────────────
# §10  Budget helpers (all pure; strict non-overlap of fields)
# ─────────────────────────────────────────────────────────────────────────────

def compute_budget_projection(
    *,
    spent_external_usd: float,
    accrued_unbilled_usd: float,
    committed_interval_usd: float,
    upload_eval_reserve_usd: float | None = None,
    contingency_usd: float | None = None,
) -> dict:
    """Pure budget projection with strictly non-overlapping fields.

    Fields:
      spent_external_usd        -- actual billed/paid external cost to date
      accrued_unbilled_usd      -- instance running time not yet on invoice
      committed_interval_usd    -- minimum burn to next safe checkpoint+terminate
      upload_eval_reserve_usd   -- fixed reserve for model upload + eval games
      contingency_usd           -- fixed buffer for unexpected overages

    projected_total = sum of all five. All must be non-negative and finite.
    """
    if upload_eval_reserve_usd is None:
        upload_eval_reserve_usd = UPLOAD_EVAL_RES
    if contingency_usd is None:
        contingency_usd = CONTINGENCY

    fields = {
        "spent_external_usd": spent_external_usd,
        "accrued_unbilled_usd": accrued_unbilled_usd,
        "committed_interval_usd": committed_interval_usd,
        "upload_eval_reserve_usd": upload_eval_reserve_usd,
        "contingency_usd": contingency_usd,
    }
    for name, val in fields.items():
        if not (isinstance(val, (int, float)) and math.isfinite(val) and val >= 0):
            raise ValueError(
                f"Budget field {name!r} must be non-negative finite float; got {val!r}")

    training_cash = (
        spent_external_usd + accrued_unbilled_usd + committed_interval_usd)
    projected = training_cash + upload_eval_reserve_usd + contingency_usd
    return {
        **fields,
        "training_cash_usd": round(training_cash, 4),
        "projected_total_usd": round(projected, 4),
        "stop_threshold_usd": STOP_THRESH,
        "hard_cap_usd": HARD_CAP,
        # $1,900 is the training/smoke cash stop. The separate $75 eval reserve
        # + $25 contingency bring that to the user-authorized $2,000 all-in cap.
        "over_stop_threshold": training_cash >= STOP_THRESH,
        "over_hard_cap": projected > HARD_CAP,
    }


def failed_smoke_receipt_spend(approval: dict) -> dict:
    """Sum only failed-smoke receipts not already acknowledged by approval."""
    paths = sorted(glob.glob(str(Path(SMOKE_FAILURES_DIR) / "*.json")))
    total = 0.0
    receipts: list[dict] = []
    acknowledged = approval.get("acknowledged_failed_smoke_receipts", [])
    if not isinstance(acknowledged, list):
        raise SystemExit(
            f"[{NAME}] PREFLIGHT-BLOCKED: acknowledged_failed_smoke_receipts "
            "must be a list.")
    acknowledged_by_id: dict[str, str] = {}
    for item in acknowledged:
        if not isinstance(item, dict):
            raise SystemExit(
                f"[{NAME}] PREFLIGHT-BLOCKED: malformed acknowledged smoke receipt.")
        receipt_id, digest = item.get("receipt_id"), item.get("sha256")
        if (not isinstance(receipt_id, str) or not receipt_id
                or not isinstance(digest, str)
                or not re.fullmatch(r"[0-9a-f]{64}", digest)):
            raise SystemExit(
                f"[{NAME}] PREFLIGHT-BLOCKED: invalid acknowledged smoke receipt.")
        if receipt_id in acknowledged_by_id:
            raise SystemExit(
                f"[{NAME}] PREFLIGHT-BLOCKED: duplicate acknowledged receipt id "
                f"{receipt_id!r}.")
        acknowledged_by_id[receipt_id] = digest

    seen: dict[str, str] = {}
    acknowledged_spend = 0.0
    for path in paths:
        data = _read_json(path)
        if not isinstance(data, dict) or data.get("termination_confirmed") is not True:
            raise SystemExit(
                f"[{NAME}] PREFLIGHT-BLOCKED: failed-smoke receipt {path} "
                "is malformed or has unconfirmed termination.")
        if data.get("campaign") != NAME:
            raise SystemExit(
                f"[{NAME}] PREFLIGHT-BLOCKED: failed-smoke receipt {path} "
                "belongs to another campaign.")
        spend = data.get("spend_usd")
        if not isinstance(spend, (int, float)) or not math.isfinite(spend) or spend < 0:
            raise SystemExit(
                f"[{NAME}] PREFLIGHT-BLOCKED: failed-smoke receipt {path} "
                f"has invalid spend_usd={spend!r}.")
        receipt_id = data.get("receipt_id") or data.get("run_id")
        if not isinstance(receipt_id, str) or not receipt_id:
            raise SystemExit(
                f"[{NAME}] PREFLIGHT-BLOCKED: failed-smoke receipt {path} "
                "has no receipt_id.")
        if data.get("run_id") != receipt_id:
            raise SystemExit(
                f"[{NAME}] PREFLIGHT-BLOCKED: failed-smoke receipt {path} "
                "has inconsistent receipt_id/run_id.")
        digest = _sha256_file(path)
        if receipt_id in seen:
            raise SystemExit(
                f"[{NAME}] PREFLIGHT-BLOCKED: duplicate failed-smoke receipt id "
                f"{receipt_id!r}.")
        seen[receipt_id] = digest
        item = {
            "path": path, "receipt_id": receipt_id,
            "sha256": digest, "spend_usd": float(spend),
        }
        if receipt_id in acknowledged_by_id:
            if acknowledged_by_id[receipt_id] != digest:
                raise SystemExit(
                    f"[{NAME}] PREFLIGHT-BLOCKED: acknowledged failed-smoke "
                    f"receipt {receipt_id!r} hash changed.")
            acknowledged_spend += float(spend)
            item["accounted_by_approval"] = True
        else:
            total += float(spend)
            item["accounted_by_approval"] = False
        receipts.append(item)
    missing_acknowledgements = set(acknowledged_by_id) - set(seen)
    if missing_acknowledgements:
        raise SystemExit(
            f"[{NAME}] PREFLIGHT-BLOCKED: acknowledged failed-smoke receipt(s) "
            f"missing from disk: {sorted(missing_acknowledgements)!r}.")
    if acknowledged_spend > float(approval.get("external_spend_usd", 0.0) or 0.0):
        raise SystemExit(
            f"[{NAME}] PREFLIGHT-BLOCKED: approval external spend does not cover "
            "its acknowledged failed-smoke receipts.")
    return {
        "spend_usd": round(total, 4),
        "acknowledged_spend_usd": round(acknowledged_spend, 4),
        "receipts": receipts,
    }


def reconcile_prior_spend(approval: dict, smoke_evidence: dict,
                          *, extra_usd: float = 0.0,
                          failed_smoke_usd: float = 0.0) -> dict:
    """Total ALL prior campaign external spend before this training run.

    Includes (non-overlapping, each a distinct real invoice):
      - approval.external_spend_usd   : any spend the approver already logged
                                        (first/second smoke boxes, prior aborts)
      - smoke_evidence.external_spend_usd : the paid smoke box(es) cost
      - extra_usd                     : any additional reconciled spend passed in

    NOTE: approval and smoke are two independent records; if the operator has
    already rolled the smoke cost into the approval total they must set the
    smoke field to 0 to avoid double counting. This function SUMS them as
    recorded, and persists a reconciliation so the sum is auditable.
    """
    a = float(approval.get("external_spend_usd", 0.0) or 0.0)
    s = float(smoke_evidence.get(
        "external_spend_usd", smoke_evidence.get("spend_usd", 0.0)) or 0.0)
    e = float(extra_usd or 0.0)
    f = float(failed_smoke_usd or 0.0)
    for label, v in (("approval", a), ("smoke", s), ("extra", e), ("failed smoke", f)):
        if not (math.isfinite(v) and v >= 0):
            raise ValueError(f"prior spend {label} must be non-negative finite; got {v!r}")
    total = round(a + s + e + f, 4)
    return {
        "approval_external_spend_usd": a,
        "smoke_external_spend_usd": s,
        "extra_external_spend_usd": e,
        "failed_smoke_external_spend_usd": f,
        "total_prior_external_usd": total,
    }


def assert_budget_ok(projection: dict, *, context: str = "") -> None:
    """Fail closed if projection exceeds stop threshold or hard cap."""
    ctx = f" ({context})" if context else ""
    if projection["over_hard_cap"]:
        raise SystemExit(
            f"[{NAME}] BUDGET HARD CAP EXCEEDED: projected "
            f"${projection['projected_total_usd']:.2f} "
            f"> hard cap ${HARD_CAP:.2f}{ctx}. Terminate immediately.")
    if projection["over_stop_threshold"]:
        raise SystemExit(
            f"[{NAME}] BUDGET STOP THRESHOLD EXCEEDED: training/smoke cash "
            f"${projection.get('training_cash_usd', projection['projected_total_usd']):.2f} "
            f">= stop threshold ${STOP_THRESH:.2f}{ctx}. "
            "Terminate to preserve upload+eval reserve.")


def monitor_decision(
    projection: dict,
    *,
    heartbeat_ts: float | None,
    relay_ts: float | None,
    checkpoint_ok: bool = True,
    now_ts: float | None = None,
) -> str:
    """Return "ok", "warn", or raise SystemExit("terminate") with reason.

    Terminate immediately on:
    - Stale heartbeat (training process may be dead)
    - Stale relay (checkpoint interval may be lost to TTL expiry)
    - Failed checkpoint (checkpoint write error)
    - Projected cost >= stop threshold

    Warn on projected cost approaching stop threshold (>= 80%).
    """
    now = time.time() if now_ts is None else now_ts

    # The immutable spend cap is the outer guard. If a delayed poll makes
    # multiple guards true at once, terminate for budget first.
    assert_budget_ok(projection, context="monitor_decision")

    if heartbeat_ts is not None and (now - heartbeat_ts) > HEARTBEAT_STALE:
        raise SystemExit(
            f"[{NAME}] TERMINATE: training heartbeat stale "
            f"({now - heartbeat_ts:.0f}s > {HEARTBEAT_STALE}s). "
            "Training process may be dead.")

    if relay_ts is not None and (now - relay_ts) > RELAY_STALE:
        raise SystemExit(
            f"[{NAME}] TERMINATE: checkpoint relay stale "
            f"({now - relay_ts:.0f}s > {RELAY_STALE}s). "
            "A TTL expiry could lose the latest checkpoint interval.")

    if not checkpoint_ok:
        raise SystemExit(
            f"[{NAME}] TERMINATE: checkpoint write failed. "
            "Cannot safely continue without durable checkpoint.")

    proj = projection["training_cash_usd"]
    warn_threshold = STOP_THRESH * 0.80
    if proj >= warn_threshold:
        return "warn"
    return "ok"


def preflight_budget_check(
    *,
    instance_usd_per_hour: float,
    estimated_train_hours: float,
    smoke_steps_per_hour: float,
    prior_external_usd: float = 0.0,
    final_export_seconds: float = 0.0,
) -> dict:
    """Prove worst-case completion is under stop threshold using actual inventory
    price and smoke throughput, INCLUDING all prior campaign spend.

    worst_case_hours = TOTAL_STEPS / smoke_steps_per_hour * safety_factor (1.2)
    worst_case_lambda = instance_usd_per_hour * worst_case_hours
    worst_training_cash = prior_external + worst_case_lambda
    worst_total = worst_training_cash + upload_eval_reserve + contingency
    Validate worst_training_cash < STOP_THRESH and worst_total <= HARD_CAP.
    """
    if smoke_steps_per_hour <= 0:
        raise ValueError("smoke_steps_per_hour must be positive")
    if instance_usd_per_hour <= 0:
        raise ValueError("instance_usd_per_hour must be positive from Lambda inventory")
    if not (math.isfinite(prior_external_usd) and prior_external_usd >= 0):
        raise ValueError("prior_external_usd must be non-negative finite")

    safety_factor = 1.2
    if not (math.isfinite(final_export_seconds) and final_export_seconds >= 0):
        raise ValueError("final_export_seconds must be non-negative finite")
    export_safety_factor = 1.5
    worst_hours = (
        (TOTAL_STEPS / smoke_steps_per_hour) * safety_factor
        + final_export_seconds / 3600.0 * export_safety_factor
    )
    worst_lambda = instance_usd_per_hour * worst_hours
    worst_total = (prior_external_usd + worst_lambda
                   + UPLOAD_EVAL_RES + CONTINGENCY)

    proof = {
        "total_steps": TOTAL_STEPS,
        "smoke_steps_per_hour": smoke_steps_per_hour,
        "safety_factor": safety_factor,
        "final_export_seconds": final_export_seconds,
        "export_safety_factor": export_safety_factor,
        "worst_case_train_hours": round(worst_hours, 2),
        "instance_usd_per_hour": instance_usd_per_hour,
        "prior_external_usd": round(prior_external_usd, 2),
        "worst_case_lambda_usd": round(worst_lambda, 2),
        "worst_case_training_cash_usd": round(
            prior_external_usd + worst_lambda, 2),
        "upload_eval_reserve_usd": UPLOAD_EVAL_RES,
        "contingency_usd": CONTINGENCY,
        "worst_case_total_usd": round(worst_total, 2),
        "stop_threshold_usd": STOP_THRESH,
        "hard_cap_usd": HARD_CAP,
        "passes": (
            prior_external_usd + worst_lambda < STOP_THRESH
            and worst_total <= HARD_CAP
        ),
    }
    if not proof["passes"]:
        raise SystemExit(
            f"[{NAME}] PREFLIGHT BUDGET FAIL: worst-case total "
            f"training/smoke cash "
            f"${prior_external_usd + worst_lambda:.2f} and all-in "
            f"${worst_total:.2f} (incl. ${prior_external_usd:.2f} prior spend) "
            f"do not fit the ${STOP_THRESH:.2f} cash stop / "
            f"${HARD_CAP:.2f} hard cap. "
            "Either reduce TTL, pick a cheaper instance type, reduce prior "
            "spend, or raise the stop threshold (requires prereg amendment).")
    print(f"[{NAME}] preflight budget: worst-case training/smoke cash "
          f"${prior_external_usd + worst_lambda:.2f} < stop "
          f"${STOP_THRESH:.2f}; all-in ${worst_total:.2f} <= "
          f"${HARD_CAP:.2f} ✓")
    return proof


# ─────────────────────────────────────────────────────────────────────────────
# §11  Provider termination evidence
# ─────────────────────────────────────────────────────────────────────────────

def assert_provider_termination_evidence(evidence: dict) -> None:
    """Assert provider-confirmed termination: instance absent from API listing.

    Required fields:
      instance_id: str        — the Lambda instance id
      terminated_at: str      — ISO timestamp of the terminate API call
      confirmed_by: str       — "lambda_api_listing_absent" (required string)
      listing_checked_at: str — ISO timestamp when listing showed absence
    """
    required = {"instance_id", "terminated_at", "confirmed_by", "listing_checked_at"}
    missing = required - set(evidence.keys())
    if missing:
        raise SystemExit(
            f"[{NAME}] Termination evidence missing fields: {missing}. "
            "Verdict cannot proceed.")
    confirmed_by = str(evidence["confirmed_by"])
    if confirmed_by != "lambda_api_listing_absent":
        raise SystemExit(
            f"[{NAME}] Termination evidence 'confirmed_by' must be exactly "
            f"'lambda_api_listing_absent'; got {confirmed_by!r}. "
            "Provider confirmation requires the instance to be absent from "
            "a live API listing, not just an accepted terminate POST.")
    print(f"[{NAME}] Termination confirmed: instance {evidence['instance_id']!r} "
          f"absent from listing at {evidence['listing_checked_at']!r}")


# ─────────────────────────────────────────────────────────────────────────────
# §12  Prereg gate (PLACEHOLDER detection)
# ─────────────────────────────────────────────────────────────────────────────

def _prereg_gate() -> str:
    """Verify prereg doc exists, has no PLACEHOLDER tokens, stamp sha256."""
    if not os.path.exists(PREREG_PATH):
        raise SystemExit(
            f"[{NAME}] LAUNCH-BLOCKED: prereg document missing ({PREREG_PATH}). "
            "Pin corpus sha256, token totals, cost forecast first.")
    with open(PREREG_PATH, "rb") as f:
        content = f.read()
    if b"PLACEHOLDER" in content:
        raise SystemExit(
            f"[{NAME}] LAUNCH-BLOCKED: {PREREG_PATH} still contains PLACEHOLDER "
            "tokens. Pin corpus/model token stats and cost forecast before preflight.")
    sha = hashlib.sha256(content).hexdigest()
    doc = _read_json(CAMPAIGN_PATH) or {}
    prior = doc.get("prereg_sha256")
    if prior and prior != sha:
        print(f"[{NAME}] WARNING: prereg changed since launch "
              f"(launch={prior[:12]}.., current={sha[:12]}..). "
              "Launch bands are binding.")
        _update_campaign(prereg_sha256_current=sha)
    else:
        _update_campaign(prereg_sha256=sha, prereg_path=PREREG_PATH)
    print(f"[{NAME}] prereg verified: sha {sha[:12]}..")
    return sha


# ─────────────────────────────────────────────────────────────────────────────
# §13  Approval receipt
# ─────────────────────────────────────────────────────────────────────────────

# Exact required format documented here and in FULLWEIGHT2M_PREREG.md §6.
APPROVAL_RECEIPT_FORMAT = """\
{
  "approved": true,
  "approved_by": "<conversation or user id>",
  "approved_at": "<ISO-8601 timestamp>",
  "campaign": "fullweight2m",
  "budget_cap_usd": 2000.0,
  "external_spend_usd": 0.0,
  "prereg_sha256": "<sha256 of the frozen prereg before any paid smoke>",
  "note": "<free text>"
}"""

def _approval_gate() -> dict:
    """Require explicit approval receipt. See FULLWEIGHT2M_PREREG.md §6."""
    if not os.path.exists(APPROVAL_PATH):
        raise SystemExit(
            f"[{NAME}] LAUNCH-BLOCKED: approval receipt missing ({APPROVAL_PATH}).\n"
            f"Required format:\n{APPROVAL_RECEIPT_FORMAT}")
    receipt = _read_json(APPROVAL_PATH)
    if not isinstance(receipt, dict):
        raise SystemExit(
            f"[{NAME}] LAUNCH-BLOCKED: {APPROVAL_PATH} is not valid JSON.")
    if receipt.get("approved") is not True:
        raise SystemExit(
            f"[{NAME}] LAUNCH-BLOCKED: approval receipt does not have approved=true.")
    if receipt.get("campaign") != NAME:
        raise SystemExit(
            f"[{NAME}] LAUNCH-BLOCKED: approval receipt campaign mismatch "
            f"(expected {NAME!r}, got {receipt.get('campaign')!r}).")
    if receipt.get("budget_cap_usd") != HARD_CAP:
        raise SystemExit(
            f"[{NAME}] LAUNCH-BLOCKED: approval receipt budget_cap_usd must equal "
            f"{HARD_CAP} (the pre-registered hard cap).")
    # Prior external spend must be an explicit, finite, non-negative number so
    # the budget accounts for every dollar already spent before this launch.
    ext = receipt.get("external_spend_usd")
    if not (isinstance(ext, (int, float)) and math.isfinite(ext) and ext >= 0):
        raise SystemExit(
            f"[{NAME}] LAUNCH-BLOCKED: approval receipt must carry a "
            f"non-negative numeric external_spend_usd (prior campaign spend: "
            f"paid smoke boxes, earlier runs, etc.); got {ext!r}.")
    bound_prereg = receipt.get("prereg_sha256")
    if bound_prereg is not None:
        if os.path.exists(PREREG_PATH):
            with open(PREREG_PATH, "rb") as f:
                current_prereg = hashlib.sha256(f.read()).hexdigest()
        else:
            current_prereg = ""
        if (not isinstance(bound_prereg, str)
                or len(bound_prereg) != 64
                or bound_prereg != current_prereg):
            raise SystemExit(
                f"[{NAME}] LAUNCH-BLOCKED: approval receipt prereg_sha256 "
                f"does not match the current frozen prereg.")
    print(f"[{NAME}] approval receipt verified: {APPROVAL_PATH} "
          f"(approval external_spend_usd=${float(ext):.2f})")
    return receipt


# ─────────────────────────────────────────────────────────────────────────────
# §14  Smoke evidence
# ─────────────────────────────────────────────────────────────────────────────

def _smoke_gate() -> dict:
    """Require exact smoke evidence. See FULLWEIGHT2M_PREREG.md §5."""
    if not os.path.exists(SMOKE_PATH):
        raise SystemExit(
            f"[{NAME}] PREFLIGHT-BLOCKED: smoke evidence missing ({SMOKE_PATH}). "
            "Run kill-switch drill and full smoke before preflight.")
    evidence = _read_json(SMOKE_PATH)
    if not isinstance(evidence, dict):
        raise SystemExit(
            f"[{NAME}] PREFLIGHT-BLOCKED: {SMOKE_PATH} is not valid JSON.")
    if GPU_DIR not in sys.path:
        sys.path.insert(0, GPU_DIR)
    try:
        import exact_resume_smoke  # type: ignore
    except ImportError as e:
        raise SystemExit(
            f"[{NAME}] PREFLIGHT-BLOCKED: exact-resume validator unavailable: {e}")
    problems = exact_resume_smoke.validate_evidence(evidence)
    if problems:
        raise SystemExit(
            f"[{NAME}] PREFLIGHT-BLOCKED: exact-resume smoke evidence invalid: "
            + "; ".join(problems[:5]))
    required = {
        "reference_instance_id", "resume_instance_id",
        "termination_confirmed", "relayed_pointer",
        "relayed_manifest_sha256", "runtime_fingerprint", "reference",
        "resumed", "compare_result", "spend_usd", "throughput_probe",
        "smoke_at",
    }
    missing = required - set(evidence.keys())
    if missing:
        raise SystemExit(
            f"[{NAME}] PREFLIGHT-BLOCKED: smoke evidence missing fields: {missing}.")
    if evidence["reference_instance_id"] == evidence["resume_instance_id"]:
        raise SystemExit(
            f"[{NAME}] PREFLIGHT-BLOCKED: smoke reference/resume used the same "
            "instance; a provider-terminated fresh box is required.")
    if evidence.get("termination_confirmed") is not True:
        raise SystemExit(
            f"[{NAME}] PREFLIGHT-BLOCKED: provider termination was not confirmed.")
    if (evidence.get("compare_result") or {}).get("ok") is not True:
        raise SystemExit(
            f"[{NAME}] PREFLIGHT-BLOCKED: exact-resume trajectory comparison failed.")
    runtime_fp = evidence.get("runtime_fingerprint")
    if not isinstance(runtime_fp, dict) or not all(
            runtime_fp.get(k) for k in
            ("python", "torch", "cuda", "cudnn", "transformers",
             "tokenizers", "safetensors", "huggingface_hub")):
        raise SystemExit(
            f"[{NAME}] PREFLIGHT-BLOCKED: smoke runtime fingerprint is incomplete.")

    # The paid smoke boxes cost real money — record every dollar.
    sm_ext = evidence.get("spend_usd")
    if not (isinstance(sm_ext, (int, float)) and math.isfinite(sm_ext)
            and sm_ext >= 0):
        raise SystemExit(
            f"[{NAME}] PREFLIGHT-BLOCKED: smoke evidence spend_usd must "
            f"be a non-negative number (paid smoke box cost); got {sm_ext!r}.")

    # Cost projection must come from a short production-shape Qwen3-8B probe,
    # not the tiny exact-resume model.
    probe = evidence.get("throughput_probe")
    if not isinstance(probe, dict):
        raise SystemExit(
            f"[{NAME}] PREFLIGHT-BLOCKED: throughput_probe must be an object.")
    expected_probe = {
        "model": BASE_MODEL,
        "revision": BASE_REVISION,
        "global_batch": BATCH,
        "max_seq_len": MAX_SEQ,
        "full_param": True,
        "lora_rank": 0,
    }
    drift = {
        k: (probe.get(k), v) for k, v in expected_probe.items()
        if probe.get(k) != v
    }
    if drift:
        raise SystemExit(
            f"[{NAME}] PREFLIGHT-BLOCKED: production throughput probe drift: "
            f"{drift}")
    rows_per_hour = float(probe.get("rows_per_hour") or 0)
    steps_per_hour = rows_per_hour / BATCH
    if steps_per_hour <= 0:
        raise SystemExit(
            f"[{NAME}] PREFLIGHT-BLOCKED: production probe has invalid "
            f"rows_per_hour ({rows_per_hour!r}).")
    export_seconds = float(probe.get("final_export_seconds") or 0)
    if not (math.isfinite(export_seconds) and export_seconds > 0):
        raise SystemExit(
            f"[{NAME}] PREFLIGHT-BLOCKED: production probe must measure a "
            "positive final_export_seconds for the BF16 gather/save.")
    evidence = dict(evidence)
    evidence.update({
        "terminate_observed": True,
        "relay_observed": True,
        "fresh_box_resume": True,
        "smoke_checkpoint_id": evidence["relayed_pointer"],
        "steps_per_hour": steps_per_hour,
        "final_export_seconds": export_seconds,
        "external_spend_usd": float(sm_ext),
    })
    print(f"[{NAME}] smoke evidence verified: {evidence['smoke_checkpoint_id']!r} "
          f"at {evidence['smoke_at']!r}, {steps_per_hour:.0f} steps/hr")
    return evidence


# ─────────────────────────────────────────────────────────────────────────────
# §15  Lambda TTL gate
# ─────────────────────────────────────────────────────────────────────────────

def _lambda_ttl_gate() -> None:
    if LAMBDA_TTL <= 0:
        raise SystemExit(
            f"[{NAME}] PREFLIGHT-BLOCKED: FW2M_LAMBDA_TTL_HOURS not set. "
            "Required before preflight.")
    if LAMBDA_TTL > 24.0:
        raise SystemExit(
            f"[{NAME}] PREFLIGHT-BLOCKED: FW2M_LAMBDA_TTL_HOURS={LAMBDA_TTL} "
            "exceeds 24h ceiling.")


# ─────────────────────────────────────────────────────────────────────────────
# §16  Mirrored corpus verification
# ─────────────────────────────────────────────────────────────────────────────

def verify_mirrored_corpus(corpus_report: dict) -> None:
    """Verify corpus is mirrored in object storage; hash and rows match."""
    ds_key = corpus_report.get("dataset_key")
    if not ds_key:
        raise SystemExit(
            f"[{NAME}] PREFLIGHT-BLOCKED: corpus report missing dataset_key. "
            "Run prepare phase first.")
    entry = dataset_registry.get_entry(ds_key)
    if not entry:
        raise SystemExit(
            f"[{NAME}] PREFLIGHT-BLOCKED: corpus key {ds_key!r} not in "
            "dataset_registry. Run prepare phase (push may have failed).")
    if entry.get("rows") != TOTAL:
        raise SystemExit(
            f"[{NAME}] PREFLIGHT-BLOCKED: registry entry rows={entry.get('rows')!r} "
            f"!= expected {TOTAL:,}.")
    # Verify object storage hash via params if available
    stored_sha = (entry.get("params") or {}).get("corpus_sha256")
    local_sha = corpus_report.get("corpus_sha256")
    if stored_sha and local_sha and stored_sha != local_sha:
        raise SystemExit(
            f"[{NAME}] PREFLIGHT-BLOCKED: registry sha256 {stored_sha[:12]}.. "
            f"!= local sha256 {local_sha[:12]}.. . Re-run prepare to rebuild.")
    print(f"[{NAME}] corpus mirror verified: {ds_key!r}, {entry['rows']:,} rows ✓")


# ─────────────────────────────────────────────────────────────────────────────
# §17  Run plan (sealed immutably at preflight)
# ─────────────────────────────────────────────────────────────────────────────

def _plan_content_sha(plan: dict) -> str:
    """Canonical content hash of a run plan (excludes the plan_sha256 field).

    Both seal and revalidation use this so the recomputed hash always matches
    the recorded one for an untampered plan.
    """
    body = {k: v for k, v in plan.items() if k != "plan_sha256"}
    return hashlib.sha256(
        json.dumps(body, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


def seal_run_plan(
    *,
    corpus_report: dict,
    smoke_evidence: dict,
    instance_type: str,
    instance_usd_per_hour: float,
    budget_proof: dict,
    snapshot: dict,
    approval: dict,
    prereg_sha: str,
    prior_spend: dict | None = None,
) -> dict:
    """Seal the run plan as an immutable JSON artifact.

    If the run plan already exists and its sha256 matches, return it unchanged.
    If it exists with a different content, refuse (tamper protection).
    Otherwise write it.
    """
    plan = {
        "campaign": NAME,
        "schema": "run-plan/1",
        "sealed_at": _now_iso(),
        # Model
        "base_model": BASE_MODEL,
        "base_revision": BASE_REVISION or corpus_report.get("base_revision", ""),
        # Corpus
        "corpus_sha256": corpus_report["corpus_sha256"],
        "corpus_rows": TOTAL,
        "terse_rows": TERSE_ROWS,
        "structured_rows": COT_ROWS,
        "corpus_ds_key": corpus_report.get("dataset_key"),
        "source_interval": corpus_report.get("source_interval"),
        # Training: full-param flags
        "arm": "one_arm_full_param",
        "lora": False,
        "batch_size": BATCH,
        "learning_rate": LR,
        "max_seq_len": MAX_SEQ,
        "max_rows": TOTAL,
        "max_steps": TOTAL_STEPS,
        "save_interval_steps": CKPT_STEPS,
        "epochs": 1,
        "sft_modes": "terse,cot",
        # Lambda
        "instance_type": instance_type,
        "instance_usd_per_hour": instance_usd_per_hour,
        "instance_price_cents": int(round(instance_usd_per_hour * 100)),
        "ttl_hours": LAMBDA_TTL,
        # Relay / budget
        "relay_campaign": NAME,
        "budget_stop_threshold_usd": STOP_THRESH,
        "budget_hard_cap_usd": HARD_CAP,
        "budget_proof": budget_proof,
        "prior_spend": prior_spend or {"total_prior_external_usd": 0.0},
        "prior_external_usd": (prior_spend or {}).get(
            "total_prior_external_usd", 0.0),
        # Evidence
        "smoke_checkpoint_id": smoke_evidence.get("smoke_checkpoint_id"),
        "smoke_steps_per_hour": smoke_evidence.get("steps_per_hour"),
        "final_export_seconds": smoke_evidence.get("final_export_seconds"),
        "runtime_fingerprint": smoke_evidence.get("runtime_fingerprint"),
        "smoke_evidence_digest": hashlib.sha256(
            json.dumps(smoke_evidence, sort_keys=True, separators=(",", ":")).encode()
        ).hexdigest(),
        # Prereg / approval
        "prereg_sha256": prereg_sha,
        "approved_by": approval.get("approved_by"),
        "approved_at": approval.get("approved_at"),
        # Serving default snapshot
        "serving_default_at_preflight": snapshot.get("default_id"),
    }

    plan_sha = _plan_content_sha(plan)
    plan["plan_sha256"] = plan_sha

    # Tamper check: if plan already exists, content (ignoring sealed_at) must match
    if os.path.exists(RUN_PLAN_PATH):
        existing = _read_json(RUN_PLAN_PATH)
        if existing:
            existing_sans = {k: v for k, v in existing.items()
                             if k not in ("plan_sha256", "sealed_at")}
            plan_sans = {k: v for k, v in plan.items()
                         if k not in ("plan_sha256", "sealed_at")}
            if existing_sans == plan_sans:
                print(f"[{NAME}] run plan already sealed (matching content); reusing.")
                return existing
            raise SystemExit(
                f"[{NAME}] PREFLIGHT-BLOCKED: run plan {RUN_PLAN_PATH} already exists "
                "with different content (tamper protection). "
                "To re-seal: delete the existing plan and re-run preflight.")

    _write_json(RUN_PLAN_PATH, plan)
    print(f"[{NAME}] run plan sealed: {RUN_PLAN_PATH} (sha {plan_sha[:12]}..) ✓")
    return plan


# ─────────────────────────────────────────────────────────────────────────────
# §18  Ordered evaluation gates
# ─────────────────────────────────────────────────────────────────────────────

# Runner type aliases for injection in tests
ConversionRunner = Callable[[str, str], dict]   # (checkpoint_id, sampler_path) -> result
WideBenchRunner  = Callable[[str, str, int], dict]  # (ckpt_id, sampler_path, games) -> result
EloRunner        = Callable[[str, str, int], dict]  # (ckpt_id, sampler_path, games) -> result
WIDE_BENCH_GAMES = 150

# Default production runners (call real evaluation machinery)

def _provider_for_sampler(sampler_path: str) -> str:
    """Return the provider a subprocess must use for this sampler URI."""
    if not isinstance(sampler_path, str) or "://" not in sampler_path:
        raise SystemExit(
            f"[{NAME}] evaluation sampler path has no provider scheme.")
    provider = sampler_path.split("://", 1)[0].strip().lower()
    if provider not in {"tinker", "fireworks", "river"}:
        raise SystemExit(
            f"[{NAME}] unsupported evaluation sampler provider {provider!r}.")
    return provider


def _validate_shipped_wide_arm(
    report: dict,
    *,
    arm: str,
    checkpoint_id: str,
    sampler_path: str,
    games: int = WIDE_BENCH_GAMES,
) -> None:
    """Fail closed unless one Gate-2 arm is the exact shipped-policy bench."""
    if not isinstance(report, dict):
        raise SystemExit(f"[{NAME}] Gate 2 {arm} report is not an object.")
    expected = {
        "checkpoint_id": checkpoint_id,
        "sampler_path": sampler_path,
        "games": games,
        "source": "wide_bench_argmax_ovar",
    }
    for field, value in expected.items():
        if report.get(field) != value:
            raise SystemExit(
                f"[{NAME}] Gate 2 {arm} report {field} mismatch: "
                f"{report.get(field)!r} != {value!r}.")
    policy = report.get("policy") or {}
    required_policy = {
        "shipped": True,
        "always_score": True,
        "opening_variance": True,
    }
    for field, value in required_policy.items():
        if policy.get(field) is not value:
            raise SystemExit(
                f"[{NAME}] Gate 2 {arm} report is not stamped as the shipped "
                f"serving policy ({field}={policy.get(field)!r}): "
                f"{policy.get('divergence') or policy!r}.")
    if report.get("sampled") is not None:
        raise SystemExit(
            f"[{NAME}] Gate 2 {arm} report contains a retired sampled half; "
            "shipped always-score must be a single-policy bench.")
    greedy = report.get("greedy") or {}
    if greedy.get("games") != games:
        raise SystemExit(
            f"[{NAME}] Gate 2 {arm} greedy game count mismatch: "
            f"{greedy.get('games')!r} != {games}.")
    if not isinstance(greedy.get("match_score"), (int, float)):
        raise SystemExit(
            f"[{NAME}] Gate 2 {arm} report must contain "
            "greedy.match_score.")


def _validate_wide_bench_result(
    result: dict,
    *,
    checkpoint_id: str,
    sampler_path: str,
) -> None:
    """Validate fresh or resumed Gate-2 evidence before it can unlock Elo."""
    from chess_trainer import ab_stats

    if not isinstance(result, dict) or result.get("status") != "scored":
        raise SystemExit(f"[{NAME}] Gate 2 result is not scored evidence.")
    expected = {
        "checkpoint_id": checkpoint_id,
        "sampler_path": sampler_path,
        "games": WIDE_BENCH_GAMES,
        "primary_metric": "shipped_always_score.match_score",
    }
    for field, value in expected.items():
        if result.get(field) != value:
            raise SystemExit(
                f"[{NAME}] Gate 2 result {field} mismatch: "
                f"{result.get(field)!r} != {value!r}.")

    control_id = result.get("control_checkpoint_id")
    control_sampler = result.get("control_sampler_path")
    if not isinstance(control_id, str) or not control_id:
        raise SystemExit(f"[{NAME}] Gate 2 result has no control checkpoint.")
    if not isinstance(control_sampler, str) or "://" not in control_sampler:
        raise SystemExit(f"[{NAME}] Gate 2 result has no control sampler.")

    candidate = result.get("candidate_result")
    control = result.get("control_result")
    _validate_shipped_wide_arm(
        candidate,
        arm="candidate",
        checkpoint_id=checkpoint_id,
        sampler_path=sampler_path,
    )
    _validate_shipped_wide_arm(
        control,
        arm="control",
        checkpoint_id=control_id,
        sampler_path=control_sampler,
    )

    candidate_match = candidate["greedy"]["match_score"]
    control_match = control["greedy"]["match_score"]
    gain = float(candidate_match) - float(control_match)
    threshold = ab_stats.cross_arm_threshold(WIDE_BENCH_GAMES)
    checks = (
        ("candidate_match_score", candidate_match),
        ("control_match_score", control_match),
        ("match_score_gain", gain),
        ("threshold", threshold),
    )
    for field, value in checks:
        recorded = result.get(field)
        if not isinstance(recorded, (int, float)) or not math.isclose(
                float(recorded), float(value), rel_tol=0.0, abs_tol=1e-12):
            raise SystemExit(
                f"[{NAME}] Gate 2 result {field} is inconsistent with its "
                f"sealed arm evidence: {recorded!r} != {value!r}.")
    if result.get("passed") is not (gain >= threshold):
        raise SystemExit(
            f"[{NAME}] Gate 2 result pass decision is inconsistent with the "
            "sealed 150-game threshold.")


def _default_conversion_runner(checkpoint_id: str, sampler_path: str) -> dict:
    """Run conversion gate against frozen pack + shipped baseline."""
    report = conversion_gate.score_checkpoint(checkpoint_id)
    target_headline = report.get("target", {}).get("headline", {})
    delta = report.get("comparison_to_baseline", {})
    # Gate passes if all three metrics improve vs baseline
    passed = (
        delta.get("advantage_held_rate", -1) >= 0 and
        delta.get("mean_advantage_retention", -1) >= 0 and
        delta.get("severe_blunder_avoidance_rate", -1) >= 0
    )
    return {
        "checkpoint_id": checkpoint_id,
        "sampler_path": sampler_path,
        "status": "scored",
        "passed": passed,
        "headline": target_headline,
        "delta_vs_baseline": delta,
        "pack_positions": report.get("pack", {}).get("positions"),
        "pack_sha": report.get("pack", {}).get("positions_sha256"),
        "full_report": report,
    }


def _default_wide_bench_runner(checkpoint_id: str, sampler_path: str, games: int) -> dict:
    """Bench candidate and the pinned shipped default under the same policy."""
    from chess_trainer import ab_stats, bench_lanes

    if games != WIDE_BENCH_GAMES:
        raise SystemExit(
            f"[{NAME}] Gate 2 is frozen at exactly {WIDE_BENCH_GAMES} games "
            f"per arm, not {games}.")

    bench_key = "wide_bench_argmax_ovar"
    shipped_env = (
        ("WIDE_BENCH_ARGMAX", "1"),
        ("WIDE_BENCH_OPENING_VARIANCE", "1"),
        ("WIDE_BENCH_SKIP_SAMPLED", "1"),
    )
    default_id = checkpoints.get_default_id()
    default_entry = checkpoints.get_default_checkpoint() or {}
    default_sampler = default_entry.get("sampler_path")
    if not default_id or not default_sampler:
        raise SystemExit(
            f"[{NAME}] Wide bench requires a resolvable shipped default control.")

    threshold = ab_stats.cross_arm_threshold(games)
    jobs = [
        bench_lanes.BenchJob(
            checkpoint_id=default_id,
            sampler_path=default_sampler,
            key=bench_key,
            games=games,
            env=shipped_env + (
                ("CHESS_PROVIDER", _provider_for_sampler(default_sampler)),),
            label="fullweight2m-shipped-control",
            campaign=NAME,
        ),
        bench_lanes.BenchJob(
            checkpoint_id=checkpoint_id,
            sampler_path=sampler_path,
            key=bench_key,
            games=games,
            env=shipped_env + (
                ("CHESS_PROVIDER", _provider_for_sampler(sampler_path)),),
            label="fullweight2m-candidate",
            campaign=NAME,
        ),
    ]
    landed = bench_lanes.run_benches(jobs, lanes=1)
    control = landed[(default_id, bench_key)]
    candidate = landed[(checkpoint_id, bench_key)]
    _validate_shipped_wide_arm(
        control,
        arm="control",
        checkpoint_id=default_id,
        sampler_path=default_sampler,
        games=games,
    )
    _validate_shipped_wide_arm(
        candidate,
        arm="candidate",
        checkpoint_id=checkpoint_id,
        sampler_path=sampler_path,
        games=games,
    )
    control_match = (control.get("greedy") or {}).get("match_score")
    candidate_match = (candidate.get("greedy") or {}).get("match_score")
    if not all(isinstance(v, (int, float))
               for v in (control_match, candidate_match)):
        raise SystemExit(
            f"[{NAME}] Wide bench reports must contain greedy.match_score "
            "for both candidate and shipped control.")
    match_gain = float(candidate_match) - float(control_match)
    passed = match_gain >= threshold
    result = {
        "checkpoint_id": checkpoint_id,
        "sampler_path": sampler_path,
        "control_checkpoint_id": default_id,
        "control_sampler_path": default_sampler,
        "status": "scored",
        "passed": passed,
        "games": games,
        "threshold": threshold,
        "primary_metric": "shipped_always_score.match_score",
        "candidate_match_score": candidate_match,
        "control_match_score": control_match,
        "match_score_gain": match_gain,
        "candidate_completion_rate": (
            candidate.get("greedy") or {}).get("completion_rate"),
        "control_completion_rate": (
            control.get("greedy") or {}).get("completion_rate"),
        "candidate_result": candidate,
        "control_result": control,
    }
    _validate_wide_bench_result(
        result,
        checkpoint_id=checkpoint_id,
        sampler_path=sampler_path,
    )
    return result


def _default_elo_runner(checkpoint_id: str, sampler_path: str, games: int) -> dict:
    """Rate candidate and shipped default on the same frozen ladder."""
    from chess_trainer import elo_ladder, elo_lanes

    default_id = checkpoints.get_default_id()
    default_entry = checkpoints.get_default_checkpoint() or {}
    default_sampler = default_entry.get("sampler_path")
    if not default_id or not default_sampler:
        raise SystemExit(
            f"[{NAME}] Elo requires a resolvable shipped default control.")
    levels = os.environ.get("FW2M_ELO_LEVELS", elo_ladder.DEFAULT_LEVELS)
    policy = elo_ladder.shipped_policy_label_for_stage("sft")
    control_run = f"elo_{NAME}_shipped_{default_id}"
    candidate_run = f"elo_{NAME}_candidate_{checkpoint_id}"
    jobs = [
        elo_lanes.EloJob(
            sampler_path=default_sampler,
            run_id=control_run,
            levels=levels,
            games=games,
            checkpoint_id=None,
            policy=policy,
            env=(("CHESS_PROVIDER", _provider_for_sampler(default_sampler)),),
            label="fullweight2m-shipped-control",
            campaign=NAME,
        ),
        elo_lanes.EloJob(
            sampler_path=sampler_path,
            run_id=candidate_run,
            levels=levels,
            games=games,
            checkpoint_id=checkpoint_id,
            policy=policy,
            env=(("CHESS_PROVIDER", _provider_for_sampler(sampler_path)),),
            label="fullweight2m-candidate",
            campaign=NAME,
        ),
    ]
    landed = elo_lanes.run_ladders(jobs)
    control = landed[control_run]
    candidate = landed[candidate_run]
    comparison = elo_lanes.compare_arms(
        {"shipped": control, "candidate": candidate},
        control="shipped",
    )
    candidate_cmp = (comparison.get("comparison") or {}).get("candidate") or {}
    delta = candidate_cmp.get("delta_elo")
    if not isinstance(delta, (int, float)):
        raise SystemExit(
            f"[{NAME}] Elo comparison did not produce a candidate delta.")
    return {
        "checkpoint_id": checkpoint_id,
        "sampler_path": sampler_path,
        "control_checkpoint_id": default_id,
        "control_sampler_path": default_sampler,
        "status": "rated",
        "games_per_rung": games,
        "levels": levels,
        "policy": policy,
        "rating": (candidate.get("elo") or {}).get("elo"),
        "shipped_rating": (control.get("elo") or {}).get("elo"),
        "delta_vs_shipped": delta,
        "comparison": candidate_cmp,
        "candidate_result": candidate,
        "control_result": control,
    }


class EvalStateMachine:
    """Ordered evaluation state machine. Each gate blocked if prior fails.

    State: pending -> conversion_gate -> wide_bench -> elo -> verdict
    OR:    pending -> conversion_gate -> BLOCKED (on gate fail)

    The eligible checkpoint is the prereg-fixed final checkpoint.
    Elo only informs the verdict; it does not auto-recommend.
    """

    PENDING           = "pending"
    CONVERSION_GATE   = "conversion_gate"
    WIDE_BENCH        = "wide_bench"
    ELO               = "elo"
    VERDICT           = "verdict"
    BLOCKED           = "blocked"

    def __init__(
        self,
        campaign: dict,
        *,
        conversion_runner: ConversionRunner | None = None,
        wide_bench_runner: WideBenchRunner | None = None,
        elo_runner: EloRunner | None = None,
    ) -> None:
        self._state = campaign.get("eval_state", self.PENDING)
        self._results: dict = {
            "conversion": campaign.get("conversion_gate_result") or {},
            "wide_bench": campaign.get("wide_bench_result") or {},
            "elo": campaign.get("elo_result") or {},
        }
        self._conv_runner = conversion_runner or _default_conversion_runner
        self._wb_runner = wide_bench_runner or _default_wide_bench_runner
        self._elo_runner = elo_runner or _default_elo_runner

    @property
    def state(self) -> str:
        return self._state

    def _advance(self, new_state: str) -> None:
        self._state = new_state
        _update_campaign(eval_state=new_state)

    def run_conversion_gate(self, checkpoint_id: str, sampler_path: str) -> tuple[bool, dict]:
        if self._state == self.BLOCKED:
            return False, {"blocked": True, "reason": "prior gate failed"}
        existing = self._results["conversion"]
        if existing.get("status") == "scored":
            passed = bool(existing.get("passed", False))
            if not passed:
                self._state = self.BLOCKED
                _update_campaign(eval_state=self.BLOCKED)
            return passed, existing
        if self._state not in (self.PENDING, self.CONVERSION_GATE):
            return existing.get("passed", False), existing

        self._advance(self.CONVERSION_GATE)
        print(f"[{NAME}] Gate 1: conversion gate ...")
        result = self._conv_runner(checkpoint_id, sampler_path)
        self._results["conversion"] = result
        passed = bool(result.get("passed", False))
        next_state = self.CONVERSION_GATE if passed else self.BLOCKED
        self._state = next_state
        _update_campaign(
            conversion_gate_result=result,
            eval_state=next_state,
        )

        if not passed:
            print(f"[{NAME}] Gate 1 FAIL -> evaluation BLOCKED")
            return False, result

        print(f"[{NAME}] Gate 1 PASS")
        return True, result

    def run_wide_bench(self, checkpoint_id: str, sampler_path: str) -> tuple[bool, dict]:
        if self._state == self.BLOCKED:
            return False, {"blocked": True, "reason": "conversion gate failed"}
        existing = self._results["wide_bench"]
        if existing.get("status") == "scored":
            _validate_wide_bench_result(
                existing,
                checkpoint_id=checkpoint_id,
                sampler_path=sampler_path,
            )
            passed = bool(existing.get("passed", False))
            next_state = self.ELO if passed else self.BLOCKED
            self._state = next_state
            _update_campaign(eval_state=next_state)
            return passed, existing
        if self._state not in (self.WIDE_BENCH, self.CONVERSION_GATE):
            if self._state in (self.ELO, self.VERDICT):
                return existing.get("passed", False), existing
            return False, {"blocked": True, "reason": f"unexpected state {self._state}"}

        self._advance(self.WIDE_BENCH)
        games = WIDE_BENCH_GAMES
        print(f"[{NAME}] Gate 2: wide bench ({games} games) ...")
        result = self._wb_runner(checkpoint_id, sampler_path, games)
        _validate_wide_bench_result(
            result,
            checkpoint_id=checkpoint_id,
            sampler_path=sampler_path,
        )
        self._results["wide_bench"] = result
        passed = bool(result.get("passed", False))
        next_state = self.ELO if passed else self.BLOCKED
        self._state = next_state
        _update_campaign(
            wide_bench_result=result,
            eval_state=next_state,
        )

        if not passed:
            print(f"[{NAME}] Gate 2 FAIL -> Elo BLOCKED")
            return False, result

        print(f"[{NAME}] Gate 2 PASS")
        return True, result

    def run_elo(self, checkpoint_id: str, sampler_path: str) -> tuple[bool, dict]:
        if self._state == self.BLOCKED:
            return False, {"blocked": True, "reason": "prior gate failed"}
        existing = self._results["elo"]
        if existing.get("status") == "rated":
            self._state = self.VERDICT
            _update_campaign(eval_state=self.VERDICT)
            return True, existing
        if self._state not in (self.ELO,):
            if self._state == self.VERDICT:
                return True, existing
            return False, {"blocked": True, "reason": f"unexpected state {self._state}"}

        games = int(os.environ.get("FW2M_ELO_GAMES", "50"))
        print(f"[{NAME}] Gate 3: Elo ladder ({games} games/rung) ...")
        result = self._elo_runner(checkpoint_id, sampler_path, games)
        self._results["elo"] = result
        self._state = self.VERDICT
        _update_campaign(
            elo_result=result,
            eval_state=self.VERDICT,
        )
        print(f"[{NAME}] Elo rated: delta_vs_shipped="
              f"{result.get('delta_vs_shipped', 'N/A')}")
        return True, result


def run_ordered_evaluation(machine: EvalStateMachine,
                           checkpoint_id: str,
                           sampler_path: str) -> tuple[dict, dict, dict]:
    """Invoke only gates authorized by the preceding gate's result."""
    conv_passed, conv_r = machine.run_conversion_gate(
        checkpoint_id, sampler_path)
    if not conv_passed:
        blocked = {"blocked": True, "reason": "conversion gate failed"}
        return conv_r, blocked, dict(blocked)
    wide_passed, wb_r = machine.run_wide_bench(
        checkpoint_id, sampler_path)
    if not wide_passed:
        return (
            conv_r,
            wb_r,
            {"blocked": True, "reason": "wide bench failed"},
        )
    _elo_passed, elo_r = machine.run_elo(
        checkpoint_id, sampler_path)
    return conv_r, wb_r, elo_r


# ─────────────────────────────────────────────────────────────────────────────
# §19  Verdict writer
# ─────────────────────────────────────────────────────────────────────────────

def write_verdict(
    *,
    checkpoint_id: str | None,
    sampler_path: str | None,
    corpus_report: dict,
    eval_machine: EvalStateMachine,
    actual_spend_usd: float,
    throughput_rows_per_hour: float | None,
    interruptions: int,
    termination_evidence: dict,
    prereg_sha: str,
    checkpoint_step: int | None = None,
    rows_consumed: int | None = None,
    stop_reason: str | None = None,
    evaluation_interruptions: int = 0,
) -> str:
    """Write FULLWEIGHT2M_VERDICT.md and return the decision string.

    Decision logic:
    - RECOMMEND_SEPARATE_5M_TASK: conversion + wide bench + Elo all passed AND
      Elo delta_vs_shipped >= ELO_BAND (demonstrably beats shipped default).
    - CLOSE: any gate failed, or Elo delta below band.

    NEVER auto-launches. NEVER promotes the checkpoint.
    """
    conv_r = eval_machine._results.get("conversion", {})
    wb_r   = eval_machine._results.get("wide_bench", {})
    elo_r  = eval_machine._results.get("elo", {})

    conv_passed  = conv_r.get("passed", False) and not conv_r.get("blocked")
    wide_passed  = wb_r.get("passed", False) and not wb_r.get("blocked")
    elo_ran      = elo_r.get("status") == "rated" and not elo_r.get("blocked")
    elo_delta    = elo_r.get("delta_vs_shipped")
    elo_beats    = (elo_ran and elo_delta is not None and elo_delta >= ELO_BAND)

    all_gates_passed = conv_passed and wide_passed and elo_ran and elo_beats

    decision = "RECOMMEND_SEPARATE_5M_TASK" if all_gates_passed else "CLOSE"

    close_reasons: list[str] = []
    if not conv_passed:
        close_reasons.append(
            "conversion gate blocked" if conv_r.get("blocked")
            else "conversion gate failed")
    if conv_passed and not wide_passed:
        close_reasons.append(
            "wide bench blocked" if wb_r.get("blocked")
            else "wide bench failed")
    if conv_passed and wide_passed and not elo_ran:
        close_reasons.append("Elo not run (blocked)")
    if elo_ran and not elo_beats:
        close_reasons.append(
            f"Elo delta {elo_delta:.1f} < band {ELO_BAND:.1f} vs shipped default")

    lines = [
        f"# FULLWEIGHT2M Verdict",
        "",
        f"**Decision: {decision}**",
        "",
        f"Pre-registration sha256: `{prereg_sha[:16]}..`",
        "",
        "## Corpus",
        f"- Total rows: {corpus_report.get('total_rows', 0):,}",
        f"- Terse rows: {corpus_report.get('terse_rows', 0):,}",
        f"- Structured rows: {corpus_report.get('structured_rows', 0):,}",
        f"- Corpus sha256: `{(corpus_report.get('corpus_sha256') or '')[:16]}..`",
        f"- Source interval: {corpus_report.get('source_interval')}",
        f"- Terse holdout removed: {corpus_report.get('terse_holdout_removed')}",
        f"- Structured holdout removed: {corpus_report.get('structured_holdout_removed')}",
        "",
        "## Training",
        f"- Checkpoint: `{checkpoint_id or 'N/A'}`",
        f"- Sampler: `{sampler_path or 'N/A'}`",
        f"- Base model: {corpus_report.get('base_model')} @ {corpus_report.get('base_revision') or 'HEAD'}",
        f"- Full-param: yes, no LoRA",
        f"- Final eligible step: {checkpoint_step if checkpoint_step is not None else 'N/A'} / {TOTAL_STEPS:,}",
        f"- Rows consumed: {rows_consumed if rows_consumed is not None else 'N/A'} / {TOTAL:,}",
        f"- Stop reason: {stop_reason or 'completed row cap'}",
        "",
        "## Evaluation Gates",
        "",
        f"### Gate 1: Conversion gate — {'PASS' if conv_passed else ('BLOCKED' if conv_r.get('blocked') else 'FAIL')}",
        f"- Status: {conv_r.get('status', 'N/A')}",
        f"- Positions: {conv_r.get('pack_positions', 'N/A')}",
        f"- Pack sha: {conv_r.get('pack_sha', 'N/A')}",
        f"- Delta vs baseline: {conv_r.get('delta_vs_baseline', {})}",
        "",
        f"### Gate 2: Wide bench — {'PASS' if wide_passed else ('BLOCKED' if wb_r.get('blocked') else 'FAIL')}",
        f"- Status: {wb_r.get('status', 'N/A')}",
        f"- Games: {wb_r.get('games', 'N/A')}",
        f"- Threshold: {wb_r.get('threshold', 'N/A')}",
        f"- Primary metric: {wb_r.get('primary_metric', 'N/A')}",
        f"- Candidate shipped-policy match score: {wb_r.get('candidate_match_score', 'N/A')}",
        f"- Shipped-control match score: {wb_r.get('control_match_score', 'N/A')}",
        f"- Match-score gain: {wb_r.get('match_score_gain', 'N/A')}",
        f"- Candidate shipped-policy completion: {wb_r.get('candidate_completion_rate', 'N/A')}",
        f"- Shipped-control completion: {wb_r.get('control_completion_rate', 'N/A')}",
        "",
        f"### Gate 3: Elo — {'RATED' if elo_ran else ('BLOCKED' if elo_r.get('blocked') else 'NOT RUN')}",
        f"- Status: {elo_r.get('status', 'N/A')}",
        f"- Delta vs shipped: {elo_delta}",
        f"- Required band: {ELO_BAND}",
        f"- Beats band: {elo_beats}",
        "",
        "## Operations",
        f"- Actual spend: ${actual_spend_usd:.4f} (hard cap: ${HARD_CAP:.2f})",
        f"- Throughput: {f'{throughput_rows_per_hour:.0f} rows/h' if throughput_rows_per_hour else 'N/A'}",
        f"- Training interruptions: {interruptions}",
        f"- Evaluation workspace disconnects: {evaluation_interruptions}",
        "",
        "## Termination",
        f"- Instance: {termination_evidence.get('instance_id', 'N/A')}",
        f"- Terminated at: {termination_evidence.get('terminated_at', 'N/A')}",
        f"- Confirmed by: {termination_evidence.get('confirmed_by', 'N/A')}",
        f"- Listing checked: {termination_evidence.get('listing_checked_at', 'N/A')}",
        "",
        "## Decision",
    ]

    if decision == "RECOMMEND_SEPARATE_5M_TASK":
        lines += [
            "All three evaluation gates passed. Elo demonstrates improvement "
            f"of {elo_delta:.1f} Elo points vs the shipped default (band: {ELO_BAND:.1f}).",
            "",
            "**A separate 5M-row task is RECOMMENDED.** This campaign does NOT "
            "auto-launch it. A new proposal with fresh pre-registration is required.",
            "",
            "No serving default was changed. No auto-launch.",
        ]
    else:
        reasons_str = "; ".join(close_reasons) if close_reasons else "gates not run or failed"
        lines += [
            f"CLOSE: {reasons_str}.",
            "",
            "No serving default was changed. No follow-on campaign auto-launched.",
        ]

    text = "\n".join(lines) + "\n"
    verdict_tables.write(VERDICT_PATH, text)

    _update_campaign(state="done", decision=decision)
    print(f"[{NAME}] verdict: {VERDICT_PATH} -> {decision}")
    return decision


# ─────────────────────────────────────────────────────────────────────────────
# §20  CLI phases
# ─────────────────────────────────────────────────────────────────────────────

def phase_prepare(args: argparse.Namespace) -> int:
    """Build and seal corpus. No arm, no approval, no Lambda TTL required.

    Produces:
    - chess-trainer/artifacts/fullweight2m_dataset.jsonl  (the corpus)
    - chess-trainer/artifacts/fullweight2m_corpus_report.json
    - Token counts (requires transformers + Qwen tokenizer)
    - Prints stats to pin in FULLWEIGHT2M_PREREG.md
    """
    print(f"[{NAME}] === PREPARE PHASE ===")
    structured_slice_path = (
        getattr(args, "structured_slice", None)
        or f"{ART}/cache/{NAME}_structured_slice.jsonl"
    )

    pack = _load_pack_safe()
    if getattr(args, "structured_slice", None):
        if not os.path.exists(structured_slice_path):
            raise SystemExit(
                f"[{NAME}] explicit structured slice missing: "
                f"{structured_slice_path}")
    else:
        struct_report = fullweight2m_structured.materialize(
            structured_slice_path,
            pack=pack,
            cache_dir=f"{ART}/cache",
        )
        if struct_report.get("dataset_key") != STRUCT_KEY:
            raise SystemExit(
                f"[{NAME}] structured key drift: materialized "
                f"{struct_report.get('dataset_key')!r}, expected {STRUCT_KEY!r}")
    corpus_report = build_corpus(pack, structured_slice_path)

    # Count tokens with real tokenizer
    skip_tokens = getattr(args, "skip_tokens", False)
    if not skip_tokens:
        print(f"[{NAME}] Counting tokens with {BASE_MODEL} tokenizer ...")
        tok_stats = count_tokens_exact(
            CORPUS_PATH,
            model_name=BASE_MODEL,
            revision=BASE_REVISION,
            max_seq=MAX_SEQ,
        )
        corpus_report["token_totals"] = tok_stats
        _write_json(REPORT_PATH, corpus_report)
        print(f"[{NAME}] Token totals: {tok_stats['total_tokens']:,} total, "
              f"{tok_stats['terse']['total']:,} terse, "
              f"{tok_stats['structured']['total']:,} structured")

    print(f"\n[{NAME}] === PREPARE COMPLETE ===")
    print(f"  Corpus:   {CORPUS_PATH}")
    print(f"  Report:   {REPORT_PATH}")
    print(f"  SHA256:   {corpus_report.get('corpus_sha256', 'N/A')[:16]}..")
    print(f"  Interval: {corpus_report.get('source_interval')}")
    print(f"  Token totals: {corpus_report.get('token_totals', {}).get('total_tokens', 'NOT YET COUNTED')}")
    print()
    print("Pin these values in FULLWEIGHT2M_PREREG.md before running preflight.")
    return 0


def phase_preflight(args: argparse.Namespace) -> int:
    """Require completed prereg, approval, smoke, mirrored corpus, budget.

    Does NOT launch anything. Does NOT consume the training arm. It ONLY seals
    a run plan immutably. The distinct 'run' phase consumes the arm atomically
    after revalidating the sealed plan.
    """
    print(f"[{NAME}] === PREFLIGHT PHASE ===")

    campaign = _read_json(CAMPAIGN_PATH)
    if campaign and campaign.get("state") == "preflight_done":
        print(f"[{NAME}] Preflight already sealed. Run plan: {RUN_PLAN_PATH}")
        return 0

    # All launch-blocking checks. Preflight does NOT touch the arm file.
    prereg_sha = _prereg_gate()
    approval = _approval_gate()
    if approval.get("prereg_sha256") != prereg_sha:
        raise SystemExit(
            f"[{NAME}] PREFLIGHT-BLOCKED: approval receipt must bind the exact "
            f"pre-registration SHA before any paid smoke.")
    smoke_evidence = _smoke_gate()
    _lambda_ttl_gate()

    # Load corpus report
    corpus_report = _read_json(REPORT_PATH)
    if not corpus_report or not os.path.exists(CORPUS_PATH):
        raise SystemExit(
            f"[{NAME}] PREFLIGHT-BLOCKED: corpus not built. Run 'prepare' first.")
    if corpus_report.get("total_rows") != TOTAL:
        raise SystemExit(
            f"[{NAME}] PREFLIGHT-BLOCKED: corpus report total_rows mismatch.")

    # Token totals must be pinned (not estimates)
    tok_totals = corpus_report.get("token_totals")
    if not tok_totals or not tok_totals.get("total_tokens"):
        raise SystemExit(
            f"[{NAME}] PREFLIGHT-BLOCKED: exact token counts not in corpus report. "
            "Run prepare with tokenizer first.")

    # Verify mirrored corpus
    verify_mirrored_corpus(corpus_report)

    # Serving default snapshot
    snapshot = snapshot_serving_default()

    # Lambda inventory + budget proof
    instance_type = getattr(args, "instance_type", None) or os.environ.get(
        "FW2M_INSTANCE_TYPE", "gpu_8x_a100_80gb_sxm4")
    instance_usd_per_hour = float(
        getattr(args, "instance_usd_per_hour", None)
        or os.environ.get("FW2M_INSTANCE_USD_PER_HOUR", "0"))
    if instance_usd_per_hour <= 0:
        raise SystemExit(
            f"[{NAME}] PREFLIGHT-BLOCKED: set FW2M_INSTANCE_USD_PER_HOUR to the "
            "actual Lambda inventory price for this instance type.")

    steps_per_hour = float(smoke_evidence["steps_per_hour"])
    failed_smokes = failed_smoke_receipt_spend(approval)
    prior_spend = reconcile_prior_spend(
        approval, smoke_evidence,
        failed_smoke_usd=failed_smokes["spend_usd"],
    )
    prior_spend["failed_smoke_receipts"] = failed_smokes["receipts"]
    budget_proof = preflight_budget_check(
        instance_usd_per_hour=instance_usd_per_hour,
        estimated_train_hours=TOTAL_STEPS / steps_per_hour,
        smoke_steps_per_hour=steps_per_hour,
        prior_external_usd=prior_spend["total_prior_external_usd"],
        final_export_seconds=float(smoke_evidence["final_export_seconds"]),
    )

    # Seal run plan (immutable)
    plan = seal_run_plan(
        corpus_report=corpus_report,
        smoke_evidence=smoke_evidence,
        instance_type=instance_type,
        instance_usd_per_hour=instance_usd_per_hour,
        budget_proof=budget_proof,
        snapshot=snapshot,
        approval=approval,
        prereg_sha=prereg_sha,
        prior_spend=prior_spend,
    )

    _update_campaign(
        state="preflight_done",
        run_plan_sha256=plan["plan_sha256"],
        serving_default_snapshot=snapshot,
        prior_spend_reconciliation=prior_spend,
        billed_external_usd=prior_spend["total_prior_external_usd"],
    )

    print(f"\n[{NAME}] === PREFLIGHT COMPLETE (plan sealed; NOT launched) ===")
    print(f"  Run plan: {RUN_PLAN_PATH}")
    print(f"  Plan SHA: {plan['plan_sha256'][:16]}..")
    print(f"  Budget proof: worst-case ${budget_proof['worst_case_total_usd']:.2f} "
          f"< stop ${STOP_THRESH:.2f} ✓")
    print()
    print("Preflight sealed the plan only. It did NOT consume the training arm.")
    print("To launch training:")
    print(f"  1. Create the arm file:  touch {ARM_FILE}")
    print(f"  2. Run:  python -m chess_trainer.{NAME} run "
          f"[--dry-run] --gpu-count N --region <region>")
    print("     (the run phase revalidates the plan and consumes the arm "
          "atomically before any launch POST)")
    return 0


def phase_evaluate(args: argparse.Namespace) -> int:
    """Consume explicit result files and run gates in order.

    Reads checkpoint_id and sampler_path from --checkpoint-id / --sampler-path
    or from the campaign doc. Calls real runner functions (injectable).
    """
    print(f"[{NAME}] === EVALUATE PHASE ===")

    campaign = _read_json(CAMPAIGN_PATH) or {}

    checkpoint_id = (
        getattr(args, "checkpoint_id", None)
        or campaign.get("final_checkpoint_id")
    )
    sampler_path = (
        getattr(args, "sampler_path", None)
        or campaign.get("final_sampler_path")
    )
    if not checkpoint_id or not sampler_path:
        raise SystemExit(
            f"[{NAME}] evaluate: --checkpoint-id and --sampler-path required "
            "(or set in campaign doc).")

    termination_path = (
        getattr(args, "termination_evidence", None)
        or f"{ART}/{NAME}_termination.json"
    )
    termination_evidence = _read_json(termination_path)
    if not termination_evidence:
        raise SystemExit(
            f"[{NAME}] evaluate: provider termination evidence is required "
            f"before any evaluation ({termination_path}).")
    assert_provider_termination_evidence(termination_evidence)

    corpus_report = _read_json(REPORT_PATH)
    if not corpus_report:
        raise SystemExit(
            f"[{NAME}] evaluate: corpus report not found ({REPORT_PATH}).")

    prereg_sha = campaign.get("prereg_sha256", "")
    snapshot = campaign.get("serving_default_snapshot", {})
    if snapshot:
        verify_default_unchanged(snapshot)

    spend_before = load_external_spend_receipt(
        getattr(args, "spend_receipt", None),
        expected_phase="pre_evaluation",
    )
    prior_recorded = campaign.get("billed_external_usd", 0.0)
    if (not isinstance(prior_recorded, (int, float))
            or spend_before["total_external_spend_usd"]
            < float(prior_recorded) - 1e-9):
        raise SystemExit(
            f"[{NAME}] evaluate: pre-evaluation spend receipt regresses below "
            f"the campaign's recorded ${float(prior_recorded):.2f}.")
    projected = (
        spend_before["total_external_spend_usd"]
        + UPLOAD_EVAL_RES
        + CONTINGENCY
    )
    if projected > HARD_CAP + 1e-9:
        raise SystemExit(
            f"[{NAME}] evaluate: BUDGET BLOCK — measured spend "
            f"${spend_before['total_external_spend_usd']:.2f} + the fixed "
            f"${UPLOAD_EVAL_RES:.2f} upload/evaluation allowance + "
            f"${CONTINGENCY:.2f} contingency = ${projected:.2f}, above the "
            f"${HARD_CAP:.2f} all-in cap.")
    _update_campaign(
        billed_external_usd=spend_before["total_external_spend_usd"],
        pre_evaluation_spend_receipt=spend_before,
        evaluation_allowance_usd=UPLOAD_EVAL_RES,
        evaluation_budget_projected_usd=projected,
    )

    # Acquire run lease for evaluation
    _acquire_run_lease()

    # Get optional runner injections (for tests; prod uses defaults)
    conv_runner = getattr(args, "_conv_runner", None)
    wb_runner   = getattr(args, "_wb_runner", None)
    elo_runner  = getattr(args, "_elo_runner", None)

    machine = EvalStateMachine(
        campaign,
        conversion_runner=conv_runner,
        wide_bench_runner=wb_runner,
        elo_runner=elo_runner,
    )

    conv_r, wb_r, elo_r = run_ordered_evaluation(
        machine, checkpoint_id, sampler_path)

    throughput   = getattr(args, "throughput_rows_per_hour", None)
    if not isinstance(throughput, (int, float)) or not math.isfinite(
            throughput) or throughput <= 0:
        raise SystemExit(
            f"[{NAME}] evaluate: --throughput-rows-per-hour must be an "
            "explicit positive finite measurement.")
    interrupts   = int(getattr(args, "interruptions", None) or 0)

    if snapshot:
        verify_default_unchanged(snapshot)

    _update_campaign(
        evaluation_finished_at=_now_iso(),
        evaluation_checkpoint_id=checkpoint_id,
        evaluation_sampler_path=sampler_path,
        training_throughput_rows_per_hour=float(throughput),
        training_interruptions=interrupts,
    )

    print(f"\n[{NAME}] === EVALUATION GATES COMPLETE ===")
    print("No verdict has been written yet. Quiesce the inference deployment, "
          "reconcile the post-evaluation provider spend receipt, then run "
          f"`python -m chess_trainer.{NAME} finalize`.")
    return 0


def _sealed_export_pointer(
        campaign: dict, requested_step: int | None) -> tuple[dict, int]:
    """Return the exact export pointer and reject any operator override."""
    export_entry = (
        (campaign.get("export_recovery") or {}).get("checkpoint_entry")
        or {}
    )
    if not export_entry:
        raise SystemExit(
            f"[{NAME}] upload: sealed export-recovery pointer is required.")
    relay_arm = export_entry.get("arm")
    pointer_ckpt = export_entry.get("ckpt")
    pointer_key = export_entry.get("key")
    if (
        export_entry.get("campaign") != NAME
        or relay_arm != EXPORT_RECOVERY_ARM
        or relay_arm == REMOTE_ARM
        or not isinstance(pointer_ckpt, str)
        or not pointer_ckpt.startswith("ckpt_step")
        or pointer_key != f"{NAME}/{relay_arm}/{pointer_ckpt}"
        or not export_entry.get("exact_resume")
        or not isinstance(export_entry.get("files"), dict)
        or not export_entry["files"]
    ):
        raise SystemExit(
            f"[{NAME}] upload: invalid sealed export pointer evidence.")
    try:
        pointer_step = int(pointer_ckpt.removeprefix("ckpt_step"))
    except ValueError:
        raise SystemExit(
            f"[{NAME}] upload: invalid sealed export pointer step.") from None
    if requested_step is not None and int(requested_step) != pointer_step:
        raise SystemExit(
            f"[{NAME}] upload: requested step does not match the sealed "
            "export pointer.")
    final_step = int(campaign.get("final_checkpoint_step") or pointer_step)
    if final_step != pointer_step:
        raise SystemExit(
            f"[{NAME}] upload: campaign final step does not match the "
            "sealed export pointer.")
    return export_entry, pointer_step


def _restore_sealed_export_pointer(
        relay, export_entry: dict, step: int, dest: str) -> None:
    """Restore only when live pointer and receipt match the sealed entry."""
    if not hasattr(relay, "pointer_entry") or not hasattr(
            relay, "verified_local_restore"):
        raise SystemExit(
            f"[{NAME}] upload: relay cannot prove sealed pointer identity.")
    current = relay.pointer_entry(step)
    try:
        sealed_bytes = json.dumps(
            export_entry, sort_keys=True, separators=(",", ":"),
            allow_nan=False).encode()
        current_bytes = json.dumps(
            current, sort_keys=True, separators=(",", ":"),
            allow_nan=False).encode()
    except (TypeError, ValueError):
        raise SystemExit(
            f"[{NAME}] upload: export pointer is not canonical JSON.") from None
    if current_bytes != sealed_bytes:
        raise SystemExit(
            f"[{NAME}] upload: live export pointer differs from the sealed "
            "recovery pointer.")
    relay.pull_checkpoint(step, dest)
    if not relay.verified_local_restore(export_entry, dest):
        raise SystemExit(
            f"[{NAME}] upload: local restore receipt is not bound to the "
            "sealed export pointer.")


def phase_upload(args: argparse.Namespace) -> int:
    """Restore, validate, and publish the relayed final HF export.

    This is the only model-upload phase. It requires provider-confirmed Lambda
    termination, a pre-upload spend receipt, and the approval-bound prereg.
    It appends a registry entry but cannot change the serving default.
    """
    print(f"[{NAME}] === UPLOAD PHASE ===")
    campaign = _read_json(CAMPAIGN_PATH) or {}
    if campaign.get("state") not in ("terminated", "uploaded"):
        raise SystemExit(
            f"[{NAME}] upload: training must be provider-terminated first.")

    prereg_sha = _prereg_gate()
    approval = _approval_gate()
    if approval.get("prereg_sha256") != prereg_sha:
        raise SystemExit(
            f"[{NAME}] upload: approval does not bind the current prereg.")

    termination_path = (
        getattr(args, "termination_evidence", None)
        or f"{ART}/{NAME}_termination.json")
    termination = _read_json(termination_path)
    if not termination:
        raise SystemExit(
            f"[{NAME}] upload: provider termination evidence missing.")
    assert_provider_termination_evidence(termination)

    spend = load_external_spend_receipt(
        getattr(args, "spend_receipt", None),
        expected_phase="pre_upload",
    )
    projected = (
        spend["total_external_spend_usd"]
        + UPLOAD_EVAL_RES
        + CONTINGENCY
    )
    if projected > HARD_CAP + 1e-9:
        raise SystemExit(
            f"[{NAME}] upload: BUDGET BLOCK — ${projected:.2f} projected "
            f"all-in exceeds ${HARD_CAP:.2f}.")

    corpus_report = _read_json(REPORT_PATH)
    if not isinstance(corpus_report, dict):
        raise SystemExit(f"[{NAME}] upload: corpus report missing.")
    verify_mirrored_corpus(corpus_report)

    snapshot = campaign.get("serving_default_snapshot") or {}
    verify_default_unchanged(snapshot)
    step_arg = getattr(args, "checkpoint_step", None)
    export_entry, pointer_step = _sealed_export_pointer(campaign, step_arg)
    step = int(
        pointer_step
        or step_arg
        or campaign.get("final_checkpoint_step")
        or 0)
    relay = getattr(args, "_relay", None)
    if relay is None:
        relay_arm = export_entry.get("arm")
        if not isinstance(relay_arm, str) or not relay_arm:
            raise SystemExit(f"[{NAME}] upload: invalid relay arm evidence.")
        relay = _default_relay(arm=relay_arm)
    if step <= 0:
        latest = relay.last_checkpoint()
        step = int((latest or {}).get("step") or 0)
    if step <= 0:
        raise SystemExit(
            f"[{NAME}] upload: no relayed checkpoint is available.")

    dest = (
        getattr(args, "checkpoint_dir", None)
        or f"{ART}/{NAME}_final_checkpoint_step{step}")
    _restore_sealed_export_pointer(relay, export_entry, step, dest)

    from chess_trainer import fullweight2m_upload
    export = fullweight2m_upload.validate_final_export(
        dest, corpus_report)
    if export["step"] != step:
        raise SystemExit(
            f"[{NAME}] upload: restored checkpoint step mismatch.")

    model_id = (
        getattr(args, "model_id", None)
        or f"{NAME}-{export['corpus_sha256'][:12]}-s{step}")
    publisher = (
        getattr(args, "_publisher", None)
        or fullweight2m_upload.FireworksPublisher())
    publication = publisher.publish(export["hf_dir"], model_id)
    quiescence = publication.get("quiescence") or {}
    assert_inference_quiesced_evidence(quiescence)

    sampler_path = publication.get("sampler_path")
    if not isinstance(sampler_path, str) or not sampler_path.startswith(
            "fireworks://"):
        raise SystemExit(
            f"[{NAME}] upload: publisher did not return a Fireworks sampler.")
    checkpoint_id = register_trained_checkpoint(
        sampler_path=sampler_path,
        label=f"{NAME} full-weight step {step}",
        metrics={
            "campaign": NAME,
            "full_param": True,
            "lora_rank": 0,
            "rows_consumed": export["rows_consumed"],
            "corpus_sha256": export["corpus_sha256"],
            "producer_manifest_sha256":
                export["producer_manifest_sha256"],
            "export_tree_sha256": export["export_tree_sha256"],
            "weight_bytes": export["weight_bytes"],
            "fireworks_model": publication.get("model"),
            "fireworks_deployment": publication.get("deployment"),
            "serving_default_changed": False,
        },
        snapshot=snapshot,
    )

    quiescence_path = f"{ART}/{NAME}_inference_quiescence.json"
    upload_path = f"{ART}/{NAME}_upload.json"
    _write_json(quiescence_path, quiescence)
    upload_receipt = {
        "schema_version": 1,
        "campaign": NAME,
        "uploaded_at": _now_iso(),
        "checkpoint_id": checkpoint_id,
        "checkpoint_step": step,
        "sampler_path": sampler_path,
        "model": publication.get("model"),
        "deployment": publication.get("deployment"),
        "source": export,
        "pre_upload_spend_receipt": spend,
        "quiescence_evidence_path": quiescence_path,
    }
    _write_json(upload_path, upload_receipt)
    _update_campaign(
        state="uploaded",
        final_checkpoint_id=checkpoint_id,
        final_sampler_path=sampler_path,
        final_checkpoint_step=step,
        upload_receipt_path=upload_path,
        upload_receipt_sha256=_sha256_file(upload_path),
        inference_quiescence_path=quiescence_path,
        billed_external_usd=spend["total_external_spend_usd"],
    )
    verify_default_unchanged(snapshot)
    print(f"[{NAME}] upload complete: {checkpoint_id} (default unchanged)")
    return 0


def phase_reactivate(args: argparse.Namespace) -> int:
    """Create a fresh capped evaluation deployment for the sealed model."""
    print(f"[{NAME}] === REACTIVATE EVALUATION DEPLOYMENT ===")
    campaign = _read_json(CAMPAIGN_PATH) or {}
    snapshot = campaign.get("serving_default_snapshot") or {}
    verify_default_unchanged(snapshot)

    spend = load_external_spend_receipt(
        getattr(args, "spend_receipt", None),
        expected_phase="pre_evaluation",
    )
    if spend["total_external_spend_usd"] + UPLOAD_EVAL_RES + CONTINGENCY > HARD_CAP:
        raise SystemExit(
            f"[{NAME}] reactivate: BUDGET BLOCK — capped evaluation would "
            f"exceed the ${HARD_CAP:.2f} all-in ceiling.")

    upload = _read_json(f"{ART}/{NAME}_upload.json")
    if not isinstance(upload, dict):
        raise SystemExit(f"[{NAME}] reactivate: sealed upload receipt missing.")
    corpus_report = _read_json(REPORT_PATH)
    expected_corpus_sha = (
        corpus_report.get("corpus_sha256")
        if isinstance(corpus_report, dict) else None
    )
    if not isinstance(expected_corpus_sha, str) or not expected_corpus_sha:
        raise SystemExit(
            f"[{NAME}] reactivate: sealed corpus report missing.")
    model = upload.get("model")
    source = upload.get("source") or {}
    if (
        not isinstance(model, str)
        or model != campaign.get("fireworks_model", model)
        or source.get("corpus_sha256") != expected_corpus_sha
        or int(source.get("step") or 0) != int(campaign.get("final_checkpoint_step") or 0)
    ):
        raise SystemExit(
            f"[{NAME}] reactivate: prior upload identity/provenance mismatch.")

    from chess_trainer import fullweight2m_upload
    publisher = (
        getattr(args, "_publisher", None)
        or fullweight2m_upload.FireworksPublisher())
    publication = publisher.reactivate(model)
    quiescence = publication.get("quiescence") or {}
    assert_inference_quiesced_evidence(quiescence)
    sampler_path = publication.get("sampler_path")
    deployment = publication.get("deployment")
    if not isinstance(sampler_path, str) or not sampler_path.startswith(
            f"fireworks://{model}#"):
        raise SystemExit(
            f"[{NAME}] reactivate: publisher returned the wrong model URI.")

    prior_checkpoint_id = campaign.get("final_checkpoint_id")
    prior_reactivation = _read_json(
        f"{ART}/{NAME}_evaluation_reactivation.json")
    if (
        isinstance(prior_reactivation, dict)
        and prior_reactivation.get("deployment") == deployment
        and isinstance(prior_reactivation.get("source_checkpoint_id"), str)
    ):
        # A restart may replay this phase after the new identity was already
        # registered. Preserve the original source rather than claiming that
        # the immutable checkpoint was reactivated from itself.
        prior_checkpoint_id = prior_reactivation["source_checkpoint_id"]
    checkpoint_id = register_trained_checkpoint(
        sampler_path=sampler_path,
        label=f"{NAME} full-weight step {int(source['step'])} reactivated",
        metrics={
            "campaign": NAME,
            "full_param": True,
            "lora_rank": 0,
            "rows_consumed": source.get("rows_consumed"),
            "corpus_sha256": source.get("corpus_sha256"),
            "producer_manifest_sha256": source.get(
                "producer_manifest_sha256"),
            "export_tree_sha256": source.get("export_tree_sha256"),
            "weight_bytes": source.get("weight_bytes"),
            "fireworks_model": model,
            "fireworks_deployment": deployment,
            "reactivated_from_checkpoint_id": prior_checkpoint_id,
            "weights_unchanged": True,
            "serving_default_changed": False,
        },
        snapshot=snapshot,
    )
    receipt = {
        "schema_version": 1,
        "created_at": _now_iso(),
        "model": model,
        "deployment": deployment,
        "sampler_path": sampler_path,
        "checkpoint_id": checkpoint_id,
        "source_checkpoint_id": prior_checkpoint_id,
        "weights_unchanged": True,
        "quiescence": quiescence,
        "pre_evaluation_spend_receipt": spend,
    }
    receipt_path = f"{ART}/{NAME}_evaluation_reactivation.json"
    _write_json(receipt_path, receipt)
    _reset_evaluation_for_checkpoint(
        checkpoint_id=checkpoint_id,
        sampler_path=sampler_path,
        model=model,
        deployment=deployment,
        receipt_path=receipt_path,
    )
    verify_default_unchanged(snapshot)
    print(
        f"[{NAME}] evaluation deployment reactivated: {checkpoint_id} "
        f"(default unchanged)")
    return 0


def _reset_evaluation_for_checkpoint(
    *,
    checkpoint_id: str,
    sampler_path: str,
    model: str,
    deployment: str,
    receipt_path: str,
) -> dict:
    """Bind a fresh evaluation attempt and clear all prior candidate evidence."""
    return _update_campaign(
        state="uploaded",
        final_checkpoint_id=checkpoint_id,
        final_sampler_path=sampler_path,
        fireworks_model=model,
        fireworks_deployment=deployment,
        evaluation_reactivation_receipt=receipt_path,
        eval_state=EvalStateMachine.PENDING,
        conversion_gate_result=None,
        wide_bench_result=None,
        elo_result=None,
        decision=None,
        evaluation_checkpoint_id=None,
        evaluation_sampler_path=None,
        evaluation_finished_at=None,
    )


def load_external_spend_receipt(path: str | None, *,
                                expected_phase: str) -> dict:
    """Validate a provider-evidence-backed, monotonic all-in spend receipt."""
    if not path:
        raise SystemExit(
            f"[{NAME}] {expected_phase}: --spend-receipt is required.")
    receipt = _read_json(path)
    if not isinstance(receipt, dict):
        raise SystemExit(
            f"[{NAME}] {expected_phase}: unreadable spend receipt: {path}")
    required = {
        "schema_version", "campaign", "as_of_phase", "measured_at",
        "total_external_spend_usd", "components", "provider_evidence_refs",
    }
    missing = required - set(receipt)
    if missing:
        raise SystemExit(
            f"[{NAME}] {expected_phase}: spend receipt missing "
            f"{sorted(missing)}.")
    if receipt["schema_version"] != 1 or receipt["campaign"] != NAME:
        raise SystemExit(
            f"[{NAME}] {expected_phase}: spend receipt identity mismatch.")
    if receipt["as_of_phase"] != expected_phase:
        raise SystemExit(
            f"[{NAME}] spend receipt phase {receipt['as_of_phase']!r} != "
            f"{expected_phase!r}.")
    total = receipt["total_external_spend_usd"]
    if (not isinstance(total, (int, float)) or isinstance(total, bool)
            or not math.isfinite(total) or total < 0):
        raise SystemExit(
            f"[{NAME}] {expected_phase}: invalid total external spend.")
    components = receipt["components"]
    if not isinstance(components, dict) or not components:
        raise SystemExit(
            f"[{NAME}] {expected_phase}: spend components are required.")
    vals = list(components.values())
    if any(not isinstance(v, (int, float)) or isinstance(v, bool)
           or not math.isfinite(v) or v < 0 for v in vals):
        raise SystemExit(
            f"[{NAME}] {expected_phase}: invalid spend component.")
    if abs(sum(float(v) for v in vals) - float(total)) > 0.01:
        raise SystemExit(
            f"[{NAME}] {expected_phase}: component sum does not reconcile "
            f"to total spend.")
    refs = receipt["provider_evidence_refs"]
    if (not isinstance(refs, list) or not refs
            or any(not isinstance(ref, str) or not ref.strip()
                   for ref in refs)):
        raise SystemExit(
            f"[{NAME}] {expected_phase}: provider evidence refs required.")
    out = dict(receipt)
    out["total_external_spend_usd"] = float(total)
    out["receipt_path"] = path
    out["receipt_sha256"] = _sha256_file(path)
    return out


def assert_inference_quiesced_evidence(evidence: dict) -> None:
    required = {
        "provider", "deployment", "confirmed_by", "checked_at",
        "min_replica_count", "max_replica_count",
    }
    missing = required - set(evidence)
    if missing:
        raise SystemExit(
            f"[{NAME}] inference quiescence evidence missing "
            f"{sorted(missing)}.")
    if evidence["provider"] != "fireworks":
        raise SystemExit(
            f"[{NAME}] unsupported inference provider in quiescence evidence.")
    if evidence["confirmed_by"] != "fireworks_api_min_replica_zero":
        raise SystemExit(
            f"[{NAME}] inference deployment is not provider-confirmed at zero.")
    if evidence["min_replica_count"] != 0:
        raise SystemExit(
            f"[{NAME}] inference deployment still has a nonzero minimum.")
    if evidence["max_replica_count"] != 1:
        raise SystemExit(
            f"[{NAME}] inference deployment exceeded the one-replica cap.")


def assert_fireworks_deletion_evidence(
    evidence: dict,
    *,
    expected_deployment: str,
) -> None:
    """Require terminal deletion of the exact evaluated Fireworks deployment."""
    required = {
        "provider", "deployment", "provider_terminal_state",
        "provider_terminal_state_confirmed", "billing_stopped",
        "terminal_checked_at", "active_deployments_after_delete",
    }
    missing = required - set(evidence)
    if missing:
        raise SystemExit(
            f"[{NAME}] Fireworks deletion evidence missing "
            f"{sorted(missing)}.")
    if evidence["provider"] != "fireworks":
        raise SystemExit(
            f"[{NAME}] deletion evidence is not from Fireworks.")
    if evidence["deployment"] != expected_deployment:
        raise SystemExit(
            f"[{NAME}] deletion evidence deployment does not match the "
            f"evaluated sampler.")
    if (
        evidence["provider_terminal_state"] != "DELETED"
        or evidence["provider_terminal_state_confirmed"] is not True
        or evidence["billing_stopped"] is not True
    ):
        raise SystemExit(
            f"[{NAME}] Fireworks deployment deletion is not terminal.")
    active = evidence["active_deployments_after_delete"]
    if not isinstance(active, list) or active:
        raise SystemExit(
            f"[{NAME}] active Fireworks deployments remain after deletion.")


def phase_finalize(args: argparse.Namespace) -> int:
    """Reconcile final spend and write the immutable verdict."""
    print(f"[{NAME}] === FINALIZE PHASE ===")
    campaign = _read_json(CAMPAIGN_PATH) or {}
    checkpoint_id = campaign.get("evaluation_checkpoint_id")
    sampler_path = campaign.get("evaluation_sampler_path")
    if not checkpoint_id or not sampler_path:
        raise SystemExit(
            f"[{NAME}] finalize: evaluation gates have not completed.")
    spend = load_external_spend_receipt(
        getattr(args, "spend_receipt", None),
        expected_phase="post_evaluation",
    )
    before = ((campaign.get("pre_evaluation_spend_receipt") or {})
              .get("total_external_spend_usd"))
    if not isinstance(before, (int, float)):
        raise SystemExit(
            f"[{NAME}] finalize: pre-evaluation spend receipt is missing.")
    if spend["total_external_spend_usd"] < float(before) - 1e-9:
        raise SystemExit(
            f"[{NAME}] finalize: post-evaluation spend regressed.")
    eval_spend = spend["total_external_spend_usd"] - float(before)
    if eval_spend > UPLOAD_EVAL_RES + 1e-9:
        raise SystemExit(
            f"[{NAME}] finalize: upload/evaluation spend ${eval_spend:.2f} "
            f"exceeded its ${UPLOAD_EVAL_RES:.2f} allowance.")
    if spend["total_external_spend_usd"] > HARD_CAP + 1e-9:
        raise SystemExit(
            f"[{NAME}] finalize: actual all-in spend "
            f"${spend['total_external_spend_usd']:.2f} exceeds the "
            f"${HARD_CAP:.2f} hard cap.")

    quiescence_path = getattr(args, "inference_quiescence_evidence", None)
    quiescence = _read_json(quiescence_path) if quiescence_path else None
    if not isinstance(quiescence, dict):
        raise SystemExit(
            f"[{NAME}] finalize: --inference-quiescence-evidence is required.")
    assert_inference_quiesced_evidence(quiescence)
    if not sampler_path.startswith("fireworks://") or "#" not in sampler_path:
        raise SystemExit(
            f"[{NAME}] finalize: evaluated sampler is not a deployment-bound "
            "Fireworks URI.")
    expected_deployment = sampler_path.rsplit("#", 1)[-1]
    if quiescence.get("deployment") != expected_deployment:
        raise SystemExit(
            f"[{NAME}] finalize: quiescence evidence does not match the "
            f"evaluated deployment.")
    deletion_path = getattr(args, "fireworks_deletion_evidence", None)
    deletion = _read_json(deletion_path) if deletion_path else None
    if not isinstance(deletion, dict):
        raise SystemExit(
            f"[{NAME}] finalize: --fireworks-deletion-evidence is required.")
    assert_fireworks_deletion_evidence(
        deletion, expected_deployment=expected_deployment)

    termination_path = (
        getattr(args, "termination_evidence", None)
        or f"{ART}/{NAME}_termination.json"
    )
    termination_evidence = _read_json(termination_path)
    if not termination_evidence:
        raise SystemExit(
            f"[{NAME}] finalize: provider termination evidence missing.")
    assert_provider_termination_evidence(termination_evidence)

    corpus_report = _read_json(REPORT_PATH)
    if not corpus_report:
        raise SystemExit(f"[{NAME}] finalize: corpus report missing.")
    snapshot = campaign.get("serving_default_snapshot", {})
    if snapshot:
        verify_default_unchanged(snapshot)
    machine = EvalStateMachine(campaign)
    decision = write_verdict(
        checkpoint_id=checkpoint_id,
        sampler_path=sampler_path,
        corpus_report=corpus_report,
        eval_machine=machine,
        actual_spend_usd=spend["total_external_spend_usd"],
        throughput_rows_per_hour=campaign.get(
            "training_throughput_rows_per_hour"),
        interruptions=int(campaign.get("training_interruptions", 0)),
        termination_evidence=termination_evidence,
        prereg_sha=campaign.get("prereg_sha256", ""),
        checkpoint_step=campaign.get("final_checkpoint_step"),
        rows_consumed=(
            int(campaign["final_checkpoint_step"]) * BATCH
            if campaign.get("final_checkpoint_step") is not None
            else None
        ),
        stop_reason=campaign.get("stop_reason"),
        evaluation_interruptions=int(
            campaign.get("evaluation_workspace_disconnects", 0)),
    )
    _update_campaign(
        billed_external_usd=spend["total_external_spend_usd"],
        post_evaluation_spend_receipt=spend,
        inference_quiescence_evidence=quiescence,
        fireworks_deployment_terminal_state="DELETED",
        fireworks_deletion_evidence_path=deletion_path,
    )
    if snapshot:
        verify_default_unchanged(snapshot)
    print(f"\n[{NAME}] === FINALIZE COMPLETE: {decision} ===")
    return 0


# ─────────────────────────────────────────────────────────────────────────────
# §21  Run controller — arm-guarded, exactly-once launch, monitor loop
# ─────────────────────────────────────────────────────────────────────────────
#
# The controller is written around INJECTABLE callables so it can be tested
# with fakes and can drive the real lambda_lab public helpers in production.
# It never calls a launch POST more than once, never treats a guest OS
# shutdown as provider termination, and fails closed if the relay is not
# confirmed active before training.
#
# A "Provider" is any object exposing:
#   inventory() -> dict            # {instance_type: {price_cents_per_hour, regions:[..]}}
#   launch(plan, region, gpu_count) -> dict  # {instance_id, ip, type, price_cents, deadline_epoch, provider_start_epoch?}
#   status(instance_id) -> dict    # {status, ip, present: bool, started_at_epoch?}
#   terminate(instance_id) -> dict # accepts the terminate POST
#   listing_absent(instance_id) -> bool  # True iff the id is absent from a live listing
#   ssh(ip, command) -> (rc, out)  # run a remote command over SSH
#   scp(ip, local, remote, recursive=False) -> None  # copy local->box
#
# A "Relay" is any object exposing:
#   prepare(run_plan) -> dict      # prove mechanism + workspace process ready
#                                  #   BEFORE launch (host unknown). {ready: bool}
#   bind(host, run_plan) -> dict   # atomically bind the active IP + start the
#                                  #   supervised relay child. {active, key, host}
#   is_active() -> bool            # a real relay process is running + targeting host
#   last_checkpoint() -> dict|None # {step, saved_at_epoch, state_key} newest mirror
#   stop() -> None
#
# A "Remote" is any object exposing:
#   status(host) -> dict|None      # reads ~/out/<NAME>/status.json + DONE/FAILED
#                                  #   markers: {step, total_steps, done, failed,
#                                  #             degraded, at_epoch}


class RunAbort(SystemExit):
    """A controller-initiated abort. Carries evidence so failures never lose it."""


def _default_provider():
    """Provider backed by lambda_lab public helpers + real SSH/SCP.

    Importing lazily keeps unit tests free of any Lambda dependency and never
    reads LAMBDA_API_KEY unless a real run is invoked.
    """
    from chess_trainer import lambda_lab

    _SSH = ["ssh", "-i", str(lambda_lab.SSH_KEY_PATH),
            "-o", "StrictHostKeyChecking=no", "-o", "ConnectTimeout=20",
            "-o", "ServerAliveInterval=15", "-o", "ServerAliveCountMax=4"]

    def _instance_row(instance_id):
        for i in lambda_lab.list_instances():
            if i.get("id") == instance_id:
                return i
        return None

    class _LambdaProvider:
        def inventory(self) -> dict:
            types = lambda_lab.list_instance_types()
            out: dict = {}
            for name, entry in types.items():
                it = entry.get("instance_type") or {}
                out[name] = {
                    "price_cents_per_hour": it.get("price_cents_per_hour"),
                    "regions": [r["name"] for r in
                                entry.get("regions_with_capacity_available") or []],
                }
            return out

        def launch(self, plan: dict, region: str, gpu_count: int) -> dict:
            import datetime as _dt
            ttl = lambda_lab.validate_ttl_hours(LAMBDA_TTL)
            deadline = _dt.datetime.now(_dt.timezone.utc) + _dt.timedelta(hours=ttl)
            name = lambda_lab.build_instance_name(deadline)
            payload = {
                "region_name": region,
                "instance_type_name": plan["instance_type"],
                "ssh_key_names": [lambda_lab.ensure_ssh_key()],
                "name": name,
                "user_data": lambda_lab.build_user_data(
                    lambda_lab._api_key(), name, deadline),
                "tags": [
                    {"key": "purpose", "value": f"{NAME}-campaign"},
                    {"key": "owner", "value": "chess-trainer"},
                    {"key": "expires-at-utc",
                     "value": deadline.isoformat(timespec="minutes")},
                ],
            }
            # Forced zero-retry launch (lambda_lab._api enforces this too).
            out = lambda_lab._api(
                "POST", "/instance-operations/launch", payload, retries=0)
            ids = (out.get("data") or {}).get("instance_ids") or []
            if not ids:
                raise RunAbort(f"[{NAME}] launch returned no instance id")
            return {
                "instance_id": ids[0],
                "ip": None,             # not yet assigned; poll status() for IP
                "type": plan["instance_type"],
                "price_cents": plan.get("instance_price_cents"),
                "deadline_epoch": int(deadline.timestamp()),
                "name": name,
            }

        def status(self, instance_id: str) -> dict:
            i = _instance_row(instance_id)
            if i is None:
                return {"status": "absent", "ip": None, "present": False}
            return {"status": i.get("status"), "ip": i.get("ip"),
                    "present": True,
                    # Lambda does not expose a precise billing start; fall back
                    # to jitted/created time when available.
                    "started_at_epoch": _parse_epoch(
                        i.get("jitted") or i.get("created_at"))}

        def terminate(self, instance_id: str) -> dict:
            return lambda_lab._api(
                "POST", "/instance-operations/terminate",
                {"instance_ids": [instance_id]})

        def listing_absent(self, instance_id: str) -> bool:
            return all(i.get("id") != instance_id
                       for i in lambda_lab.list_instances())

        def ssh(self, ip: str, command: str) -> tuple[int, str]:
            import subprocess
            r = subprocess.run(_SSH + [f"ubuntu@{ip}", command],
                               capture_output=True, text=True)
            return r.returncode, (r.stdout or "") + (r.stderr or "")

        def scp(self, ip: str, local: str, remote: str,
                recursive: bool = False) -> None:
            import subprocess
            args = ["scp", "-i", str(lambda_lab.SSH_KEY_PATH),
                    "-o", "StrictHostKeyChecking=no", "-o", "ConnectTimeout=20"]
            if recursive:
                args.append("-r")
            args += [local, f"ubuntu@{ip}:{remote}"]
            subprocess.run(args, check=True)

    return _LambdaProvider()


def _parse_epoch(v) -> float | None:
    """Best-effort ISO / epoch parse to a float epoch, or None."""
    if v is None:
        return None
    if isinstance(v, (int, float)):
        return float(v)
    try:
        import datetime as _dt
        return _dt.datetime.fromisoformat(
            str(v).replace("Z", "+00:00")).timestamp()
    except Exception:
        return None


def _default_relay(*, arm: str | None = None):
    """Relay adapter around gpu_box/relay.py running as a supervised child.

    prepare(): proves the relay mechanism + a workspace process can run BEFORE
      launch (host is unknown, so we cannot truthfully claim 'active' yet). We
      import gpu_box.relay, verify object storage is reachable, and write the
      relay target file skeleton.
    bind(host): atomically writes the relay target file with the active IP and
      starts `python -m relay relay --host <ip> --arm ... --campaign fullweight2m`
      as a supervised subprocess, then confirms the process is alive.
    is_active(): the child process is running AND targeting the bound host.
    last_checkpoint(): newest mirrored checkpoint via relay.list_checkpoints().
    """
    import importlib
    import subprocess

    class _GpuBoxRelay:
        def __init__(self):
            self._relay = None
            self._proc = None
            self._host = None
            self._campaign = NAME
            self._arm = arm or REMOTE_ARM
            self._target_file = f"{ART}/gpu_relay_target_{NAME}.json"

        def _load(self):
            if self._relay is None:
                # gpu_box is a top-level dir; add to path lazily.
                gpu_box_dir = os.path.join(
                    os.path.dirname(os.path.dirname(__file__)), "gpu_box")
                if gpu_box_dir not in sys.path:
                    sys.path.insert(0, gpu_box_dir)
                self._relay = importlib.import_module("relay")
            return self._relay

        def prepare(self, run_plan: dict) -> dict:
            r = self._load()
            # Prove object storage is reachable (the relay's mirror target).
            from chess_trainer import object_store
            object_store.list_keys(prefix=f"{self._campaign}/")  # raises if broken
            # Prove pull_checkpoint / list_checkpoints are importable + callable.
            assert hasattr(r, "relay_once") and hasattr(r, "pull_checkpoint")
            assert hasattr(r, "list_checkpoints")
            return {"ready": True, "mechanism": "gpu_box/relay.py",
                    "campaign": self._campaign, "arm": self._arm}

        def bind(self, host: str, run_plan: dict) -> dict:
            if not host:
                raise RunAbort(f"[{NAME}] relay.bind requires an active host IP")
            self._host = host
            _write_json(self._target_file, {
                "host": host, "arm": self._arm, "campaign": self._campaign,
                "bound_at": _now_iso()})
            # Start a supervised relay child targeting the bound host.
            gpu_box_dir = os.path.join(
                os.path.dirname(os.path.dirname(__file__)), "gpu_box")
            self._proc = subprocess.Popen(
                [sys.executable, os.path.join(gpu_box_dir, "relay.py"), "relay",
                 "--host", host, "--arm", self._arm,
                 "--campaign", self._campaign, "--interval", "300"],
                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            time.sleep(1)
            if self._proc.poll() is not None:
                raise RunAbort(
                    f"[{NAME}] relay child exited immediately (rc="
                    f"{self._proc.returncode}); refusing to train without a "
                    "live relay.")
            return {"active": True, "host": host,
                    "key": f"{self._campaign}/{self._arm}"}

        def is_active(self) -> bool:
            return (self._proc is not None and self._proc.poll() is None
                    and self._host is not None)

        def last_checkpoint(self) -> dict | None:
            r = self._load()
            entries = r.list_checkpoints(self._campaign, self._arm)
            if not entries:
                return None
            newest = entries[-1]
            return {"step": r._step(newest["ckpt"]),
                    "saved_at_epoch": _parse_epoch(newest.get("mirrored_utc")),
                    "state_key": newest.get("key")}

        def pointer_entry(self, step: int) -> dict:
            r = self._load()
            key = f"{self._campaign}/{self._arm}/ckpt_step{step}"
            matches = [
                entry
                for entry in r.list_checkpoints(self._campaign, self._arm)
                if entry.get("key") == key
            ]
            if len(matches) != 1:
                raise SystemExit(
                    f"[{NAME}] upload: expected exactly one live pointer "
                    f"for {key}.")
            return matches[0]

        def verified_local_restore(self, entry: dict, dest: str) -> bool:
            return bool(self._load()._verified_local_restore(entry, dest))

        def last_activity(self) -> dict | None:
            progress = _read_json(os.path.join(
                ART, "gpu_relay", self._campaign, self._arm,
                ".relay_progress.json"))
            if not progress:
                return None
            return {
                "at_epoch": progress.get("updated_at_epoch"),
                "stage": progress.get("stage"),
                "checkpoint": progress.get("checkpoint"),
            }

        def pull_checkpoint(self, step: int, dest: str) -> None:
            self._load().pull_checkpoint(self._campaign, self._arm, step, dest)

        def stop(self) -> None:
            if self._proc is not None and self._proc.poll() is None:
                self._proc.terminate()

    return _GpuBoxRelay()


def _default_remote():
    """Remote status reader over the provider's SSH channel.

    status(host) reads ~/out/<NAME>/status.json plus DONE/FAILED markers on the
    box. A guest that has powered off simply yields no SSH output -> None, which
    the monitor treats as a stale heartbeat, NEVER as termination.
    """
    class _SshRemote:
        def __init__(self, provider):
            self._provider = provider

        def status(self, host: str) -> dict | None:
            if not host:
                return None
            rc, out = self._provider.ssh(
                host,
                f"cat {REMOTE_OUT}/status.json 2>/dev/null; "
                f"echo '---'; ls {REMOTE_OUT}/TRAINING_DONE 2>/dev/null; "
                f"echo '---'; ls {REMOTE_OUT}/FAILED 2>/dev/null")
            if rc != 0 and "---" not in out:
                return None
            parts = out.split("---")
            st = {}
            try:
                st = json.loads(parts[0]) if parts[0].strip() else {}
            except json.JSONDecodeError:
                st = {}
            done_marker = bool(len(parts) > 1 and parts[1].strip())
            failed = bool(len(parts) > 2 and parts[2].strip())
            if not st and not done_marker and not failed:
                return None
            final_step = bool(
                st.get("step") is not None
                and st.get("total_steps") is not None
                and st["step"] >= st["total_steps"])
            return {
                "step": st.get("step"),
                "total_steps": st.get("total_steps"),
                "done": done_marker and final_step,
                "failed": failed,
                "degraded": False,
                "at_epoch": _parse_epoch(st.get("updated")),
                "phase": st.get("phase"),
                "export_started_at_epoch": _parse_epoch(
                    st.get("export_started")),
                "loss": st.get("loss"),
                "loss_ema": st.get("loss_ema"),
            }

    return _SshRemote


def _revalidate_sealed_plan(*, now_fn=time.time) -> tuple[dict, dict, dict, dict, str]:
    """Re-check EVERY launch-blocking condition against the sealed plan.

    Returns (plan, corpus_report, smoke_evidence, snapshot, prereg_sha).
    Raises SystemExit on any mismatch. Does NOT consume the arm.
    """
    plan = _read_json(RUN_PLAN_PATH)
    if not plan:
        raise SystemExit(
            f"[{NAME}] RUN-BLOCKED: no sealed run plan ({RUN_PLAN_PATH}). "
            "Run 'preflight' first.")

    # Recompute the plan hash from its content and compare.
    recorded_sha = plan.get("plan_sha256")
    recomputed = _plan_content_sha(plan)
    if recorded_sha != recomputed:
        raise SystemExit(
            f"[{NAME}] RUN-BLOCKED: sealed plan hash mismatch "
            f"(recorded {str(recorded_sha)[:12]}.., recomputed {recomputed[:12]}..). "
            "The plan was tampered with after preflight.")

    campaign = _read_json(CAMPAIGN_PATH) or {}
    if campaign.get("run_plan_sha256") != recorded_sha:
        raise SystemExit(
            f"[{NAME}] RUN-BLOCKED: campaign run_plan_sha256 does not match the "
            "sealed plan. Re-run preflight.")

    # Re-run approval / smoke / prereg / TTL against current state.
    prereg_sha = _prereg_gate()
    if prereg_sha != plan.get("prereg_sha256"):
        raise SystemExit(
            f"[{NAME}] RUN-BLOCKED: prereg sha changed since the plan was sealed.")
    approval = _approval_gate()
    if approval.get("prereg_sha256") != prereg_sha:
        raise SystemExit(
            f"[{NAME}] RUN-BLOCKED: approval receipt no longer binds the "
            f"sealed preregistration.")
    if approval.get("approved_at") != plan.get("approved_at"):
        raise SystemExit(
            f"[{NAME}] RUN-BLOCKED: approval receipt changed since the plan "
            "was sealed.")
    smoke_evidence = _smoke_gate()
    smoke_digest = hashlib.sha256(
        json.dumps(smoke_evidence, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()
    if smoke_digest != plan.get("smoke_evidence_digest"):
        raise SystemExit(
            f"[{NAME}] RUN-BLOCKED: smoke evidence changed since the plan "
            "was sealed.")
    _lambda_ttl_gate()

    # Corpus mirror + hash.
    corpus_report = _read_json(REPORT_PATH)
    if not corpus_report:
        raise SystemExit(f"[{NAME}] RUN-BLOCKED: corpus report missing.")
    if corpus_report.get("corpus_sha256") != plan.get("corpus_sha256"):
        raise SystemExit(
            f"[{NAME}] RUN-BLOCKED: corpus sha changed since the plan was sealed.")
    if os.path.exists(CORPUS_PATH):
        live_sha = _sha256_file(CORPUS_PATH)
        if live_sha != plan.get("corpus_sha256"):
            raise SystemExit(
                f"[{NAME}] RUN-BLOCKED: local corpus file hash "
                f"{live_sha[:12]}.. != sealed {str(plan.get('corpus_sha256'))[:12]}..")
    verify_mirrored_corpus(corpus_report)

    # Serving default snapshot unchanged.
    snapshot = campaign.get("serving_default_snapshot") or {}
    if not snapshot:
        raise SystemExit(f"[{NAME}] RUN-BLOCKED: no serving default snapshot.")
    verify_default_unchanged(snapshot)
    if snapshot.get("default_id") != plan.get("serving_default_at_preflight"):
        raise SystemExit(
            f"[{NAME}] RUN-BLOCKED: serving default changed since preflight "
            f"(snapshot {snapshot.get('default_id')!r} != "
            f"plan {plan.get('serving_default_at_preflight')!r}).")

    return plan, corpus_report, smoke_evidence, snapshot, prereg_sha


def _revalidate_inventory(provider, plan: dict, region: str) -> int:
    """Confirm current Lambda price/capacity match the sealed budget.

    Returns the live price_cents_per_hour. Raises if capacity is gone or the
    price rose enough to break the sealed worst-case budget.
    """
    inv = provider.inventory()
    itype = plan["instance_type"]
    if itype not in inv:
        raise SystemExit(
            f"[{NAME}] RUN-BLOCKED: instance type {itype!r} not in inventory.")
    entry = inv[itype]
    regions = entry.get("regions") or []
    if region not in regions:
        raise SystemExit(
            f"[{NAME}] RUN-BLOCKED: no capacity for {itype!r} in {region!r}. "
            f"Regions with capacity: {regions or 'NONE'}.")
    live_cents = entry.get("price_cents_per_hour")
    if not live_cents or live_cents <= 0:
        raise SystemExit(
            f"[{NAME}] RUN-BLOCKED: inventory returned no price for {itype!r}.")
    live_usd_per_hour = live_cents / 100.0
    # Re-prove worst-case budget at the LIVE price, INCLUDING every interruption
    # reconciled after the sealed plan. A stale plan-level prior-spend field must
    # never authorize a later replacement box.
    campaign_spend = float(
        (_read_json(CAMPAIGN_PATH) or {}).get("billed_external_usd", 0.0) or 0.0)
    prior_external_usd = max(
        float(plan.get("prior_external_usd", 0.0) or 0.0),
        campaign_spend,
    )
    steps_per_hour = float(plan["smoke_steps_per_hour"])
    # A continuation may use a separately recorded, conservative production
    # rate only after an interruption. This does not alter the sealed model,
    # corpus, optimizer, row cap, cash stop, or hard cap; it replaces the
    # intentionally pessimistic smoke rate for the already-started arm with
    # measured long-arm throughput. The authorization is bound to this exact
    # sealed plan and exact reconciled spend.
    resume_auth_path = f"{ART}/{NAME}_resume_authorization.json"
    resume_auth = _read_json(resume_auth_path)
    if resume_auth:
        if resume_auth.get("campaign") != NAME:
            raise SystemExit(
                f"[{NAME}] RUN-BLOCKED: resume budget authorization has the "
                "wrong campaign.")
        if resume_auth.get("parent_run_plan_sha256") != plan.get("plan_sha256"):
            raise SystemExit(
                f"[{NAME}] RUN-BLOCKED: resume budget authorization is not "
                "bound to the sealed run plan.")
        if float(resume_auth.get("hard_cap_usd", -1)) != HARD_CAP:
            raise SystemExit(
                f"[{NAME}] RUN-BLOCKED: resume authorization changes the "
                "hard cap.")
        if float(resume_auth.get("cash_stop_usd", -1)) != STOP_THRESH:
            raise SystemExit(
                f"[{NAME}] RUN-BLOCKED: resume authorization changes the "
                "cash stop.")
        spend_basis = float(resume_auth.get("campaign_spend_basis_usd", -1))
        if not math.isclose(spend_basis, campaign_spend, rel_tol=0,
                            abs_tol=0.0001):
            raise SystemExit(
                f"[{NAME}] RUN-BLOCKED: resume spend basis "
                f"${spend_basis:.4f} != reconciled campaign spend "
                f"${campaign_spend:.4f}.")
        planning_rows_per_hour = float(
            resume_auth.get("planning_rows_per_hour", 0))
        observed_rows_per_hour = float(
            resume_auth.get("observed_rows_per_hour", 0))
        if (not math.isfinite(planning_rows_per_hour)
                or planning_rows_per_hour <= 0
                or not math.isfinite(observed_rows_per_hour)
                or planning_rows_per_hour > observed_rows_per_hour):
            raise SystemExit(
                f"[{NAME}] RUN-BLOCKED: invalid conservative resume rate.")
        steps_per_hour = planning_rows_per_hour / BATCH
        print(f"[{NAME}] resume budget authorization: "
              f"{planning_rows_per_hour:,.0f} rows/hour planning rate "
              f"(observed {observed_rows_per_hour:,.0f})")
    preflight_budget_check(
        instance_usd_per_hour=live_usd_per_hour,
        estimated_train_hours=TOTAL_STEPS / steps_per_hour,
        smoke_steps_per_hour=steps_per_hour,
        prior_external_usd=prior_external_usd,
        final_export_seconds=float(plan.get("final_export_seconds", 0.0) or 0.0),
    )
    return int(live_cents)


def phase_wait_run(args: argparse.Namespace) -> int:
    """Wait read-only for exact live capacity, then invoke normal `run` once.

    This phase never consumes the paid arm itself.  Capacity races are the only
    failure it retries; every other run/preflight failure propagates and is
    consumed by the lane supervisor rather than becoming a dangerous retry
    loop.
    """
    provider = getattr(args, "_provider", None) or _default_provider()
    sleep_fn = getattr(args, "_sleep_fn", None) or time.sleep
    interval = int(getattr(args, "capacity_poll_interval", None) or 300)
    region = getattr(args, "region", None) or os.environ.get("FW2M_REGION", "")
    if not region:
        raise SystemExit(f"[{NAME}] WAIT-BLOCKED: --region is required.")
    plan = _read_json(RUN_PLAN_PATH)
    if not plan:
        raise SystemExit(
            f"[{NAME}] WAIT-BLOCKED: sealed run plan missing.")
    itype = plan["instance_type"]
    while True:
        # Once phase_run has consumed the paid launch arm, a workflow reboot
        # must still re-enter phase_run so its existing-instance branch can
        # rebind the relay and resume monitoring. Checking the consumed arm
        # first would abandon a live, billing instance.
        campaign = _read_json(CAMPAIGN_PATH) or {}
        existing = campaign.get("launched_instance")
        if existing and existing.get("instance_id"):
            print(f"[{NAME}] recorded instance {existing['instance_id']!r}; "
                  "invoking reboot-safe run recovery.", flush=True)
            return phase_run(args)
        if not os.path.exists(ARM_FILE):
            print(f"[{NAME}] capacity wait aborted: paid arm removed.")
            return 4
        inv = provider.inventory()
        regions = (inv.get(itype) or {}).get("regions") or []
        if region not in regions:
            print(f"[{NAME}] waiting for {itype} capacity in {region}; "
                  f"live regions={regions or 'NONE'}", flush=True)
            sleep_fn(interval)
            continue
        print(f"[{NAME}] capacity available in {region}; invoking the normal "
              "arm-guarded run controller.", flush=True)
        try:
            return phase_run(args)
        except SystemExit as exc:
            # Capacity can disappear between the read-only inventory poll and
            # phase_run's authoritative revalidation. Retry only that race.
            if "no capacity for" not in str(exc):
                raise
            print(f"[{NAME}] capacity vanished before launch; continuing "
                  "read-only wait.", flush=True)
            sleep_fn(interval)


# Remote box layout (paths on the rented Lambda box, ubuntu home).
REMOTE_HOME = "/home/ubuntu"
REMOTE_ARM = "one_arm_full_param"           # matches plan["arm"] / relay arm dir
EXPORT_RECOVERY_ARM = "one_arm_full_param_export"
REMOTE_OUT = f"~/out/{REMOTE_ARM}"           # relay probes ~/out/<arm>
REMOTE_DATA = f"~/data/{NAME}_corpus.jsonl"  # corpus on box
REMOTE_CODE = "~/gpu_box"                    # train_fp.py + relay.py copied here
REMOTE_RESUME_DIR = f"~/out/{NAME}/restored" # a pulled checkpoint restored on box


def _valid_micro_batch(gpu_count: int, global_batch: int = BATCH) -> int:
    """Largest micro-batch such that global_batch % (gpu_count*micro) == 0.

    train_fp asserts accum = global_batch // (world*micro) is exact, so we must
    pick a micro-batch that divides global_batch/gpu_count. Prefer 8, then the
    largest valid divisor <= 8.
    """
    if gpu_count < 1:
        raise ValueError("gpu_count must be >= 1")
    if global_batch % gpu_count != 0:
        raise ValueError(
            f"global_batch {global_batch} not divisible by gpu_count {gpu_count}; "
            "pick a GPU count that divides 128 (1,2,4,8,16,...).")
    per_gpu = global_batch // gpu_count
    for micro in (8, 4, 2, 1):
        if micro <= per_gpu and per_gpu % micro == 0:
            return micro
    return 1


def build_trainer_command(plan: dict, corpus_report: dict, *, gpu_count: int,
                          resume_from: str = "") -> dict:
    """The EXACT gpu_box/train_fp.py invocation for the box.

    Real CLI (see gpu_box/train_fp.py main()):
      torchrun --nproc_per_node=N train_fp.py \
        --data <corpus> --expect-sha <sha> \
        --init <model> --init-revision <rev> \
        --out <outdir> \
        --lr 2e-5 --global-batch 128 --micro-batch <valid> --max-len 2048 \
        --save-every 250 --max-steps 15625 --lora-rank 0 \
        --export-final-hf \
        [--resume-from <dir>]

    max-steps caps the run at 15,625 optimizer steps = 2,000,000 rows / 128.
    resume_from, when set, is a checkpoint dir already restored on the box.
    """
    if gpu_count < 1:
        raise ValueError("gpu_count must be >= 1")
    micro = _valid_micro_batch(gpu_count, BATCH)
    train_py = f"{REMOTE_CODE}/train_fp.py"
    argv = [
        "torchrun", f"--nproc_per_node={gpu_count}", train_py,
        "--data", REMOTE_DATA,
        "--expect-sha", plan["corpus_sha256"],
        "--init", plan["base_model"],
        "--init-revision", plan.get("base_revision") or "",
        "--out", REMOTE_OUT,
        "--lr", repr(LR),
        "--global-batch", str(BATCH),
        "--micro-batch", str(micro),
        "--max-len", str(MAX_SEQ),
        "--save-every", str(CKPT_STEPS),      # 250-step saves
        "--keep-checkpoints", "12",           # guest-disk retention only
        "--max-steps", str(TOTAL_STEPS),      # HARD CAP: never > 2M rows
        "--lora-rank", "0",                   # full-parameter, no LoRA
        "--export-final-hf",                   # BF16 HF files inside final ckpt
    ]
    if resume_from:
        argv += ["--resume-from", resume_from]
    return {
        "argv": argv,
        "gpu_count": gpu_count,
        "micro_batch": micro,
        "global_batch": BATCH,
        "accum": BATCH // (gpu_count * micro),
        "out_dir": REMOTE_OUT,
        "status_path": f"{REMOTE_OUT}/status.json",
        "data_path": REMOTE_DATA,
        "resume_from": resume_from,
        "max_steps": TOTAL_STEPS,
        "max_rows": TOTAL,
        # A convenient single-line shell command for SSH / systemd ExecStart.
        "shell": " ".join(_shq(a) for a in argv),
    }


def _shq(s: str) -> str:
    """Minimal shell quoting for building a remote command line."""
    if s == "" or any(c in s for c in " \t\n'\"\\$`"):
        return "'" + s.replace("'", "'\\''") + "'"
    return s


def compute_run_projection(
    *,
    price_cents_per_hour: int,
    provider_start_epoch: float,
    now_epoch: float,
    billed_external_usd: float = 0.0,
    seconds_to_safe_checkpoint: float = 0.0,
) -> dict:
    """Non-overlapping accrued+committed+reserve projection from provider clock.

    accrued_unbilled  = price * (now - start) [not yet invoiced]
    committed_interval = price * seconds_to_safe_checkpoint (minimum burn to a
                         safe terminate point)
    plus the fixed upload/eval reserve and contingency.

    All derived from the provider's own start time and current time — never a
    guest clock.
    """
    if now_epoch < provider_start_epoch:
        raise ValueError("now_epoch precedes provider_start_epoch")
    price_per_sec = price_cents_per_hour / 100.0 / 3600.0
    elapsed_secs = max(0.0, now_epoch - provider_start_epoch)
    accrued = price_per_sec * elapsed_secs
    committed = price_per_sec * max(0.0, seconds_to_safe_checkpoint)
    return compute_budget_projection(
        spent_external_usd=billed_external_usd,
        accrued_unbilled_usd=round(accrued, 4),
        committed_interval_usd=round(committed, 4),
    )


def _reconcile_terminated_instance(
    instance_id: str,
    *,
    absence_epoch: float,
    reason: str,
    durable_resume_step: int | None = None,
) -> dict | None:
    """Add one provider-confirmed instance burn to campaign spend, once.

    The campaign's billed_external_usd is the spend basis for every replacement
    launch.  A terminated instance therefore has to be reconciled before a
    later box can pass inventory/budget revalidation.  Instance id makes this
    idempotent across reboot recovery and repeated provider-absence checks.
    """
    campaign = _read_json(CAMPAIGN_PATH) or {}
    interruptions = list(campaign.get("interruptions") or [])
    for item in interruptions:
        if item.get("instance_id") == instance_id:
            return item

    launched = campaign.get("launched_instance") or {}
    if launched.get("instance_id") != instance_id:
        return None
    try:
        start_epoch = float(launched["provider_start_epoch"])
        price_cents = int(launched["price_cents"])
    except (KeyError, TypeError, ValueError):
        return None
    if price_cents <= 0 or absence_epoch < start_epoch:
        return None

    billed_hours = (float(absence_epoch) - start_epoch) / 3600.0
    billed_usd = billed_hours * price_cents / 100.0
    confirmed_at = time.strftime(
        "%Y-%m-%dT%H:%M:%SZ", time.gmtime(absence_epoch))
    interruption = {
        "instance_id": instance_id,
        "reason": reason,
        "provider_start_epoch": start_epoch,
        "provider_absence_confirmed_at": confirmed_at,
        "billed_hours_conservative": round(billed_hours, 10),
        "billed_usd_conservative": round(billed_usd, 4),
    }
    if durable_resume_step is not None:
        interruption["durable_resume_step"] = int(durable_resume_step)
    interruptions.append(interruption)

    prior = float(campaign.get("billed_external_usd", 0.0) or 0.0)
    _update_campaign(
        billed_external_usd=round(prior + billed_usd, 4),
        interruptions=interruptions,
    )
    return interruption


def _write_termination_evidence(
    provider, instance_id: str, *, reason: str, now_fn=time.time,
    poll_fn=None, max_polls: int = 60, sleep_fn=time.sleep,
) -> dict:
    """Terminate via provider API and poll until the id is absent from listing.

    A guest OS shutdown is NEVER treated as termination — only provider listing
    absence after an accepted terminate POST counts. Writes exact evidence.
    """
    provider.terminate(instance_id)
    absent = False
    for _ in range(max_polls):
        if provider.listing_absent(instance_id):
            absent = True
            break
        sleep_fn(1)
    confirmed_epoch = float(now_fn())
    checked_at = time.strftime(
        "%Y-%m-%dT%H:%M:%SZ", time.gmtime(confirmed_epoch))
    evidence = {
        "instance_id": instance_id,
        "terminated_at": checked_at,
        "confirmed_by": "lambda_api_listing_absent" if absent else "TERMINATE_UNCONFIRMED",
        "listing_checked_at": checked_at,
        "reason": reason,
    }
    term_path = f"{ART}/{NAME}_termination.json"
    _write_json(term_path, evidence)
    _update_campaign(termination_evidence=evidence)
    if not absent:
        raise RunAbort(
            f"[{NAME}] TERMINATE UNCONFIRMED: instance {instance_id!r} still "
            f"present after {max_polls} polls. It is STILL BILLING. "
            f"Evidence written to {term_path}; manual termination required.")
    _reconcile_terminated_instance(
        instance_id,
        absence_epoch=confirmed_epoch,
        reason=reason,
    )
    print(f"[{NAME}] termination confirmed: {instance_id!r} absent from listing")
    return evidence


def _poll_active_ip(provider, instance_id, *, now_fn, sleep_fn,
                    timeout_s: float, interval_s: float = 20.0) -> str:
    """Poll provider.status until the instance is active with an IP, or timeout.

    Returns the IP. On timeout the instance is STILL BILLING, so the caller
    must provider-terminate + confirm absence. Raises RunAbort on timeout.
    """
    deadline = now_fn() + timeout_s
    while now_fn() < deadline:
        st = provider.status(instance_id)
        if not st.get("present"):
            raise RunAbort(
                f"[{NAME}] instance {instance_id!r} vanished from listing while "
                "waiting for active IP.")
        if st.get("status") == "active" and st.get("ip"):
            return st["ip"]
        sleep_fn(interval_s)
    raise RunAbort(
        f"[{NAME}] instance {instance_id!r} not active with an IP within "
        f"{timeout_s:.0f}s. It is STILL BILLING.")


def _bootstrap_box(provider, relay, plan, corpus_report, *, host, gpu_count,
                   resume_from="") -> dict:
    """Copy code + corpus, optionally restore a checkpoint, and start the trainer.

    Returns the trainer_cmd dict actually used. Raises RunAbort on any failure
    so the caller can provider-terminate. Steps:
      1. mkdir remote dirs.
      2. SCP gpu_box code (train_fp.py, relay.py, deps) and the corpus.
      3. Install exact user-space pins and match the paid-smoke runtime.
      4. Verify the corpus SHA on the box (fail closed on mismatch).
      5. If resume_from is set, it is a checkpoint dir already restored on box.
      6. Launch the trainer as a durable systemd-style nohup child; write a
         FAILED marker if torchrun exits non-zero so the monitor can see it.
    """
    repo = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    gpu_box_local = os.path.join(repo, "gpu_box")

    rc, out = provider.ssh(
        host, f"mkdir -p {REMOTE_OUT} ~/data {REMOTE_CODE}")
    if rc != 0:
        raise RunAbort(f"[{NAME}] bootstrap mkdir failed: {out[:300]}")

    # 2. Copy code + corpus.
    provider.scp(host, gpu_box_local, "~/", recursive=True)
    provider.scp(host, CORPUS_PATH, REMOTE_DATA)

    # 3. Install exact pins and require the same runtime proven by paid smoke.
    rc, out = provider.ssh(host, f"bash {REMOTE_CODE}/bootstrap.sh")
    if rc != 0 or "bootstrap OK" not in out:
        raise RunAbort(
            f"[{NAME}] pinned bootstrap failed on box: rc={rc} {out[-500:]}")
    fp_cmd = (
        f"cd {REMOTE_CODE} && python3 -c "
        "\"import json,train_fp; "
        "print(json.dumps(train_fp.runtime_fingerprint(),sort_keys=True))\"")
    rc, out = provider.ssh(host, fp_cmd)
    try:
        live_fp = json.loads((out or "").strip().splitlines()[-1])
    except (IndexError, json.JSONDecodeError):
        live_fp = None
    expected_fp = plan.get("runtime_fingerprint")
    if rc != 0 or not isinstance(live_fp, dict) or live_fp != expected_fp:
        raise RunAbort(
            f"[{NAME}] runtime fingerprint differs from paid smoke: "
            f"live={live_fp!r}, expected={expected_fp!r}")

    # 4. Verify corpus SHA on the box.
    rc, out = provider.ssh(
        host, f"sha256sum {REMOTE_DATA} | cut -d' ' -f1")
    box_sha = (out or "").strip().split()[0] if out.strip() else ""
    if box_sha != plan["corpus_sha256"]:
        raise RunAbort(
            f"[{NAME}] corpus SHA on box {box_sha[:12]}.. != sealed "
            f"{plan['corpus_sha256'][:12]}..; refusing to train.")

    # 5. Build the exact trainer command (resume_from already restored on box).
    trainer_cmd = build_trainer_command(
        plan, corpus_report, gpu_count=gpu_count, resume_from=resume_from)

    # 6. Launch trainer as a durable child; FAILED marker on non-zero exit.
    launch_sh = (
        f"cd {REMOTE_CODE} && rm -f {REMOTE_OUT}/FAILED && "
        f"nohup setsid -f bash -c '{trainer_cmd['shell']}; "
        f"code=$?; if [ $code -ne 0 ]; then echo $code > {REMOTE_OUT}/FAILED; fi' "
        f"</dev/null > {REMOTE_OUT}/train.log 2>&1 & "
        f"pid=$!; disown; echo STARTED $pid; exit 0")
    rc, out = provider.ssh(host, launch_sh)
    if rc != 0 or "STARTED" not in out:
        raise RunAbort(
            f"[{NAME}] trainer start failed on box: rc={rc} {out[:300]}")
    print(f"[{NAME}] trainer started on {host}: {out.strip()}")
    return trainer_cmd


def _select_resume_and_restore(relay, provider, *, host) -> str:
    """If a mirrored fullweight2m checkpoint exists, restore it for --resume-from.

    Restore is atomic: relay.pull_checkpoint downloads + sha-validates + atomic-
    renames into a workspace dir, then we SCP it to the box. Returns the remote
    resume dir, or "" if there is no checkpoint to resume from (fresh start).
    """
    last = relay.last_checkpoint() if relay is not None else None
    if not last or last.get("step") in (None, 0):
        return ""
    step = int(last["step"])
    ws_dir = f"{ART}/gpu_relay/{NAME}/{REMOTE_ARM}/restore_step{step}"
    # Atomic restore into the workspace (pull_checkpoint handles temp+rename).
    if hasattr(relay, "pull_checkpoint"):
        relay.pull_checkpoint(step, ws_dir)
    else:
        return ""
    # SCP the restored checkpoint dir to the box and pass it as --resume-from.
    remote_dir = f"{REMOTE_RESUME_DIR}_step{step}"
    provider.ssh(host, f"rm -rf {remote_dir} && mkdir -p "
                       f"{os.path.dirname(remote_dir)}")
    provider.scp(host, ws_dir, remote_dir, recursive=True)
    # The object-store checkpoint remains the durable source of truth and the
    # GPU box now has its verified restore copy. Keeping another ~92 GB local
    # cache leaves too little headroom for the relay's next checkpoint pull.
    # Remove both the atomic pull destination and its verification receipt only
    # after SCP succeeds; a failed SCP deliberately leaves them for retry.
    shutil.rmtree(ws_dir)
    Path(f"{ws_dir}.verified.json").unlink(missing_ok=True)
    print(f"[{NAME}] restored checkpoint step {step} -> {remote_dir} "
          "(exact resume); removed redundant workspace restore cache")
    return remote_dir


def phase_run(args: argparse.Namespace) -> int:
    """Arm-guarded, exactly-once launch + real bootstrap + monitor loop.

    Reboot-safe: if the campaign already has a launched_instance, this does NOT
    relaunch. It queries the provider and resumes monitoring (rebinding relay +
    remote), or, if the instance is gone, records provider absence and either
    restores the latest relayed checkpoint onto a freshly ARMED box or fails
    closed awaiting a new arm.

    Fresh-launch order (fail-closed at each step; arm consumed only after
    revalidation):
      1. Acquire run lease.
      2. Revalidate the sealed plan hash + gates + snapshot.
      3. Revalidate live Lambda inventory price/capacity + budget.
      4. Prove the relay MECHANISM ready pre-launch (host unknown yet).
      5. Consume the arm ATOMICALLY (rename).
      6. Launch (exactly-once POST); persist instance id IMMEDIATELY.
      7. Poll to active IP (timeout -> terminate+confirm).
      8. Bind relay to the IP and confirm active BEFORE trainer start.
      9. Restore latest checkpoint (if any) and bootstrap+start the trainer.
     10. Enter the monitor loop.

    --dry-run performs steps 1-3 and emits the real trainer command WITHOUT
    consuming the arm or launching anything.
    """
    print(f"[{NAME}] === RUN PHASE ===")

    provider = getattr(args, "_provider", None)
    relay = getattr(args, "_relay", None)
    remote = getattr(args, "_remote", None)
    now_fn = getattr(args, "_now_fn", None) or time.time
    sleep_fn = getattr(args, "_sleep_fn", None) or time.sleep
    dry_run = bool(getattr(args, "dry_run", False))
    gpu_count = int(getattr(args, "gpu_count", None) or 8)
    region = getattr(args, "region", None) or os.environ.get("FW2M_REGION", "")
    poll_interval = int(getattr(args, "poll_interval", None) or 60)
    # Production max_polls exhaustion TERMINATES. Tests may set an explicit
    # escape via _test_max_polls_no_terminate to inspect loop state.
    max_polls = int(getattr(args, "max_polls", None) or 0)
    test_escape = bool(getattr(args, "_test_max_polls_no_terminate", False))
    ip_timeout = float(getattr(args, "ip_timeout_s", None) or 900.0)

    # A regional dry-run promises live inventory/budget revalidation. Construct
    # the provider for GET-only inventory work, while still never launching.
    if provider is None and (not dry_run or bool(region)):
        provider = _default_provider()
    if not dry_run and relay is None:
        relay = _default_relay()
    if not dry_run and remote is None:
        remote = _default_remote()(provider)

    # 1. Run lease
    _acquire_run_lease()

    # ── Reboot-safe resume: an instance already recorded ────────────────────
    campaign = _read_json(CAMPAIGN_PATH) or {}
    existing = campaign.get("launched_instance")
    if existing and existing.get("instance_id") and not dry_run:
        return _resume_existing(
            provider, relay, remote, existing, now_fn=now_fn,
            sleep_fn=sleep_fn, poll_interval=poll_interval,
            max_polls=max_polls, test_escape=test_escape,
            ip_timeout=ip_timeout)

    # 2. Revalidate sealed plan
    plan, corpus_report, smoke_evidence, snapshot, prereg_sha = \
        _revalidate_sealed_plan(now_fn=now_fn)

    # 3. Revalidate inventory (only when a provider is available)
    live_price_cents = plan.get("instance_price_cents")
    if provider is not None and region:
        live_price_cents = _revalidate_inventory(provider, plan, region)
    elif not dry_run:
        raise SystemExit(
            f"[{NAME}] RUN-BLOCKED: --region required for a live run.")

    trainer_cmd = build_trainer_command(
        plan, corpus_report, gpu_count=gpu_count)

    if dry_run:
        print(f"\n[{NAME}] === DRY RUN (no arm consumed, nothing launched) ===")
        print(f"  Plan SHA:   {plan['plan_sha256'][:16]}..")
        print(f"  Instance:   {plan['instance_type']} x{gpu_count} GPU")
        print(f"  Live price: "
              f"{f'${live_price_cents/100:.2f}/hr' if live_price_cents else 'N/A'}")
        print(f"  Corpus SHA: {plan['corpus_sha256'][:16]}..")
        print(f"  Prior spend: ${plan.get('prior_external_usd', 0.0):.2f}")
        print(f"  Max steps:  {trainer_cmd['max_steps']:,} "
              f"(rows cap {trainer_cmd['max_rows']:,})")
        print(f"  micro-batch {trainer_cmd['micro_batch']} "
              f"(accum {trainer_cmd['accum']})")
        print(f"  Trainer:    {trainer_cmd['shell']}")
        _update_campaign(dry_run_at=_now_iso(), dry_run_plan_sha=plan["plan_sha256"])
        return 0

    if relay is None:
        raise SystemExit(
            f"[{NAME}] RUN-BLOCKED: no relay configured. A confirmed relay is "
            "mandatory before training so a TTL/crash cannot lose the run.")

    # 4. Prove the relay MECHANISM is ready pre-launch. The host is unknown
    #    before launch, so we CANNOT truthfully claim the relay is active yet;
    #    we only prove it can run and will bind after the IP exists.
    prep = relay.prepare(plan)
    if not prep.get("ready"):
        raise RunAbort(
            f"[{NAME}] RUN-ABORT: relay mechanism not ready pre-launch. "
            "Refusing to launch a paid box without a working relay.")
    print(f"[{NAME}] relay mechanism ready pre-launch: {prep.get('mechanism')}")

    # 5. Consume the arm ATOMICALLY, only now that everything revalidated.
    if not os.path.exists(ARM_FILE):
        raise SystemExit(
            f"[{NAME}] RUN-BLOCKED: arm file missing ({ARM_FILE}). "
            f"Create it to authorize the launch:\n  touch {ARM_FILE}")
    consumed_marker = f"{ART}/.arm-{NAME}.consumed"
    os.replace(ARM_FILE, consumed_marker)   # atomic rename = single consumer
    _update_campaign(state="arm_consumed", arm_consumed_at=_now_iso(),
                     arm_plan_sha=plan["plan_sha256"])
    print(f"[{NAME}] arm consumed atomically (plan {plan['plan_sha256'][:12]}..)")

    # 6. Launch (exactly-once). Persist identity IMMEDIATELY, before boot.
    launch = provider.launch(plan, region, gpu_count)
    started_epoch = launch.get("provider_start_epoch") or now_fn()
    launched = {
        "instance_id": launch["instance_id"],
        "ip": launch.get("ip"),
        "type": launch.get("type", plan["instance_type"]),
        "price_cents": launch.get("price_cents", live_price_cents),
        "deadline_epoch": launch.get("deadline_epoch"),
        "provider_start_epoch": started_epoch,
        "plan_sha": plan["plan_sha256"],
        "launched_at": _now_iso(),
        "gpu_count": gpu_count,
    }
    _update_campaign(state="launched", launched_instance=launched)
    print(f"[{NAME}] launched instance {launched['instance_id']!r} "
          f"(exactly-once; recorded before bootstrap)")

    instance_id = launched["instance_id"]

    # From here, any failure MUST provider-terminate + confirm absence.
    try:
        # 7. Poll to active IP.
        ip = _poll_active_ip(provider, instance_id, now_fn=now_fn,
                             sleep_fn=sleep_fn, timeout_s=ip_timeout)
        launched["ip"] = ip
        # Prefer the provider's own start time once the box is active.
        pstart = provider.status(instance_id).get("started_at_epoch")
        if pstart:
            launched["provider_start_epoch"] = pstart
        _update_campaign(launched_instance=launched)
        print(f"[{NAME}] instance active at {ip}")

        # 8. Bind relay to the IP and confirm active BEFORE trainer start.
        bind = relay.bind(ip, plan)
        if not bind.get("active") or not relay.is_active():
            raise RunAbort(
                f"[{NAME}] RUN-ABORT: relay did not confirm active after "
                "binding to the box IP. Refusing to train.")
        print(f"[{NAME}] relay bound + active: {bind.get('key')} @ {ip}")

        # 9. Restore latest checkpoint (if any) + bootstrap + start trainer.
        resume_from = _select_resume_and_restore(relay, provider, host=ip)
        _bootstrap_box(provider, relay, plan, corpus_report, host=ip,
                       gpu_count=gpu_count, resume_from=resume_from)
        # Provider billing starts before the potentially long corpus/checkpoint
        # SCP + bootstrap. Heartbeat freshness must start when the trainer does,
        # while budget projection must continue to use provider_start_epoch.
        trainer_started_epoch = now_fn()
        launched["trainer_started_epoch"] = trainer_started_epoch
        _update_campaign(state="training", training_started_at=_now_iso(),
                          resume_from=resume_from or None,
                          launched_instance=launched)
    except (RunAbort, SystemExit) as exc:
        print(f"[{NAME}] bootstrap/start FAILED: {exc}")
        _write_termination_evidence(
            provider, instance_id, reason="bootstrap_failure",
            now_fn=now_fn, sleep_fn=sleep_fn)
        _update_campaign(state="terminated", stop_reason="bootstrap_failure")
        if relay is not None:
            try:
                relay.stop()
            except Exception:
                pass
        raise

    # 10. Monitor loop
    return _monitor_loop(
        provider=provider, relay=relay, remote=remote,
        launched=launched, now_fn=now_fn, sleep_fn=sleep_fn,
        poll_interval=poll_interval, max_polls=max_polls,
        test_escape=test_escape)


def _resume_existing(provider, relay, remote, existing, *, now_fn, sleep_fn,
                     poll_interval, max_polls, test_escape,
                     ip_timeout: float = 900.0) -> int:
    """Reboot recovery: an instance was already launched by a prior process.

    Never relaunch, never block. Query the provider:
      - present  -> rebind relay/remote to the recorded IP and resume monitoring.
      - absent   -> record provider absence; restore the latest relayed
                    checkpoint onto a NEWLY ARMED fresh box, else fail closed.
    """
    instance_id = existing["instance_id"]
    print(f"[{NAME}] reboot-resume: instance {instance_id!r} already recorded; "
          "NOT relaunching.")
    st = provider.status(instance_id)
    if st.get("present"):
        ip = st.get("ip") or existing.get("ip")
        print(f"[{NAME}] instance still present (status={st.get('status')}, "
              f"ip={ip}); resuming monitoring.")
        # A workspace reboot can land after the exactly-once launch record but
        # before checkpoint restore/bootstrap finishes.  In that state there is
        # no trainer_started_epoch, so entering the normal monitor would compare
        # the previous box's stale run document against provider_start_epoch and
        # kill a healthy replacement during its restore.  Resume the incomplete
        # bootstrap first; only a persisted trainer start may enter monitoring.
        if existing.get("trainer_started_epoch") is None:
            try:
                if st.get("status") != "active" or not ip:
                    ip = _poll_active_ip(
                        provider, instance_id, now_fn=now_fn,
                        sleep_fn=sleep_fn, timeout_s=ip_timeout)
                existing["ip"] = ip
                pstart = provider.status(instance_id).get("started_at_epoch")
                if pstart:
                    existing["provider_start_epoch"] = pstart
                _update_campaign(state="launched", launched_instance=existing)

                plan = _read_json(RUN_PLAN_PATH)
                corpus_report = _read_json(REPORT_PATH)
                if not isinstance(plan, dict) or not isinstance(
                        corpus_report, dict):
                    raise RunAbort(
                        f"[{NAME}] reboot bootstrap missing sealed plan/corpus "
                        "report.")
                if relay is None:
                    raise RunAbort(
                        f"[{NAME}] reboot bootstrap has no relay configured.")
                prep = relay.prepare(plan)
                if not prep.get("ready"):
                    raise RunAbort(
                        f"[{NAME}] reboot bootstrap relay mechanism not ready.")
                bind = relay.bind(ip, plan)
                if not bind.get("active") or not relay.is_active():
                    raise RunAbort(
                        f"[{NAME}] reboot bootstrap relay did not become active.")

                # Close the tiny race where the trainer started just before the
                # workspace died but trainer_started_epoch was not persisted.
                # A heartbeat from this provider lifetime proves it is already
                # live, so adopting it is safer than launching a duplicate.
                rstat = remote.status(ip) if remote is not None else None
                remote_heartbeat = (
                    rstat.get("at_epoch") if isinstance(rstat, dict) else None)
                provider_start = float(existing["provider_start_epoch"])
                if (remote_heartbeat is not None
                        and float(remote_heartbeat) >= provider_start):
                    trainer_started_epoch = min(
                        float(now_fn()), float(remote_heartbeat))
                    resume_from = (
                        (_read_json(CAMPAIGN_PATH) or {}).get("resume_from")
                        or "")
                    print(f"[{NAME}] adopted fresh trainer heartbeat after "
                          "reboot; refusing a duplicate trainer launch.")
                else:
                    resume_from = _select_resume_and_restore(
                        relay, provider, host=ip)
                    _bootstrap_box(
                        provider, relay, plan, corpus_report, host=ip,
                        gpu_count=int(existing.get("gpu_count") or 8),
                        resume_from=resume_from)
                    trainer_started_epoch = float(now_fn())

                existing["trainer_started_epoch"] = trainer_started_epoch
                _update_campaign(
                    state="training", training_started_at=_now_iso(),
                    resume_from=resume_from or None,
                    launched_instance=existing)
                print(f"[{NAME}] reboot bootstrap complete; trainer heartbeat "
                      "grace starts now.")
            except (RunAbort, SystemExit) as exc:
                print(f"[{NAME}] reboot bootstrap/start FAILED: {exc}")
                _write_termination_evidence(
                    provider, instance_id, reason="bootstrap_failure",
                    now_fn=now_fn, sleep_fn=sleep_fn)
                _update_campaign(
                    state="terminated", stop_reason="bootstrap_failure")
                if relay is not None:
                    try:
                        relay.stop()
                    except Exception:
                        pass
                raise
        else:
            # Trainer start was durably recorded. Rebind the relay child that
            # may have died with the workspace, then resume normal monitoring.
            if relay is not None and ip:
                try:
                    relay.prepare({"relay_campaign": NAME})
                    relay.bind(ip, {"relay_campaign": NAME})
                except Exception as exc:
                    print(f"[{NAME}] relay rebind warning: {exc}")
            existing["ip"] = ip
            _update_campaign(state="training", launched_instance=existing)
        return _monitor_loop(
            provider=provider, relay=relay, remote=remote,
            launched=existing, now_fn=now_fn, sleep_fn=sleep_fn,
            poll_interval=poll_interval, max_polls=max_polls,
            test_escape=test_escape)

    # Instance absent: record provider absence (evidence), do NOT auto-relaunch
    # unless a fresh arm authorizes a new box.
    print(f"[{NAME}] instance {instance_id!r} ABSENT from provider on reboot.")
    evidence = {
        "instance_id": instance_id,
        "confirmed_by": "lambda_api_listing_absent",
        "listing_checked_at": time.strftime(
            "%Y-%m-%dT%H:%M:%SZ", time.gmtime(now_fn())),
        "reason": "provider_absent_on_reboot",
    }
    _write_json(f"{ART}/{NAME}_termination.json", evidence)
    last_ckpt = relay.last_checkpoint() if relay is not None else None
    _reconcile_terminated_instance(
        instance_id,
        absence_epoch=float(now_fn()),
        reason="provider_absent_on_reboot",
        durable_resume_step=int((last_ckpt or {}).get("step") or 0),
    )
    _update_campaign(state="instance_absent", termination_evidence=evidence)
    if not os.path.exists(ARM_FILE):
        raise SystemExit(
            f"[{NAME}] REBOOT: recorded instance is gone and no fresh arm is "
            f"present. Fail closed. To resume on a new box: verify the latest "
            f"relayed checkpoint, then `touch {ARM_FILE}` and re-run. The "
            "controller will restore the checkpoint and pass --resume-from.")
    # A fresh arm exists: clear the stale instance so the next invocation
    # performs a normal armed launch (which will restore the latest checkpoint).
    print(f"[{NAME}] fresh arm present: clearing stale instance record so a new "
          "armed launch can restore the latest checkpoint.")
    _update_campaign(launched_instance=None, state="preflight_done")
    raise SystemExit(
        f"[{NAME}] Stale instance cleared. Re-run `run` to launch a fresh box "
        "that resumes from the latest relayed checkpoint.")


def _monitor_loop(*, provider, relay, remote, launched,
                  now_fn, sleep_fn, poll_interval: int, max_polls: int,
                  test_escape: bool = False) -> int:
    """Poll provider/remote/relay; call monitor_decision; terminate on any stop.

    Stop conditions (each provider-terminates + confirms absence):
      completion, training FAILED marker, stale/deadlock heartbeat, stale relay,
      failed checkpoint, TTL reached, degradation, budget threshold, or
      max-polls exhaustion (production).

    A guest OS shutdown is NEVER termination: an unreachable box yields a stale
    heartbeat, which terminates via the provider and confirms listing absence.
    """
    instance_id = launched["instance_id"]
    host = launched.get("ip")
    price_cents = int(launched.get("price_cents")
                      or (_read_json(RUN_PLAN_PATH) or {}).get(
                          "instance_price_cents") or 0)
    start_epoch = float(launched["provider_start_epoch"])
    trainer_start_epoch = float(
        launched.get("trainer_started_epoch") or start_epoch)
    deadline_epoch = launched.get("deadline_epoch")

    def terminate_and_exit(reason: str, rc: int) -> int:
        print(f"[{NAME}] monitor: STOP ({reason})")
        _write_termination_evidence(
            provider, instance_id, reason=reason, now_fn=now_fn, sleep_fn=sleep_fn)
        _update_campaign(state="terminated", stop_reason=reason)
        if relay is not None:
            try:
                relay.stop()
            except Exception:
                pass
        return rc

    campaign_state = _read_json(CAMPAIGN_PATH) or {}
    best_loss_ema = campaign_state.get("best_checkpoint_loss_ema")
    degradation_streak = int(
        campaign_state.get("degradation_checkpoint_streak") or 0)
    last_loss_step = int(
        campaign_state.get("last_degradation_check_step") or 0)
    polls = 0
    while True:
        polls += 1
        now = now_fn()

        # Provider status: only listing-absence counts as termination.
        pstat = provider.status(instance_id)
        if not pstat.get("present"):
            _write_termination_evidence(
                provider, instance_id, reason="provider_absent",
                now_fn=now_fn, sleep_fn=sleep_fn)
            _update_campaign(state="terminated", stop_reason="provider_absent")
            if relay is not None:
                try:
                    relay.stop()
                except Exception:
                    pass
            return 0
        # Refresh IP if the provider now reports one.
        host = pstat.get("ip") or host

        # Remote heartbeat / completion / failure. remote.status(host) reads the
        # real status.json + DONE/FAILED markers over SSH.
        rstat = remote.status(host) if (remote is not None and host) else None
        checkpoint_ok = True
        last_ckpt = relay.last_checkpoint() if relay is not None else None
        relay_activity = (
            relay.last_activity()
            if relay is not None and hasattr(relay, "last_activity")
            else None)
        relay_times = []
        if last_ckpt and last_ckpt.get("saved_at_epoch") is not None:
            relay_times.append(float(last_ckpt["saved_at_epoch"]))
        if relay_activity and relay_activity.get("at_epoch") is not None:
            relay_times.append(float(relay_activity["at_epoch"]))
        # A restored box can spend tens of minutes staging before trainer start.
        # Old checkpoint/heartbeat timestamps must not make the new trainer look
        # stale on its first monitor poll. The trainer still has only the normal
        # freshness window to publish a post-start heartbeat.
        relay_ts = max([trainer_start_epoch, *relay_times])
        remote_heartbeat = rstat.get("at_epoch") if rstat else None
        heartbeat_ts = max(
            trainer_start_epoch,
            float(remote_heartbeat) if remote_heartbeat is not None
            else trainer_start_epoch,
        )
        mirrored_step = int((last_ckpt or {}).get("step") or 0)
        remote_phase = rstat.get("phase") if rstat else None
        export_phase = remote_phase in (
            "exporting_final_hf", "awaiting_final_relay")
        export_deadline = None
        if export_phase:
            plan = _read_json(RUN_PLAN_PATH) or {}
            measured = float(plan.get("final_export_seconds") or 0)
            export_started = rstat.get("export_started_at_epoch")
            if measured <= 0 or export_started is None:
                return terminate_and_exit("final_export_evidence_missing", 1)
            if remote_phase == "exporting_final_hf":
                export_deadline = (
                    float(export_started) + measured * 1.5)
                if now > export_deadline:
                    return terminate_and_exit("final_export_stall", 1)
                # The final gather/save is collective and has no normal trainer
                # heartbeat/checkpoint.
                relay_ts = now
            # Once the guest reports awaiting_final_relay, the final checkpoint
            # is already complete.  A rebooted workspace may discover it after
            # the historical export deadline, so relay freshness—not the old
            # export start time—must govern the transfer.  Do not overwrite
            # relay_ts here: a dead or stalled relay must still fail closed.
            heartbeat_ts = now

        # Preregistered degradation stop. Sample one loss EMA at each newly
        # relayed checkpoint, not at every noisy heartbeat. Three successive
        # checkpoint observations above 1.20x the best observed EMA stop.
        if rstat and mirrored_step > last_loss_step:
            loss_value = rstat.get("loss_ema", rstat.get("loss"))
            if loss_value is not None:
                try:
                    loss_value = float(loss_value)
                except (TypeError, ValueError):
                    return terminate_and_exit("nonfinite_loss", 1)
                if not math.isfinite(loss_value):
                    return terminate_and_exit("nonfinite_loss", 1)
                if best_loss_ema is None:
                    best_loss_ema = loss_value
                    degradation_streak = 0
                elif loss_value > (
                        float(best_loss_ema) * (1.0 + DEGRADATION_RELATIVE)):
                    degradation_streak += 1
                else:
                    best_loss_ema = min(float(best_loss_ema), loss_value)
                    degradation_streak = 0
                last_loss_step = mirrored_step
                _update_campaign(
                    best_checkpoint_loss_ema=best_loss_ema,
                    last_checkpoint_loss_ema=loss_value,
                    last_degradation_check_step=last_loss_step,
                    degradation_checkpoint_streak=degradation_streak,
                )
                if degradation_streak >= DEGRADATION_CHECKPOINTS:
                    return terminate_and_exit("degradation_stop", 1)

        if rstat and rstat.get("done"):
            final_step = int(rstat.get("total_steps") or TOTAL_STEPS)
            if mirrored_step >= final_step:
                _update_campaign(
                    final_checkpoint_step=mirrored_step,
                    final_checkpoint_state_key=(last_ckpt or {}).get(
                        "state_key"),
                    training_completed_at=_now_iso(),
                )
                return terminate_and_exit("completion", 0)
            print(f"[{NAME}] final training marker observed at step "
                  f"{final_step}; waiting for relay (mirrored={mirrored_step}).")
        if rstat and rstat.get("failed"):
            return terminate_and_exit("training_failed", 1)
        if rstat and rstat.get("degraded"):
            return terminate_and_exit("degradation_stop", 1)
        if rstat and rstat.get("checkpoint_failed"):
            checkpoint_ok = False

        # TTL reached (provider deadline).
        if deadline_epoch and now >= deadline_epoch:
            return terminate_and_exit("ttl_reached", 0)

        # Relay must stay active during training.
        if relay is not None and not relay.is_active():
            return terminate_and_exit("relay_inactive", 1)

        # Budget + freshness via monitor_decision. Committed interval = burn to
        # the next safe checkpoint boundary.
        secs_to_safe = poll_interval * 2
        if export_deadline is not None:
            secs_to_safe = max(secs_to_safe, export_deadline - now)
        projection = compute_run_projection(
            price_cents_per_hour=price_cents,
            provider_start_epoch=start_epoch,
            now_epoch=now,
            billed_external_usd=float(
                (_read_json(CAMPAIGN_PATH) or {}).get("billed_external_usd", 0.0)),
            seconds_to_safe_checkpoint=secs_to_safe,
        )
        try:
            monitor_decision(projection, heartbeat_ts=heartbeat_ts,
                             relay_ts=relay_ts, checkpoint_ok=checkpoint_ok,
                             now_ts=now)
        except SystemExit as exc:
            reason = "monitor_decision"
            msg = str(exc)
            if "heartbeat" in msg:
                reason = "stale_heartbeat"
            elif "relay" in msg:
                reason = "stale_relay"
            elif "checkpoint" in msg:
                reason = "checkpoint_failed"
            elif "BUDGET" in msg:
                reason = "budget_threshold"
            return terminate_and_exit(reason, 1)

        if max_polls and polls >= max_polls:
            if test_escape:
                # TESTS ONLY: inspect loop state without terminating.
                print(f"[{NAME}] monitor: test escape at max_polls={max_polls} "
                      "(instance NOT terminated — test-only path).")
                return 0
            # PRODUCTION: max-polls exhaustion is a stop; never leave a box billing.
            return terminate_and_exit("max_polls_exhausted", 1)
        sleep_fn(poll_interval)


# ─────────────────────────────────────────────────────────────────────────────
# §22  Module CLI entry point
# ─────────────────────────────────────────────────────────────────────────────

def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(
        prog=f"python -m chess_trainer.{NAME}",
        description=(
            "Fullweight 2M campaign machinery. "
            "Phases: prepare (build/seal corpus) | preflight (verify, seal plan; "
            "no arm, no launch) | run (arm-guarded, exactly-once Lambda launch + "
            "bootstrap + monitor; consumes the arm) | upload (publish final HF "
            "export) | evaluate (ordered gates) | finalize (spend+verdict). "
            "The `run` phase DOES launch a paid Lambda box when armed with a "
            "live --region; no phase mutates the serving default."),
    )
    sub = p.add_subparsers(dest="phase", required=True)

    pr = sub.add_parser("prepare", help="Build and seal the corpus (no arm required)")
    pr.add_argument("--structured-slice", default=None,
                    help="Path to the structured reasoning slice JSONL")
    pr.add_argument("--skip-tokens", action="store_true",
                    help="Skip token counting (requires transformers)")
    pr.set_defaults(fn=phase_prepare)

    pf = sub.add_parser("preflight", help="Verify all gates; seal run plan (no arm)")
    pf.add_argument("--instance-type", default=None)
    pf.add_argument("--instance-usd-per-hour", type=float, default=None)
    pf.set_defaults(fn=phase_preflight)

    rn = sub.add_parser(
        "run",
        help="Arm-guarded exactly-once launch + monitor loop (--dry-run for plan only)")
    rn.add_argument("--dry-run", action="store_true",
                    help="Revalidate and emit the launch/trainer plan without "
                         "consuming the arm or launching anything")
    rn.add_argument("--gpu-count", type=int, default=8,
                    help="GPU count for torchrun --nproc_per_node")
    rn.add_argument("--region", default=None,
                    help="Lambda region with live capacity (required for live run)")
    rn.add_argument("--poll-interval", type=int, default=60)
    rn.add_argument("--max-polls", type=int, default=0,
                    help="0 = run until a stop condition. In production, "
                         "exhausting max-polls TERMINATES + confirms (never "
                         "leaves a box billing).")
    rn.add_argument("--ip-timeout-s", type=float, default=900.0,
                    help="Seconds to wait for the box to reach active+IP before "
                         "terminating.")
    rn.set_defaults(fn=phase_run)

    wr = sub.add_parser(
        "wait-run",
        help="Poll read-only for exact Lambda capacity, then invoke `run` once")
    wr.add_argument("--gpu-count", type=int, default=8)
    wr.add_argument("--region", required=True)
    wr.add_argument("--poll-interval", type=int, default=60)
    wr.add_argument("--max-polls", type=int, default=0)
    wr.add_argument("--ip-timeout-s", type=float, default=900.0)
    wr.add_argument("--capacity-poll-interval", type=int, default=300)
    wr.set_defaults(fn=phase_wait_run, dry_run=False)

    up = sub.add_parser(
        "upload",
        help="Restore final relay checkpoint; upload/register without promotion")
    up.add_argument("--checkpoint-step", type=int, default=None)
    up.add_argument("--checkpoint-dir", default=None)
    up.add_argument("--model-id", default=None)
    up.add_argument("--termination-evidence", default=None)
    up.add_argument("--spend-receipt", required=True,
                    help="Provider-backed pre_upload all-in spend receipt")
    up.set_defaults(fn=phase_upload)

    re = sub.add_parser(
        "reactivate",
        help="Create a fresh capped deployment for the sealed uploaded model")
    re.add_argument("--spend-receipt", required=True,
                    help="Provider-backed pre_evaluation spend receipt")
    re.set_defaults(fn=phase_reactivate)

    ev = sub.add_parser("evaluate", help="Run ordered gates; write verdict")
    ev.add_argument("--checkpoint-id", default=None)
    ev.add_argument("--sampler-path", default=None)
    ev.add_argument("--termination-evidence", default=None,
                    help="Path to termination evidence JSON")
    ev.add_argument("--spend-receipt", required=True,
                    help="Provider-backed pre_evaluation all-in spend receipt")
    ev.add_argument("--throughput-rows-per-hour", type=float, default=None)
    ev.add_argument("--interruptions", type=int, default=0)
    ev.set_defaults(fn=phase_evaluate)

    fin = sub.add_parser(
        "finalize",
        help="Reconcile post-evaluation spend + quiescence; write verdict")
    fin.add_argument("--spend-receipt", required=True,
                     help="Provider-backed post_evaluation all-in spend receipt")
    fin.add_argument("--termination-evidence", default=None)
    fin.add_argument("--inference-quiescence-evidence", required=True)
    fin.add_argument("--fireworks-deletion-evidence", required=True)
    fin.set_defaults(fn=phase_finalize)

    args = p.parse_args(argv)
    return args.fn(args)


if __name__ == "__main__":
    sys.exit(main())
