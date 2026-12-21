"""Seal the 160k canonical-unique reasoning slice for ``fullweight2m``.

The original agreement-filtered source contains 160,000 rows but only 156,708
canonical chess positions: FEN halfmove/fullmove counters made 3,292 repeated
positions look distinct.  Task 571 requires 160,000 unique reasoning examples,
so this builder keeps the first canonical occurrence from that source and
deterministically fills the shortfall from the already-sealed, legal,
Stockfish-gated human-commentary pool.

No inference or paid API is used.  Every emitted row is:
* a valid FEN and legal tagged UCI move,
* unique by ``conversion_gate.position_key`` (counter-normalized),
* disjoint from all four frozen live-conversion identity categories.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
from pathlib import Path
from typing import Any

import chess

from chess_trainer import conversion_gate, dataset_registry
from chess_trainer.cot_placement import is_cot_row
from chess_trainer.pointer_file import write_json_atomic

ROWS = 160_000
PRIMARY_KEY = "agreecot2m_commscale5_cp15_s52000"
BACKFILL_KEY = "commentary_cot_cp15_v9"
SOURCE_KEYS = (PRIMARY_KEY, BACKFILL_KEY)
_MOVE_RE = re.compile(r"<move>([a-h][1-8][a-h][1-8][qrbn]?)</move>\s*$")


def _sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _holdout_sets(pack: dict) -> tuple[set, set, set, set]:
    holdout = pack.get("holdout") or {}
    return (
        set(holdout.get("game_ids") or []),
        set(holdout.get("position_fingerprints") or []),
        set(holdout.get("source_game_fingerprints") or []),
        set(holdout.get("opponent_line_fingerprints") or []),
    )


def _holdout_category(row: dict, holdouts: tuple[set, set, set, set]) -> str | None:
    game_ids, positions, games, lines = holdouts
    if row.get("game_id") in game_ids:
        return "game_id"
    position_fp = row.get("position_fingerprint")
    if not position_fp:
        position_fp = conversion_gate.position_fingerprint(row["fen"])
    if position_fp in positions:
        return "position"
    if row.get("source_game_fingerprint") in games:
        return "exact_game"
    if row.get("opponent_line_fingerprint") in lines:
        return "opponent_line"
    return None


def _validate_row(row: Any, *, source_key: str, line_number: int) -> str:
    where = f"{source_key}:{line_number}"
    if not isinstance(row, dict):
        raise SystemExit(f"[fullweight2m] {where}: row is not an object")
    if not isinstance(row.get("prompt"), str) or not row["prompt"]:
        raise SystemExit(f"[fullweight2m] {where}: missing prompt")
    if not isinstance(row.get("completion"), str) or not is_cot_row(row):
        raise SystemExit(f"[fullweight2m] {where}: not a structured reasoning row")
    fen = row.get("fen")
    if not isinstance(fen, str) or not fen:
        raise SystemExit(f"[fullweight2m] {where}: missing FEN")
    try:
        position = conversion_gate.position_key(fen)
        board = chess.Board(fen)
    except (ValueError, conversion_gate.PackError) as exc:
        raise SystemExit(f"[fullweight2m] {where}: invalid FEN: {exc}") from exc
    tagged = _MOVE_RE.search(row["completion"])
    if not tagged:
        raise SystemExit(
            f"[fullweight2m] {where}: completion must end in one tagged UCI move")
    try:
        move = chess.Move.from_uci(tagged.group(1))
    except ValueError as exc:
        raise SystemExit(f"[fullweight2m] {where}: invalid UCI move") from exc
    if move not in board.legal_moves:
        raise SystemExit(
            f"[fullweight2m] {where}: tagged move {move.uci()} is illegal")
    return position


def _source_path(cache_dir: str, key: str) -> str:
    return os.path.join(cache_dir, f"{key}.jsonl")


def _pull_source(cache_dir: str, key: str) -> tuple[str, dict]:
    os.makedirs(cache_dir, exist_ok=True)
    path = _source_path(cache_dir, key)
    meta = path.replace(".jsonl", ".meta.json")
    if not dataset_registry.pull(key, path, meta) and not os.path.exists(path):
        raise SystemExit(
            f"[fullweight2m] structured source {key!r} unavailable")
    entry = dataset_registry.get_entry(key)
    if not entry:
        raise SystemExit(
            f"[fullweight2m] structured source {key!r} has no registry entry")
    return path, entry


def materialize(
    output_path: str,
    *,
    pack: dict,
    cache_dir: str,
) -> dict:
    """Build, mirror, and return provenance for the sealed structured slice."""
    sources = [_pull_source(cache_dir, key) for key in SOURCE_KEYS]
    holdouts = _holdout_sets(pack)
    seen_positions: set[str] = set()
    selected: list[dict] = []
    source_reports: list[dict] = []
    removed = {
        "duplicate_position": 0,
        "game_id": 0,
        "position": 0,
        "exact_game": 0,
        "opponent_line": 0,
    }

    for (path, entry), source_key in zip(sources, SOURCE_KEYS):
        source_selected = 0
        source_rows = 0
        with open(path) as f:
            for line_number, line in enumerate(f, 1):
                if not line.strip():
                    continue
                source_rows += 1
                try:
                    row = json.loads(line)
                except json.JSONDecodeError as exc:
                    raise SystemExit(
                        f"[fullweight2m] {source_key}:{line_number}: "
                        f"malformed JSON: {exc}") from exc
                position = _validate_row(
                    row, source_key=source_key, line_number=line_number)
                if position in seen_positions:
                    removed["duplicate_position"] += 1
                    continue
                seen_positions.add(position)
                category = _holdout_category(row, holdouts)
                if category:
                    removed[category] += 1
                    continue
                if len(selected) < ROWS:
                    selected.append(row)
                    source_selected += 1
        expected_rows = entry.get("rows")
        if expected_rows != source_rows:
            raise SystemExit(
                f"[fullweight2m] source {source_key!r} row count {source_rows:,} "
                f"!= registry {expected_rows!r}")
        source_reports.append({
            "key": source_key,
            "registry_rows": expected_rows,
            "sha256": _sha256(path),
            "selected_rows": source_selected,
        })

    if len(selected) != ROWS:
        raise SystemExit(
            f"[fullweight2m] only {len(selected):,}/{ROWS:,} canonical-unique, "
            "holdout-disjoint structured rows available")

    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    tmp = output_path + ".tmp"
    with open(tmp, "w") as f:
        for row in selected:
            f.write(json.dumps(row, separators=(",", ":")) + "\n")
    os.replace(tmp, output_path)

    body_sha = _sha256(output_path)
    report = {
        "schema": "fullweight2m-structured/1",
        "rows": ROWS,
        "unique_positions": ROWS,
        "sha256": body_sha,
        "sources": source_reports,
        "removed": removed,
        "selection_rule": (
            "source order; first valid canonical position; frozen holdouts "
            "excluded; stop selecting at 160000 while fully auditing sources"),
        "canonical_identity": "conversion_gate.position_key(fen)",
        "conversion_pack_sha256": pack.get("positions_sha256"),
    }
    meta_path = output_path.replace(".jsonl", ".meta.json")
    write_json_atomic(meta_path, {"rows": ROWS, "params": report})

    dataset_key = f"fullweight2m_structured_s{ROWS}_sha{body_sha[:16]}"
    if not dataset_registry.push(
            dataset_key, output_path, meta_path, rows=ROWS,
            exhausted=False, params=report):
        raise SystemExit(
            f"[fullweight2m] failed to mirror structured slice {dataset_key!r}")
    report["dataset_key"] = dataset_key
    return report