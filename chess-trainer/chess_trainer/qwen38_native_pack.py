"""Build and validate the frozen Qwen supported-interface diagnostic pack.

This module is deliberately offline.  It only copies already tracked position
data and cached labels; it has no engine, model, provider, or serving hooks.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path
from typing import Any

import chess

from chess_trainer.game_phase import PhaseBoundaries, phase_of


SCHEMA = "qwen38-native-pack/1"
SELECTION_SEED = "qwen38-native-supported-interface-v1"
PHASE_LIMITS = PhaseBoundaries(
    opening_max_ply=20,
    opening_min_non_pawn_material=52,
    opening_min_men=28,
    endgame_max_non_pawn_material=20,
    endgame_max_men=12,
)
STRATA = tuple(
    (color, phase)
    for phase in ("opening", "middlegame", "endgame")
    for color in ("white", "black")
)
FALLBACK_QUOTAS = {
    ("white", "opening"): 18,
    ("black", "opening"): 14,
    ("white", "middlegame"): 18,
    ("black", "middlegame"): 18,
    ("white", "endgame"): 18,
    ("black", "endgame"): 14,
}


def canonical_sha256(value: Any) -> str:
    encoded = json.dumps(
        value, sort_keys=True, separators=(",", ":"), ensure_ascii=False
    ).encode()
    return hashlib.sha256(encoded).hexdigest()


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _color(board: chess.Board) -> str:
    return "white" if board.turn == chess.WHITE else "black"


def _source_rows(path: Path) -> tuple[dict, list[dict]]:
    if path.suffix == ".jsonl":
        rows = [json.loads(line) for line in path.read_text().splitlines() if line]
        return {
            "schema": "frozen-eval-pack-jsonl/1",
            "version": path.stem,
            "depth": 12,
        }, rows
    doc = json.loads(path.read_text())
    rows = doc.get("positions", doc.get("rows"))
    if not isinstance(rows, list):
        raise ValueError(f"{path}: expected positions or rows list")
    return doc, rows


def collect_candidates(source_paths: list[Path]) -> tuple[list[dict], list[dict]]:
    """Copy authentic source fields and deduplicate by full FEN.

    Source order is provenance only; selection is by a stable identity hash, so
    filesystem order cannot change the frozen result.
    """
    candidates: list[dict] = []
    sources: list[dict] = []
    seen: set[str] = set()
    for path in source_paths:
        doc, rows = _source_rows(path)
        source_name = str(doc.get("version") or doc.get("schema"))
        archived_v1 = source_name == "r1z2_evalpack_v1"
        sources.append({
            "archive_object_key": (
                "chess-trainer/datasets/r1z2_evalpack_v1.jsonl"
                if archived_v1 else None
            ),
            "retrieval_path": None if archived_v1 else path.as_posix(),
            "sha256": file_sha256(path),
            "schema": doc.get("schema"),
            "version": doc.get("version"),
            "stockfish_depth": (
                doc.get("thresholds", {}).get("stockfish_depth")
                or doc.get("depth")
            ),
            "rows": len(rows),
        })
        for index, source in enumerate(rows):
            fen = source.get("fen")
            if not isinstance(fen, str) or fen in seen:
                continue
            cached_moves = source.get("legal_moves", source.get("moves"))
            # The supported-interface runner requires complete legal UCI->CP
            # labels.  A best-move-only row is not silently widened into one.
            if not isinstance(cached_moves, dict):
                continue
            board = chess.Board(fen)
            if board.is_game_over():
                continue
            seen.add(fen)
            source_id = str(source.get("id") or source.get("game_id") or index)
            identity = f"{source_name}:{source_id}"
            row: dict[str, Any] = {
                "source": {
                    "dataset": source_name,
                    "row_id": source_id,
                    "source_index": index,
                    "game_id": source.get("game_id"),
                    "url": source.get("url"),
                    "stratum": source.get("stratum"),
                    "fen_sha256": hashlib.sha256(fen.encode()).hexdigest(),
                },
                "fen": fen,
                "color": _color(board),
                "phase": phase_of(board, PHASE_LIMITS),
                "moves": dict(sorted(cached_moves.items())),
                "source_game_id": source.get("game_id"),
            }
            if isinstance(source.get("history_uci"), list):
                row["history_uci"] = list(source["history_uci"])
            elif isinstance(source.get("moves_uci"), list):
                row["history_uci"] = list(source["moves_uci"])
            if isinstance(source.get("pre_cp"), int):
                row["cached_position_label"] = {
                    "score_cp": source["pre_cp"],
                    "best_move_uci": source.get("stockfish_best_move"),
                    "depth": (
                        doc.get("thresholds", {}).get("stockfish_depth")
                        or doc.get("depth")
                    ),
                    "complete_legal_set_cp": True,
                }
            row["_selection_key"] = hashlib.sha256(
                f"{SELECTION_SEED}:{identity}:{fen}".encode()
            ).hexdigest()
            candidates.append(row)
    return candidates, sources


def selection_quotas(capacities: Counter[tuple[str, str]]) -> dict[tuple[str, str], int]:
    """Use the preregistered exact target, or the documented 100-row fallback."""
    exact = {stratum: 20 for stratum in STRATA}
    if all(capacities[stratum] >= quota for stratum, quota in exact.items()):
        return exact
    if all(capacities[stratum] >= quota for stratum, quota in FALLBACK_QUOTAS.items()):
        return dict(FALLBACK_QUOTAS)
    short = {
        f"{color}:{phase}": capacities[color, phase]
        for color, phase in STRATA
        if capacities[color, phase] < FALLBACK_QUOTAS[color, phase]
    }
    raise ValueError(
        "tracked sources cannot support either the exact 120-row design or "
        f"the preregistered balanced 100-row fallback; short strata: {short}"
    )


def select_rows(candidates: list[dict]) -> tuple[list[dict], dict[str, int]]:
    buckets: dict[tuple[str, str], list[dict]] = {key: [] for key in STRATA}
    for row in candidates:
        buckets[row["color"], row["phase"]].append(row)
    capacities = Counter({key: len(value) for key, value in buckets.items()})
    quotas = selection_quotas(capacities)
    selected: list[dict] = []
    for stratum in STRATA:
        bucket = sorted(buckets[stratum], key=lambda row: row["_selection_key"])
        selected.extend(bucket[:quotas[stratum]])
    selected.sort(key=lambda row: row["_selection_key"])
    for index, row in enumerate(selected, 1):
        row["id"] = f"qwen38-native-{index:03d}"
        row["position_sha256"] = canonical_sha256({
            key: value for key, value in row.items() if not key.startswith("_")
        })
        row.pop("_selection_key")
    return selected, {
        f"{color}:{phase}": quotas[color, phase] for color, phase in STRATA
    }


def validate_pack(pack: dict) -> dict:
    if pack.get("schema") != SCHEMA:
        raise ValueError(f"unexpected schema: {pack.get('schema')!r}")
    rows = pack.get("positions")
    if not isinstance(rows, list) or not 100 <= len(rows) <= 300:
        raise ValueError("pack must contain 100-300 positions")
    ids: set[str] = set()
    fens: set[str] = set()
    counts: Counter[str] = Counter()
    complete_labels = 0
    for row in rows:
        board = chess.Board(row["fen"])
        if row["id"] in ids or row["fen"] in fens:
            raise ValueError("duplicate id or FEN")
        ids.add(row["id"])
        fens.add(row["fen"])
        if _color(board) != row["color"]:
            raise ValueError(f"{row['id']}: side-to-move mismatch")
        if phase_of(board, PHASE_LIMITS) != row["phase"]:
            raise ValueError(f"{row['id']}: phase mismatch")
        history = row.get("history_uci")
        if history is not None:
            replay = chess.Board()
            for uci in history:
                replay.push_uci(uci)
            if replay.fen() != row["fen"]:
                raise ValueError(f"{row['id']}: history does not reproduce FEN")
        legal = row.get("moves")
        if not isinstance(legal, dict) or set(legal) != {
            move.uci() for move in board.legal_moves
        }:
            raise ValueError(f"{row['id']}: incomplete cached legal move set")
        if not all(isinstance(score, int) for score in legal.values()):
            raise ValueError(f"{row['id']}: non-integer cached CP label")
        expected_hash = canonical_sha256({
            key: value
            for key, value in row.items()
            if key not in {"position_sha256"} and not key.startswith("_")
        })
        if row.get("position_sha256") != expected_hash:
            raise ValueError(f"{row['id']}: position hash mismatch")
        complete_labels += bool(
            True
        )
        counts[f"{row['color']}:{row['phase']}"] += 1
    expected_counts = pack["selection"]["selected_counts"]
    if dict(counts) != expected_counts:
        raise ValueError("selected counts disagree with positions")
    if pack["label_coverage"]["complete_legal_set_cp_rows"] != complete_labels:
        raise ValueError("complete legal-set label coverage mismatch")
    return {"positions": len(rows), "selected_counts": dict(counts)}


def build(source_paths: list[Path]) -> tuple[dict, dict]:
    candidates, sources = collect_candidates(source_paths)
    capacities = Counter(
        (row["color"], row["phase"]) for row in candidates
    )
    rows, selected_counts = select_rows(candidates)
    exact_target = len(rows) == 120 and all(value == 20 for value in selected_counts.values())
    limitations = [
        "The archived source contains no move histories; history_uci is omitted "
        "rather than reconstructed.",
        "Source row identity is retained as archive version, zero-based row "
        "index, source stratum, and FEN SHA256.",
    ]
    if not exact_target:
        limitations.extend([
            "Tracked sources had fewer than 20 black opening, black endgame, "
            "white opening, and white endgame positions after full-FEN deduplication.",
            "Used the preregistered 100-row fallback; its six cells differ by "
            "at most four rows (14-18).",
        ])
    pack = {
        "schema": SCHEMA,
        "name": "qwen38_native_supported_interface_pack_v1",
        "frozen": True,
        "purpose": "Qwen supported-interface inference diagnostic only",
        "phase_rule": {
            **PHASE_LIMITS.as_dict(),
            "precedence": "endgame, then opening, else middlegame",
            "implementation": "chess_trainer.game_phase.phase_of",
        },
        "selection": {
            "seed": SELECTION_SEED,
            "method": "SHA256(seed:source-identity:FEN), ascending within stratum",
            "target": "20 per side-to-move x phase (120 total)",
            "selected_counts": selected_counts,
            "limitations": limitations,
        },
        "label_coverage": {
            "complete_legal_set_cp_rows": len(rows),
            "stockfish_depth": 12,
            "score_perspective": "side to move in the source FEN (mover view)",
            "mate_value_cp": 10000,
            "policy": "copy cached labels only; never infer missing CP labels",
        },
        "sources": sources,
        "positions": rows,
    }
    pack["positions_sha256"] = canonical_sha256(rows)
    manifest = {
        "schema": "qwen38-native-pack-manifest/1",
        "pack_name": pack["name"],
        "pack_schema": SCHEMA,
        "positions": len(rows),
        "positions_sha256": pack["positions_sha256"],
        "source_files": sources,
        "construction_module": "chess_trainer.qwen38_native_pack",
        "selection_seed": SELECTION_SEED,
        "source_capacities": {
            f"{color}:{phase}": capacities[color, phase]
            for color, phase in STRATA
        },
    }
    validate_pack(pack)
    return pack, manifest


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", action="append", type=Path, required=True)
    parser.add_argument("--pack", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    args = parser.parse_args(argv)
    pack, manifest = build(args.source)
    args.pack.parent.mkdir(parents=True, exist_ok=True)
    args.pack.write_text(json.dumps(pack, indent=2, sort_keys=True) + "\n")
    manifest["pack_file"] = args.pack.as_posix()
    manifest["pack_file_sha256"] = file_sha256(args.pack)
    args.manifest.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()