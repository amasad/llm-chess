"""One-shot offline adoption of valid games from calibration attempt 1.

No engine is launched here.  Completed game and receipt bytes are copied
unchanged; an authorization-, identity-, and archive-bound mapping lets the
collector recognize their old identity without pretending they were replayed.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
from pathlib import Path

from chess_trainer.chess_native_ceiling_games import (
    _canonical_hash,
    validate_game_record,
)
from chess_trainer.pointer_file import write_json_atomic


class CalibrationRepairError(RuntimeError):
    pass


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _validated_games(attempt: Path) -> dict[str, dict]:
    result = {}
    for game_path in sorted((attempt / "games").glob("calibration-*.json")):
        if any(part in game_path.name for part in (".receipt.", ".pending.", ".interrupted.")):
            continue
        row = json.loads(game_path.read_text())
        validate_game_record(row)
        if not row.get("complete") or row.get("game_id") != game_path.stem:
            raise CalibrationRepairError(f"not a sealed game: {game_path}")
        receipt_path = game_path.with_suffix(".receipt.json")
        if not receipt_path.exists():
            raise CalibrationRepairError(f"missing receipt: {game_path.name}")
        game_sha = _sha(game_path)
        receipt = json.loads(receipt_path.read_text())
        if receipt.get("sha") != game_sha:
            raise CalibrationRepairError(f"receipt mismatch: {game_path.name}")
        result[row["game_id"]] = {
            "game_sha256": game_sha,
            "receipt_sha256": _sha(receipt_path),
            "old_run_identity_sha256": row.get("run_identity_hash"),
        }
    if not result:
        raise CalibrationRepairError("attempt contains no valid sealed games")
    return result


def prepare_repair(attempt_dir, output_dir, *, new_manifest_sha256: str,
                   authorization_sha256: str, archive_receipt_path) -> dict:
    """Prepare a byte-preserving repaired calibration directory offline."""
    attempt, output = Path(attempt_dir), Path(output_dir)
    archive_receipt_path = Path(archive_receipt_path)
    old_identity = json.loads((attempt / "identity.json").read_text())
    if old_identity["mode"] != "calibration":
        raise CalibrationRepairError("attempt identity is not calibration")
    if old_identity["identity"]["authorization_sha256"] != authorization_sha256:
        raise CalibrationRepairError("authorization does not match attempt")
    games = _validated_games(attempt)
    old_identity_sha = _canonical_hash(old_identity)
    if {item["old_run_identity_sha256"] for item in games.values()} != {old_identity_sha}:
        raise CalibrationRepairError("game identity hashes are inconsistent")

    archive_receipt = json.loads(archive_receipt_path.read_text())
    if archive_receipt.get("sha") not in archive_receipt.get("key", ""):
        raise CalibrationRepairError("attempt archive receipt is not content-addressed")
    new_identity = json.loads(json.dumps(old_identity))
    new_identity["identity"]["manifest_sha256"] = new_manifest_sha256
    mapping = {
        "schema": "chess-native-ceiling-calibration-repair-adoption/1",
        "authorization": "explicit-user-authorized-serialization-validation-repair",
        "authorization_sha256": authorization_sha256,
        "old_manifest_sha256": old_identity["identity"]["manifest_sha256"],
        "new_manifest_sha256": new_manifest_sha256,
        "old_identity_sha256": old_identity_sha,
        "new_identity_sha256": _canonical_hash(new_identity),
        "attempt_archive": archive_receipt,
        "source_directory": str(attempt),
        "games": games,
        "adopted_game_count": len(games),
        "policy_change": False,
        "record_bytes_rewritten": False,
    }
    mapping["mapping_sha256"] = _canonical_hash(mapping)

    staging = output.with_name(output.name + ".repair-staging")
    live_backup = output.with_name(output.name + "_attempt1_live")
    if staging.exists() or live_backup.exists():
        raise CalibrationRepairError("repair staging/backup already exists; inspect before retry")
    (staging / "games").mkdir(parents=True)
    for game_id in games:
        for suffix in (".json", ".receipt.json"):
            shutil.copy2(attempt / "games" / f"{game_id}{suffix}",
                         staging / "games" / f"{game_id}{suffix}")
    incomplete = staging / "attempt1_incomplete"
    incomplete.mkdir()
    adopted_names = {f"{game_id}.json" for game_id in games}
    adopted_names |= {f"{game_id}.receipt.json" for game_id in games}
    for source in sorted((attempt / "games").iterdir()):
        if source.is_file() and source.name not in adopted_names:
            shutil.copy2(source, incomplete / source.name)

    # Keep the old identity in place until the collector verifies the adoption
    # mapping against both identities, then atomically advances it itself.
    shutil.copy2(attempt / "identity.json", staging / "identity.json")
    write_json_atomic(str(staging / "repair_adoption.json"), mapping)
    state = {
        "mode": "calibration", "status": "incomplete", "total_games": 704,
        "sealed_games": len(games),
        "game_sha256": {key: value["game_sha256"] for key, value in games.items()},
        "receipt_sha256": {key: value["receipt_sha256"] for key, value in games.items()},
        "identity_hash": old_identity_sha,
        "repair_mapping_sha256": mapping["mapping_sha256"],
    }
    write_json_atomic(str(staging / "state.json"), state)
    if output.exists():
        os.replace(output, live_backup)
    os.replace(staging, output)
    return mapping


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Adopt valid calibration attempt-1 games")
    parser.add_argument("--attempt-dir", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--new-manifest-sha256", required=True)
    parser.add_argument("--authorization-sha256", required=True)
    parser.add_argument("--archive-receipt", required=True)
    args = parser.parse_args(argv)
    result = prepare_repair(
        args.attempt_dir, args.output_dir,
        new_manifest_sha256=args.new_manifest_sha256,
        authorization_sha256=args.authorization_sha256,
        archive_receipt_path=args.archive_receipt,
    )
    print(json.dumps({"adopted": result["adopted_game_count"],
                      "mapping_sha256": result["mapping_sha256"]}, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())