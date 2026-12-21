"""Independent, offline audit of native-reference evidence, never a model runner.

Consumes the immutable tar, not the report's reconstruction function. Does not
extract or execute archived code. Missing full transcripts fail corroboration,
even if every checksum and every reported W/D/L count agrees.
"""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import io
import json
from pathlib import Path, PurePosixPath
import tarfile

import chess


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def verified_members(data: bytes, entries: list[dict]) -> dict[str, bytes]:
    expected = {entry["path"]: entry for entry in entries}
    if len(expected) != len(entries):
        raise ValueError("duplicate manifest path")
    result = {}
    with tarfile.open(fileobj=io.BytesIO(data), mode="r:gz") as archive:
        for member in archive:
            name = member.name
            path = PurePosixPath(name)
            if path.is_absolute() or ".." in path.parts or not member.isfile():
                raise ValueError(f"unsafe archive member: {name}")
            if name not in expected or name in result:
                raise ValueError(f"unexpected/duplicate archive member: {name}")
            entry = expected[name]
            if member.size != entry["bytes"]:
                raise ValueError(f"member size mismatch: {name}")
            stream = archive.extractfile(member)
            assert stream is not None
            body = stream.read()
            if sha(body) != entry["sha256"]:
                raise ValueError(f"member digest mismatch: {name}")
            result[name] = body
    if result.keys() != expected.keys():
        raise ValueError("missing archive members")
    return result


def inspect_phase(games: dict, openings: list[dict], repetitions: int,
                  max_plies: int) -> dict:
    """Check arithmetic and opening legality, explicitly not absent game plies."""
    expected = {
        f"{op['id']}-r{rep:02d}-{color}:{arm}"
        for op in openings for rep in range(repetitions)
        for color in ("w", "b") for arm in ("candidate", "incumbent")
    }
    errors = []
    if set(games) != expected:
        errors.append("scenario coverage mismatch")
    boards = {}
    for op in openings:
        board = chess.Board()
        for uci in op["moves"]:
            move = chess.Move.from_uci(uci)
            if move not in board.legal_moves:
                raise ValueError(f"illegal opening {op['id']}: {uci}")
            board.push(move)
        boards[op["id"]] = board
    counts = {arm: Counter() for arm in ("candidate", "incumbent")}
    colors = {arm: {"white": Counter(), "black": Counter()} for arm in counts}
    caps = {arm: Counter() for arm in counts}
    first_moves_checked = 0
    missing = 0
    total_plies = Counter()
    model_plies = Counter()
    for key, record in games.items():
        scenario, arm = key.split(":")
        opening_id, _, color = scenario.split("-")
        result = record["result"]
        board = boards[opening_id]
        is_white = color == "w"
        if (record["scenario_id"] != scenario or record["side"] != arm
                or record["opening_cluster_id"] != opening_id):
            errors.append(f"{key}: identity mismatch")
        plies = result["plies"]
        moves = result["move_uci"]
        expected_model_moves = (plies + int(board.turn == is_white)) // 2
        if not 0 <= plies <= max_plies:
            errors.append(f"{key}: invalid ply count")
        if len(moves) != result["model_moves"] or len(moves) != expected_model_moves:
            errors.append(f"{key}: model/total ply accounting mismatch")
        for uci in moves:
            chess.Move.from_uci(uci)  # syntax only, NOT legal-transition proof
        if board.turn == is_white and moves:
            first_moves_checked += 1
            if chess.Move.from_uci(moves[0]) not in board.legal_moves:
                errors.append(f"{key}: illegal first model move")
        if result["result"] not in ("win", "draw", "loss", "illegal"):
            errors.append(f"{key}: unknown result")
        if result["fallback_moves"]:
            errors.append(f"{key}: fallback/forfeit present")
        counts[arm][result["result"]] += 1
        colors[arm]["white" if is_white else "black"][result["result"]] += 1
        if plies == max_plies:
            caps[arm][result["result"]] += 1
        total_plies[arm] += plies
        model_plies[arm] += len(moves)
        if not all(k in result for k in ("all_moves_uci", "final_fen", "termination")):
            missing += 1
    return {
        "records": len(games), "reported_wdl_recount": counts,
        "reported_wdl_by_model_color": colors,
        "total_plies": total_plies, "stored_model_plies": model_plies,
        "records_at_ply_cap_not_proven_cap_adjudications": caps,
        "opening_transitions_legal": True,
        "first_model_moves_independently_legal": first_moves_checked,
        "records_missing_complete_transcript_or_terminal_evidence": missing,
        "arithmetic_discrepancies": errors,
        "legal_game_transitions_verified": False,
        "outcome_and_terminal_reason_verified": False,
        "caveat": "Counts are reported labels, not independently verified chess outcomes.",
    }


def audit(archive_path: Path, manifest_path: Path) -> dict:
    manifest = json.loads(manifest_path.read_text())
    data = archive_path.read_bytes()
    if len(data) != manifest["bytes"] or sha(data) != manifest["sha256"]:
        raise ValueError("outer archive identity mismatch")
    members = verified_members(data, manifest["files"])
    root = "chess-trainer/docs/research/chess_native_reference/"
    decode = lambda path: json.loads(members[path])
    inputs = decode(root + "execution_inputs/manifest.json")
    nested = members[root + "execution_inputs/inputs.tar.gz"]
    if sha(nested) != inputs["archive_sha256"]:
        raise ValueError("nested archive mismatch")
    verified_members(nested, inputs["files"])
    plan_bytes = members[root + "execution_plan.frozen.json"]
    if sha(plan_bytes) != inputs["plan_file_sha256"]:
        raise ValueError("frozen plan mismatch")
    plan = json.loads(plan_bytes)
    suite = decode(root + "suite_inputs.json")
    results = {}
    for phase in ("screen", "confirmation"):
        path = f"chess-trainer/artifacts/chess_native_reference/native_270m.progress.{phase}.json"
        progress = decode(path)
        if (progress["identity"]["plan_sha256"] != plan["plan_sha256"]
                or progress["identity"]["scenario_sha256"]
                != plan["suite_design"][phase]["scenario_sha256"]):
            raise ValueError(f"{phase} identity mismatch")
        results[phase] = inspect_phase(
            progress["games"], suite["screen_openings"],
            plan["suite_design"][phase]["repetitions"],
            plan["suite_design"]["max_plies_after_history"],
        )
    return {
        "schema": "native-reference-independent-archive-audit/1",
        "status": "BLOCKED_MISSING_FULL_GAME_EVIDENCE",
        "archive_sha256": sha(data), "archive_members_verified": len(members),
        "nested_instrument_members_verified": len(inputs["files"]),
        "phases": results,
        "no_model_or_engine_execution": True,
        "independently_corroborated": False,
        "strength_or_elo_estimate": None,
        "block": "Opponent moves, final boards and termination reasons were not retained. "
                 "Do not reconstruct missing replies, equate hashes with chess validity, "
                 "or extrapolate Elo from the reported all-win result.",
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(audit(args.archive, args.manifest), indent=2, sort_keys=True))


if __name__ == "__main__":
    main()