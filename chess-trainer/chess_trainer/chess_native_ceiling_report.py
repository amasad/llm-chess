"""Offline replay, calibration admission gate and one final native ceiling analysis."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import statistics
import time

from chess_trainer.pointer_file import write_json_atomic
from chess_trainer.chess_native_ceiling_games import validate_game_record
from chess_trainer import chess_native_ceiling_analysis as analysis

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "artifacts/native_ceiling"
DOCS = ROOT / "docs/research/chess_native_reference/ceiling"


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_sealed(mode):
    directory = OUT / mode
    completion_path = directory / "completion.json"
    completion = json.loads(completion_path.read_text())
    records = []
    for entry in completion["games"]:
        path = directory / "games" / f"{entry['game_id']}.json"
        if sha(path) != entry["sha256"]:
            raise RuntimeError(f"sealed {mode} game changed")
        receipt = json.loads(path.with_suffix(".receipt.json").read_text())
        if receipt["sha"] != entry["sha256"] or receipt["bytes"] != path.stat().st_size:
            raise RuntimeError("immutable archive receipt mismatch")
        if sha(path.with_suffix(".receipt.json")) != entry.get("receipt_sha256"):
            raise RuntimeError("receipt was changed after collection")
        record = json.loads(path.read_text())
        if not record["complete"]:
            raise RuntimeError("incomplete record in sealed evidence")
        validate_game_record(record)
        records.append(record)
    return records, sha(completion_path)


def analysis_row(record):
    """Map board-result and actor color to the nominated side, never White by default."""
    mode = record["mode"]
    color = record["candidate_color"] if mode == "candidate" else record["lower_color"]
    result = record["result"]
    if result == "1/2-1/2":
        perspective = "draw"
    elif result in ("1-0", "0-1"):
        winning_color = "white" if result == "1-0" else "black"
        perspective = "win" if color == winning_color else "loss"
    else:
        raise RuntimeError("unknown board result")
    base = {"opening_id": record["opening_id"], "family_id": record["family_id"],
            "result": perspective, "termination": record["terminal_reason"],
            "capped": record["terminal_reason"] == "post_history_ply_cap"}
    if mode == "candidate":
        return {**base, "rung": record["group"], "model_is_white": color == "white"}
    return {**base, "low": record["group"][0], "high": record["group"][1],
            "low_is_white": color == "white"}


def calibration_gate(manifest):
    from chess_trainer.chess_native_ceiling_host import validate_execution_manifest
    validated = validate_execution_manifest(manifest)
    records, completion_hash = load_sealed("calibration")
    rows = [analysis_row(record) for record in records]
    plan, openings = analysis._read_design(None)
    normal, _, completeness = analysis._normalise(rows, [], plan, openings)
    if len(normal) != 704:
        raise RuntimeError("local calibration incomplete")
    families = {row["family"]: 1 for row in normal}
    ratings = analysis._fit_calibration(normal, families)
    passed = bool(ratings and min(ratings.values()) < 2000 < max(ratings.values()))
    gate = {"schema": "chess-native-ceiling-calibration-gate/1", "passed": passed,
            "completed_games": len(normal), "calibration_completion_sha256": completion_hash,
            "panel": {"below_2000": bool(ratings and min(ratings.values()) < 2000),
                      "above_2000": bool(ratings and max(ratings.values()) > 2000)},
            "manifest_sha256": validated["manifest_sha256"],
            "calibrated_rungs": ratings, "scope": "internal coordinate, not human ratings",
            "candidate_calls": 0, "created_at_unix": time.time()}
    write_json_atomic(str(OUT / "calibration_gate.json"), gate)
    if not passed:
        raise RuntimeError("calibration does not support a panel spanning internal 2000")
    return gate


def latency_summary(records):
    values = [p["native_latency_seconds"] for r in records for p in r["plies"]
              if p["actor"] == "candidate"]
    if any(v is None or v < 0 for v in values):
        raise RuntimeError("missing native-only latency")
    ordered = sorted(values)
    def percentile(p):
        return ordered[min(len(ordered)-1, int((len(ordered)-1)*p))] if ordered else None
    whole = sum(p["elapsed_seconds"] for r in records for p in r["plies"])
    return {"native_moves": len(values), "native_mean_seconds":
            statistics.mean(values) if values else None,
            "native_p50_seconds": percentile(.5), "native_p95_seconds": percentile(.95),
            "native_total_seconds": sum(values), "total_actor_elapsed_seconds": whole,
            "note": "Native durations include device synchronization; actor elapsed includes "
                    "network/opponent calls. Neither sum equals complete orchestration wall time."}


def finalize(manifest):
    from chess_trainer.chess_native_ceiling_host import validate_execution_manifest, host_state
    from chess_trainer.chess_native_ceiling_store import put_bytes
    validated = validate_execution_manifest(manifest)
    cal, cal_hash = load_sealed("calibration")
    cand, cand_hash = load_sealed("candidate")
    budget = host_state()
    if any(h.get("state") != "terminated_verified" for h in budget["hosts"]):
        raise RuntimeError("independent paid-host teardown not verified")
    if budget["retained_usd"] > 25 or budget["retained_host_hours"] > 12:
        raise RuntimeError("execution exceeded authorized host bounds")
    result_path = DOCS / "execution_results.json"
    if result_path.exists():
        raise RuntimeError("final analysis already sealed; do not re-analyze")
    result = analysis.analyze_ceiling(
        [analysis_row(r) for r in cal], [analysis_row(r) for r in cand], sealed=True)
    result.update(manifest_sha256=validated["manifest_sha256"],
                  calibration_completion_sha256=cal_hash,
                  candidate_completion_sha256=cand_hash,
                  all_games_independently_replayed=True,
                  latency=latency_summary(cand), host_accounting=budget,
                  origin="External DeepMind Searchless Chess 270M; not improved Qwen or project-trained weights")
    write_json_atomic(str(result_path), result)
    receipt = put_bytes(result_path.read_bytes(), "native-ceiling/final-report")
    write_json_atomic(str(DOCS / "execution_results.receipt.json"), receipt)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["calibration-gate", "finalize"])
    parser.add_argument("--manifest", required=True)
    args = parser.parse_args()
    result = calibration_gate(args.manifest) if args.mode == "calibration-gate" else finalize(args.manifest)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()