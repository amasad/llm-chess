"""Deterministically assemble the canonical Qwen 3.8 audit evidence.

The expensive position run and the corrected strict-game run are retained as
separate immutable segments.  This finalizer validates their identity and
scope, combines only the valid transcript records, and writes the published
schema-2 result.  It performs no inference.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
from collections import Counter
from pathlib import Path

from chess_trainer.qwen38_hf_eval import (
    MODEL_ID,
    MODEL_REVISION,
    PACK_SHA256,
    PROVENANCE_MANIFEST_SHA256,
)


def file_sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _load_json(path: str | Path) -> dict:
    return json.loads(Path(path).read_text())


def _load_jsonl(path: str | Path) -> list[dict]:
    return [
        json.loads(line)
        for line in Path(path).read_text().splitlines()
        if line.strip()
    ]


def _write_json(path: Path, value: dict) -> None:
    path.write_text(
        json.dumps(value, sort_keys=True, indent=2, allow_nan=False) + "\n"
    )


def _validate_model(result: dict, *, label: str) -> None:
    model = result.get("model", {})
    if model.get("model_id") != MODEL_ID:
        raise RuntimeError(f"{label} model ID is not the exact target")
    if model.get("model_revision") != MODEL_REVISION:
        raise RuntimeError(f"{label} model revision is not the pinned target")
    if model.get("quantization") is not None or model.get("adapter") is not None:
        raise RuntimeError(f"{label} used quantization or an adapter")


def _source_record(
    result_path: Path,
    transcript_path: Path,
    rows: list[dict],
    result: dict,
) -> dict:
    return {
        "results_path": result_path.name,
        "results_sha256": file_sha256(result_path),
        "transcripts_path": transcript_path.name,
        "transcripts_sha256": file_sha256(transcript_path),
        "records": len(rows),
        "started_at_utc": result["started_at_utc"],
        "completed_at_utc": result["completed_at_utc"],
    }


def _validate_declared_transcript(
    result: dict,
    transcript_path: Path,
    rows: list[dict],
    *,
    label: str,
) -> None:
    declared = result.get("transcripts", {})
    if declared.get("path") != transcript_path.name:
        raise RuntimeError(f"{label} transcript path does not match its result")
    if declared.get("sha256") != file_sha256(transcript_path):
        raise RuntimeError(f"{label} transcript hash does not match its result")
    if declared.get("records") != len(rows):
        raise RuntimeError(f"{label} transcript record count does not match its result")


def finalize(args: argparse.Namespace) -> dict:
    position_result_path = Path(args.position_results)
    position_transcript_path = Path(args.position_transcripts)
    strict_result_path = Path(args.strict_games_results)
    strict_transcript_path = Path(args.strict_games_transcripts)
    token_usage_path = Path(args.token_usage)
    provenance_path = Path(args.provenance)
    teardown_path = Path(args.teardown)

    position = _load_json(position_result_path)
    strict = _load_json(strict_result_path)
    token_usage = _load_json(token_usage_path)
    provenance = _load_json(provenance_path)
    teardown = _load_json(teardown_path)
    position_rows = _load_jsonl(position_transcript_path)
    strict_rows = _load_jsonl(strict_transcript_path)

    _validate_model(position, label="position segment")
    _validate_model(strict, label="strict-game segment")
    _validate_declared_transcript(
        position,
        position_transcript_path,
        position_rows,
        label="position segment",
    )
    _validate_declared_transcript(
        strict,
        strict_transcript_path,
        strict_rows,
        label="strict-game segment",
    )
    if position.get("position_pack", {}).get("sha256") != PACK_SHA256:
        raise RuntimeError("position segment frozen-pack hash mismatch")
    if set(position.get("position_metrics", {})) != {
        "terse_greedy",
        "terse_sampled",
        "cot_greedy",
        "cot_sampled",
    }:
        raise RuntimeError("position segment is missing a decode arm")
    if any(metrics.get("positions") != 50 for metrics in position["position_metrics"].values()):
        raise RuntimeError("position segment arms are not matched 50-position runs")
    if len(position_rows) != 201:
        raise RuntimeError("position segment must contain 200 positions plus one smoke")
    if sum(row.get("phase") == "position_pack" for row in position_rows) != 200:
        raise RuntimeError("position transcript has an invalid position count")
    if sum(row.get("phase") == "capability_smoke" for row in position_rows) != 1:
        raise RuntimeError("position transcript has an invalid smoke count")
    if any(row.get("phase") == "completion_game" for row in position_rows):
        raise RuntimeError("discarded non-strict games remain in the position segment")
    position_counts = Counter(
        (row.get("interface"), row.get("policy"))
        for row in position_rows
        if row.get("phase") == "position_pack"
    )
    expected_position_arms = {
        ("terse", "greedy"): 50,
        ("terse", "sampled"): 50,
        ("cot", "greedy"): 50,
        ("cot", "sampled"): 50,
    }
    if position_counts != expected_position_arms:
        raise RuntimeError("position transcript arm decomposition is not matched")
    if len(strict_rows) != 22 or any(
        row.get("phase") != "completion_game" for row in strict_rows
    ):
        raise RuntimeError("strict-game transcript has an unexpected scope")
    if set(strict.get("completion_games", {}).get("arms", {})) != {
        "terse_greedy",
        "terse_sampled",
        "cot_greedy",
        "cot_sampled",
    }:
        raise RuntimeError("strict-game segment is missing a decode arm")
    for arm in strict["completion_games"]["arms"].values():
        if not arm.get("strict_no_fallback_policy"):
            raise RuntimeError("strict-game segment permits fallback")
        if arm.get("fallback_moves_played") != 0:
            raise RuntimeError("strict-game segment played fallback moves")
    strict_counts = Counter(
        (row.get("interface"), row.get("policy")) for row in strict_rows
    )
    expected_strict_counts = Counter()
    for arm_name, arm in strict["completion_games"]["arms"].items():
        interface, policy = arm_name.split("_", maxsplit=1)
        expected_strict_counts[(interface, policy)] = sum(
            outcome["model_moves"] for outcome in arm["outcomes"]
        )
    if strict_counts != expected_strict_counts:
        raise RuntimeError("strict-game transcript does not match game model-move counts")
    if file_sha256(provenance_path) != PROVENANCE_MANIFEST_SHA256:
        raise RuntimeError("provenance manifest hash is not the pinned manifest")
    if (
        provenance.get("model_id") != MODEL_ID
        or provenance.get("requested_revision") != MODEL_REVISION
        or not provenance.get("all_files_match")
        or not provenance.get("all_weight_shards_present")
    ):
        raise RuntimeError("provenance manifest does not prove the exact checkpoint")
    if teardown.get("post_termination_instances") != []:
        raise RuntimeError("teardown evidence still lists an active instance")
    if teardown.get("post_termination_burn_usd_per_hour") != 0:
        raise RuntimeError("teardown evidence does not show zero burn")
    raw_capture_path = teardown_path.parent / teardown["raw_capture_path"]
    if teardown.get("raw_capture_sha256") != file_sha256(raw_capture_path):
        raise RuntimeError("teardown raw capture hash does not match its summary")
    raw_capture = _load_json(raw_capture_path)
    if raw_capture.get("instance_id") != teardown.get("instance_id"):
        raise RuntimeError("teardown raw capture has a different instance ID")
    if raw_capture.get("post_status_response", {}).get("instances") != []:
        raise RuntimeError("raw teardown status still lists an active instance")
    if raw_capture.get("post_status_response", {}).get("burn_usd_per_hour") != 0:
        raise RuntimeError("raw teardown status does not show zero burn")

    combined_rows = position_rows + strict_rows
    if token_usage.get("overall", {}).get("calls") != len(combined_rows):
        raise RuntimeError("token accounting does not cover the canonical calls")

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    transcript_path = output_dir / "qwen38_hf_transcripts.jsonl"
    transcript_path.write_text(
        "".join(
            json.dumps(row, sort_keys=True, separators=(",", ":"), allow_nan=False)
            + "\n"
            for row in combined_rows
        )
    )

    canonical = copy.deepcopy(position)
    canonical.pop("segment_kind", None)
    canonical.pop("discarded_original_game_records", None)
    canonical.pop("discard_reason", None)
    canonical["schema_version"] = 2
    canonical["run_kind"] = "untouched_exact_upstream_checkpoint_no_project_training"
    canonical["completed_at_utc"] = strict["completed_at_utc"]
    canonical["completion_games"] = strict["completion_games"]
    canonical["token_usage"] = token_usage
    scoring = canonical["teacher_forced_legal_set_smoke"]
    scoring["shipped_policy_parity_claimed"] = False
    scoring["scope"] = (
        "capability smoke only; not an unassisted greedy result and not a "
        "shipped-policy parity claim"
    )
    for metrics in canonical["position_metrics"].values():
        count = metrics["positions"]
        legal = round(metrics["legal_rate"] * count)
        strict_count = round(metrics["strict_format_ok_rate"] * count)
        metrics.update({
            "legal_count": legal,
            "strict_format_ok_count": strict_count,
            "move_quality_denominator": "legal outputs only",
            "move_quality_count": legal,
            "invalid_outputs_excluded_from_move_quality": count - legal,
        })
    canonical["transcripts"] = {
        "path": transcript_path.name,
        "sha256": file_sha256(transcript_path),
        "records": len(combined_rows),
        "position_and_smoke_records": len(position_rows),
        "strict_game_records": len(strict_rows),
        "discarded_non_strict_game_records": 31,
        "discard_reason": (
            "the first game loop allowed CoT parser recovery despite claiming "
            "strict no-fallback; all such game records were replaced"
        ),
    }
    canonical["provenance"] = {
        "path": provenance_path.name,
        "sha256": file_sha256(provenance_path),
        "all_files_match": True,
        "all_weight_shards_present": True,
    }
    canonical["run_segments"] = {
        "positions_and_capability_smoke": _source_record(
            position_result_path,
            position_transcript_path,
            position_rows,
            position,
        ),
        "strict_completion_games": _source_record(
            strict_result_path,
            strict_transcript_path,
            strict_rows,
            strict,
        ),
    }
    canonical["resource_teardown"] = {
        "path": teardown_path.name,
        "sha256": file_sha256(teardown_path),
        "raw_capture_path": raw_capture_path.name,
        "raw_capture_sha256": file_sha256(raw_capture_path),
        "verified": True,
    }
    canonical["decision"] = {
        "verdict": "no_go",
        "evidence_class": (
            "sufficient evidence for no follow-up on this exact checkpoint "
            "under the tested raw project interfaces"
        ),
        "reason": (
            "terse was 0% legal, CoT reached only 12% greedy / 22% sampled "
            "legality, and all four strict game arms completed 0 of 2 games"
        ),
        "recommended_follow_up": None,
    }
    canonical["cost"] = teardown["cost"]
    canonical["safety"].update({
        "temporary_inference_resource_removed": True,
        "post_teardown_burn_usd_per_hour": 0,
        "parser_recovery_used_for_strict_games": False,
    })
    canonical["finalizer"] = {
        "module": "chess_trainer.qwen38_finalize",
        "source_sha256": file_sha256(__file__),
    }
    result_path = output_dir / "qwen38_hf_results.json"
    _write_json(result_path, canonical)
    return canonical


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--position-results", required=True)
    parser.add_argument("--position-transcripts", required=True)
    parser.add_argument("--strict-games-results", required=True)
    parser.add_argument("--strict-games-transcripts", required=True)
    parser.add_argument("--token-usage", required=True)
    parser.add_argument("--provenance", required=True)
    parser.add_argument("--teardown", required=True)
    parser.add_argument("--output-dir", required=True)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    result = finalize(parse_args(argv))
    print(json.dumps({
        "result": "qwen38_hf_results.json",
        "transcript": result["transcripts"],
        "decision": result["decision"],
    }, sort_keys=True, indent=2))


if __name__ == "__main__":
    main()