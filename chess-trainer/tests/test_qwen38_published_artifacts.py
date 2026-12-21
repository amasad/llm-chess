"""Regression checks for the published exact-checkpoint decision record."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

from chess_trainer import qwen38_finalize


RESEARCH = Path(__file__).resolve().parents[1] / "docs" / "research"


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def test_published_result_is_exact_strict_and_torn_down():
    result = json.loads((RESEARCH / "qwen38_hf_results.json").read_text())
    assert result["model"]["model_id"] == "Qwen/Qwen3.8-27B"
    assert (
        result["model"]["model_revision"]
        == "1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0"
    )
    assert result["decision"]["verdict"] == "no_go"
    assert result["position_pack"]["sha256"] == (
        "0a8ba2b63d3ee5add119dfd199d48a99259073360a866b8c9ee65cd31d5832e6"
    )
    assert set(result["position_metrics"]) == {
        "terse_greedy",
        "terse_sampled",
        "cot_greedy",
        "cot_sampled",
    }
    assert all(
        arm["positions"] == 50
        for arm in result["position_metrics"].values()
    )
    assert result["teacher_forced_legal_set_smoke"][
        "shipped_policy_parity_claimed"
    ] is False
    for arm in result["completion_games"]["arms"].values():
        assert arm["strict_no_fallback_policy"] is True
        assert arm["fallback_moves_played"] == 0
        assert arm["completion_rate"] == 0
        assert all(
            game["forfeit_reason"] == "illegal_or_unparseable"
            for game in arm["outcomes"]
        )
    assert result["safety"]["temporary_inference_resource_removed"] is True
    assert result["safety"]["post_teardown_burn_usd_per_hour"] == 0
    assert result["safety"]["checkpoint_promoted"] is False
    assert result["safety"]["serving_default_changed"] is False


def test_canonical_transcript_excludes_discarded_game_attempt():
    result = json.loads((RESEARCH / "qwen38_hf_results.json").read_text())
    transcript = RESEARCH / result["transcripts"]["path"]
    rows = [
        json.loads(line)
        for line in transcript.read_text().splitlines()
        if line.strip()
    ]
    assert len(rows) == result["transcripts"]["records"] == 223
    assert _sha256(transcript) == result["transcripts"]["sha256"]
    assert sum(row["phase"] == "position_pack" for row in rows) == 200
    assert sum(row["phase"] == "capability_smoke" for row in rows) == 1
    assert sum(row["phase"] == "completion_game" for row in rows) == 22
    assert result["transcripts"]["discarded_non_strict_game_records"] == 31


def test_published_provenance_and_token_accounting_are_consistent():
    result = json.loads((RESEARCH / "qwen38_hf_results.json").read_text())
    provenance = RESEARCH / result["provenance"]["path"]
    assert _sha256(provenance) == result["provenance"]["sha256"]
    assert result["provenance"]["all_files_match"] is True
    assert result["provenance"]["all_weight_shards_present"] is True
    usage = result["token_usage"]
    assert usage["overall"]["calls"] == result["transcripts"]["records"]
    assert usage["overall"]["total_tokens"] == (
        usage["overall"]["prompt_tokens"]
        + usage["overall"]["completion_tokens"]
    )
    for segment in result["run_segments"].values():
        assert _sha256(RESEARCH / segment["results_path"]) == (
            segment["results_sha256"]
        )
        assert _sha256(RESEARCH / segment["transcripts_path"]) == (
            segment["transcripts_sha256"]
        )
    teardown = result["resource_teardown"]
    assert _sha256(RESEARCH / teardown["path"]) == teardown["sha256"]
    teardown_record = json.loads((RESEARCH / teardown["path"]).read_text())
    assert teardown_record["post_termination_instances"] == []
    assert teardown_record["post_termination_burn_usd_per_hour"] == 0
    raw_teardown = RESEARCH / teardown["raw_capture_path"]
    assert _sha256(raw_teardown) == teardown["raw_capture_sha256"]
    raw_record = json.loads(raw_teardown.read_text())
    assert raw_record["post_status_response"]["instances"] == []
    assert raw_record["post_status_response"]["burn_usd_per_hour"] == 0


def test_committed_finalizer_reproduces_canonical_artifacts(tmp_path):
    args = SimpleNamespace(
        position_results=RESEARCH / "qwen38_hf_position_segment_results.json",
        position_transcripts=(
            RESEARCH / "qwen38_hf_position_segment_transcripts.jsonl"
        ),
        strict_games_results=(
            RESEARCH / "qwen38_hf_strict_games_segment_results.json"
        ),
        strict_games_transcripts=(
            RESEARCH / "qwen38_hf_strict_games_segment_transcripts.jsonl"
        ),
        token_usage=RESEARCH / "qwen38_hf_token_usage.json",
        provenance=RESEARCH / "qwen38_hf_provenance.json",
        teardown=RESEARCH / "qwen38_lambda_teardown.json",
        output_dir=tmp_path,
    )
    regenerated = qwen38_finalize.finalize(args)
    published = json.loads((RESEARCH / "qwen38_hf_results.json").read_text())
    assert regenerated == published
    assert (
        (tmp_path / "qwen38_hf_transcripts.jsonl").read_bytes()
        == (RESEARCH / "qwen38_hf_transcripts.jsonl").read_bytes()
    )
    assert (
        (tmp_path / "qwen38_hf_results.json").read_bytes()
        == (RESEARCH / "qwen38_hf_results.json").read_bytes()
    )