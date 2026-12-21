import hashlib
import json
from pathlib import Path

import chess
import pytest

from chess_trainer.qwen38_native_prepare import estimate, verify_upstream
from chess_trainer.qwen38_native_protocol import (
    CONDITIONS, committed_move, game_screen, measure, summarize,
)


def test_only_final_commitments_count():
    assert committed_move("\n\n", "raw_terse") is None
    assert committed_move("e2e4", "raw_terse") == "e2e4"
    assert committed_move("<move>e2e4</move>", "native_thinking") is None
    assert committed_move("Consider <move>d2d4</move> and", "native_thinking") is None
    assert committed_move("analysis</think>\n<move>e2e4</move><|im_end|>",
                          "native_thinking") == "e2e4"
    assert committed_move("<move>e2e4</move><|endoftext|>", "native_direct") == "e2e4"
    assert committed_move("Maybe e2e4 then <move>e2e4</move> done", "native_direct") is None
    assert committed_move("<move>e2e4</move><move>d2d4</move>", "raw_cot") is None


def test_constrained_legality_is_not_unassisted():
    board = chess.Board()
    row = dict(id="test", fen=board.fen(), moves={m.uci(): 0 for m in board.legal_moves})
    response = dict(argmax_move="e2e4", prompt_tokens=1000, completion_tokens=100,
                    latency_seconds=1)
    record = measure(row, response, CONDITIONS[-1])
    result = summarize([record], constrained=True)
    assert result["unassisted_legal_rate"] is None
    assert result["committed_move_rate"] is None
    assert result["constrained_selection_legal_rate"] == 1
    assert result["teacher_forced_repeated_prompt_tokens"] == 1000
    assert result["teacher_forced_candidate_tokens"] == 100
    assert result["completion_tokens"] == 0
    assert "prompt_tokens" not in result
    assert not game_screen(result)["promising"]
    row["moves"].pop("e2e4")
    with pytest.raises(ValueError, match="exactly"):
        measure(row, response, CONDITIONS[-1])


def test_failed_outputs_not_disguised_as_good_moves():
    board = chess.Board()
    row = dict(id="test", fen=board.fen(), moves={m.uci(): 0 for m in board.legal_moves})
    response = dict(completion="<move>a1a8</move>", prompt_tokens=100, completion_tokens=8,
                    latency_seconds=1, stop_reason="length")
    result = summarize([measure(row, response, CONDITIONS[2])], constrained=False)
    assert result["committed_move_rate"] == 1
    assert result["unassisted_legal_rate"] == 0
    assert result["mean_regret_cp"] is None
    assert result["invalid_excluded"] == 1
    assert result["length_limit_rate"] == 1
    assert result["prompt_tokens"] == 100
    assert result["completion_tokens"] == 8
    assert not any(key.startswith("teacher_forced_") for key in result)


@pytest.mark.parametrize("count", [0, 2])
def test_scoring_totals_never_count_as_generated_completions(count):
    board = chess.Board()
    row = dict(id="test", fen=board.fen(), moves={m.uci(): 0 for m in board.legal_moves})
    response = dict(argmax_move="e2e4", prompt_tokens=1000, completion_tokens=100,
                    latency_seconds=1)
    record = measure(row, response, CONDITIONS[-1])
    result = summarize([record] * count, constrained=True)
    assert result["teacher_forced_repeated_prompt_tokens"] == 1000 * count
    assert result["teacher_forced_candidate_tokens"] == 100 * count
    assert result["completion_tokens"] == 0
    assert "prompt_tokens" not in result


def test_saved_smoke_summary_replays_with_separate_scoring_tokens():
    from chess_trainer.qwen38_native_run import build_summary

    research = Path(__file__).resolve().parents[1] / "docs/research/qwen38_native"
    records = [
        json.loads(line)
        for line in (research / "smoke/transcript.jsonl").read_text().splitlines()
    ]
    summary = build_summary(records, phase="smoke")
    saved = json.loads((research / "smoke/summary.json").read_text())
    final = json.loads((research / "smoke_result.json").read_text())
    assert summary == saved
    assert hashlib.sha256((research / "smoke/summary.json").read_bytes()).hexdigest() == (
        final["evidence_sha256"]["summary"]
    )
    metrics = [arm["metrics"] for arm in summary["arms"].values()]
    assert sum(m["completion_tokens"] for m in metrics) == final["generated_completion_tokens"]
    assert sum(m.get("prompt_tokens", 0) for m in metrics) == final["generated_prompt_tokens"]
    constrained = summary["arms"]["native_legal_argmax"]["metrics"]
    for key in ("teacher_forced_candidate_tokens", "teacher_forced_repeated_prompt_tokens"):
        assert constrained[key] == final[key]


def test_batch_summary_uses_only_batch_token_accounting():
    from chess_trainer.qwen38_native_run import build_summary

    board = chess.Board()
    row = dict(id="test", fen=board.fen(), moves={m.uci(): 0 for m in board.legal_moves})
    records = []
    for condition in (CONDITIONS[0], CONDITIONS[-1]):
        for segment, tokens in (("smoke", 999), ("batch", 10)):
            response = dict(completion="e2e4", argmax_move="e2e4", prompt_tokens=tokens,
                            completion_tokens=tokens, latency_seconds=1)
            records.append(dict(segment=segment, condition_id=condition["id"],
                                measurement=measure(row, response, condition)))
    arms = build_summary(records, phase="positions")["arms"]
    assert arms["raw_terse_greedy"]["metrics"]["completion_tokens"] == 10
    assert arms["raw_terse_greedy"]["metrics"]["prompt_tokens"] == 10
    constrained = arms["native_legal_argmax"]["metrics"]
    assert constrained["completion_tokens"] == 0
    assert constrained["teacher_forced_candidate_tokens"] == 10
    assert constrained["teacher_forced_repeated_prompt_tokens"] == 10


def test_cost_has_full_token_and_setup_accounting():
    smoke = estimate(0, 2.29)
    full = estimate(120, 2.29)
    assert smoke["max_completion_tokens"] == 3 * sum(c["max_new_tokens"] for c in CONDITIONS)
    assert smoke["conservative_wall_hours"] < 4
    assert smoke["all_in_estimate_usd"] < 12
    assert full["conservative_wall_hours"] > 24
    assert full["teacher_forced_total_token_bound"] > full["generation_prompt_token_bound"]
    assert not full["optional_games_included"]


def test_upstream_native_artifacts_are_independently_pinned():
    manifest = verify_upstream()
    assert len(manifest["files"]) == 3
    assert manifest["original_weight_manifest_sha256"]