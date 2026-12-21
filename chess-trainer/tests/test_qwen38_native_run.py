import hashlib
import json
import time

import chess
import pytest

from chess_trainer import qwen38_native_run as runner


def _hash(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_bundle_verification_is_root_relative_and_fail_closed(tmp_path, monkeypatch):
    root = tmp_path / "root"
    root.mkdir()
    payload = root / "f.txt"
    payload.write_text("frozen")
    bundle = root / "bundle.json"
    bundle.write_text(json.dumps({
        "model_id": "m",
        "model_revision": "r",
        "files": [{"path": "f.txt", "sha256": _hash(payload)}],
    }))
    monkeypatch.setattr(runner, "ROOT", root)

    _, digest = runner.verify_bundle(bundle)
    assert digest == _hash(bundle)

    payload.write_text("changed")
    with pytest.raises(ValueError, match="hash mismatch"):
        runner.verify_bundle(bundle)


def test_approval_is_stage_bundle_and_expiry_bound():
    now = time.time()
    approval = {
        "bundle_sha256": "a" * 64,
        "approved": True,
        "approval_reference": "human-ticket-1",
        "max_all_in_usd": 12,
        "stage": "smoke",
        "expires_at": now + 60,
        "conservative_projection_hours": 0.01,
    }
    assert runner.validate_approval(
        approval, phase="smoke", bundle_sha256="a" * 64, now=now
    )["approved"]

    bad = dict(approval, stage="positions")
    with pytest.raises(ValueError, match="binding mismatch"):
        runner.validate_approval(
            bad, phase="smoke", bundle_sha256="a" * 64, now=now
        )
    with pytest.raises(ValueError, match="keys mismatch"):
        runner.validate_approval(
            dict(approval, surprise=True),
            phase="smoke", bundle_sha256="a" * 64, now=now,
        )


def test_resource_receipt_checks_absolute_ttl_cost_and_evidence(tmp_path):
    now = time.time()
    evidence = tmp_path / "termination.json"
    evidence.write_text('{"verified":true}\n')
    approval = {
        "stage": "smoke",
        "max_all_in_usd": 12,
        "conservative_projection_hours": 0.5,
    }
    receipt = {
        "run_id": "native-smoke-1",
        "instance_id": "gpu-1",
        "launched_at": now - 60,
        "deadline": now + 3600,
        "hourly_usd": 2,
        "prior_spend_usd": 1,
        "noncompute_reserve_usd": 2,
        "self_termination_verified": True,
        "self_termination_evidence_path": str(evidence),
        "self_termination_evidence_sha256": _hash(evidence),
        "max_runtime_seconds": 1800,
    }
    assert runner.validate_resource(receipt, approval, now=now)["instance_id"] == "gpu-1"

    over = dict(receipt, deadline=now + 20_000, max_runtime_seconds=1800)
    with pytest.raises(ValueError, match="cost exceeds"):
        runner.validate_resource(over, approval, now=now)
    with pytest.raises(ValueError, match="rate must be positive"):
        runner.validate_resource(dict(receipt, hourly_usd=0), approval, now=now)


def test_smoke_selection_is_phase_ordered_and_alternates_colors():
    rows = [
        {"id": "z", "phase": "opening", "color": "black"},
        {"id": "b", "phase": "opening", "color": "white"},
        {"id": "c", "phase": "middlegame", "color": "white"},
        {"id": "d", "phase": "middlegame", "color": "black"},
        {"id": "e", "phase": "endgame", "color": "white"},
    ]
    selected = runner.smoke_positions(rows)
    assert [(r["phase"], r["color"]) for r in selected] == [
        ("opening", "white"),
        ("middlegame", "black"),
        ("endgame", "white"),
    ]


def test_scoring_adapter_uses_teacher_forced_accounting_labels():
    adapted = runner._adapt_scoring({
        "accounting": {
            "repeated_prompt_tokens": 123,
            "candidate_tokens": 45,
        }
    })
    assert adapted["prompt_tokens"] == 123
    assert adapted["completion_tokens"] == 45
    assert adapted["scoring_label"] == "teacher_forced_not_generated"


def test_transcript_resume_rejects_torn_duplicate_and_wrong_binding(tmp_path):
    path = tmp_path / "transcript.jsonl"
    bindings = {
        "bundle_sha256": "a" * 64,
        "approval_sha256": "b" * 64,
        "resource_receipt_sha256": "c" * 64,
    }
    row = {
        "schema": "qwen38-native-transcript/1",
        "key": "smoke:p1:c1",
        "segment": "smoke",
        "position_id": "p1",
        "condition_id": "c1",
        "seed": 1,
        **bindings,
        "response": {},
        "measurement": {},
    }
    path.write_text(json.dumps(row) + "\n")
    loaded, keys = runner.load_transcript(path, bindings)
    assert len(loaded) == 1 and keys == {"smoke:p1:c1"}

    path.write_text(json.dumps(row) + "\n" + json.dumps(row) + "\n")
    with pytest.raises(ValueError, match="duplicate"):
        runner.load_transcript(path, bindings)

    path.write_text(json.dumps(row))  # no durable newline means torn append
    with pytest.raises(ValueError, match="torn"):
        runner.load_transcript(path, bindings)


def test_pack_validation_never_passes_labels_to_board_or_runtime():
    board = chess.Board()
    row = {
        "id": "start",
        "fen": board.fen(),
        "moves": {move.uci(): 0 for move in board.legal_moves},
        "phase": "opening",
        "color": "white",
    }
    assert runner.validate_pack({"positions": [row]}) == [row]
    row["moves"].pop(next(iter(row["moves"])))
    with pytest.raises(ValueError, match="exactly cover"):
        runner.validate_pack({"positions": [row]})


def test_resume_schedule_rejects_key_response_condition_disagreement():
    board = chess.Board()
    position = {
        "id": "p1",
        "fen": board.fen(),
        "moves": {move.uci(): 0 for move in board.legal_moves},
        "phase": "opening",
        "color": "white",
    }
    condition = runner.CONDITIONS[0]
    response = {
        "condition_id": "wrong-condition",
        "interface": condition["interface"],
        "completion": "e2e4",
        "decode": {"seed": runner.SEED},
        "prompt_tokens": 1,
        "completion_tokens": 1,
        "latency_seconds": 0.1,
        "stop_reason": "eos",
    }
    record = {
        "key": f"smoke:p1:{condition['id']}",
        "segment": "smoke",
        "position_id": "p1",
        "condition_id": condition["id"],
        "seed": runner.SEED,
        "response": response,
        "measurement": runner.measure(position, response, condition),
    }
    with pytest.raises(ValueError, match="response condition mismatch"):
        runner.validate_resume_schedule([record], [("smoke", position)])


def _three_position_pack():
    board = chess.Board()
    return {
        "positions": [
            {
                "id": f"p{index}",
                "fen": board.fen(),
                "moves": {move.uci(): 0 for move in board.legal_moves},
                "phase": phase,
                "color": color,
            }
            for index, (phase, color) in enumerate([
                ("opening", "white"),
                ("middlegame", "black"),
                ("endgame", "white"),
            ])
        ]
    }


def test_smoke_inspection_rejects_empty_and_random_transcripts(tmp_path, monkeypatch):
    evidence = tmp_path / "evidence"
    evidence.mkdir()
    (evidence / "pack.json").write_text(json.dumps(_three_position_pack()))
    monkeypatch.setattr(runner, "EVIDENCE", evidence)

    empty = tmp_path / "empty.jsonl"
    empty.write_text("")
    with pytest.raises(ValueError, match="exact 3x7"):
        runner._validate_smoke_transcript(empty, bundle_sha256="a" * 64)

    random = tmp_path / "random.jsonl"
    random.write_text('{"anything":true}\n')
    with pytest.raises(ValueError, match="keys mismatch"):
        runner._validate_smoke_transcript(random, bundle_sha256="a" * 64)


def test_inspection_rejects_wrong_named_checks_before_adoption(tmp_path):
    smoke = tmp_path / "smoke.jsonl"
    smoke.write_text("")
    inspection = tmp_path / "inspection.json"
    inspection.write_text(json.dumps({
        "approved": True,
        "approval_reference": "review-1",
        "smoke_transcript_path": str(smoke),
        "smoke_transcript_sha256": _hash(smoke),
        "checks": {"transcripts_inspected": True, "made_up": True},
        "conservative_projection_hours": 1,
        "prior_experiment_spend_usd": 2,
    }))
    with pytest.raises(ValueError, match="frozen true template"):
        runner.validate_inspection(
            inspection,
            {"bundle_sha256": "a" * 64, "conservative_projection_hours": 1},
            {"prior_spend_usd": 2},
        )


def test_smoke_inspection_rejects_two_of_three_native_length_stops(
    tmp_path, monkeypatch
):
    evidence = tmp_path / "evidence"
    evidence.mkdir()
    pack = _three_position_pack()
    (evidence / "pack.json").write_text(json.dumps(pack))
    monkeypatch.setattr(runner, "EVIDENCE", evidence)
    bindings = {
        "bundle_sha256": "a" * 64,
        "approval_sha256": "b" * 64,
        "resource_receipt_sha256": "c" * 64,
    }
    records = []
    for position in pack["positions"]:
        for condition in runner.CONDITIONS:
            interface = condition["interface"]
            if interface == "legal_scoring":
                legal = sorted(position["moves"])
                response = {
                    "policy": "native_direct_teacher_forced_legal_set_argmax",
                    "scoring_label": "teacher_forced_not_generated",
                    "prompt_token_ids": [1],
                    "prompt_tokens": len(legal),
                    "completion_tokens": len(legal),
                    "legal_moves_scored": len(legal),
                    "candidates": [
                        {"move": move, "candidate_token_ids": [2]}
                        for move in legal
                    ],
                    "accounting": {
                        "repeated_prompt_tokens": len(legal),
                        "candidate_tokens": len(legal),
                    },
                    "argmax_move": "e2e4",
                    "latency_seconds": 0.1,
                }
            else:
                completion = (
                    "e2e4" if interface == "raw_terse"
                    else "<move>e2e4</move>" if interface == "raw_cot"
                    else "x</think><move>e2e4</move>"
                    if interface == "native_thinking"
                    else "<move>e2e4</move>"
                )
                native = interface.startswith("native_")
                response = {
                    "condition_id": condition["id"],
                    "interface": interface,
                    "completion": completion,
                    "prompt_token_ids": [1],
                    "completion_token_ids": [2],
                    "prompt_tokens": 1,
                    "completion_tokens": 1,
                    "total_tokens": 2,
                    "latency_seconds": 0.1,
                    "stop_reason": "length" if native else "eos",
                    "decode": {
                        "seed": runner.SEED,
                        "eos_token_ids": [248046, 248044] if native else [0],
                    },
                }
            record = {
                "schema": "qwen38-native-transcript/1",
                "key": f"smoke:{position['id']}:{condition['id']}",
                "segment": "smoke",
                "position_id": position["id"],
                "condition_id": condition["id"],
                "seed": runner.SEED,
                **bindings,
                "response": response,
                "measurement": runner.measure(position, response, condition),
            }
            records.append(record)
    transcript = tmp_path / "smoke.jsonl"
    transcript.write_text("".join(json.dumps(row) + "\n" for row in records))
    with pytest.raises(ValueError, match="at least 2/3"):
        runner._validate_smoke_transcript(
            transcript, bundle_sha256=bindings["bundle_sha256"]
        )