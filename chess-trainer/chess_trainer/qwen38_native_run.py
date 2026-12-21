"""Fail-closed, local-only runner for the frozen Qwen3.8 native screen.

This program does not allocate resources, download weights, call an API, serve
anything, or advance a smoke run to the positions stage.  Its JSON contracts
are intentionally small and strict; launchers remain responsible for checking
the live instance price and actual remaining TTL.  A local approval file cannot
independently prove that a human approved spending in chat: it is a
trusted-operator handoff artifact, to be created only after AskQuestion.  No
approval file is shipped, and receipt checks prevent accidental replay rather
than providing an external authorization service.
"""
from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import math
import os
import signal
import time
from pathlib import Path
from typing import Any

import chess

from chess_trainer import chess_core
from chess_trainer.qwen38_hf_eval import file_sha256
from chess_trainer.qwen38_native_protocol import (
    CONDITIONS,
    SEED,
    game_screen,
    measure,
    summarize,
)
from chess_trainer.qwen38_native_runtime import NativeRuntime
from chess_trainer.run_status import RunStatus


ROOT = Path(__file__).resolve().parents[1]
EVIDENCE = ROOT / "docs/research/qwen38_native"
TEARDOWN_RESERVE_SECONDS = 120
MAX_PROMPT_TOKENS = 4096
MAX_CANDIDATES = 218
MAX_SUFFIX_TOKENS = 32

APPROVAL_KEYS = {
    "bundle_sha256", "approved", "approval_reference", "max_all_in_usd",
    "stage", "expires_at", "conservative_projection_hours",
}
RESOURCE_KEYS = {
    "run_id", "instance_id", "launched_at", "deadline", "hourly_usd",
    "prior_spend_usd", "noncompute_reserve_usd", "self_termination_verified",
    "self_termination_evidence_path", "self_termination_evidence_sha256",
    "max_runtime_seconds",
}
INSPECTION_KEYS = {
    "approved", "approval_reference", "smoke_transcript_path",
    "smoke_transcript_sha256", "checks", "conservative_projection_hours",
    "prior_experiment_spend_usd",
}
INSPECTION_CHECKS = {
    "template_matches", "eos_verified", "thinking_boundary_verified",
    "suffix_alignment_verified", "transcripts_inspected", "budget_reforecast",
}
TRANSCRIPT_KEYS = {
    "schema", "key", "segment", "position_id", "condition_id", "seed",
    "bundle_sha256", "approval_sha256", "resource_receipt_sha256",
    "response", "measurement",
}


def _strict_object(value: Any, keys: set[str], name: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise ValueError(f"{name} must be a JSON object")
    unknown = set(value) - keys
    missing = keys - set(value)
    if unknown or missing:
        raise ValueError(
            f"{name} keys mismatch; missing={sorted(missing)!r}, "
            f"unknown={sorted(unknown)!r}"
        )
    return value


def _read_json(path: Path, name: str) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text())
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"cannot read valid {name} JSON: {path}: {exc}") from exc
    if not isinstance(value, dict):
        raise ValueError(f"{name} must be a JSON object")
    return value


def _sha(path: Path) -> str:
    return file_sha256(path)


def verify_bundle(bundle_path: Path = EVIDENCE / "bundle.json") -> tuple[dict, str]:
    """Verify every bundle entry beneath the chess-trainer root."""
    bundle = _read_json(bundle_path, "bundle")
    if set(bundle) != {"model_id", "model_revision", "files"}:
        raise ValueError("bundle has unknown or missing keys")
    if not isinstance(bundle["files"], list) or not bundle["files"]:
        raise ValueError("bundle.files must be a nonempty list")
    seen: set[str] = set()
    for entry in bundle["files"]:
        entry = _strict_object(entry, {"path", "sha256"}, "bundle file")
        rel = Path(entry["path"]) if isinstance(entry["path"], str) else Path("/")
        expected = entry["sha256"]
        name = os.fspath(rel)
        if (
            not name or rel.is_absolute() or ".." in rel.parts or name in seen
            or not isinstance(expected, str) or len(expected) != 64
        ):
            raise ValueError(f"unsafe or duplicate bundle entry: {name!r}")
        seen.add(name)
        target = ROOT / rel
        if not target.is_file() or _sha(target) != expected:
            raise ValueError(f"bundle file hash mismatch: {name}")
    return bundle, _sha(bundle_path)


def validate_approval(doc: dict, *, phase: str, bundle_sha256: str,
                      now: float) -> dict:
    keys = set(APPROVAL_KEYS)
    doc = _strict_object(doc, keys, "approval")
    if doc["approved"] is not True:
        raise ValueError("approval.approved must be true (no prefilled approval)")
    if doc["stage"] != phase or doc["bundle_sha256"] != bundle_sha256:
        raise ValueError("approval stage or bundle binding mismatch")
    if not isinstance(doc["approval_reference"], str) or not doc["approval_reference"].strip():
        raise ValueError("approval_reference must identify a human approval")
    for key in ("max_all_in_usd", "expires_at"):
        if not isinstance(doc[key], (int, float)) or not math.isfinite(doc[key]):
            raise ValueError(f"approval.{key} must be finite")
    if doc["max_all_in_usd"] <= 0 or doc["expires_at"] <= now:
        raise ValueError("approval is expired or has a nonpositive cap")
    projection = doc["conservative_projection_hours"]
    if not isinstance(projection, (int, float)) or not math.isfinite(projection) or projection <= 0:
        raise ValueError("approval requires a positive finite conservative projection")
    return doc


def validate_resource(doc: dict, approval: dict, *, now: float) -> dict:
    doc = _strict_object(doc, RESOURCE_KEYS, "resource receipt")
    for key in ("run_id", "instance_id"):
        if not isinstance(doc[key], str) or not doc[key].strip():
            raise ValueError(f"resource receipt {key} must be nonempty")
    for key in (
        "launched_at", "deadline", "hourly_usd", "prior_spend_usd",
        "noncompute_reserve_usd", "max_runtime_seconds",
    ):
        if not isinstance(doc[key], (int, float)) or not math.isfinite(doc[key]):
            raise ValueError(f"resource receipt {key} must be finite")
    if doc["self_termination_verified"] is not True:
        raise ValueError("self termination must be verified")
    evidence = Path(doc["self_termination_evidence_path"]) if isinstance(
        doc["self_termination_evidence_path"], str
    ) else Path("/")
    evidence_hash = doc["self_termination_evidence_sha256"]
    if (not evidence.is_file() or not isinstance(evidence_hash, str)
            or len(evidence_hash) != 64 or _sha(evidence) != evidence_hash):
        raise ValueError("self-termination evidence path/hash mismatch")
    if not (0 < doc["max_runtime_seconds"] <= doc["deadline"] - doc["launched_at"]):
        raise ValueError("max_runtime_seconds exceeds the immutable receipt TTL")
    if doc["deadline"] - now <= TEARDOWN_RESERVE_SECONDS:
        raise ValueError("resource deadline leaves no teardown reserve")
    if doc["hourly_usd"] <= 0 or min(
        doc["prior_spend_usd"], doc["noncompute_reserve_usd"]
    ) < 0:
        raise ValueError("hourly rate must be positive and costs cannot be negative")
    approved_ttl_cost = (
        doc["prior_spend_usd"] + doc["noncompute_reserve_usd"]
        + doc["hourly_usd"] * (doc["deadline"] - doc["launched_at"]) / 3600
    )
    if approved_ttl_cost > approval["max_all_in_usd"] + 1e-9:
        raise ValueError("receipt TTL all-in cost exceeds approval cap")
    remaining_hours = (doc["deadline"] - now - TEARDOWN_RESERVE_SECONDS) / 3600
    if approval["conservative_projection_hours"] > remaining_hours:
        raise ValueError("approved conservative projection does not fit remaining TTL")
    return doc


def _validate_smoke_transcript(path: Path, *, bundle_sha256: str) -> None:
    """Require the complete, internally consistent 3x7 protocol smoke matrix."""
    pack = _read_json(EVIDENCE / "pack.json", "pack")
    selected = smoke_positions(validate_pack(pack))
    expected = {
        f"smoke:{row['id']}:{condition['id']}"
        for row in selected for condition in CONDITIONS
    }
    rows: list[dict] = []
    with path.open(encoding="utf-8") as handle:
        for number, line in enumerate(handle, 1):
            if not line.endswith("\n") or not line.strip():
                raise ValueError(f"torn/blank smoke transcript line {number}")
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"invalid smoke transcript line {number}") from exc
            _strict_object(row, TRANSCRIPT_KEYS, f"smoke transcript line {number}")
            rows.append(row)
    if len(rows) != 21 or {row.get("key") for row in rows} != expected:
        raise ValueError("smoke transcript must contain the exact 3x7 record matrix")
    bindings = {
        (row["bundle_sha256"], row["approval_sha256"],
         row["resource_receipt_sha256"])
        for row in rows
    }
    if len(bindings) != 1 or next(iter(bindings))[0] != bundle_sha256:
        raise ValueError("smoke transcript bundle/approval/resource bindings mismatch")
    native_truncations = {
        condition["id"]: 0 for condition in CONDITIONS
        if condition["interface"].startswith("native_")
    }
    by_id = {condition["id"]: condition for condition in CONDITIONS}
    for row in rows:
        if row["schema"] != "qwen38-native-transcript/1" or row["segment"] != "smoke":
            raise ValueError("invalid smoke transcript schema or segment")
        condition = by_id.get(row["condition_id"])
        if condition is None:
            raise ValueError("unknown smoke condition")
        response = row["response"]
        if not isinstance(response, dict):
            raise ValueError("smoke response must be an object")
        prompt_ids = response.get("prompt_token_ids")
        if not isinstance(prompt_ids, list) or len(prompt_ids) > MAX_PROMPT_TOKENS:
            raise ValueError("invalid smoke prompt token IDs/count")
        if condition["interface"] == "legal_scoring":
            candidates = response.get("candidates")
            accounting = response.get("accounting")
            if (
                not isinstance(candidates, list) or len(candidates) > MAX_CANDIDATES
                or not isinstance(accounting, dict)
                or response.get("prompt_tokens") != accounting.get("repeated_prompt_tokens")
                or response.get("completion_tokens") != accounting.get("candidate_tokens")
                or response.get("scoring_label") != "teacher_forced_not_generated"
            ):
                raise ValueError("invalid teacher-forced smoke accounting")
            if any(
                not isinstance(candidate, dict)
                or not isinstance(candidate.get("candidate_token_ids"), list)
                or len(candidate["candidate_token_ids"]) > MAX_SUFFIX_TOKENS
                for candidate in candidates
            ):
                raise ValueError("invalid smoke candidate suffix tokens")
            continue
        completion_ids = response.get("completion_token_ids")
        if (
            not isinstance(completion_ids, list)
            or response.get("prompt_tokens") != len(prompt_ids)
            or response.get("completion_tokens") != len(completion_ids)
            or response.get("total_tokens") != len(prompt_ids) + len(completion_ids)
        ):
            raise ValueError("smoke completion token IDs/counts mismatch")
        if condition["interface"].startswith("native_"):
            if response.get("decode", {}).get("eos_token_ids") != [248046, 248044]:
                raise ValueError("native smoke EOS configuration mismatch")
            stop = response.get("stop_reason")
            if stop not in {"eos", "length"}:
                raise ValueError("native smoke has an invalid stop reason")
            if stop == "eos" and (
                not completion_ids or completion_ids[-1] not in {248046, 248044}
            ):
                raise ValueError("native smoke EOS stop lacks an EOS token")
            native_truncations[condition["id"]] += stop == "length"
    if any(count >= 2 for count in native_truncations.values()):
        raise ValueError("native arm hit its length budget on at least 2/3 smoke positions")
    validate_resume_schedule(
        rows, [("smoke", row) for row in selected]
    )


def validate_inspection(path: Path, approval: dict,
                        resource: dict) -> tuple[dict, str]:
    doc = _strict_object(_read_json(path, "inspection"), INSPECTION_KEYS, "inspection")
    if doc["approved"] is not True:
        raise ValueError("inspection did not approve positions")
    if not isinstance(doc["approval_reference"], str) or not doc["approval_reference"].strip():
        raise ValueError("inspection approval_reference must be nonempty")
    checks = doc["checks"]
    if (
        not isinstance(checks, dict) or set(checks) != INSPECTION_CHECKS
        or any(v is not True for v in checks.values())
    ):
        raise ValueError("inspection checks must exactly match the frozen true template")
    smoke = Path(doc["smoke_transcript_path"]) if isinstance(
        doc["smoke_transcript_path"], str
    ) else Path("/")
    expected = doc["smoke_transcript_sha256"]
    if (not smoke.is_file() or not isinstance(expected, str) or len(expected) != 64
            or _sha(smoke) != expected):
        raise ValueError("inspection smoke transcript path/hash mismatch")
    _validate_smoke_transcript(smoke, bundle_sha256=approval["bundle_sha256"])
    projection = doc["conservative_projection_hours"]
    if (not isinstance(projection, (int, float)) or not math.isfinite(projection)
            or projection <= 0 or projection != approval["conservative_projection_hours"]):
        raise ValueError("inspection projection is not bound to positions approval")
    spend = doc["prior_experiment_spend_usd"]
    if (
        not isinstance(spend, (int, float)) or not math.isfinite(spend)
        or spend < 0 or spend != resource["prior_spend_usd"]
    ):
        raise ValueError("inspection prior experiment spend does not match resource receipt")
    return doc, _sha(path)


def _board(row: dict) -> chess.Board:
    history = row.get("history_uci")
    if history is None:
        return chess.Board(row["fen"])
    if not isinstance(history, list) or not all(isinstance(move, str) for move in history):
        raise ValueError("history_uci must be a list of UCI strings")
    board = chess.Board()
    for move in history:
        board.push_uci(move)
    target = chess.Board(row["fen"])
    if board.fen() != target.fen():
        raise ValueError(f"history_uci does not reproduce FEN for {row.get('id')}")
    return board


def validate_pack(doc: dict) -> list[dict]:
    if not isinstance(doc, dict) or not isinstance(doc.get("positions"), list):
        raise ValueError("pack must be an object containing positions")
    rows = doc["positions"]
    ids: set[str] = set()
    # The frozen pack builder retains auditable source/label provenance in
    # addition to the inference-facing fields.  These values are validated
    # here but are never supplied to NativeRuntime.
    allowed = {
        "id", "fen", "moves", "phase", "color", "history_uci",
        "source_game_id", "position_sha256", "source",
        "cached_position_label",
    }
    for row in rows:
        if not isinstance(row, dict) or set(row) - allowed:
            raise ValueError("pack position has unknown keys")
        if not {"id", "fen", "moves", "phase", "color"} <= set(row):
            raise ValueError("pack position is incomplete")
        if not isinstance(row["id"], str) or row["id"] in ids:
            raise ValueError("pack position ids must be unique strings")
        ids.add(row["id"])
        board = _board(row)
        legal = {move.uci() for move in board.legal_moves}
        if not isinstance(row["moves"], dict) or set(row["moves"]) != legal:
            raise ValueError(f"moves do not exactly cover legal set for {row['id']}")
        if not all(
            isinstance(value, (int, float))
            and not isinstance(value, bool)
            and math.isfinite(value)
            for value in row["moves"].values()
        ):
            raise ValueError(f"moves contain invalid CP labels for {row['id']}")
        if len(legal) > MAX_CANDIDATES:
            raise ValueError("position exceeds legal candidate bound")
        if row["phase"] not in {"opening", "middlegame", "endgame"}:
            raise ValueError("unknown position phase")
        if row["color"] not in {"white", "black"}:
            raise ValueError("unknown position color")
    return rows


def smoke_positions(rows: list[dict]) -> list[dict]:
    """Deterministic phase-stratified three, with W/B/W preference."""
    result = []
    for phase, color in zip(("opening", "middlegame", "endgame"),
                            ("white", "black", "white")):
        pool = sorted((r for r in rows if r["phase"] == phase),
                      key=lambda r: r["id"])
        preferred = [r for r in pool if r["color"] == color]
        if not pool:
            raise ValueError(f"pack has no {phase} smoke position")
        result.append((preferred or pool)[0])
    return result


def _adapt_scoring(response: dict) -> dict:
    # Preserve the frozen transcript format. summarize() exposes these as
    # teacher-forced tokens, not generation prompt/completion usage.
    response = dict(response)
    accounting = response.get("accounting")
    if not isinstance(accounting, dict):
        raise ValueError("scoring response lacks accounting")
    response["prompt_tokens"] = accounting.get("repeated_prompt_tokens")
    response["completion_tokens"] = accounting.get("candidate_tokens")
    if not isinstance(response["prompt_tokens"], int) or not isinstance(
        response["completion_tokens"], int
    ):
        raise ValueError("scoring accounting is incomplete")
    response["scoring_label"] = "teacher_forced_not_generated"
    return response


def _preflight_runtime(runtime: NativeRuntime, board: chess.Board) -> None:
    """Check all tokenizer-dependent limits before an inference call."""
    for condition in CONDITIONS:
        if condition["interface"] == "legal_scoring":
            _, prompt = runtime._native_prompt(board, thinking=False)
        elif condition["interface"].startswith("native_"):
            _, prompt = runtime._native_prompt(
                board, thinking=condition["interface"] == "native_thinking"
            )
        else:
            prompt = chess_core.render_prompt(
                board, cot=condition["interface"] == "raw_cot", perception=False
            )
        prompt_ids = runtime.tokenizer.encode(prompt, add_special_tokens=False)
        if len(prompt_ids) > MAX_PROMPT_TOKENS:
            raise ValueError("prompt exceeds 4096-token frozen bound")
        if condition["interface"] == "legal_scoring":
            moves = sorted(board.uci(move) for move in board.legal_moves)
            if len(moves) > MAX_CANDIDATES:
                raise ValueError("legal set exceeds 218 candidates")
            for move in moves:
                full = runtime.tokenizer.encode(
                    prompt + f"<move>{move}</move><|im_end|>",
                    add_special_tokens=False,
                )
                if full[:len(prompt_ids)] != prompt_ids:
                    raise ValueError("candidate tokenizer prefix instability")
                if len(full) - len(prompt_ids) > MAX_SUFFIX_TOKENS:
                    raise ValueError("candidate suffix exceeds 32 tokens")


def _append_fsync(path: Path, value: dict) -> None:
    data = json.dumps(value, sort_keys=True, separators=(",", ":"),
                      allow_nan=False) + "\n"
    with path.open("a", encoding="utf-8") as handle:
        handle.write(data)
        handle.flush()
        os.fsync(handle.fileno())


def load_transcript(path: Path, bindings: dict[str, str]) -> tuple[list[dict], set[str]]:
    rows: list[dict] = []
    keys: set[str] = set()
    if not path.exists():
        return rows, keys
    with path.open(encoding="utf-8") as handle:
        for number, line in enumerate(handle, 1):
            if not line.endswith("\n") or not line.strip():
                raise ValueError(f"torn/blank transcript line {number}")
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"torn transcript line {number}") from exc
            _strict_object(row, TRANSCRIPT_KEYS, f"transcript line {number}")
            if row["schema"] != "qwen38-native-transcript/1":
                raise ValueError("unknown transcript schema")
            if any(row[name] != value for name, value in bindings.items()):
                raise ValueError("transcript resume binding mismatch")
            if not isinstance(row["key"], str) or row["key"] in keys:
                raise ValueError("duplicate or invalid transcript key")
            keys.add(row["key"])
            rows.append(row)
    return rows, keys


def validate_resume_schedule(records: list[dict],
                             tasks: list[tuple[str, dict]]) -> None:
    """Adopt only records belonging exactly to this frozen task schedule."""
    scheduled = {
        f"{segment}:{row['id']}:{condition['id']}": (segment, row, condition)
        for segment, row in tasks for condition in CONDITIONS
    }
    for record in records:
        item = scheduled.get(record["key"])
        if item is None:
            raise ValueError("transcript record is outside the current frozen schedule")
        segment, row, condition = item
        if (
            record["segment"] != segment
            or record["position_id"] != row["id"]
            or record["condition_id"] != condition["id"]
            or record["seed"] != SEED
        ):
            raise ValueError("transcript key fields do not match the frozen schedule")
        response = record["response"]
        if not isinstance(response, dict):
            raise ValueError("transcript response must be an object")
        token_ids = lambda value: (
            isinstance(value, list)
            and all(isinstance(token, int) and not isinstance(token, bool)
                    and token >= 0 for token in value)
        )
        if condition["interface"] == "legal_scoring":
            candidates = response.get("candidates")
            accounting = response.get("accounting")
            legal = {move.uci() for move in _board(row).legal_moves}
            candidates_valid = (
                isinstance(candidates, list)
                and all(
                    isinstance(candidate, dict)
                    and token_ids(candidate.get("candidate_token_ids"))
                    and len(candidate["candidate_token_ids"]) <= MAX_SUFFIX_TOKENS
                    for candidate in candidates
                )
            )
            if (
                response.get("policy")
                != "native_direct_teacher_forced_legal_set_argmax"
                or response.get("scoring_label") != "teacher_forced_not_generated"
                or not token_ids(response.get("prompt_token_ids"))
                or len(response["prompt_token_ids"]) > MAX_PROMPT_TOKENS
                or not candidates_valid
                or len(candidates) != len(legal)
                or response.get("legal_moves_scored") != len(legal)
                or {candidate.get("move") for candidate in candidates} != legal
                or not isinstance(accounting, dict)
                or accounting.get("repeated_prompt_tokens")
                != len(response["prompt_token_ids"]) * len(candidates)
                or accounting.get("candidate_tokens")
                != sum(len(candidate["candidate_token_ids"])
                       for candidate in candidates)
                or response.get("prompt_tokens")
                != accounting.get("repeated_prompt_tokens")
                or response.get("completion_tokens")
                != accounting.get("candidate_tokens")
            ):
                raise ValueError("transcript scoring response policy mismatch")
        else:
            prompt_ids = response.get("prompt_token_ids")
            completion_ids = response.get("completion_token_ids")
            if (
                response.get("condition_id") != condition["id"]
                or response.get("interface") != condition["interface"]
                or response.get("decode", {}).get("seed") != SEED
                or not token_ids(prompt_ids) or len(prompt_ids) > MAX_PROMPT_TOKENS
                or not token_ids(completion_ids)
                or len(completion_ids) > condition["max_new_tokens"]
                or response.get("prompt_tokens") != len(prompt_ids)
                or response.get("completion_tokens") != len(completion_ids)
                or response.get("total_tokens") != len(prompt_ids) + len(completion_ids)
            ):
                raise ValueError("transcript generation response condition mismatch")
            if condition["interface"].startswith("native_"):
                stop = response.get("stop_reason")
                if (
                    response.get("decode", {}).get("eos_token_ids")
                    != [248046, 248044]
                    or stop not in {"eos", "length"}
                    or (
                        stop == "eos"
                        and (not completion_ids
                             or completion_ids[-1] not in {248046, 248044})
                    )
                ):
                    raise ValueError("transcript native stop mismatch")
        try:
            recomputed = measure(row, response, condition)
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError("transcript response cannot be remeasured") from exc
        if recomputed != record["measurement"]:
            raise ValueError("transcript measurement does not match recomputed result")


def build_summary(records: list[dict], *, phase: str) -> dict:
    considered = [r for r in records if phase == "smoke" or r["segment"] == "batch"]
    arms = {}
    for condition in CONDITIONS:
        selected = [
            r["measurement"] for r in considered
            if r["condition_id"] == condition["id"]
        ]
        constrained = condition["interface"] == "legal_scoring"
        arms[condition["id"]] = {
            "arm": "constrained" if constrained else "unassisted",
            "metrics": summarize(selected, constrained=constrained),
        }
    result = {
        "schema": "qwen38-native-summary/1",
        "phase": phase,
        "state": (
            "SMOKE_COMPLETE_AWAITING_INSPECTION"
            if phase == "smoke" else "BATCH_SCREEN_COMPLETE"
        ),
        "capability_verdict": (
            "NOT_ASSESSED_UNTIL_BATCH"
            if phase == "smoke" else "DESCRIPTIVE_SCREEN_ONLY"
        ),
        "arms": arms,
        "games": {"state": "NOT_RUN", "reason": "future conditional stage"},
    }
    if phase == "positions":
        constrained = arms["native_legal_argmax"]["metrics"]
        result["game_screen"] = game_screen(constrained)
    return result


def _write_new_json(path: Path, value: dict) -> None:
    if path.exists():
        raise ValueError(f"refusing to overwrite history: {path}")
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL
    fd = os.open(path, flags, 0o600)
    with os.fdopen(fd, "w") as handle:
        json.dump(value, handle, indent=2, sort_keys=True, allow_nan=False)
        handle.write("\n")
        handle.flush()
        os.fsync(handle.fileno())


def run(args: argparse.Namespace, *, process_started: float | None = None) -> dict:
    started = time.time() if process_started is None else process_started
    now = time.time()
    bundle, bundle_hash = verify_bundle()
    approval_path = Path(args.approval)
    resource_path = Path(args.resource_receipt)
    approval = validate_approval(
        _read_json(approval_path, "approval"), phase=args.phase,
        bundle_sha256=bundle_hash, now=now,
    )
    receipt = validate_resource(
        _read_json(resource_path, "resource receipt"), approval, now=now
    )
    inspection_hash = None
    if args.phase == "positions":
        if not args.inspection:
            raise ValueError("--inspection is required for positions")
        _, inspection_hash = validate_inspection(
            Path(args.inspection), approval, receipt
        )
    elif args.inspection:
        raise ValueError("--inspection is positions-only")

    out = Path(args.output_dir)
    if not out.name.startswith("qwen38-native-") or out.name == "qwen38-native-":
        raise ValueError("output directory basename must have a unique qwen38-native- prefix")
    out.mkdir(parents=True, exist_ok=True)
    lock_handle = (out / ".lock").open("a+")
    fcntl.flock(lock_handle, fcntl.LOCK_EX | fcntl.LOCK_NB)

    approval_hash, receipt_hash = _sha(approval_path), _sha(resource_path)
    bindings = {
        "bundle_sha256": bundle_hash,
        "approval_sha256": approval_hash,
        "resource_receipt_sha256": receipt_hash,
    }
    frozen = {
        "schema": "qwen38-native-inputs/1", **bindings,
        "phase": args.phase, "model_dir": os.fspath(Path(args.model_dir).resolve()),
        "inspection_sha256": inspection_hash,
        "immutable_deadline": receipt["deadline"],
        "run_id": receipt["run_id"], "instance_id": receipt["instance_id"],
    }
    frozen_path = out / "inputs.json"
    if frozen_path.exists():
        if _read_json(frozen_path, "frozen inputs") != frozen:
            raise ValueError("output directory is owned by different frozen inputs")
    else:
        _write_new_json(frozen_path, frozen)

    status = RunStatus(
        receipt["run_id"], kind="qwen38-native", phase=args.phase,
        dir=os.fspath(out / "runs"),
    )
    transcript_path = out / "transcript.jsonl"
    records, complete = load_transcript(transcript_path, bindings)

    hard_stop = min(
        receipt["deadline"] - TEARDOWN_RESERVE_SECONDS,
        started + receipt["max_runtime_seconds"],
    )

    def budget_check() -> None:
        current = time.time()
        accrued = (
            receipt["prior_spend_usd"] + receipt["noncompute_reserve_usd"]
            + receipt["hourly_usd"] * max(0, current - receipt["launched_at"]) / 3600
        )
        if current >= hard_stop:
            raise TimeoutError("deadline/max_runtime reached with teardown reserve")
        if accrued > approval["max_all_in_usd"] + 1e-9:
            raise RuntimeError("all-in approval cap reached")

    alarm_seconds = max(1, math.ceil(hard_stop - time.time()))
    old_alarm = signal.getsignal(signal.SIGALRM)
    signal.signal(
        signal.SIGALRM,
        lambda _signum, _frame: (_ for _ in ()).throw(
            TimeoutError("whole-process SIGALRM watchdog expired")
        ),
    )
    signal.alarm(alarm_seconds)
    try:
        budget_check()  # immediately before model load
        pack = _read_json(EVIDENCE / "pack.json", "pack")
        all_rows = validate_pack(pack)
        if args.phase == "positions" and len(all_rows) != 120:
            raise ValueError("positions stage requires the frozen full 120-position pack")
        smoke = smoke_positions(all_rows)
        tasks = (
            [("smoke", row) for row in smoke]
            if args.phase == "smoke"
            else [("batch", row) for row in all_rows]
        )
        validate_resume_schedule(records, tasks)
        total = len(tasks) * len(CONDITIONS)
        status.update(step=len(records), phase="model_load", total_steps=total, force=True)
        runtime = NativeRuntime(
            args.model_dir,
            ROOT / "docs/research/qwen38_hf_provenance.json",
            EVIDENCE / "interface_manifest.json",
            budget_check,
        )
        for segment, row in tasks:
            board = _board(row)
            _preflight_runtime(runtime, board)
            for condition in CONDITIONS:
                key = f"{segment}:{row['id']}:{condition['id']}"
                if key in complete:
                    continue
                budget_check()
                if condition["interface"] == "legal_scoring":
                    response = _adapt_scoring(runtime.score_legal_set(board))
                else:
                    response = runtime.generate(board, condition, SEED)
                measurement = measure(row, response, condition)
                record = {
                    "schema": "qwen38-native-transcript/1", "key": key,
                    "segment": segment, "position_id": row["id"],
                    "condition_id": condition["id"], "seed": SEED,
                    **bindings, "response": response, "measurement": measurement,
                }
                _append_fsync(transcript_path, record)
                records.append(record)
                complete.add(key)
                status.update(
                    step=len(records), phase=segment,
                    metrics={"completed_records": len(records)}, force=True,
                )
        summary = build_summary(records, phase=args.phase)
        _write_new_json(out / "summary.json", summary)
        status.finish(note=summary["state"], summary_path=os.fspath(out / "summary.json"))
        return summary
    except BaseException as exc:
        _append_fsync(out / "failures.jsonl", {
            "at_epoch": time.time(), "phase": args.phase,
            "completed_records": len(records), "error": f"{type(exc).__name__}: {exc}",
            **bindings,
        })
        status.fail(str(exc), completed_records=len(records))
        raise
    finally:
        signal.alarm(0)
        signal.signal(signal.SIGALRM, old_alarm)
        lock_handle.close()


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser(description=__doc__)
    result.add_argument("--approval", required=True)
    result.add_argument("--resource-receipt", required=True)
    result.add_argument("--output-dir", required=True)
    result.add_argument("--model-dir", required=True)
    result.add_argument("--phase", required=True, choices=("smoke", "positions"))
    result.add_argument("--inspection")
    return result


def main() -> None:
    process_started = time.time()
    args = parser().parse_args()
    summary = run(args, process_started=process_started)
    print(json.dumps({
        "state": summary["state"], "phase": summary["phase"],
        "games": summary["games"]["state"],
    }, sort_keys=True))


if __name__ == "__main__":
    main()