"""Reproduce the cross-model failure challenge without any model inference.

This is an evidence reader, not a new conversion-gate run. The original gate
stores chosen moves and scalar ranks, NOT score vectors. We join those records
to the immutable, fully labelled pack and check the histories before computing
paired statistics. A uniform-legal control is integrated exactly over the
archived labels: it needs neither model calls nor another Stockfish run.

Run from the workspace root:
    PYTHONPATH=chess-trainer python -m chess_trainer.cross_model_archive
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import statistics
from pathlib import Path

import chess

from chess_trainer import conversion_gate as gate
from chess_trainer.pointer_file import write_json_atomic

INCUMBENT = "commscale5_sft-3e25da17"
CANDIDATE = "fullweight2m_sft-fa3a02b5"
GATE_SHA = "984c316a3e5dc7b1298ea0b7ad758d4a1d898f857fe58663ef9ccec04015509a"
PACK_SHA = "2140429ef4cce98c00b12be52cfe13a704b5b0f0400c669c1f68b85e1a90fbb1"
ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT = ROOT / "docs/research/cross_model_correction_archive.json"


def verified_json(path: Path, expected: str) -> dict:
    data = path.read_bytes()
    actual = hashlib.sha256(data).hexdigest()
    if actual != expected:
        raise gate.PackError(f"{path}: expected {expected}, got {actual}")
    return json.loads(data)


def _index(rows: list[dict]) -> dict[str, dict]:
    result = {r["id"]: r for r in rows}
    if len(result) != len(rows):
        raise gate.PackError("duplicate position ID")
    return result


def _loss_summary(losses: list[int]) -> dict:
    ordered = sorted(losses)
    tail_n = max(1, math.ceil(len(losses) * 0.05))
    return {
        "mean_cp": statistics.fmean(losses),
        "median_cp": statistics.median(losses),
        "p95_cp_nearest_rank": ordered[math.ceil(len(losses) * 0.95) - 1],
        "worst_cp": ordered[-1],
        "worst_5_percent_mean_cp": statistics.fmean(ordered[-tail_n:]),
    }


def _transitions(pairs: list[dict], field: str) -> dict:
    return {
        "rescue": sum(not r["incumbent"][field] and r["candidate"][field] for r in pairs),
        "harm": sum(r["incumbent"][field] and not r["candidate"][field] for r in pairs),
        "both_success": sum(r["incumbent"][field] and r["candidate"][field] for r in pairs),
        "neither_success": sum(not r["incumbent"][field] and not r["candidate"][field] for r in pairs),
    }


def analyse(archive: dict, pack: dict) -> dict:
    """Pure analysis, also usable in offline tests with synthetic evidence."""
    expected_ids = {"baseline": INCUMBENT, "target": CANDIDATE}
    for arm, checkpoint_id in expected_ids.items():
        if archive[arm]["checkpoint"]["checkpoint_id"] != checkpoint_id:
            raise gate.PackError(f"wrong {arm} checkpoint")
    if archive["pack"]["positions_sha256"] != gate._sha(pack["positions"]):
        raise gate.PackError("archive and pack content differ")
    sources = _index(pack["positions"])
    baseline = _index(archive["baseline"]["metrics"]["per_position"])
    target = _index(archive["target"]["metrics"]["per_position"])
    if not sources or sources.keys() != baseline.keys() or sources.keys() != target.keys():
        raise gate.PackError("archive/pack position ID sets differ")

    pairs = []
    random_control = {
        "held_advantage_expected_count": 0.0,
        "avoided_severe_expected_count": 0.0,
        "held_advantage_rescue_expected_count": 0.0,
        "held_advantage_harm_expected_count": 0.0,
        "severe_avoidance_rescue_expected_count": 0.0,
        "severe_avoidance_harm_expected_count": 0.0,
        "lower_loss_expected_count": 0.0,
        "equal_loss_expected_count": 0.0,
        "higher_loss_expected_count": 0.0,
        "mean_cp_loss": 0.0,
    }
    for pid, row in sources.items():
        board = gate.board_from_history(row["history_uci"])
        if board.fen() != row["fen"] or len(board.move_stack) + 1 != row["ply"]:
            raise gate.PackError(f"{pid}: history/FEN/ply mismatch")
        moves = row["game_moves_uci"]
        if moves[:row["ply"] - 1] != row["history_uci"]:
            raise gate.PackError(f"{pid}: history is not a source-game prefix")
        gate.board_from_history(moves)  # rejects illegal moves anywhere in source
        if row["played_move"] != moves[row["ply"] - 1]:
            raise gate.PackError(f"{pid}: played move differs from source game")
        if row["position_fingerprint"] != gate.position_fingerprint(row["fen"]):
            raise gate.PackError(f"{pid}: position identity differs")
        if pid != row["position_fingerprint"][:16]:
            raise gate.PackError(f"{pid}: abbreviated position identity differs")
        if row["source_game_fingerprint"] != gate.game_fingerprint(moves, row["our_color"]):
            raise gate.PackError(f"{pid}: source game identity differs")
        labels = row["legal_moves"]
        legal = {m.uci() for m in board.legal_moves}
        if legal != labels.keys():
            raise gate.PackError(f"{pid}: missing legal-action labels")
        if not all(isinstance(v, (int, float)) and math.isfinite(v) for v in labels.values()):
            raise gate.PackError(f"{pid}: nonfinite legal-action label")
        pre = row["pre_cp"]
        for record in (baseline[pid], target[pid]):
            chosen = record["chosen_move"]
            if (record["game_id"], record["ply"]) != (row["game_id"], row["ply"]):
                raise gate.PackError(f"{pid}: source attribution differs")
            if chosen not in legal or record["pre_cp"] != pre:
                raise gate.PackError(f"{pid}: chosen move/pre-eval differs")
            post = labels[chosen]
            loss = max(0, pre - post)
            if (record["chosen_post_cp"], record["chosen_cp_loss"],
                record["held_advantage"], record["avoided_severe_blunder"]) != (
                    post, loss, post >= gate.MIN_PRE_CP, loss < gate.SEVERE_LOSS_CP):
                raise gate.PackError(f"{pid}: archived metrics differ from labels")
            if not 1 <= record["best_move_model_rank"] <= len(legal):
                raise gate.PackError(f"{pid}: invalid archived scalar rank")

        b = baseline[pid]
        losses = [max(0, pre - post) for post in labels.values()]
        hold = sum(post >= gate.MIN_PRE_CP for post in labels.values()) / len(legal)
        safe = sum(loss < gate.SEVERE_LOSS_CP for loss in losses) / len(legal)
        random_control["held_advantage_expected_count"] += hold
        random_control["avoided_severe_expected_count"] += safe
        random_control["held_advantage_rescue_expected_count"] += hold * (not b["held_advantage"])
        random_control["held_advantage_harm_expected_count"] += (1 - hold) * b["held_advantage"]
        random_control["severe_avoidance_rescue_expected_count"] += safe * (not b["avoided_severe_blunder"])
        random_control["severe_avoidance_harm_expected_count"] += (1 - safe) * b["avoided_severe_blunder"]
        for name, value in (
            ("lower", sum(loss < b["chosen_cp_loss"] for loss in losses)),
            ("equal", sum(loss == b["chosen_cp_loss"] for loss in losses)),
            ("higher", sum(loss > b["chosen_cp_loss"] for loss in losses)),
        ):
            random_control[f"{name}_loss_expected_count"] += value / len(legal)
        random_control["mean_cp_loss"] += statistics.fmean(losses) / len(sources)
        pairs.append({
            "id": pid, "game_id": row["game_id"], "ply": row["ply"],
            "root_fen": chess.STARTING_FEN, "fen": row["fen"],
            "history_uci": row["history_uci"],
            "source_game_fingerprint": row["source_game_fingerprint"],
            "opponent_line_fingerprint": row["opponent_line_fingerprint"],
            "incumbent": b, "candidate": target[pid],
            "candidate_minus_incumbent_cp_loss": target[pid]["chosen_cp_loss"] - b["chosen_cp_loss"],
        })
    bl = [r["incumbent"]["chosen_cp_loss"] for r in pairs]
    cl = [r["candidate"]["chosen_cp_loss"] for r in pairs]
    deltas = [c - b for b, c in zip(bl, cl)]
    return {
        "schema": "cross-model-correction-archive/1",
        "stage": "ARCHIVED_CHALLENGE_ONLY",
        "claim": "Selected incumbent failures; not representative strength or a deployable selector.",
        "positions": len(pairs),
        "identities": {arm: archive[arm]["checkpoint"] for arm in expected_ids},
        "policy": archive["policy"],
        "paired_cp_loss": {
            "candidate_lower": sum(d < 0 for d in deltas),
            "equal": sum(d == 0 for d in deltas),
            "candidate_higher": sum(d > 0 for d in deltas),
            "candidate_minus_incumbent_mean_cp": statistics.fmean(deltas),
            "additional_loss_at_least_300cp": sum(d >= 300 for d in deltas),
            "worst_additional_loss_cp": max(deltas),
        },
        "held_advantage": _transitions(pairs, "held_advantage"),
        "avoided_severe_blunder": _transitions(pairs, "avoided_severe_blunder"),
        "incumbent_loss": _loss_summary(bl),
        "candidate_loss": _loss_summary(cl),
        "oracle": {
            "mean_cp_loss": statistics.fmean(min(b, c) for b, c in zip(bl, cl)),
            "mean_reduction_vs_incumbent_cp": statistics.fmean(max(0, b - c) for b, c in zip(bl, cl)),
            "deployable": False,
        },
        "uniform_legal_control": {
            "definition": "Exact expectation over ALL legal actions, without finishing guards; diagnostic only, never a serving fallback.",
            **random_control,
        },
        "missing": [
            "Both models' full legal-action score vectors (scalar ranks cannot reconstruct them)",
            "Representative shared-state paired inference",
            "Untouched selector confirmation and paired games",
            "Current endpoint readiness, measured dual-model latency and approved all-in spend cap",
        ],
        "new_model_calls": 0,
        "pairs": pairs,
    }


def reproduce(gate_path: Path, pack_path: Path) -> dict:
    archive = verified_json(gate_path, GATE_SHA)
    pack = verified_json(pack_path, PACK_SHA)
    gate.load_pack(pack_path)
    if archive["pack"]["file_sha256"] != PACK_SHA:
        raise gate.PackError("archive whole-pack file hash differs")
    registry = json.loads((ROOT / "artifacts/checkpoints.json").read_text())
    entries = registry["registry"]["checkpoints"]
    if isinstance(entries, list):
        entries = {r["id"]: r for r in entries}
    for arm, cid in (("baseline", INCUMBENT), ("target", CANDIDATE)):
        if entries[cid]["sampler_path"] != archive[arm]["checkpoint"]["sampler_path"]:
            raise gate.PackError(f"{cid}: registry sampler differs from archived identity")
    result = analyse(archive, pack)
    result["input_sha256"] = {
        "archived_gate": GATE_SHA, "frozen_pack_file": PACK_SHA,
        "frozen_positions": pack["positions_sha256"],
    }
    result["registry_identity_verified_locally"] = True
    result["provider_availability_verified"] = False
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gate", type=Path, default=gate.DEFAULT_REPORT_PATH)
    parser.add_argument("--pack", type=Path, default=gate.DEFAULT_PACK_PATH)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    # Never accept an output path that could clobber old evaluation evidence.
    if args.out.resolve() != DEFAULT_OUTPUT.resolve():
        parser.error(f"output must be the experiment-owned {DEFAULT_OUTPUT}")
    report = reproduce(args.gate, args.pack)
    write_json_atomic(str(args.out), report)
    print(json.dumps({k: v for k, v in report.items() if k != "pairs"}, indent=2))


if __name__ == "__main__":
    main()