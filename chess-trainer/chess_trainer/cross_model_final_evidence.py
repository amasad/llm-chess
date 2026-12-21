"""Build and verify the immutable Task577 final evidence chain."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

from chess_trainer.cross_model_smoke import _atomic_json, _digest, _read_json

ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / "artifacts/cross_model_static/cmcstatic-20260905"
MANIFEST = ROOT / "docs/research/cross_model_correction_evidence_manifest.json"
FINAL_SEAL = ROOT / "docs/research/cross_model_correction_final_seal.json"
STATIC_SEAL = ROOT / "docs/research/cross_model_correction_seal.json"
STATIC_ARM = ROOT / "docs/research/cross_model_correction_static_arm.json"
APPROVAL = ROOT / "docs/research/cross_model_correction_static_approval.json"
DOMAIN = b"task577-tree-v1\0"


class EvidenceError(RuntimeError):
    pass


def tree_entries(root: Path) -> list[dict[str, str]]:
    files = sorted((RUN / "vectors").rglob("*.json"))
    files += sorted((RUN / "stockfish_depth12").rglob("*.json"))
    return [{"path": str(p.relative_to(ROOT)), "sha256": _digest(p)} for p in files]


def aggregate(entries: list[dict[str, str]]) -> str:
    digest = hashlib.sha256(DOMAIN)
    for row in sorted(entries, key=lambda item: item["path"]):
        digest.update(row["path"].encode())
        digest.update(b"\0")
        digest.update(bytes.fromhex(row["sha256"]))
    return digest.hexdigest()


def build() -> dict[str, Any]:
    entries = tree_entries(ROOT)
    manifest = {
        "schema": "cross-model-correction-evidence-manifest/1",
        "aggregation": "SHA256(domain task577-tree-v1 NUL, then sorted relative UTF-8 path NUL and raw 32-byte leaf SHA256)",
        "entries": entries,
        "aggregate_sha256": aggregate(entries),
    }
    _atomic_json(MANIFEST, manifest)
    static_seal = _read_json(STATIC_SEAL)
    arm = _read_json(STATIC_ARM)
    analysis = _read_json(ROOT / "docs/research/cross_model_correction_analysis.json")
    result = _read_json(RUN / "result.json")
    consumed = ROOT / "artifacts/cross_model_static/consumed" / f"{_digest(STATIC_ARM)}.json"
    execution_runner_hash = static_seal["files"]["chess-trainer/chess_trainer/cross_model_static.py"]
    seal = {
        "schema": "cross-model-correction-final-seal/2",
        "state": "NO_GO",
        "execution_chain": {
            "approval_sha256": _digest(APPROVAL),
            "execution_static_seal_sha256": _digest(STATIC_SEAL),
            "execution_arm_sha256": _digest(STATIC_ARM),
            "consumed_marker_sha256": _digest(consumed),
            "execution_runner_sha256": execution_runner_hash,
            "arm_bound_runner_sha256": arm["runner_sha256"],
            "arm_bound_seal_sha256": arm["seal_sha256"],
            "pack_sha256": arm["pack_sha256"],
            "challenge_sha256": arm["challenge_sha256"],
        },
        "evidence_manifest_sha256": _digest(MANIFEST),
        "evidence_aggregate_sha256": manifest["aggregate_sha256"],
        "counts": {"paired_vector_files": 1596, "stockfish_label_files": 798},
        "leaf_files": {
            str(p): _digest(p) for p in [
                RUN / "result.json", RUN / "teardown.json", RUN / "status.json",
                ROOT / "docs/research/cross_model_correction_analysis.json",
                ROOT / "docs/research/CROSS_MODEL_CORRECTION_VERDICT.md",
                ROOT / "docs/research/CROSS_MODEL_CORRECTION_PREFLIGHT.md",
            ]
        },
        "accounted_cost_usd": result["actual_accounted_usd"],
        "cost_basis": "exact retained Tinker input tokens at checked public rate + measured H100 uptime at checked public rate + conservative prior-smoke allowance; not a provider invoice",
        "teardown_verified": result["teardown_verified"],
        "verdict": analysis["verdict"],
        "games_run": 0,
        "production_changes": 0,
        "post_execution_source_drift": {
            "current_static_runner_sha256": _digest(ROOT / "chess_trainer/cross_model_static.py"),
            "note": "Source changed after paid execution for metadata preservation and future pre-admission hardening; execution bytes remain bound above.",
        },
    }
    _atomic_json(FINAL_SEAL, seal)
    return verify()


def verify() -> dict[str, Any]:
    manifest, seal = _read_json(MANIFEST), _read_json(FINAL_SEAL)
    entries = tree_entries(ROOT)
    if manifest.get("entries") != entries or manifest.get("aggregate_sha256") != aggregate(entries):
        raise EvidenceError("raw vector/label manifest does not reproduce")
    if seal.get("evidence_manifest_sha256") != _digest(MANIFEST):
        raise EvidenceError("final seal does not bind evidence manifest")
    if seal.get("evidence_aggregate_sha256") != aggregate(entries):
        raise EvidenceError("final seal aggregate does not reproduce")
    if len([x for x in entries if "/vectors/" in x["path"]]) != 1596:
        raise EvidenceError("paired vector leaf count changed")
    if len([x for x in entries if "/stockfish_depth12/" in x["path"]]) != 798:
        raise EvidenceError("Stockfish leaf count changed")
    arm, static_seal = _read_json(STATIC_ARM), _read_json(STATIC_SEAL)
    chain = seal["execution_chain"]
    expected = {
        "approval_sha256": _digest(APPROVAL),
        "execution_static_seal_sha256": _digest(STATIC_SEAL),
        "execution_arm_sha256": _digest(STATIC_ARM),
        "arm_bound_runner_sha256": arm["runner_sha256"],
        "arm_bound_seal_sha256": arm["seal_sha256"],
        "execution_runner_sha256": static_seal["files"]["chess-trainer/chess_trainer/cross_model_static.py"],
        "pack_sha256": arm["pack_sha256"],
        "challenge_sha256": arm["challenge_sha256"],
    }
    if any(chain.get(k) != v for k, v in expected.items()):
        raise EvidenceError("approval/seal/arm/runner/input chain changed")
    if arm["seal_sha256"] != _digest(STATIC_SEAL):
        raise EvidenceError("execution arm did not bind the execution seal")
    if arm["runner_sha256"] != chain["execution_runner_sha256"]:
        raise EvidenceError("execution arm did not bind the sealed runner")
    consumed = ROOT / "artifacts/cross_model_static/consumed" / f"{_digest(STATIC_ARM)}.json"
    if chain.get("consumed_marker_sha256") != _digest(consumed):
        raise EvidenceError("one-use arm consumption proof changed")
    for name, expected_hash in seal["leaf_files"].items():
        if _digest(Path(name)) != expected_hash:
            raise EvidenceError(f"final leaf changed: {name}")
    teardown = _read_json(RUN / "teardown.json")
    if teardown.get("provider_terminal_state") != "DELETED" or teardown.get("teardown_verified") is not True:
        raise EvidenceError("terminal endpoint teardown proof missing")
    return {"verified": True, "entries": len(entries), "aggregate_sha256": aggregate(entries)}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--build", action="store_true")
    args = parser.parse_args(argv)
    print(json.dumps(build() if args.build else verify(), sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())