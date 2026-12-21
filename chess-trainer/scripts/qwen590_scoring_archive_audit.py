#!/usr/bin/env python3
"""Offline admissibility audit for task 590's score-normalization diagnostic.

This script never imports a provider client, tokenizer, chess engine, or runner.
It inspects retained JSONL structure and provenance only.  It deliberately does
not calculate a token-normalized ranking unless the archive authenticates the
tokenizer used when the scores were produced and supplies compatible labels and
whole-game cluster IDs.
"""

from __future__ import annotations

import argparse
import ast
import hashlib
import json
import re
import statistics
from collections import Counter
from pathlib import Path
from typing import Any


SCHEMA_VERSION = 1
PREREG = Path("chess-trainer/docs/research/QWEN_REMAINING_SCORING_PREREG.md")
ENSEMBLE = Path("chess-trainer/artifacts/runs/ensemble_probe.jsonl")
SEARCH = Path("chess-trainer/artifacts/runs/search_probe.jsonl")
CROSS_EVIDENCE = Path(
    "chess-trainer/docs/research/cross_model_correction_evidence_manifest.json"
)
CROSS_PACK = Path(
    "chess-trainer/docs/research/cross_model_correction_pack.json"
)
CROSS_TOKENS = Path(
    "chess-trainer/docs/research/cross_model_correction_token_inventory.json"
)
CROSS_SOURCE = Path(
    "chess-trainer/docs/research/cross_model_correction_source_manifest.json"
)
QWEN38_RESULTS = Path(
    "chess-trainer/docs/research/qwen38_hf_position_segment_results.json"
)
QWEN38_PROVENANCE = Path(
    "chess-trainer/docs/research/qwen38_hf_provenance.json"
)
QWEN38_NATIVE_TRANSCRIPT = Path(
    "chess-trainer/docs/research/qwen38_native/smoke/transcript.jsonl"
)
QWEN38_NATIVE_SETUP = Path(
    "chess-trainer/docs/research/qwen38_native/smoke/setup_receipt.json"
)
QWEN38_NATIVE_PACK = Path(
    "chess-trainer/docs/research/qwen38_native/pack.json"
)
FROZEN_EVAL = Path("chess-trainer/chess_trainer/frozen_eval.py")
OUTPUT = Path(
    "chess-trainer/docs/research/qwen_remaining_scoring_diagnostic.json"
)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def describe_counts(values: list[int]) -> dict[str, Any]:
    if not values:
        return {"n": 0, "min": None, "median": None, "max": None}
    return {
        "n": len(values),
        "min": min(values),
        "median": statistics.median(values),
        "max": max(values),
    }


def inspect_ensemble(path: Path) -> dict[str, Any]:
    keys: Counter[tuple[str, ...]] = Counter()
    members: Counter[str] = Counter()
    candidate_counts: list[int] = []
    unique_fens: set[str] = set()
    aligned = 0
    rows = 0
    metadata_fields = {
        "tokenizer_id",
        "tokenizer_revision",
        "completion_token_counts",
        "token_logprobs",
        "prompt",
        "history",
        "game_id",
        "source_game_id",
        "labels",
        "moves",
        "policy",
        "guard_config",
    }
    observed_metadata: set[str] = set()
    with path.open() as source:
        for line in source:
            if not line.strip():
                continue
            row = json.loads(line)
            rows += 1
            keys[tuple(sorted(row))] += 1
            observed_metadata.update(metadata_fields.intersection(row))
            members[str(row.get("member"))] += 1
            unique_fens.add(str(row.get("fen")))
            candidates = row.get("candidates")
            scores = row.get("scores")
            if isinstance(candidates, list):
                candidate_counts.append(len(candidates))
            if (
                isinstance(candidates, list)
                and isinstance(scores, list)
                and len(candidates) == len(scores)
            ):
                aligned += 1
    return {
        "path": str(path),
        "sha256": sha256(path),
        "rows": rows,
        "unique_positions": len(unique_fens),
        "members": dict(sorted(members.items())),
        "schemas": [
            {"keys": list(schema), "rows": count}
            for schema, count in sorted(keys.items())
        ],
        "candidate_counts_per_record": describe_counts(candidate_counts),
        "candidate_score_length_aligned_rows": aligned,
        "observed_required_metadata_fields": sorted(observed_metadata),
        "missing_required_metadata_fields": sorted(
            metadata_fields - observed_metadata
        ),
        "scope": (
            "complete retained score vectors only after the then-active "
            "finishing guard filtered candidates"
        ),
    }


def inspect_search(path: Path) -> dict[str, Any]:
    keys: Counter[tuple[str, ...]] = Counter()
    candidate_counts: list[int] = []
    legal_counts: list[int] = []
    rows = 0
    full_vectors = 0
    metadata_fields = {
        "tokenizer_id",
        "tokenizer_revision",
        "completion_token_counts",
        "token_logprobs",
        "prompt",
        "history",
        "game_id",
        "source_game_id",
        "policy",
        "guard_config",
    }
    observed_metadata: set[str] = set()
    with path.open() as source:
        for line in source:
            if not line.strip():
                continue
            row = json.loads(line)
            rows += 1
            keys[tuple(sorted(row))] += 1
            observed_metadata.update(metadata_fields.intersection(row))
            candidates = row.get("candidates")
            root = row.get("root")
            if isinstance(candidates, list):
                candidate_counts.append(len(candidates))
            if isinstance(root, dict) and isinstance(root.get("n_moves"), int):
                n_moves = root["n_moves"]
                legal_counts.append(n_moves)
                if isinstance(candidates, list) and len(candidates) == n_moves:
                    full_vectors += 1
    return {
        "path": str(path),
        "sha256": sha256(path),
        "rows": rows,
        "schemas": [
            {"keys": list(schema), "rows": count}
            for schema, count in sorted(keys.items())
        ],
        "retained_candidate_counts": describe_counts(candidate_counts),
        "reported_legal_move_counts": describe_counts(legal_counts),
        "rows_retaining_every_reported_legal_candidate": full_vectors,
        "observed_required_metadata_fields": sorted(observed_metadata),
        "missing_required_metadata_fields": sorted(
            metadata_fields - observed_metadata
        ),
        "scope": (
            "root score plus a bounded top-candidate expansion, not a complete "
            "legal score vector on most rows"
        ),
    }


def read_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"expected JSON object: {path}")
    return value


def inspect_cross_model(
    evidence_path: Path,
    pack_path: Path,
    token_path: Path,
    source_path: Path,
    *,
    workspace_root: Path = Path("chess-trainer"),
) -> dict[str, Any]:
    """Inventory the sealed correction run without interpreting its outcomes."""
    evidence = read_json(evidence_path)
    pack = read_json(pack_path)
    tokens = read_json(token_path)
    source = read_json(source_path)
    entries = evidence.get("entries", [])
    if not isinstance(entries, list):
        raise ValueError("cross-model evidence entries must be a list")
    paths = [
        row.get("path") for row in entries
        if isinstance(row, dict) and isinstance(row.get("path"), str)
    ]
    incumbent = [p for p in paths if "/vectors/incumbent/" in p]
    candidate = [p for p in paths if "/vectors/fullweight/" in p]
    labels = [p for p in paths if "/stockfish_depth12/" in p]
    local = sum((workspace_root / p).is_file() for p in paths)
    positions = pack.get("positions", [])
    if not isinstance(positions, list):
        raise ValueError("cross-model pack positions must be a list")
    split_counts = Counter(
        str(row.get("split")) for row in positions if isinstance(row, dict)
    )
    tokenizer_hash = (
        source.get("files", {}).get("hf_export/tokenizer.json", {}).get("sha256")
    )
    return {
        "evidence_manifest": {
            "path": str(evidence_path),
            "sha256": sha256(evidence_path),
            "aggregate_sha256": evidence.get("aggregate_sha256"),
            "entries": len(paths),
            "incumbent_vector_leaves": len(incumbent),
            "candidate_vector_leaves": len(candidate),
            "stockfish_label_leaves": len(labels),
            "leaf_payloads_present_in_checkout": local,
        },
        "representative_pack": {
            "path": str(pack_path),
            "sha256": sha256(pack_path),
            "positions": len(positions),
            "splits": dict(sorted(split_counts.items())),
            "all_have_history": all(
                isinstance(row, dict) and isinstance(row.get("history_uci"), list)
                for row in positions
            ),
            "all_have_game_cluster_id": all(
                isinstance(row, dict)
                and isinstance(row.get("game_cluster_id"), str)
                for row in positions
            ),
            "all_have_source_game_fingerprint": all(
                isinstance(row, dict)
                and isinstance(row.get("source_game_fingerprint"), str)
                for row in positions
            ),
        },
        "identity": {
            "candidate_tokenizer_sha256": tokenizer_hash,
            "token_inventory_tokenizer_sha256": tokens.get("tokenizer_sha256"),
            "candidate_tokenizer_hashes_match": bool(tokenizer_hash)
            and tokenizer_hash == tokens.get("tokenizer_sha256"),
            "token_inventory_method": tokens.get("method"),
        },
        "admissibility": {
            "labels_and_game_clusters_are_sealed": len(labels) == 798
            and all(
                isinstance(row, dict)
                and isinstance(row.get("game_cluster_id"), str)
                for row in positions
            ),
            "full_vector_leaf_counts_are_sealed": (
                len(incumbent) == 798 and len(candidate) == 798
            ),
            "normalization_comparison_runnable_from_checkout": local == len(paths)
            and bool(paths),
            "missing": [
                message
                for condition, message in (
                    (
                        local == len(paths) and bool(paths),
                        "sealed raw vector and label leaf payloads are not retained "
                        "in this checkout",
                    ),
                    (
                        False,
                        "per-candidate completion token counts are not in the "
                        "retained manifest or pack",
                    ),
                    (
                        False,
                        "incumbent tokenizer equality was explicitly unresolved by "
                        "the frozen token inventory",
                    ),
                    (
                        False,
                        "Fireworks byte-boundary/BOS accounting parity with the "
                        "local candidate tokenizer was explicitly unresolved",
                    ),
                )
                if not condition
            ],
        },
        "scope": (
            "completed 798-position correction run: 700 representative "
            "(350 discovery, 350 confirmation) plus 98 challenge; selector retry "
            "is out of scope"
        ),
    }


def inspect_qwen38(results_path: Path, provenance_path: Path) -> dict[str, Any]:
    results = read_json(results_path)
    provenance = read_json(provenance_path)
    smoke = results.get("teacher_forced_legal_set_smoke", {})
    positions = smoke.get("positions", []) if isinstance(smoke, dict) else []
    tokenizer = next(
        (
            row.get("expected_sha256")
            for row in provenance.get("files_verified", [])
            if isinstance(row, dict) and row.get("path") == "tokenizer.json"
        ),
        None,
    )
    full = sum(
        isinstance(row, dict)
        and isinstance(row.get("scores"), list)
        and len(row["scores"]) == row.get("legal_moves_scored")
        for row in positions
    )
    return {
        "results_path": str(results_path),
        "results_sha256": sha256(results_path),
        "model_id": results.get("model", {}).get("model_id"),
        "model_revision": results.get("model", {}).get("model_revision"),
        "tokenizer_sha256": tokenizer,
        "transformers_revision": (
            provenance.get("transformers_install", {})
            .get("vcs_info", {})
            .get("commit_id")
        ),
        "teacher_forced_smoke_positions": len(positions),
        "reported_legal_moves_scored": sum(
            int(row.get("legal_moves_scored", 0))
            for row in positions if isinstance(row, dict)
        ),
        "full_score_vectors_retained": full,
        "retained_scores_per_position": [
            len(row.get("top3", [])) if isinstance(row, dict) else 0
            for row in positions
        ],
        "admissible": False,
        "missing": [
            "only ranked top-3 sequence scores are retained, not full legal vectors",
            "no compatible shipped-Qwen labels/game clusters are bound to the smoke",
        ],
        "scope": "pinned newer-Qwen capability smoke; not a substitute for shipped-policy evidence",
    }


def inspect_qwen38_native(
    transcript_path: Path, setup_path: Path, pack_path: Path
) -> dict[str, Any]:
    """Inspect the newer-Qwen full-vector smoke without treating it as shipped."""
    setup = read_json(setup_path)
    pack = read_json(pack_path)
    vectors = []
    with transcript_path.open(encoding="utf-8") as source:
        for line in source:
            row = json.loads(line)
            response = row.get("response", {})
            if isinstance(response, dict) and isinstance(response.get("candidates"), list):
                vectors.append(row)
    pack_rows = {
        row.get("id"): row
        for row in pack.get("positions", [])
        if isinstance(row, dict) and isinstance(row.get("id"), str)
    }
    counts = []
    complete = 0
    token_aligned = 0
    fully_labelled = 0
    source_games = 0
    for row in vectors:
        response = row["response"]
        candidates = response["candidates"]
        counts.append(len(candidates))
        if len(candidates) == response.get("legal_moves_scored"):
            complete += 1
        if all(
            isinstance(candidate, dict)
            and isinstance(candidate.get("candidate_token_ids"), list)
            and isinstance(candidate.get("token_logprobs"), list)
            and len(candidate["candidate_token_ids"]) == len(candidate["token_logprobs"])
            for candidate in candidates
        ):
            token_aligned += 1
        position = pack_rows.get(row.get("position_id"), {})
        moves = position.get("moves", {})
        if (
            isinstance(moves, dict)
            and set(moves)
            == {
                candidate.get("move")
                for candidate in candidates if isinstance(candidate, dict)
            }
        ):
            fully_labelled += 1
        if isinstance(position.get("source_game_id"), str):
            source_games += 1
    return {
        "transcript_path": str(transcript_path),
        "transcript_sha256": sha256(transcript_path),
        "setup_path": str(setup_path),
        "setup_sha256": sha256(setup_path),
        "model_id": setup.get("model_id"),
        "model_revision": setup.get("model_revision"),
        "transformers_revision": setup.get("transformers_revision"),
        "positions": len(vectors),
        "candidate_counts": describe_counts(counts),
        "full_legal_vectors": complete,
        "vectors_with_aligned_token_ids_and_logprobs": token_aligned,
        "vectors_with_full_move_labels": fully_labelled,
        "vectors_with_source_game_id": source_games,
        "schema_supports_exact_within_smoke_normalization": bool(vectors)
        and complete == token_aligned == fully_labelled == len(vectors),
        "admissible_for_shipped_qwen_comparison": False,
        "missing": [
            "the model and native <move>...</move><|im_end|> interface are not the shipped Qwen scorer",
            "three smoke positions are not a representative or untouched split",
            "source_game_id is null, so whole-game cluster bootstrap is unavailable",
        ],
        "scope": "three-position pinned newer-Qwen native smoke; not a substitute for shipped",
    }


def inspect_frozen_eval(path: Path) -> dict[str, Any]:
    """Read pinned constants and output schema statically; never import the runner."""
    source = path.read_text(encoding="utf-8")
    tree = ast.parse(source)
    wanted = {
        "INCUMBENT_EVAL_PREFIX",
        "PINNED_INCUMBENT_ID",
        "PINNED_INCUMBENT_SAMPLER",
        "PINNED_INCUMBENT_REGISTRY_SHA256",
        "PINNED_POLICY_SNAPSHOT_SHA256",
        "PINNED_V2_SHA256",
        "PINNED_V2_META_SHA256",
    }
    constants: dict[str, Any] = {}
    for node in tree.body:
        if (
            isinstance(node, (ast.Assign, ast.AnnAssign))
            and isinstance(node.value, ast.Constant)
        ):
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            for target in targets:
                if isinstance(target, ast.Name) and target.id in wanted:
                    constants[target.id] = node.value.value
    prefix = constants.get("INCUMBENT_EVAL_PREFIX")
    local_manifests = []
    if isinstance(prefix, str):
        root = path.parents[1]
        local_manifests = [
            str(candidate)
            for candidate in root.glob(prefix.removeprefix("chess-trainer/") + "/**/*.json")
        ]
    record_block = re.search(
        r'record = \{(?P<body>.*?)\n\s*\}', source, flags=re.DOTALL
    )
    block = record_block.group("body") if record_block else ""
    retains_scores = '"scores"' in block or "'scores'" in block
    return {
        "source_path": str(path),
        "source_sha256": sha256(path),
        "pinned_constants": constants,
        "local_manifest_files": sorted(local_manifests),
        "record_retains_full_scores": retains_scores,
        "admissible": False,
        "missing": [
            "no retained local pointer/manifest payload under the pinned object prefix"
            if not local_manifests else "retained records contain choices/regret, not score vectors",
            "the frozen record schema persists choice/regret but not candidate scores or token counts",
            "the pinned pack has FEN-only rows, so shipped history-dependent guards and whole-game clustering are excluded",
        ],
        "scope": "pinned incumbent static-eval contract and immutable object prefix",
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--ensemble", type=Path, default=ENSEMBLE)
    parser.add_argument("--search", type=Path, default=SEARCH)
    parser.add_argument("--prereg", type=Path, default=PREREG)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--cross-evidence", type=Path, default=CROSS_EVIDENCE)
    parser.add_argument("--cross-pack", type=Path, default=CROSS_PACK)
    parser.add_argument("--cross-tokens", type=Path, default=CROSS_TOKENS)
    parser.add_argument("--cross-source", type=Path, default=CROSS_SOURCE)
    parser.add_argument("--qwen38-results", type=Path, default=QWEN38_RESULTS)
    parser.add_argument("--qwen38-provenance", type=Path, default=QWEN38_PROVENANCE)
    parser.add_argument(
        "--qwen38-native-transcript", type=Path, default=QWEN38_NATIVE_TRANSCRIPT
    )
    parser.add_argument("--qwen38-native-setup", type=Path, default=QWEN38_NATIVE_SETUP)
    parser.add_argument("--qwen38-native-pack", type=Path, default=QWEN38_NATIVE_PACK)
    parser.add_argument("--frozen-eval", type=Path, default=FROZEN_EVAL)
    args = parser.parse_args()

    for required in (
        args.prereg, args.ensemble, args.search, args.cross_evidence,
        args.cross_pack, args.cross_tokens, args.cross_source,
        args.qwen38_results, args.qwen38_provenance, args.frozen_eval,
        args.qwen38_native_transcript, args.qwen38_native_setup,
        args.qwen38_native_pack,
    ):
        if not required.is_file():
            raise SystemExit(f"required retained input is missing: {required}")

    report = {
        "schema_version": SCHEMA_VERSION,
        "task": 590,
        "mode": "offline_metadata_and_schema_only",
        "preregistration": {
            "path": str(args.prereg),
            "sha256": sha256(args.prereg),
        },
        "archives": {
            "ensemble_probe": inspect_ensemble(args.ensemble),
            "search_probe": inspect_search(args.search),
            "cross_model_correction": inspect_cross_model(
                args.cross_evidence,
                args.cross_pack,
                args.cross_tokens,
                args.cross_source,
            ),
            "qwen38_pinned_smoke": inspect_qwen38(
                args.qwen38_results, args.qwen38_provenance
            ),
            "qwen38_pinned_native_smoke_vectors": inspect_qwen38_native(
                args.qwen38_native_transcript,
                args.qwen38_native_setup,
                args.qwen38_native_pack,
            ),
            "frozen_eval_pinned_incumbent": inspect_frozen_eval(args.frozen_eval),
        },
        "tokenizer": {
            "used": False,
            "reason": (
                "No tokenizer was loaded. Correction and Qwen38 identity "
                "metadata include pinned tokenizer hashes, but the correction "
                "inventory explicitly leaves incumbent equality and Fireworks "
                "boundary parity unresolved; the other archives omit scorer "
                "tokenizer identity."
            ),
        },
        "comparison": {
            "ran": False,
            "admissible": False,
            "reasons": [
                "shipped/correction evidence lacks per-candidate completion token counts",
                "the correction run's raw sealed leaves are unavailable in this checkout",
                "correction incumbent tokenizer equality and candidate provider-boundary parity remain unresolved",
                "ensemble vectors omit move labels and whole-game cluster identity",
                "search records retain only a bounded candidate subset on most rows",
                "Qwen38 retains only top-3 scores and is not the shipped model",
                "Qwen38 native full vectors are only a three-position, non-shipped-interface smoke",
                "frozen incumbent records retain choices/regret rather than score vectors",
                "the older ensemble/search probes omit exact prompt/history and policy/guard stamps",
            ],
            "unavailable_metrics": [
                "changed-decision better/worse/tied",
                "mean and median regret delta",
                "severe-harm tails",
                "whole-game bootstrap interval",
            ],
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(args.output)


if __name__ == "__main__":
    main()