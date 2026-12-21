from __future__ import annotations

import importlib.util
import json
from pathlib import Path


SCRIPT = Path(__file__).resolve().parents[1] / "scripts/qwen590_scoring_archive_audit.py"
SPEC = importlib.util.spec_from_file_location("qwen590_scoring_archive_audit", SCRIPT)
assert SPEC is not None and SPEC.loader is not None
audit = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(audit)


def dump(path: Path, value: object) -> Path:
    path.write_text(json.dumps(value), encoding="utf-8")
    return path


def test_cross_model_admissibility_requires_local_sealed_leaves(tmp_path: Path) -> None:
    entries = [
        {"path": "run/vectors/incumbent/a.json", "sha256": "1" * 64},
        {"path": "run/vectors/fullweight/a.json", "sha256": "2" * 64},
        {"path": "run/stockfish_depth12/a.json", "sha256": "3" * 64},
    ]
    pack = {
        "positions": [{
            "split": "confirmation",
            "history_uci": ["e2e4"],
            "game_cluster_id": "game",
            "source_game_fingerprint": "source",
        }]
    }
    tokens = {"tokenizer_sha256": "a" * 64, "method": "candidate only"}
    source = {
        "files": {"hf_export/tokenizer.json": {"sha256": "a" * 64}}
    }
    report = audit.inspect_cross_model(
        dump(tmp_path / "evidence.json", {"entries": entries}),
        dump(tmp_path / "pack.json", pack),
        dump(tmp_path / "tokens.json", tokens),
        dump(tmp_path / "source.json", source),
        workspace_root=tmp_path,
    )
    assert report["identity"]["candidate_tokenizer_hashes_match"] is True
    assert report["representative_pack"]["all_have_history"] is True
    assert report["admissibility"]["normalization_comparison_runnable_from_checkout"] is False
    assert any(
        "leaf payloads" in reason for reason in report["admissibility"]["missing"]
    )


def test_qwen38_top3_is_not_a_full_vector(tmp_path: Path) -> None:
    results = {
        "model": {"model_id": "Qwen/test", "model_revision": "revision"},
        "teacher_forced_legal_set_smoke": {
            "positions": [{
                "legal_moves_scored": 20,
                "top3": [{"move": "a2a3", "sequence_logprob": -1.0}] * 3,
            }]
        },
    }
    provenance = {
        "files_verified": [{
            "path": "tokenizer.json",
            "expected_sha256": "b" * 64,
        }],
        "transformers_install": {"vcs_info": {"commit_id": "transformers"}},
    }
    report = audit.inspect_qwen38(
        dump(tmp_path / "results.json", results),
        dump(tmp_path / "provenance.json", provenance),
    )
    assert report["tokenizer_sha256"] == "b" * 64
    assert report["reported_legal_moves_scored"] == 20
    assert report["full_score_vectors_retained"] == 0
    assert report["admissible"] is False


def test_native_smoke_schema_is_complete_but_not_shipped(tmp_path: Path) -> None:
    transcript = tmp_path / "transcript.jsonl"
    transcript.write_text(json.dumps({
        "position_id": "p1",
        "response": {
            "legal_moves_scored": 2,
            "candidates": [
                {
                    "move": move,
                    "candidate_token_ids": [1, token],
                    "token_logprobs": [-0.1, -0.2],
                    "sequence_logprob": -0.3,
                }
                for move, token in (("a2a3", 2), ("a2a4", 3))
            ],
        },
    }) + "\n", encoding="utf-8")
    setup = dump(tmp_path / "setup.json", {
        "model_id": "Qwen/newer",
        "model_revision": "revision",
        "transformers_revision": "transformers",
    })
    pack = dump(tmp_path / "pack.json", {
        "positions": [{
            "id": "p1",
            "moves": {"a2a3": 0, "a2a4": -10},
            "source_game_id": None,
        }]
    })
    report = audit.inspect_qwen38_native(transcript, setup, pack)
    assert report["full_legal_vectors"] == 1
    assert report["vectors_with_aligned_token_ids_and_logprobs"] == 1
    assert report["vectors_with_full_move_labels"] == 1
    assert report["schema_supports_exact_within_smoke_normalization"] is True
    assert report["admissible_for_shipped_qwen_comparison"] is False