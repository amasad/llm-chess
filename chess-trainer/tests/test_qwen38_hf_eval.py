from types import SimpleNamespace

import chess
import pytest

from chess_trainer import qwen38_hf_eval as audit


def test_pack_selection_is_deterministic_and_spans_full_pack():
    rows = [{"i": i} for i in range(200)]
    selected, indices = audit.select_frozen_rows(rows, 50)
    assert len(selected) == 50
    assert indices[0] == 0
    assert indices[-1] == 199
    assert len(set(indices)) == 50
    assert [row["i"] for row in selected] == indices


@pytest.mark.parametrize("n", [0, 201])
def test_pack_selection_rejects_bad_size(n):
    with pytest.raises(ValueError):
        audit.select_frozen_rows([{}] * 200, n)


def test_strict_terse_format_rejects_extra_prose():
    assert audit.strict_format_ok("e2e4", cot=False, parser_format_ok=True)
    assert not audit.strict_format_ok("e2e4 is best", cot=False, parser_format_ok=True)
    assert audit.strict_format_ok(
        "reason\n<move>e2e4</move>", cot=True, parser_format_ok=True
    )
    assert not audit.strict_format_ok(
        "reason e2e4", cot=True, parser_format_ok=False
    )


def test_failure_categories_keep_fallback_separate():
    legal = chess.Move.from_uci("e2e4")
    parsed = SimpleNamespace(legal=True, well_formed=True, raw="e2e4", move=legal)
    assert audit.failure_category(parsed, strict_ok=True, cot=True) == "legal_strict_format"
    assert audit.failure_category(parsed, strict_ok=False, cot=True) == "legal_parser_fallback"
    assert audit.failure_category(parsed, strict_ok=False, cot=False) == "legal_extra_text"


def test_position_summary_conditions_quality_on_legal_moves():
    records = [
        {
            "legal": True, "strict_format_ok": True, "parser_format_ok": True,
            "regret_cp": 0, "best_move": True, "top3": True, "blunder": False,
            "severe_blunder": False, "completion_tokens": 4,
            "latency_seconds": 1.0, "failure_category": "legal_strict_format",
            "grounded_ok": 1, "grounded_total": 1, "reason_chars": 10,
        },
        {
            "legal": False, "strict_format_ok": False, "parser_format_ok": False,
            "regret_cp": None, "best_move": False, "top3": False, "blunder": False,
            "severe_blunder": False, "completion_tokens": 8,
            "latency_seconds": 3.0, "failure_category": "malformed_or_no_move",
            "grounded_ok": 0, "grounded_total": 1, "reason_chars": 20,
        },
    ]
    summary = audit.summarize_position_records(records, cot=True)
    assert summary["legal_rate"] == 0.5
    assert summary["mean_regret_cp_legal_only"] == 0
    assert summary["best_move_rate_legal_only"] == 1.0
    assert summary["avg_completion_tokens"] == 6
    assert summary["grounded_claim_rate"] == 0.5


def test_game_summary_never_counts_fallback():
    games = [
        {"completed": False, "model_score": 0.0, "plies": 3, "forfeit_ply": 4},
        {"completed": True, "model_score": 0.5, "plies": 80, "forfeit_ply": None},
    ]
    summary = audit.summarize_games(games, max_plies=80)
    assert summary["completion_rate"] == 0.5
    assert summary["match_score"] == 0.25
    assert summary["median_forfeit_ply"] == 4
    assert summary["fallback_moves_played"] == 0
    assert summary["strict_no_fallback_policy"] is True


def test_completion_game_forfeits_legal_cot_parser_recovery():
    class FakeSampler:
        def generate(self, *args, **kwargs):
            return audit.Generation(
                text="I would choose e2e4",
                token_ids=[1, 2, 3],
                latency_seconds=0.01,
            )

    game = audit.play_game(
        FakeSampler(),
        engine=SimpleNamespace(),
        cot=True,
        sampled=False,
        model_color=chess.WHITE,
        game_index=0,
        max_plies=20,
        seed=1,
    )
    assert game["completed"] is False
    assert game["forfeit_reason"] == "non_strict_format"
    assert game["termination"] == "model_non_strict_format_forfeit"
    assert game["moves_uci"] == []


def test_snapshot_verification_rejects_untrusted_manifest(tmp_path):
    model_dir = tmp_path / "model"
    model_dir.mkdir()
    manifest = tmp_path / "manifest.json"
    manifest.write_text("{}")
    with pytest.raises(RuntimeError, match="untrusted provenance manifest"):
        audit.validate_local_snapshot(model_dir, manifest)


def test_snapshot_verification_checks_every_pinned_file(tmp_path, monkeypatch):
    model_dir = tmp_path / "model"
    model_dir.mkdir()
    pinned = model_dir / "config.json"
    pinned.write_text("expected")
    manifest = tmp_path / "manifest.json"
    manifest.write_text(
        """{
          "model_id": "Qwen/Qwen3.8-27B",
          "requested_revision": "1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0",
          "huggingface_api_revision": "1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0",
          "all_files_match": true,
          "all_weight_shards_present": true,
          "weight_shards_expected": 0,
          "files_verified": [{
            "path": "config.json",
            "expected_sha256": "cea23dd4b87e8b00d19fb9ccaaef93e97353c7353e2070f3baf05aeb3995dff4",
            "size_bytes": 8
          }]
        }"""
    )
    monkeypatch.setattr(
        audit,
        "PROVENANCE_MANIFEST_SHA256",
        audit.file_sha256(manifest),
    )
    verified = audit.validate_local_snapshot(model_dir, manifest)
    assert verified["files_verified"] == 1
    pinned.write_text("substitute")
    with pytest.raises(RuntimeError, match="pinned model hash mismatch"):
        audit.validate_local_snapshot(model_dir, manifest)