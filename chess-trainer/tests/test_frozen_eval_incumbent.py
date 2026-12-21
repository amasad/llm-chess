"""Task 582's paid runner must remain capped, aligned, and resumable."""
from __future__ import annotations

import json
import hashlib

import chess
import pytest

from chess_trainer import frozen_eval


FEN = "8/8/8/8/8/8/8/K6k w - - 0 1"


def _pack():
    return [{"fen": FEN, "stratum": "endgame", "moves": {"a1a2": 3, "a1b1": 1,
                                                           "a1b2": 2}}]


def test_pinned_runner_stops_before_a_position_that_exceeds_cap(tmp_path, monkeypatch):
    monkeypatch.setattr(frozen_eval, "verify_pinned_v2_pack", lambda path: _pack())
    called = []
    result = frozen_eval.run_pinned_incumbent_eval(
        lambda board: (["a1a2", "a1b1", "a1b2"], [1, 0, 0]),
        state_path=str(tmp_path / "state.json"), max_usd=1,
        usd_per_score_call=.5, max_score_calls=10, upload=False,
    )
    assert not result["manifest"]["complete"]
    assert result["manifest"]["records"] == []


def test_pinned_runner_records_choice_regret_and_resumes(tmp_path, monkeypatch):
    monkeypatch.setattr(frozen_eval, "verify_pinned_v2_pack", lambda path: _pack())
    state = tmp_path / "state.json"
    result = frozen_eval.run_pinned_incumbent_eval(
        lambda board: (["a1a2", "a1b1", "a1b2"], [.1, .9, .2]),
        state_path=str(state), max_usd=100, usd_per_score_call=.01,
        max_score_calls=10, upload=False,
    )
    record = result["manifest"]["records"][0]
    assert result["manifest"]["complete"]
    assert record["choice_uci"] == "a1b1"
    assert record["regret_cp"] == 2
    assert record["provenance"]["checkpoint_id"] == frozen_eval.PINNED_INCUMBENT_ID
    resumed = frozen_eval.run_pinned_incumbent_eval(
        lambda board: pytest.fail("a completed state must not call the provider"),
        state_path=str(state), max_usd=100, usd_per_score_call=.01,
        max_score_calls=10, upload=False,
    )
    assert resumed["manifest"]["records"] == result["manifest"]["records"]


def test_external_comparison_is_read_only_and_requires_alignment(
    tmp_path, monkeypatch
):
    pack = [{"fen": FEN, "moves": {"a1a2": 20, "a1b1": 5}}
            for _ in range(frozen_eval.PACK_V2_POSITIONS)]
    rows_a = [{"index": i, "fen": FEN, "choice_uci": "a1b1", "regret_cp": 15}
              for i in range(frozen_eval.PACK_V2_POSITIONS)]
    rows_b = [{"index": i, "fen": FEN, "choice_uci": "a1a2", "regret_cp": 0}
              for i in range(frozen_eval.PACK_V2_POSITIONS)]
    base = {
        "complete": True, "failures": 0,
        "next_index": frozen_eval.PACK_V2_POSITIONS,
        "pack": {
            "version": frozen_eval.PACK_V2_VERSION,
            "sha256": frozen_eval.PINNED_V2_SHA256,
            "metadata_sha256": frozen_eval.PINNED_V2_META_SHA256,
        },
    }
    one = {
        **base,
        "provenance": {
            "provider": "tinker",
            "checkpoint_id": frozen_eval.PINNED_INCUMBENT_ID,
            "sampler_path": frozen_eval.PINNED_INCUMBENT_SAMPLER,
            "registry_entry_canonical_sha256":
                frozen_eval.PINNED_INCUMBENT_REGISTRY_SHA256,
            "shipped_policy_snapshot_sha256":
                frozen_eval.PINNED_POLICY_SNAPSHOT_SHA256,
            "observed_retry_warnings": 0,
        },
        "records": rows_a,
    }
    two = {**base, "records": rows_b}
    a, b, p = tmp_path / "a.json", tmp_path / "b.json", tmp_path / "pointer.json"
    a.write_text(json.dumps(one)); b.write_text(json.dumps(two))
    p.write_text(json.dumps({
        "schema": "pinned-incumbent-static-eval-pointer/1",
        "manifest_sha256": hashlib.sha256(
            frozen_eval._canonical_bytes(one)
        ).hexdigest(),
        "pack_sha256": frozen_eval.PINNED_V2_SHA256,
        "pack_meta_sha256": frozen_eval.PINNED_V2_META_SHA256,
        "checkpoint_id": frozen_eval.PINNED_INCUMBENT_ID,
        "sampler_path": frozen_eval.PINNED_INCUMBENT_SAMPLER,
        "complete": True, "positions": frozen_eval.PACK_V2_POSITIONS,
        "failures": 0,
    }))
    monkeypatch.setattr(frozen_eval, "verify_pinned_v2_pack", lambda: pack)
    report = frozen_eval.paired_external_comparison(str(p), str(a), str(b))
    assert report["incumbent_minus_external_mean_regret_cp"] == 15
    assert report["paired_regret_se_cp"] == 0
    assert report["paired_regret_95ci_cp"] == [15, 15]
    two["records"][0]["fen"] = "wrong"
    b.write_text(json.dumps(two))
    with pytest.raises(ValueError, match="pinned pack"):
        frozen_eval.paired_external_comparison(str(p), str(a), str(b))
    p.write_text(p.read_text().replace(p.read_text()[20:24], "xxxx"))
    with pytest.raises((ValueError, json.JSONDecodeError)):
        frozen_eval.paired_external_comparison(str(p), str(a), str(b))


def test_external_comparison_rejects_truncated_results(tmp_path):
    manifest = {"complete": True, "failures": 0, "next_index": 1,
                "pack": {"version": frozen_eval.PACK_V2_VERSION,
                         "sha256": frozen_eval.PINNED_V2_SHA256,
                         "metadata_sha256": frozen_eval.PINNED_V2_META_SHA256},
                "records": [{"index": 0, "fen": FEN, "choice_uci": "a1a2",
                             "regret_cp": 0}]}
    with pytest.raises(ValueError, match="complete"):
        frozen_eval._validate_static_manifest(manifest)


def test_pull_incumbent_materializes_only_hash_verified_bytes(
    tmp_path, monkeypatch
):
    manifest = {
        "complete": True, "failures": 0,
        "next_index": frozen_eval.PACK_V2_POSITIONS,
        "pack": {"version": frozen_eval.PACK_V2_VERSION,
                 "sha256": frozen_eval.PINNED_V2_SHA256,
                 "metadata_sha256": frozen_eval.PINNED_V2_META_SHA256},
        "provenance": {
            "provider": "tinker",
            "checkpoint_id": frozen_eval.PINNED_INCUMBENT_ID,
            "sampler_path": frozen_eval.PINNED_INCUMBENT_SAMPLER,
            "registry_entry_canonical_sha256":
                frozen_eval.PINNED_INCUMBENT_REGISTRY_SHA256,
            "shipped_policy_snapshot_sha256":
                frozen_eval.PINNED_POLICY_SNAPSHOT_SHA256,
            "observed_retry_warnings": 0,
        },
        "records": [{"index": i, "fen": FEN, "choice_uci": "a1a2",
                     "regret_cp": 0}
                    for i in range(frozen_eval.PACK_V2_POSITIONS)],
    }
    digest = hashlib.sha256(frozen_eval._canonical_bytes(manifest)).hexdigest()
    pointer = tmp_path / "pointer.json"
    pointer.write_text(json.dumps({
        "schema": "pinned-incumbent-static-eval-pointer/1",
        "object_key": frozen_eval.INCUMBENT_EVAL_PREFIX + "/run/" + digest + ".json",
        "manifest_sha256": digest,
        "pack_sha256": frozen_eval.PINNED_V2_SHA256,
        "pack_meta_sha256": frozen_eval.PINNED_V2_META_SHA256,
        "checkpoint_id": frozen_eval.PINNED_INCUMBENT_ID,
        "sampler_path": frozen_eval.PINNED_INCUMBENT_SAMPLER,
        "complete": True, "positions": frozen_eval.PACK_V2_POSITIONS,
        "failures": 0,
    }))
    from chess_trainer import object_store
    monkeypatch.setattr(
        object_store, "download_text",
        lambda key: frozen_eval._canonical_bytes(manifest).decode(),
    )
    destination = tmp_path / "cache" / "manifest.json"
    monkeypatch.setattr(
        frozen_eval, "verify_pinned_v2_pack",
        lambda: [{"fen": FEN, "moves": {"a1a2": 0}}
                 for _ in range(frozen_eval.PACK_V2_POSITIONS)],
    )
    frozen_eval.pull_incumbent_manifest(str(pointer), str(destination))
    assert json.loads(destination.read_text()) == manifest


def test_static_manifest_rejects_illegal_choice_and_forged_regret(monkeypatch):
    pack = [{"fen": FEN, "moves": {"a1a2": 10, "a1b1": 0}}
            for _ in range(frozen_eval.PACK_V2_POSITIONS)]
    base_records = [{"index": i, "fen": FEN, "choice_uci": "a1a2",
                     "regret_cp": 0}
                    for i in range(frozen_eval.PACK_V2_POSITIONS)]
    manifest = {
        "complete": True, "failures": 0,
        "next_index": frozen_eval.PACK_V2_POSITIONS,
        "pack": {"version": frozen_eval.PACK_V2_VERSION,
                 "sha256": frozen_eval.PINNED_V2_SHA256,
                 "metadata_sha256": frozen_eval.PINNED_V2_META_SHA256},
        "records": base_records,
    }
    frozen_eval._validate_static_manifest(manifest, pack_rows=pack)
    manifest["records"][0]["choice_uci"] = "a1b2"
    with pytest.raises(ValueError, match="pinned pack"):
        frozen_eval._validate_static_manifest(manifest, pack_rows=pack)
    manifest["records"][0]["choice_uci"] = "a1a2"
    manifest["records"][0]["regret_cp"] = 99
    with pytest.raises(ValueError, match="pinned pack"):
        frozen_eval._validate_static_manifest(manifest, pack_rows=pack)


def test_runner_writes_local_manifest_without_upload(tmp_path, monkeypatch):
    monkeypatch.setattr(frozen_eval, "verify_pinned_v2_pack", lambda path: _pack())
    manifest_path = tmp_path / "manifest.json"
    result = frozen_eval.run_pinned_incumbent_eval(
        lambda board: (["a1a2", "a1b1", "a1b2"], [.9, .2, .1]),
        state_path=str(tmp_path / "state.json"), max_usd=1,
        usd_per_score_call=.01, max_score_calls=3, upload=False,
        manifest_path=str(manifest_path),
    )
    assert json.loads(manifest_path.read_text()) == result["manifest"]


def test_resume_state_is_bound_to_pack_and_incumbent(tmp_path, monkeypatch):
    monkeypatch.setattr(frozen_eval, "verify_pinned_v2_pack", lambda path: _pack())
    state = tmp_path / "state.json"
    frozen_eval.run_pinned_incumbent_eval(
        lambda board: (["a1a2", "a1b1", "a1b2"], [.9, .2, .1]),
        state_path=str(state), max_usd=1, usd_per_score_call=.01,
        max_score_calls=3, upload=False,
    )
    stale = json.loads(state.read_text())
    stale["records"][0]["fen"] = "wrong"
    state.write_text(json.dumps(stale))
    with pytest.raises(RuntimeError, match="resume record"):
        frozen_eval.run_pinned_incumbent_eval(
            lambda board: pytest.fail("stale state must fail before scoring"),
            state_path=str(state), max_usd=1, usd_per_score_call=.01,
            max_score_calls=3, upload=False,
        )


def test_pinned_registry_entry_hash_is_verified(monkeypatch):
    entry = {"sampler_path": frozen_eval.PINNED_INCUMBENT_SAMPLER, "id": "x"}
    monkeypatch.setattr(
        frozen_eval, "PINNED_INCUMBENT_REGISTRY_SHA256",
        hashlib.sha256(frozen_eval._canonical_bytes(entry)).hexdigest(),
    )
    frozen_eval.verify_pinned_registry_entry(entry)
    entry["id"] = "wrong"
    with pytest.raises(RuntimeError, match="hash"):
        frozen_eval.verify_pinned_registry_entry(entry)