"""
Tests for the fullweight2m offline campaign machinery.

Covers:
- prepare/preflight separation and phase gate logic
- arm consumption ordering (only after all checks pass)
- launch gate (arm file, in-progress resume, done refusal)
- prereg PLACEHOLDER detection
- approval gate format validation
- Lambda TTL gate
- budget: strict non-overlapping fields, finite/nonneg validation, cutoff
- budget preflight worst-case proof
- monitor_decision helper (stale heartbeat, relay, checkpoint failure, threshold)
- corpus holdout exclusion with backfill (streaming, four categories, malformed row)
- source interval ledger accounting after backfill
- structured slice identity: canonical position uniqueness, malformed rows
- ordered gate blocking: conv fail -> wide bench BLOCKED -> Elo BLOCKED
- real runner injection into EvalStateMachine
- token counting with fake tokenizer seam
- no-default mutation: register_trained_checkpoint checks, idempotency
- verdict: CLOSE vs RECOMMEND logic, Elo delta band
- sealed run plan: hash tamper detection
- provider termination evidence: exact confirmed_by string
- mirrored corpus: hash/rows validation
"""
from __future__ import annotations

import hashlib
import json
import os
import tempfile
import time
from pathlib import Path
from typing import Any
from unittest import mock

import pytest

# ── Env before import ───────────────────────────────────────────────────────
os.environ.setdefault("CONSUMPTION_SCAN_REPORTS", "0")
os.environ.setdefault("CONSUMPTION_LEDGER_OBJECT_STORAGE", "0")

import chess_trainer.fullweight2m_run as m


# ── Shared helpers ──────────────────────────────────────────────────────────

def _write(path: str, obj: Any) -> None:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w") as f:
        if isinstance(obj, str):
            f.write(obj)
        else:
            json.dump(obj, f)


def _write_jsonl(path: str, rows: list[dict]) -> None:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w") as f:
        for row in rows:
            f.write(json.dumps(row, separators=(",", ":")) + "\n")


def _valid_approval(external_spend_usd: float = 0.0) -> dict:
    receipt = {
        "approved": True,
        "approved_by": "test_operator",
        "approved_at": "2026-08-13T10:00:00Z",
        "campaign": "fullweight2m",
        "budget_cap_usd": 2000.0,
        "external_spend_usd": external_spend_usd,
        "note": "test",
    }
    if os.path.exists(m.PREREG_PATH):
        receipt["prereg_sha256"] = hashlib.sha256(
            Path(m.PREREG_PATH).read_bytes()).hexdigest()
    return receipt


def _valid_smoke(steps_per_hour: float = 1200.0,
                 external_spend_usd: float = 0.0) -> dict:
    runtime = {
        "python": "3.11.9", "torch": "2.7.0", "cuda": "12.8",
        "cudnn": 91002, "transformers": "5.13.1",
        "tokenizers": "0.22.2", "safetensors": "0.8.0",
        "huggingface_hub": "1.23.0",
    }
    return {
        "reference_instance_id": "box-a",
        "resume_instance_id": "box-b",
        "termination_confirmed": True,
        "relayed_pointer": "fullweight2m/smoke/ckpt_step3",
        "relayed_manifest_sha256": "a" * 64,
        "runtime_fingerprint": runtime,
        "reference": {"losses": [1.0], "parameter_digest": "b" * 64},
        "resumed": {"losses": [1.0], "parameter_digest": "b" * 64},
        "compare_result": {"ok": True},
        "smoke_at": "2026-08-12T10:00:00Z",
        "spend_usd": external_spend_usd,
        "throughput": "tiny-smoke 1000 steps/hour",
        "throughput_probe": {
            "model": m.BASE_MODEL, "revision": m.BASE_REVISION,
            "global_batch": m.BATCH, "max_seq_len": m.MAX_SEQ,
            "full_param": True, "lora_rank": 0,
            "rows_per_hour": steps_per_hour * m.BATCH,
            "final_export_seconds": 900.0,
        },
    }


@pytest.fixture(autouse=True)
def _isolated(tmp_path, monkeypatch):
    """Redirect ledger, campaign, corpus, approval, smoke, run-plan to tmp."""
    monkeypatch.setenv("CONSUMPTION_LEDGER", str(tmp_path / "ledger.jsonl"))
    monkeypatch.setenv("CONSUMPTION_SCAN_REPORTS", "0")
    monkeypatch.setenv("CONSUMPTION_LEDGER_OBJECT_STORAGE", "0")
    monkeypatch.setattr(m, "ART", str(tmp_path / "artifacts"))
    monkeypatch.setattr(m, "ARM_FILE", str(tmp_path / "artifacts" / ".arm-fw2m"))
    monkeypatch.setattr(m, "CAMPAIGN_PATH", str(tmp_path / "artifacts" / "campaign.json"))
    monkeypatch.setattr(m, "REPORT_PATH", str(tmp_path / "artifacts" / "report.json"))
    monkeypatch.setattr(m, "CORPUS_PATH", str(tmp_path / "artifacts" / "corpus.jsonl"))
    monkeypatch.setattr(m, "APPROVAL_PATH", str(tmp_path / "approval.json"))
    monkeypatch.setattr(m, "SMOKE_PATH", str(tmp_path / "smoke.json"))
    monkeypatch.setattr(m, "SMOKE_FAILURES_DIR", str(tmp_path / "smoke-failures"))
    monkeypatch.setattr(m, "RUN_PLAN_PATH", str(tmp_path / "run_plan.json"))
    monkeypatch.setattr(m, "PREREG_PATH", str(tmp_path / "prereg.md"))
    monkeypatch.setattr(m, "VERDICT_PATH", str(tmp_path / "verdict.md"))
    os.makedirs(str(tmp_path / "artifacts"), exist_ok=True)
    yield tmp_path


# ─────────────────────────────────────────────────────────────────────────────
# Frozen constants
# ─────────────────────────────────────────────────────────────────────────────

class TestFrozenConstants:
    def test_totals(self):
        assert m.TOTAL == 2_000_000
        assert m.TERSE_ROWS == 1_840_000
        assert m.COT_ROWS == 160_000
        assert m.TERSE_ROWS + m.COT_ROWS == m.TOTAL

    def test_model_and_training(self):
        assert m.BASE_MODEL == "Qwen/Qwen3-8B"
        assert m.BATCH == 128
        assert m.LR == pytest.approx(2e-5)
        assert m.TOTAL_STEPS == 15_625   # ceil(2_000_000 / 128)

    def test_budget_ordering(self):
        assert 0 < m.STOP_THRESH < m.HARD_CAP
        assert m.UPLOAD_EVAL_RES > 0
        assert m.CONTINGENCY >= 0

    def test_holdout_categories(self):
        assert len(m._HOLDOUT_CATS) == 4
        assert set(m._HOLDOUT_CATS) == {"game_id", "position", "exact_game", "opponent_line"}


# ─────────────────────────────────────────────────────────────────────────────
# Prepare/preflight separation
# ─────────────────────────────────────────────────────────────────────────────

class TestPhaseSeparation:
    """prepare must not require arm/approval/TTL; preflight must require them."""

    def test_prepare_does_not_check_arm_file(self, tmp_path):
        """prepare runs without arm file present."""
        # We patch the heavy internal calls; just confirm prepare entrypoint
        # does not call _approval_gate/_lambda_ttl_gate/_prereg_gate
        calls = []
        def noop_build(pack, path):
            calls.append("build_corpus")
            return {"total_rows": m.TOTAL, "terse_rows": m.TERSE_ROWS,
                    "structured_rows": m.COT_ROWS, "corpus_sha256": "a" * 64,
                    "source_interval": {"start": 0, "end": 1},
                    "dataset_key": "dk", "token_totals": {"total_tokens": 100}}

        args = mock.MagicMock()
        args.structured_slice = str(tmp_path / "slice.jsonl")
        args.skip_tokens = True
        _write_jsonl(str(tmp_path / "slice.jsonl"), [])

        with mock.patch.object(m, "_load_pack_safe", return_value={}), \
             mock.patch.object(m, "build_corpus", noop_build), \
             mock.patch.object(m, "_approval_gate", side_effect=AssertionError("should not call")) as ag, \
             mock.patch.object(m, "_lambda_ttl_gate", side_effect=AssertionError("should not call")) as lt, \
             mock.patch.object(m, "_prereg_gate", side_effect=AssertionError("should not call")) as pg:
            m.phase_prepare(args)

    def test_preflight_requires_prereg_no_placeholder(self, tmp_path):
        """preflight blocks if prereg has PLACEHOLDER."""
        # Write prereg with PLACEHOLDER (no arm file needed for preflight)
        _write(m.PREREG_PATH, "# Test\nPLACEHOLDER value\n")
        with pytest.raises(SystemExit, match="PLACEHOLDER"):
            m.phase_preflight(mock.MagicMock(
                instance_type=None, instance_usd_per_hour=None))

    def test_preflight_does_not_require_arm_file(self, tmp_path):
        """preflight must NOT require or consume the arm; it only seals a plan.

        It fails later (on corpus), NOT on a missing arm file.
        """
        _write(m.PREREG_PATH, "# Clean\nno placeholders\n")
        _write(m.APPROVAL_PATH, _valid_approval())
        _write(m.SMOKE_PATH, _valid_smoke())
        # No arm file, no corpus -> should fail on corpus, never on arm.
        with mock.patch.object(m, "LAMBDA_TTL", 12.0):
            with pytest.raises(SystemExit) as exc:
                m.phase_preflight(mock.MagicMock(
                    instance_type=None, instance_usd_per_hour=14.32))
        assert "arm" not in str(exc.value).lower()
        assert "corpus not built" in str(exc.value)


# ─────────────────────────────────────────────────────────────────────────────
# Preflight seals plan without consuming arm
# ─────────────────────────────────────────────────────────────────────────────

class TestPreflightSealsPlan:
    """Preflight seals a plan and must NEVER consume the arm."""

    def _prep_valid_state(self, tmp_path):
        _write(m.PREREG_PATH, "# Clean prereg\nall pinned\n")
        _write(m.APPROVAL_PATH, _valid_approval())
        _write(m.SMOKE_PATH, _valid_smoke())
        corpus_report = {
            "total_rows": m.TOTAL, "terse_rows": m.TERSE_ROWS,
            "structured_rows": m.COT_ROWS, "corpus_sha256": "a" * 64,
            "source_interval": {"start": 60_000_000, "end": 61_840_001},
            "dataset_key": "fw2m_dataset_s2000000_sha" + "a" * 16,
            "token_totals": {"total_tokens": 999, "terse": {}, "structured": {}},
        }
        _write(m.REPORT_PATH, corpus_report)
        _write_jsonl(m.CORPUS_PATH, [{"id": "x"}] * 1)

    def test_preflight_does_not_consume_arm_even_if_present(self, tmp_path):
        """If an arm exists, preflight leaves it untouched (run consumes it)."""
        self._prep_valid_state(tmp_path)
        arm = Path(m.ARM_FILE)
        arm.touch()

        with mock.patch.object(m, "LAMBDA_TTL", 12.0), \
             mock.patch.object(m, "verify_mirrored_corpus"), \
             mock.patch.object(m, "snapshot_serving_default",
                               return_value={"default_id": "d1"}), \
             mock.patch.object(m, "seal_run_plan",
                               return_value={"plan_sha256": "z" * 64, "sealed_at": "t"}), \
             mock.patch("chess_trainer.fullweight2m_run.preflight_budget_check",
                        return_value={"worst_case_total_usd": 350.0,
                                      "stop_threshold_usd": 1900.0, "passes": True}):
            m.phase_preflight(mock.MagicMock(
                instance_type="gpu_8x_a100", instance_usd_per_hour=14.32))

        assert arm.exists(), "Preflight must NOT consume the arm"

    def test_preflight_records_plan_sha_and_state(self, tmp_path):
        self._prep_valid_state(tmp_path)
        with mock.patch.object(m, "LAMBDA_TTL", 12.0), \
             mock.patch.object(m, "verify_mirrored_corpus"), \
             mock.patch.object(m, "snapshot_serving_default",
                               return_value={"default_id": "d1"}), \
             mock.patch.object(m, "seal_run_plan",
                               return_value={"plan_sha256": "z" * 64, "sealed_at": "t"}), \
             mock.patch("chess_trainer.fullweight2m_run.preflight_budget_check",
                        return_value={"worst_case_total_usd": 350.0,
                                      "stop_threshold_usd": 1900.0, "passes": True}):
            m.phase_preflight(mock.MagicMock(
                instance_type="gpu_8x_a100", instance_usd_per_hour=14.32))
        doc = json.loads(Path(m.CAMPAIGN_PATH).read_text())
        assert doc["state"] == "preflight_done"
        assert doc["run_plan_sha256"] == "z" * 64


# ─────────────────────────────────────────────────────────────────────────────
# Prereg gate
# ─────────────────────────────────────────────────────────────────────────────

class TestPreregGate:
    def test_blocks_missing(self, tmp_path):
        with pytest.raises(SystemExit, match="prereg document missing"):
            m._prereg_gate()

    def test_blocks_placeholder(self, tmp_path):
        _write(m.PREREG_PATH, "# Some PLACEHOLDER here\n")
        with pytest.raises(SystemExit, match="PLACEHOLDER"):
            m._prereg_gate()

    def test_passes_clean(self, tmp_path):
        _write(m.PREREG_PATH, "# All pinned\nno placeholders\n")
        sha = m._prereg_gate()
        assert len(sha) == 64

    def test_sha_recorded_in_campaign(self, tmp_path):
        _write(m.PREREG_PATH, "# Clean\npinned\n")
        sha = m._prereg_gate()
        doc = json.loads(Path(m.CAMPAIGN_PATH).read_text())
        assert doc["prereg_sha256"] == sha


# ─────────────────────────────────────────────────────────────────────────────
# Approval gate
# ─────────────────────────────────────────────────────────────────────────────

class TestApprovalGate:
    def test_blocks_missing(self):
        with pytest.raises(SystemExit, match="approval receipt missing"):
            m._approval_gate()

    def test_blocks_approved_false(self, tmp_path):
        r = _valid_approval(); r["approved"] = False
        _write(m.APPROVAL_PATH, r)
        with pytest.raises(SystemExit, match="approved=true"):
            m._approval_gate()

    def test_blocks_wrong_campaign(self, tmp_path):
        r = _valid_approval(); r["campaign"] = "other"
        _write(m.APPROVAL_PATH, r)
        with pytest.raises(SystemExit, match="campaign mismatch"):
            m._approval_gate()

    def test_blocks_wrong_cap(self, tmp_path):
        r = _valid_approval(); r["budget_cap_usd"] = 999.0
        _write(m.APPROVAL_PATH, r)
        with pytest.raises(SystemExit, match="budget_cap_usd"):
            m._approval_gate()

    def test_passes_valid(self, tmp_path):
        _write(m.APPROVAL_PATH, _valid_approval())
        result = m._approval_gate()
        assert result["approved"] is True


# ─────────────────────────────────────────────────────────────────────────────
# Smoke gate
# ─────────────────────────────────────────────────────────────────────────────

class TestSmokeGate:
    def test_blocks_missing(self):
        with pytest.raises(SystemExit, match="smoke evidence missing"):
            m._smoke_gate()

    def test_blocks_no_terminate(self, tmp_path):
        e = _valid_smoke(); e["termination_confirmed"] = False
        _write(m.SMOKE_PATH, e)
        with pytest.raises(SystemExit, match="TERMINATION_NOT_CONFIRMED"):
            m._smoke_gate()

    def test_blocks_no_relay(self, tmp_path):
        e = _valid_smoke(); del e["relayed_pointer"]
        _write(m.SMOKE_PATH, e)
        with pytest.raises(SystemExit, match="MISSING: relayed_pointer"):
            m._smoke_gate()

    def test_blocks_no_fresh_box(self, tmp_path):
        e = _valid_smoke(); e["resume_instance_id"] = e["reference_instance_id"]
        _write(m.SMOKE_PATH, e)
        with pytest.raises(SystemExit, match="same instance"):
            m._smoke_gate()

    def test_blocks_zero_steps_per_hour(self, tmp_path):
        e = _valid_smoke(); e["throughput_probe"]["rows_per_hour"] = 0
        _write(m.SMOKE_PATH, e)
        with pytest.raises(SystemExit, match="rows_per_hour"):
            m._smoke_gate()

    def test_passes_valid(self, tmp_path):
        _write(m.SMOKE_PATH, _valid_smoke(1500.0))
        ev = m._smoke_gate()
        assert ev["steps_per_hour"] == 1500.0


# ─────────────────────────────────────────────────────────────────────────────
# Budget helpers — strict non-overlapping fields
# ─────────────────────────────────────────────────────────────────────────────

class TestBudgetProjection:
    def test_all_fields_present(self):
        p = m.compute_budget_projection(
            spent_external_usd=50.0,
            accrued_unbilled_usd=28.64,
            committed_interval_usd=14.32,
        )
        for key in ("spent_external_usd", "accrued_unbilled_usd",
                    "committed_interval_usd", "upload_eval_reserve_usd",
                    "contingency_usd", "projected_total_usd",
                    "stop_threshold_usd", "hard_cap_usd",
                    "over_stop_threshold", "over_hard_cap"):
            assert key in p, key

    def test_no_overlap_all_summed(self):
        p = m.compute_budget_projection(
            spent_external_usd=10.0,
            accrued_unbilled_usd=5.0,
            committed_interval_usd=3.0,
            upload_eval_reserve_usd=20.0,
            contingency_usd=7.0,
        )
        assert p["projected_total_usd"] == pytest.approx(45.0)

    def test_negative_field_raises(self):
        with pytest.raises(ValueError, match="non-negative"):
            m.compute_budget_projection(
                spent_external_usd=-1.0,
                accrued_unbilled_usd=0.0,
                committed_interval_usd=0.0,
            )

    def test_infinite_field_raises(self):
        import math
        with pytest.raises(ValueError, match="non-negative"):
            m.compute_budget_projection(
                spent_external_usd=float("inf"),
                accrued_unbilled_usd=0.0,
                committed_interval_usd=0.0,
            )

    def test_nan_field_raises(self):
        import math
        with pytest.raises(ValueError, match="non-negative"):
            m.compute_budget_projection(
                spent_external_usd=float("nan"),
                accrued_unbilled_usd=0.0,
                committed_interval_usd=0.0,
            )

    def test_over_stop_threshold(self):
        p = m.compute_budget_projection(
            spent_external_usd=1800.0,
            accrued_unbilled_usd=80.0,
            committed_interval_usd=30.0,
            upload_eval_reserve_usd=m.UPLOAD_EVAL_RES,
            contingency_usd=m.CONTINGENCY,
        )
        # 1800+80+30 = 1910 > 1900 cash stop; all-in 2010 > 2000.
        assert p["over_stop_threshold"] is True
        assert p["over_hard_cap"] is True

    def test_assert_budget_ok_stop_threshold_raises(self):
        p = {"projected_total_usd": 1950.0, "over_stop_threshold": True,
             "over_hard_cap": False, "stop_threshold_usd": 1900.0, "hard_cap_usd": 2000.0}
        with pytest.raises(SystemExit, match="STOP THRESHOLD"):
            m.assert_budget_ok(p)

    def test_assert_budget_ok_hard_cap_raises(self):
        p = {"projected_total_usd": 2050.0, "over_stop_threshold": True,
             "over_hard_cap": True, "stop_threshold_usd": 1900.0, "hard_cap_usd": 2000.0}
        with pytest.raises(SystemExit, match="HARD CAP"):
            m.assert_budget_ok(p)

    def test_assert_budget_ok_safe(self):
        p = {"projected_total_usd": 100.0, "over_stop_threshold": False,
             "over_hard_cap": False, "stop_threshold_usd": 1900.0, "hard_cap_usd": 2000.0}
        m.assert_budget_ok(p)  # no raise


class TestBudgetPreflight:
    def test_proof_passes_fast_smoke(self):
        # With 2000 steps/hr: 15625/2000*1.2 = 9.375h * $14.32 = $134.25 + 75+25 = $234.25 < 400
        proof = m.preflight_budget_check(
            instance_usd_per_hour=14.32,
            estimated_train_hours=15_625 / 2000,
            smoke_steps_per_hour=2000.0,
        )
        assert proof["passes"] is True
        assert proof["worst_case_total_usd"] < m.STOP_THRESH

    def test_proof_fails_slow_smoke(self):
        # With 120 steps/hr: 15625/120*1.2 = 156.25h * $14.32 = $2237.50 -> fail
        with pytest.raises(SystemExit, match="PREFLIGHT BUDGET FAIL"):
            m.preflight_budget_check(
                instance_usd_per_hour=14.32,
                estimated_train_hours=15_625 / 120,
                smoke_steps_per_hour=120.0,
            )

    def test_zero_steps_per_hour_raises(self):
        with pytest.raises(ValueError, match="smoke_steps_per_hour"):
            m.preflight_budget_check(
                instance_usd_per_hour=14.32,
                estimated_train_hours=10.0,
                smoke_steps_per_hour=0.0,
            )

    def test_zero_price_raises(self):
        with pytest.raises(ValueError, match="instance_usd_per_hour"):
            m.preflight_budget_check(
                instance_usd_per_hour=0.0,
                estimated_train_hours=10.0,
                smoke_steps_per_hour=1000.0,
            )


class TestMonitorDecision:
    def _safe_proj(self) -> dict:
        return m.compute_budget_projection(
            spent_external_usd=50.0,
            accrued_unbilled_usd=10.0,
            committed_interval_usd=5.0,
        )

    def test_ok_when_all_fine(self):
        proj = self._safe_proj()
        fresh_ts = time.time() - 10
        result = m.monitor_decision(proj, heartbeat_ts=fresh_ts, relay_ts=fresh_ts)
        assert result in ("ok", "warn")

    def test_terminate_on_stale_heartbeat(self, monkeypatch):
        monkeypatch.setattr(m, "HEARTBEAT_STALE", 60)
        proj = self._safe_proj()
        stale_ts = time.time() - 120
        with pytest.raises(SystemExit, match="heartbeat stale"):
            m.monitor_decision(proj, heartbeat_ts=stale_ts, relay_ts=None)

    def test_terminate_on_stale_relay(self, monkeypatch):
        monkeypatch.setattr(m, "RELAY_STALE", 60)
        proj = self._safe_proj()
        stale_ts = time.time() - 120
        with pytest.raises(SystemExit, match="relay stale"):
            m.monitor_decision(proj, heartbeat_ts=None, relay_ts=stale_ts)

    def test_terminate_on_failed_checkpoint(self):
        proj = self._safe_proj()
        with pytest.raises(SystemExit, match="checkpoint write failed"):
            m.monitor_decision(proj, heartbeat_ts=None, relay_ts=None,
                               checkpoint_ok=False)

    def test_terminate_on_budget_threshold(self):
        proj = {"projected_total_usd": 1950.0, "over_stop_threshold": True,
                "over_hard_cap": False, "stop_threshold_usd": 1900.0, "hard_cap_usd": 2000.0}
        with pytest.raises(SystemExit, match="STOP THRESHOLD"):
            m.monitor_decision(proj, heartbeat_ts=None, relay_ts=None)


# ─────────────────────────────────────────────────────────────────────────────
# Holdout exclusion with backfill (streaming, four categories)
# ─────────────────────────────────────────────────────────────────────────────

class TestHoldoutExclusionStreaming:
    def _make_cache(self, tmp_path: Path, rows: list[dict]) -> str:
        path = str(tmp_path / "cache.jsonl")
        _write_jsonl(path, rows)
        return path

    def _empty_holdouts(self) -> tuple:
        return set(), set(), set(), set()

    def test_no_exclusion_empty_holdouts(self, tmp_path):
        rows = [{"id": str(i)} for i in range(10)]
        cache = self._make_cache(tmp_path, rows)
        rows_read, stats = m._stream_terse_with_exclusion(
            cache, 0, 5, *self._empty_holdouts())
        assert stats["rows_kept"] == 5
        assert stats["total_excluded"] == 0
        assert _m_count_tmp_rows(m.CORPUS_PATH + ".terse.tmp") == 5

    def test_offset_respected(self, tmp_path):
        rows = (
            [{"id": str(i), "tag": "before"} for i in range(5)] +
            [{"id": str(i + 5), "tag": "after"} for i in range(10)]
        )
        cache = self._make_cache(tmp_path, rows)
        rows_read, stats = m._stream_terse_with_exclusion(
            cache, 5, 3, *self._empty_holdouts())
        assert stats["rows_kept"] == 3
        # verify only "after" rows in output
        written = _read_tmp_rows(m.CORPUS_PATH + ".terse.tmp")
        assert all(r["tag"] == "after" for r in written)

    def test_game_id_exclusion_backfill(self, tmp_path):
        # rows 0..14: gid_0..gid_14; exclude gid_1, gid_3 -> need 5 clean
        rows = [{"game_id": f"gid_{i}", "id": str(i)} for i in range(15)]
        cache = self._make_cache(tmp_path, rows)
        excl = {"gid_1", "gid_3"}
        rows_read, stats = m._stream_terse_with_exclusion(
            cache, 0, 5, excl, set(), set(), set())
        assert stats["rows_kept"] == 5
        assert stats["holdout_removed"]["game_id"] == 2
        assert stats["total_excluded"] == 2
        written_ids = {r["game_id"] for r in _read_tmp_rows(m.CORPUS_PATH + ".terse.tmp")}
        assert "gid_1" not in written_ids
        assert "gid_3" not in written_ids

    def test_rows_read_includes_excluded_rows(self, tmp_path):
        """rows_read = kept + excluded (the actual source interval width)."""
        rows = [{"game_id": f"g{i}"} for i in range(20)]
        cache = self._make_cache(tmp_path, rows)
        excl = {f"g{i}" for i in range(3)}  # 3 excluded
        rows_read, stats = m._stream_terse_with_exclusion(
            cache, 0, 5, excl, set(), set(), set())
        # 5 kept + 3 excluded = 8 read
        assert rows_read == 8
        assert stats["total_excluded"] == 3

    def test_source_interval_end_accounts_for_backfill(self, tmp_path):
        """source_interval_end > offset + need_terse when exclusion requires backfill."""
        rows = [{"game_id": f"g{i}"} for i in range(20)]
        cache = self._make_cache(tmp_path, rows)
        excl = {f"g{i}" for i in range(0, 10, 2)}  # every other: 5 excluded in first 10
        rows_read, stats = m._stream_terse_with_exclusion(
            cache, 0, 5, excl, set(), set(), set())
        assert stats["source_interval_end"] > 5  # needed more than 5 rows

    def test_all_four_categories_tracked(self, tmp_path):
        rows = [
            {"game_id": "g_holdout"},
            {"source_game_fingerprint": "sgf_holdout"},
            {"opponent_line_fingerprint": "olf_holdout"},
            {"id": "clean1"}, {"id": "clean2"}, {"id": "clean3"},
            {"id": "clean4"}, {"id": "clean5"},
        ]
        cache = self._make_cache(tmp_path, rows)
        rows_read, stats = m._stream_terse_with_exclusion(
            cache, 0, 5,
            {"g_holdout"}, set(), {"sgf_holdout"}, {"olf_holdout"})
        assert stats["holdout_removed"]["game_id"] == 1
        assert stats["holdout_removed"]["exact_game"] == 1
        assert stats["holdout_removed"]["opponent_line"] == 1
        assert stats["rows_kept"] == 5

    def test_malformed_json_raises_loudly(self, tmp_path):
        cache = str(tmp_path / "cache.jsonl")
        with open(cache, "w") as f:
            f.write('{"id": "good"}\n')
            f.write('not_valid_json\n')
            f.write('{"id": "also_good"}\n')
        with pytest.raises(SystemExit, match="Malformed JSON"):
            m._stream_terse_with_exclusion(
                cache, 0, 2, *self._empty_holdouts())

    def test_shortfall_raises(self, tmp_path):
        rows = [{"id": str(i)} for i in range(3)]
        cache = self._make_cache(tmp_path, rows)
        with pytest.raises(SystemExit, match="came up short"):
            m._stream_terse_with_exclusion(
                cache, 0, 10, *self._empty_holdouts())

    def test_position_fingerprint_only_checked_when_positions_nonempty(self, tmp_path):
        """When positions holdout set is empty, FEN validation not attempted."""
        rows = [{"id": str(i), "fen": "invalid_fen_string"} for i in range(5)]
        cache = self._make_cache(tmp_path, rows)
        # Empty positions set: should not raise despite invalid FEN
        rows_read, stats = m._stream_terse_with_exclusion(
            cache, 0, 3, set(), set(), set(), set())
        assert stats["rows_kept"] == 3

    def test_invalid_fen_with_nonempty_positions_raises(self, tmp_path):
        """When positions holdout is non-empty and FEN is invalid, must fail."""
        rows = [{"id": "0", "fen": "totally_invalid_fen"}]
        cache = self._make_cache(tmp_path, rows)
        with pytest.raises(SystemExit, match="Malformed row"):
            m._stream_terse_with_exclusion(
                cache, 0, 1, set(), {"some_fp"}, set(), set())


def _m_count_tmp_rows(path: str) -> int:
    if not os.path.exists(path):
        return 0
    n = 0
    with open(path) as f:
        for line in f:
            if line.strip():
                n += 1
    return n


def _read_tmp_rows(path: str) -> list[dict]:
    if not os.path.exists(path):
        return []
    rows = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


# ─────────────────────────────────────────────────────────────────────────────
# Structured slice identity
# ─────────────────────────────────────────────────────────────────────────────

class TestStructuredSliceIdentity:
    VALID_FEN = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1"

    def _make_slice(self, tmp_path: Path, rows: list[dict]) -> str:
        path = str(tmp_path / "struct.jsonl")
        _write_jsonl(path, rows)
        return path

    def test_passes_unique_positions(self, tmp_path, monkeypatch):
        monkeypatch.setattr(m, "STRUCT_ROWS", 2)
        monkeypatch.setattr(m, "COT_ROWS", 2)
        # Use valid but distinct FENs (same starting pos, different move counts)
        fen1 = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1"
        fen2 = "rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq e3 0 1"
        rows = [{"fen": fen1, "moves": []}, {"fen": fen2, "moves": []}]
        path = self._make_slice(tmp_path, rows)
        prov = m.verify_structured_slice(path)
        assert prov["rows"] == 2
        assert prov["unique_positions"] == 2

    def test_fails_same_position_with_different_counters(
            self, tmp_path, monkeypatch):
        monkeypatch.setattr(m, "STRUCT_ROWS", 2)
        rows = [
            {"fen": "8/8/8/8/8/8/4K3/7k w - - 0 1"},
            {"fen": "8/8/8/8/8/8/4K3/7k w - - 47 92"},
        ]
        path = self._make_slice(tmp_path, rows)
        with pytest.raises(SystemExit, match="duplicate canonical positions"):
            m.verify_structured_slice(path)

    def test_fails_wrong_row_count(self, tmp_path, monkeypatch):
        monkeypatch.setattr(m, "STRUCT_ROWS", 5)
        rows = [{"fen": self.VALID_FEN}]
        path = self._make_slice(tmp_path, rows)
        with pytest.raises(SystemExit, match="rows, expected 5"):
            m.verify_structured_slice(path)

    def test_fails_missing_fen(self, tmp_path, monkeypatch):
        monkeypatch.setattr(m, "STRUCT_ROWS", 1)
        rows = [{"no_fen": "here"}]
        path = self._make_slice(tmp_path, rows)
        with pytest.raises(SystemExit, match="no 'fen' field"):
            m.verify_structured_slice(path)

    def test_fails_invalid_fen(self, tmp_path, monkeypatch):
        monkeypatch.setattr(m, "STRUCT_ROWS", 1)
        rows = [{"fen": "totally_invalid_fen"}]
        path = self._make_slice(tmp_path, rows)
        with pytest.raises(SystemExit, match="Invalid FEN"):
            m.verify_structured_slice(path)

    def test_fails_missing_file(self, tmp_path):
        with pytest.raises(SystemExit, match="not found"):
            m.verify_structured_slice(str(tmp_path / "nope.jsonl"))

    def test_fails_malformed_json(self, tmp_path, monkeypatch):
        monkeypatch.setattr(m, "STRUCT_ROWS", 1)
        path = str(tmp_path / "struct.jsonl")
        with open(path, "w") as f:
            f.write("not_json\n")
        with pytest.raises(SystemExit, match="Malformed JSON"):
            m.verify_structured_slice(path)


# ─────────────────────────────────────────────────────────────────────────────
# Ordered gate blocking
# ─────────────────────────────────────────────────────────────────────────────

class TestOrderedGateBlocking:
    """Real runner injection: EvalStateMachine accepts callables."""

    def _failing_conv(self, ckpt_id, sampler):
        return {"status": "scored", "passed": False, "delta_vs_baseline": {}}

    def _passing_conv(self, ckpt_id, sampler):
        return {"status": "scored", "passed": True,
                "pack_positions": 50, "pack_sha": "x" * 64,
                "delta_vs_baseline": {"advantage_held_rate": 0.05}}

    def _wide_result(self, ckpt_id, sampler, games, *, candidate=0.4):
        from chess_trainer import ab_stats

        control = 0.2
        threshold = ab_stats.cross_arm_threshold(games)

        def arm(cid, uri, score):
            return {
                "checkpoint_id": cid,
                "sampler_path": uri,
                "games": games,
                "source": "wide_bench_argmax_ovar",
                "policy": {
                    "shipped": True,
                    "always_score": True,
                    "opening_variance": True,
                },
                "greedy": {
                    "games": games,
                    "match_score": score,
                    "completion_rate": 1.0,
                },
                "sampled": None,
            }

        gain = candidate - control
        return {
            "checkpoint_id": ckpt_id,
            "sampler_path": sampler,
            "control_checkpoint_id": "shipped",
            "control_sampler_path": "tinker://control",
            "status": "scored",
            "passed": gain >= threshold,
            "games": games,
            "threshold": threshold,
            "primary_metric": "shipped_always_score.match_score",
            "candidate_match_score": candidate,
            "control_match_score": control,
            "match_score_gain": gain,
            "candidate_result": arm(ckpt_id, sampler, candidate),
            "control_result": arm("shipped", "tinker://control", control),
        }

    def _passing_wb(self, ckpt_id, sampler, games):
        return self._wide_result(ckpt_id, sampler, games, candidate=0.4)

    def _failing_wb(self, ckpt_id, sampler, games):
        return self._wide_result(ckpt_id, sampler, games, candidate=0.05)

    def _passing_elo(self, ckpt_id, sampler, games):
        return {"status": "rated", "games_per_rung": games,
                "rating": 1600, "shipped_rating": 1523,
                "delta_vs_shipped": 77.0}

    def _below_band_elo(self, ckpt_id, sampler, games):
        return {"status": "rated", "games_per_rung": games,
                "rating": 1540, "shipped_rating": 1523,
                "delta_vs_shipped": 17.0}

    def test_conv_fail_blocks_wide_bench(self, tmp_path):
        m._update_campaign()
        machine = m.EvalStateMachine({}, conversion_runner=self._failing_conv)
        conv_ok, _ = machine.run_conversion_gate("c", "s")
        assert conv_ok is False
        wb_ok, wb_r = machine.run_wide_bench("c", "s")
        assert wb_ok is False
        assert wb_r.get("blocked") is True

    def test_conv_fail_blocks_elo(self, tmp_path):
        m._update_campaign()
        machine = m.EvalStateMachine({}, conversion_runner=self._failing_conv)
        machine.run_conversion_gate("c", "s")
        elo_ok, elo_r = machine.run_elo("c", "s")
        assert elo_ok is False
        assert elo_r.get("blocked") is True

    def test_wide_bench_fail_blocks_elo(self, tmp_path):
        m._update_campaign()
        machine = m.EvalStateMachine(
            {},
            conversion_runner=self._passing_conv,
            wide_bench_runner=self._failing_wb,
        )
        machine.run_conversion_gate("c", "s")
        machine.run_wide_bench("c", "s")
        elo_ok, elo_r = machine.run_elo("c", "s")
        assert elo_ok is False
        assert elo_r.get("blocked") is True

    def test_ordered_runner_never_invokes_later_runners_after_conversion_fail(
            self, tmp_path):
        def must_not_run(*_args, **_kwargs):
            raise AssertionError("blocked paid runner was invoked")
        machine = m.EvalStateMachine(
            {},
            conversion_runner=self._failing_conv,
            wide_bench_runner=must_not_run,
            elo_runner=must_not_run,
        )
        conv, wide, elo = m.run_ordered_evaluation(machine, "c", "s")
        assert conv["passed"] is False
        assert wide["blocked"] is True
        assert elo["blocked"] is True

    def test_ordered_runner_never_invokes_elo_after_wide_fail(
            self, tmp_path):
        def must_not_run(*_args, **_kwargs):
            raise AssertionError("blocked Elo runner was invoked")
        machine = m.EvalStateMachine(
            {},
            conversion_runner=self._passing_conv,
            wide_bench_runner=self._failing_wb,
            elo_runner=must_not_run,
        )
        conv, wide, elo = m.run_ordered_evaluation(machine, "c", "s")
        assert conv["passed"] is True
        assert wide["passed"] is False
        assert elo["blocked"] is True

    def test_all_pass_advances_to_verdict(self, tmp_path):
        m._update_campaign()
        machine = m.EvalStateMachine(
            {},
            conversion_runner=self._passing_conv,
            wide_bench_runner=self._passing_wb,
            elo_runner=self._passing_elo,
        )
        machine.run_conversion_gate("c", "s")
        machine.run_wide_bench("c", "s")
        machine.run_elo("c", "s")
        assert machine.state == m.EvalStateMachine.VERDICT

    def test_state_persisted_to_campaign_doc(self, tmp_path):
        m._update_campaign()
        machine = m.EvalStateMachine({}, conversion_runner=self._failing_conv)
        machine.run_conversion_gate("c", "s")
        doc = json.loads(Path(m.CAMPAIGN_PATH).read_text())
        assert doc.get("eval_state") == m.EvalStateMachine.BLOCKED

    def test_resume_from_blocked_state(self, tmp_path):
        m._update_campaign(eval_state=m.EvalStateMachine.BLOCKED)
        machine = m.EvalStateMachine(
            {"eval_state": m.EvalStateMachine.BLOCKED},
            conversion_runner=self._passing_conv,
        )
        assert machine.state == m.EvalStateMachine.BLOCKED
        # Running any gate should return blocked
        _, r = machine.run_wide_bench("c", "s")
        assert r.get("blocked") is True

    def test_resume_reuses_committed_conversion_result(self, tmp_path):
        def must_not_run(*_args, **_kwargs):
            raise AssertionError("committed conversion was rerun")
        result = {"status": "scored", "passed": True}
        machine = m.EvalStateMachine(
            {
                "eval_state": m.EvalStateMachine.CONVERSION_GATE,
                "conversion_gate_result": result,
            },
            conversion_runner=must_not_run,
        )
        passed, got = machine.run_conversion_gate("c", "s")
        assert passed is True
        assert got == result

    def test_resume_reuses_committed_wide_result_and_advances_to_elo(
            self, tmp_path):
        def must_not_run(*_args, **_kwargs):
            raise AssertionError("committed wide bench was rerun")
        result = self._passing_wb("c", "s", m.WIDE_BENCH_GAMES)
        machine = m.EvalStateMachine(
            {
                "eval_state": m.EvalStateMachine.WIDE_BENCH,
                "conversion_gate_result": {"status": "scored", "passed": True},
                "wide_bench_result": result,
            },
            wide_bench_runner=must_not_run,
        )
        passed, got = machine.run_wide_bench("c", "s")
        assert passed is True
        assert got == result
        assert machine.state == m.EvalStateMachine.ELO

    def test_resume_rejects_legacy_unstamped_wide_result(self, tmp_path):
        machine = m.EvalStateMachine(
            {
                "eval_state": m.EvalStateMachine.WIDE_BENCH,
                "wide_bench_result": {
                    "status": "scored",
                    "passed": True,
                    "games": m.WIDE_BENCH_GAMES,
                },
            },
        )
        with pytest.raises(SystemExit, match="mismatch"):
            machine.run_wide_bench("c", "s")

    def test_resume_rejects_more_than_frozen_game_count(self, tmp_path):
        result = self._passing_wb("c", "s", m.WIDE_BENCH_GAMES)
        result["games"] = 200
        result["candidate_result"]["games"] = 200
        result["candidate_result"]["greedy"]["games"] = 200
        result["control_result"]["games"] = 200
        result["control_result"]["greedy"]["games"] = 200
        machine = m.EvalStateMachine(
            {
                "eval_state": m.EvalStateMachine.WIDE_BENCH,
                "wide_bench_result": result,
            },
        )
        with pytest.raises(SystemExit, match="games mismatch"):
            machine.run_wide_bench("c", "s")

    def test_operator_cannot_override_frozen_wide_game_count(
            self, tmp_path, monkeypatch):
        seen = {}

        def runner(ckpt_id, sampler, games):
            seen["games"] = games
            return self._passing_wb(ckpt_id, sampler, games)

        monkeypatch.setenv("FW2M_WIDE_BENCH_GAMES", "200")
        machine = m.EvalStateMachine(
            {
                "eval_state": m.EvalStateMachine.CONVERSION_GATE,
                "conversion_gate_result": {"status": "scored", "passed": True},
            },
            wide_bench_runner=runner,
        )
        machine.run_wide_bench("c", "s")
        assert seen["games"] == m.WIDE_BENCH_GAMES

    def test_resume_reuses_committed_elo_result(self, tmp_path):
        def must_not_run(*_args, **_kwargs):
            raise AssertionError("committed Elo was rerun")
        result = {"status": "rated", "delta_vs_shipped": 10.0}
        machine = m.EvalStateMachine(
            {
                "eval_state": m.EvalStateMachine.ELO,
                "elo_result": result,
            },
            elo_runner=must_not_run,
        )
        passed, got = machine.run_elo("c", "s")
        assert passed is True
        assert got == result
        assert machine.state == m.EvalStateMachine.VERDICT


# ─────────────────────────────────────────────────────────────────────────────
# Provider routing for subprocess evaluation lanes
# ─────────────────────────────────────────────────────────────────────────────

class TestEvaluationProviderRouting:
    def test_wide_bench_jobs_route_each_sampler_provider(self, monkeypatch):
        from chess_trainer import bench_lanes

        captured = {}

        def fake_run(jobs, lanes):
            captured["jobs"] = jobs
            assert lanes == 1
            return {
                ("shipped", "wide_bench_argmax_ovar"): {
                    "checkpoint_id": "shipped",
                    "sampler_path": "tinker://control",
                    "games": 150,
                    "source": "wide_bench_argmax_ovar",
                    "greedy": {
                        "games": 150,
                        "match_score": 0.2,
                        "completion_rate": 1.0,
                    },
                    "sampled": None,
                    "policy": {
                        "shipped": True,
                        "always_score": True,
                        "opening_variance": True,
                        "divergence": [],
                    },
                },
                ("candidate", "wide_bench_argmax_ovar"): {
                    "checkpoint_id": "candidate",
                    "sampler_path": "fireworks://model#deployment",
                    "games": 150,
                    "source": "wide_bench_argmax_ovar",
                    "greedy": {
                        "games": 150,
                        "match_score": 0.4,
                        "completion_rate": 1.0,
                    },
                    "sampled": None,
                    "policy": {
                        "shipped": True,
                        "always_score": True,
                        "opening_variance": True,
                        "divergence": [],
                    },
                },
            }

        monkeypatch.setattr(m.checkpoints, "get_default_id",
                            lambda: "shipped")
        monkeypatch.setattr(m.checkpoints, "get_default_checkpoint",
                            lambda: {"sampler_path": "tinker://control"})
        monkeypatch.setattr(bench_lanes, "run_benches", fake_run)

        result = m._default_wide_bench_runner(
            "candidate", "fireworks://model#deployment", 150)

        assert result["passed"] is True
        control, candidate = captured["jobs"]
        assert dict(control.env)["CHESS_PROVIDER"] == "tinker"
        assert dict(candidate.env)["CHESS_PROVIDER"] == "fireworks"
        assert control.key == candidate.key == "wide_bench_argmax_ovar"
        for job in (control, candidate):
            assert dict(job.env)["WIDE_BENCH_ARGMAX"] == "1"
            assert dict(job.env)["WIDE_BENCH_OPENING_VARIANCE"] == "1"
            assert dict(job.env)["WIDE_BENCH_SKIP_SAMPLED"] == "1"
        assert result["primary_metric"] == "shipped_always_score.match_score"

    def test_real_registry_handoff_preserves_gate2_identity(
            self, monkeypatch):
        from chess_trainer import bench_lanes, wide_bench
        from chess_trainer.completion_benchmark import CompletionReport

        checkpoint_id = "candidate"
        sampler_path = "fireworks://model#deployment"
        key = "wide_bench_argmax_ovar"
        captured = {}
        monkeypatch.setattr(wide_bench.checkpoints, "get_checkpoint",
                            lambda _checkpoint_id: {})
        monkeypatch.setattr(
            wide_bench.checkpoints,
            "merge_metrics",
            lambda _checkpoint_id, metrics: captured.update(metrics),
        )
        monkeypatch.setattr(wide_bench.checkpoints, "annotate_checkpoint",
                            lambda *_args, **_kwargs: None)
        report = CompletionReport(games=150, wins=60, losses=60, draws=30)
        wide_bench.annotate_wide_bench(
            checkpoint_id,
            report,
            None,
            150,
            0,
            key=key,
            extra={
                "policy": {
                    "shipped": True,
                    "always_score": True,
                    "opening_variance": True,
                },
            },
            sampler_path=sampler_path,
            source=key,
        )
        monkeypatch.setattr(
            bench_lanes.checkpoints,
            "get_checkpoint",
            lambda _checkpoint_id: {"metrics": captured},
        )
        adopted = bench_lanes.adopt(bench_lanes.BenchJob(
            checkpoint_id=checkpoint_id,
            sampler_path=sampler_path,
            key=key,
            games=150,
        ))
        assert adopted is not None
        m._validate_shipped_wide_arm(
            adopted,
            arm="candidate",
            checkpoint_id=checkpoint_id,
            sampler_path=sampler_path,
        )

    def test_elo_jobs_route_each_sampler_provider(self, monkeypatch):
        from chess_trainer import elo_ladder, elo_lanes

        captured = {}

        def fake_run(jobs):
            captured["jobs"] = jobs
            return {
                jobs[0].run_id: {"elo": {"elo": 1500}},
                jobs[1].run_id: {"elo": {"elo": 1600}},
            }

        monkeypatch.setattr(m.checkpoints, "get_default_id",
                            lambda: "shipped")
        monkeypatch.setattr(m.checkpoints, "get_default_checkpoint",
                            lambda: {"sampler_path": "tinker://control"})
        monkeypatch.setattr(elo_ladder, "shipped_policy_label_for_stage",
                            lambda _stage: "policy")
        monkeypatch.setattr(elo_lanes, "run_ladders", fake_run)
        monkeypatch.setattr(
            elo_lanes,
            "compare_arms",
            lambda *_args, **_kwargs: {
                "comparison": {"candidate": {"delta_elo": 100.0}},
            },
        )

        result = m._default_elo_runner(
            "candidate", "fireworks://model#deployment", 40)

        assert result["delta_vs_shipped"] == 100.0
        control, candidate = captured["jobs"]
        assert dict(control.env)["CHESS_PROVIDER"] == "tinker"
        assert dict(candidate.env)["CHESS_PROVIDER"] == "fireworks"


# ─────────────────────────────────────────────────────────────────────────────
# Upload pointer binding
# ─────────────────────────────────────────────────────────────────────────────

class TestUploadPointerBinding:
    def _campaign(self) -> dict:
        return {
            "final_checkpoint_step": 8750,
            "export_recovery": {
                "checkpoint_entry": {
                    "key": (
                        "fullweight2m/one_arm_full_param_export/"
                        "ckpt_step8750"
                    ),
                    "campaign": "fullweight2m",
                    "arm": "one_arm_full_param_export",
                    "ckpt": "ckpt_step8750",
                    "exact_resume": True,
                    "files": {
                        "manifest.json": {
                            "size": 1,
                            "sha256": "a" * 64,
                        },
                    },
                },
            },
        }

    def test_requested_step_cannot_override_sealed_export_pointer(self):
        with pytest.raises(SystemExit, match="requested step"):
            m._sealed_export_pointer(self._campaign(), 9000)

    def test_sealed_export_pointer_selects_exact_arm_and_step(self):
        entry, step = m._sealed_export_pointer(self._campaign(), None)
        assert entry["arm"] == "one_arm_full_param_export"
        assert step == 8750

    def test_missing_export_recovery_pointer_is_rejected(self):
        with pytest.raises(SystemExit, match="pointer is required"):
            m._sealed_export_pointer(
                {"final_checkpoint_step": 8750}, None)

    def test_training_arm_substitution_is_rejected(self):
        campaign = self._campaign()
        entry = campaign["export_recovery"]["checkpoint_entry"]
        entry["arm"] = m.REMOTE_ARM
        entry["key"] = f"{m.NAME}/{m.REMOTE_ARM}/ckpt_step8750"
        with pytest.raises(SystemExit, match="invalid sealed"):
            m._sealed_export_pointer(campaign, None)

    def test_live_pointer_mutation_is_rejected_before_pull(self, tmp_path):
        sealed = self._campaign()["export_recovery"]["checkpoint_entry"]
        changed = json.loads(json.dumps(sealed))
        changed["files"]["manifest.json"]["sha256"] = "b" * 64

        class FakeRelay:
            def pointer_entry(self, _step):
                return changed

            def pull_checkpoint(self, *_args):
                raise AssertionError("mutated pointer must not be pulled")

            def verified_local_restore(self, *_args):
                raise AssertionError("mutated pointer has no valid receipt")

        with pytest.raises(SystemExit, match="live export pointer differs"):
            m._restore_sealed_export_pointer(
                FakeRelay(), sealed, 8750, str(tmp_path / "restore"))

    def test_restore_receipt_must_bind_exact_sealed_entry(self, tmp_path):
        sealed = self._campaign()["export_recovery"]["checkpoint_entry"]

        class FakeRelay:
            def pointer_entry(self, _step):
                return sealed

            def pull_checkpoint(self, _step, _dest):
                pass

            def verified_local_restore(self, _entry, _dest):
                return False

        with pytest.raises(SystemExit, match="restore receipt"):
            m._restore_sealed_export_pointer(
                FakeRelay(), sealed, 8750, str(tmp_path / "restore"))


def test_reactivation_reset_clears_exact_evaluation_evidence(monkeypatch):
    captured = {}
    monkeypatch.setattr(
        m, "_update_campaign", lambda **fields: captured.update(fields) or fields)

    m._reset_evaluation_for_checkpoint(
        checkpoint_id="candidate-new",
        sampler_path="fireworks://model#deployment",
        model="accounts/a/models/model",
        deployment="accounts/a/deployments/deployment",
        receipt_path="artifacts/reactivation.json",
    )

    assert captured["eval_state"] == m.EvalStateMachine.PENDING
    assert captured["conversion_gate_result"] is None
    assert captured["wide_bench_result"] is None
    assert captured["elo_result"] is None
    assert captured["decision"] is None
    assert captured["evaluation_checkpoint_id"] is None
    assert "conversion_result" not in captured


def _deleted_fireworks_evidence(deployment="accounts/a/deployments/d"):
    return {
        "provider": "fireworks",
        "deployment": deployment,
        "provider_terminal_state": "DELETED",
        "provider_terminal_state_confirmed": True,
        "billing_stopped": True,
        "terminal_checked_at": "2026-08-28T17:02:00Z",
        "active_deployments_after_delete": [],
    }


def test_fireworks_deletion_must_match_evaluated_deployment():
    with pytest.raises(SystemExit, match="does not match"):
        m.assert_fireworks_deletion_evidence(
            _deleted_fireworks_evidence("accounts/a/deployments/other"),
            expected_deployment="accounts/a/deployments/d",
        )


@pytest.mark.parametrize("field,value", [
    ("provider_terminal_state", "READY"),
    ("provider_terminal_state_confirmed", False),
    ("billing_stopped", False),
])
def test_fireworks_deletion_must_be_terminal(field, value):
    evidence = _deleted_fireworks_evidence()
    evidence[field] = value
    with pytest.raises(SystemExit, match="not terminal"):
        m.assert_fireworks_deletion_evidence(
            evidence, expected_deployment=evidence["deployment"])


def test_fireworks_deletion_rejects_any_active_deployment():
    evidence = _deleted_fireworks_evidence()
    evidence["active_deployments_after_delete"] = [
        "accounts/a/deployments/still-live"]
    with pytest.raises(SystemExit, match="active Fireworks"):
        m.assert_fireworks_deletion_evidence(
            evidence, expected_deployment=evidence["deployment"])


def test_finalize_persists_matching_terminal_fireworks_deletion(monkeypatch):
    deployment = "accounts/a/deployments/d"
    sampler = f"fireworks://accounts/a/models/m#{deployment}"
    campaign = {
        "evaluation_checkpoint_id": "candidate",
        "evaluation_sampler_path": sampler,
        "pre_evaluation_spend_receipt": {
            "total_external_spend_usd": 10.0},
        "serving_default_snapshot": {},
    }
    documents = {
        m.CAMPAIGN_PATH: campaign,
        "quiescence.json": {
            "provider": "fireworks",
            "deployment": deployment,
            "confirmed_by": "fireworks_api_min_replica_zero",
            "checked_at": "2026-08-28T17:01:58Z",
            "min_replica_count": 0,
            "max_replica_count": 1,
        },
        "deletion.json": _deleted_fireworks_evidence(deployment),
        "termination.json": {"confirmed": True},
        m.REPORT_PATH: {"corpus_sha256": "c" * 64},
    }
    updates = []
    monkeypatch.setattr(m, "_read_json", lambda path: documents.get(path))
    monkeypatch.setattr(
        m, "load_external_spend_receipt",
        lambda *_args, **_kwargs: {
            "total_external_spend_usd": 15.0,
            "components": {"all": 15.0},
        },
    )
    monkeypatch.setattr(
        m, "assert_provider_termination_evidence", lambda _evidence: None)
    monkeypatch.setattr(m, "write_verdict", lambda **_kwargs: "CLOSE")
    monkeypatch.setattr(
        m, "_update_campaign", lambda **fields: updates.append(fields) or fields)

    args = m.argparse.Namespace(
        spend_receipt="spend.json",
        termination_evidence="termination.json",
        inference_quiescence_evidence="quiescence.json",
        fireworks_deletion_evidence="deletion.json",
    )
    assert m.phase_finalize(args) == 0
    assert updates[-1]["fireworks_deployment_terminal_state"] == "DELETED"
    assert (
        updates[-1]["fireworks_deletion_evidence_path"]
        == "deletion.json"
    )


# ─────────────────────────────────────────────────────────────────────────────
# Token counting with fake tokenizer
# ─────────────────────────────────────────────────────────────────────────────

class TestTokenCounting:
    """Inject a fake tokenizer to test count_tokens_exact without transformers."""

    def _make_fake_tokenizer(self, vocab_size: int = 32000,
                             tokens_per_char: int = 1) -> mock.MagicMock:
        tok = mock.MagicMock()
        tok.vocab_size = vocab_size
        tok.eos_token_id = 2
        tok.get_vocab.return_value = {str(i): i for i in range(vocab_size)}
        # Encode: return one token per character of text
        def encode(text, add_special_tokens=False, **kw):
            return list(range(len(text) * tokens_per_char))
        tok.encode.side_effect = encode
        return tok

    def test_token_counts_by_slice_type(self, tmp_path):
        """Verify prompt/completion/truncated counted separately per slice type."""
        from chess_trainer.cot_placement import is_cot_row

        # Corpus with 2 terse rows + 1 structured row (with "<move>" tag)
        corpus_path = str(tmp_path / "corpus.jsonl")
        rows = [
            {"prompt": "P", "completion": "CC"},     # 3 chars -> 3 tokens (terse)
            {"prompt": "PP", "completion": "C"},      # 3 chars -> 3 tokens (terse)
            {"prompt": "P", "completion": "<move>x</move>"},  # structured indicator
        ]
        _write_jsonl(corpus_path, rows)

        fake_tok = self._make_fake_tokenizer()

        # Patch AutoTokenizer
        with mock.patch("transformers.AutoTokenizer.from_pretrained", return_value=fake_tok):
            stats = m.count_tokens_exact(corpus_path, model_name="test", max_seq=2048)

        assert stats["total_rows_counted"] == 3
        assert stats["terse"]["rows"] == 2
        # structured row has "<move>" tag so is_cot_row should flag it
        # (actual detection depends on is_cot_row; just verify total adds up)
        assert stats["terse"]["total"] + stats["structured"]["total"] == stats["total_tokens"]
        assert stats["tokenizer"]["vocab_size"] == 32000

    def test_truncation_counted(self, tmp_path):
        """Rows longer than max_seq must be counted as truncated."""
        corpus_path = str(tmp_path / "corpus.jsonl")
        # 20-char prompt -> 20 tokens, max_seq=10
        rows = [{"prompt": "A" * 20, "completion": ""}]
        _write_jsonl(corpus_path, rows)

        fake_tok = self._make_fake_tokenizer()
        with mock.patch("transformers.AutoTokenizer.from_pretrained", return_value=fake_tok):
            stats = m.count_tokens_exact(corpus_path, model_name="test", max_seq=10)

        # At least one slice should show truncated > 0
        total_truncated = (stats["terse"]["truncated"]
                           + stats["structured"]["truncated"])
        assert total_truncated > 0

    def test_prompt_completion_boundary_matches_trainer(self, tmp_path):
        corpus_path = str(tmp_path / "corpus.jsonl")
        _write_jsonl(
            corpus_path, [{"prompt": "A", "completion": "B"}])
        fake_tok = self._make_fake_tokenizer()

        def boundary_sensitive(text, add_special_tokens=False, **kw):
            # A concatenated encode would merge the boundary; the trainer
            # encodes prompt and completion separately.
            if text == "AB":
                return [99]
            return [ord(ch) for ch in text]

        fake_tok.encode.side_effect = boundary_sensitive
        with mock.patch(
                "transformers.AutoTokenizer.from_pretrained",
                return_value=fake_tok):
            stats = m.count_tokens_exact(
                corpus_path, model_name="test", max_seq=20)

        assert stats["terse"]["prompt"] == 1
        assert stats["terse"]["completion"] == 2  # completion + EOS
        assert stats["terse"]["total"] == 3
        assert not any(
            call.args and call.args[0] == "AB"
            for call in fake_tok.encode.call_args_list
        )

    def test_malformed_json_raises(self, tmp_path):
        corpus_path = str(tmp_path / "corpus.jsonl")
        with open(corpus_path, "w") as f:
            f.write("not_json\n")

        fake_tok = self._make_fake_tokenizer()
        with mock.patch("transformers.AutoTokenizer.from_pretrained", return_value=fake_tok):
            with pytest.raises(SystemExit, match="malformed JSON"):
                m.count_tokens_exact(corpus_path, model_name="test")

    def test_sample_rows_limits_count(self, tmp_path):
        corpus_path = str(tmp_path / "corpus.jsonl")
        rows = [{"prompt": "x", "completion": "y"} for _ in range(100)]
        _write_jsonl(corpus_path, rows)

        fake_tok = self._make_fake_tokenizer()
        with mock.patch("transformers.AutoTokenizer.from_pretrained", return_value=fake_tok):
            stats = m.count_tokens_exact(
                corpus_path, model_name="test", sample_rows=10)

        assert stats["total_rows_counted"] == 10


# ─────────────────────────────────────────────────────────────────────────────
# No-default mutation
# ─────────────────────────────────────────────────────────────────────────────

class TestNoDefaultMutation:
    def test_register_refuses_when_default_changed(self, tmp_path):
        """register_trained_checkpoint must raise if default has changed.

        verify_default_unchanged is called first and raises SystemExit;
        the under-lock registry check raises RuntimeError. Both are tested.
        """
        snapshot = {"default_id": "expected_default"}
        # Scenario 1: verify_default_unchanged (pre-lock check) raises SystemExit
        with mock.patch("chess_trainer.checkpoints.get_default_id",
                        return_value="changed_default"):
            with pytest.raises(SystemExit, match="INTEGRITY VIOLATION"):
                m.register_trained_checkpoint(
                    sampler_path="s3://b/sampler",
                    label="test",
                    metrics={},
                    snapshot=snapshot,
                )

    def test_register_refuses_when_default_changed_under_lock(self, tmp_path):
        """Under the registry lock, if default diverged, RuntimeError is raised."""
        snapshot = {"default_id": "expected_default"}
        # Scenario 2: pre-lock check passes but under-lock check differs
        with mock.patch("chess_trainer.checkpoints.get_default_id",
                        return_value="expected_default"), \
             mock.patch("chess_trainer.checkpoints._file_lock",
                        return_value=_noop_ctx()), \
             mock.patch("chess_trainer.checkpoints._read_all",
                        return_value={"registry":
                                      {"default": "changed_under_lock",
                                       "checkpoints": []}}):
            with pytest.raises(RuntimeError, match="different serving default"):
                m.register_trained_checkpoint(
                    sampler_path="s3://b/sampler",
                    label="test",
                    metrics={},
                    snapshot=snapshot,
                )

    def test_verify_default_unchanged_raises(self, tmp_path):
        snapshot = {"default_id": "original"}
        with mock.patch("chess_trainer.checkpoints.get_default_id",
                        return_value="changed"):
            with pytest.raises(SystemExit, match="INTEGRITY VIOLATION"):
                m.verify_default_unchanged(snapshot)

    def test_verify_default_unchanged_passes(self, tmp_path):
        snapshot = {"default_id": "same"}
        with mock.patch("chess_trainer.checkpoints.get_default_id",
                        return_value="same"):
            m.verify_default_unchanged(snapshot)  # no raise

    def test_idempotent_registration_no_double_entry(self, tmp_path):
        """register_checkpoint_once is idempotent on replay with same URI."""
        snapshot = {"default_id": "d1"}
        with mock.patch("chess_trainer.checkpoints.get_default_id",
                        return_value="d1"), \
             mock.patch("chess_trainer.checkpoints._file_lock",
                        return_value=_noop_ctx()), \
             mock.patch("chess_trainer.checkpoints._read_all",
                        return_value={"registry": {
                            "default": "d1",
                            "checkpoints": [{"id": "ckpt1", "sampler_path": "s3://b/s",
                                             "stage": "fullweight2m_sft"}]}}), \
             mock.patch("chess_trainer.checkpoints._write_all"), \
             mock.patch("chess_trainer.checkpoints.register_checkpoint_once",
                        return_value="ckpt1") as mock_reg:
            ckpt_id = m.register_trained_checkpoint(
                sampler_path="s3://b/s",
                label="test",
                metrics={},
                snapshot=snapshot,
            )
            assert ckpt_id == "ckpt1"


def checkpoints_module():
    import chess_trainer.checkpoints as ckpts
    return ckpts


def _noop_ctx():
    class CM:
        def __enter__(self): return None
        def __exit__(self, *a): return False
    return CM()


# ─────────────────────────────────────────────────────────────────────────────
# Verdict outcome
# ─────────────────────────────────────────────────────────────────────────────

class TestVerdictOutcome:
    def _base_corpus_report(self) -> dict:
        return {
            "total_rows": m.TOTAL, "terse_rows": m.TERSE_ROWS,
            "structured_rows": m.COT_ROWS,
            "corpus_sha256": "a" * 64,
            "source_interval": {"start": 60_000_000, "end": 61_840_001},
            "terse_holdout_removed": {"game_id": 0, "position": 0,
                                      "exact_game": 0, "opponent_line": 0},
            "structured_holdout_removed": {},
            "base_model": "Qwen/Qwen3-8B", "base_revision": "",
        }

    def _make_machine(self, *, conv_passed: bool, wb_passed: bool,
                      elo_delta: float | None = None) -> m.EvalStateMachine:
        m._update_campaign()
        results: dict = {}
        if not conv_passed:
            results["conversion_gate_result"] = {"status": "scored", "passed": False}
            results["eval_state"] = m.EvalStateMachine.BLOCKED
        elif not wb_passed:
            results["conversion_gate_result"] = {
                "status": "scored", "passed": True,
                "pack_positions": 50, "pack_sha": "x"}
            results["wide_bench_result"] = {"status": "scored", "passed": False}
            results["eval_state"] = m.EvalStateMachine.BLOCKED
        elif elo_delta is not None:
            results["conversion_gate_result"] = {
                "status": "scored", "passed": True,
                "pack_positions": 50, "pack_sha": "x"}
            results["wide_bench_result"] = {
                "status": "scored", "passed": True, "games": 150}
            results["elo_result"] = {
                "status": "rated", "delta_vs_shipped": elo_delta}
            results["eval_state"] = m.EvalStateMachine.VERDICT
        m._update_campaign(**results)
        return m.EvalStateMachine(results)

    def test_close_when_conv_fails(self, tmp_path):
        machine = self._make_machine(conv_passed=False, wb_passed=True)
        decision = m.write_verdict(
            checkpoint_id="c", sampler_path="s",
            corpus_report=self._base_corpus_report(),
            eval_machine=machine,
            actual_spend_usd=0.0, throughput_rows_per_hour=None, interruptions=0,
            termination_evidence=_valid_termination(),
            prereg_sha="a" * 64)
        assert decision == "CLOSE"
        text = Path(m.VERDICT_PATH).read_text()
        assert "CLOSE" in text

    def test_close_when_wb_fails(self, tmp_path):
        machine = self._make_machine(conv_passed=True, wb_passed=False)
        decision = m.write_verdict(
            checkpoint_id="c", sampler_path="s",
            corpus_report=self._base_corpus_report(),
            eval_machine=machine,
            actual_spend_usd=1245.798733333,
            throughput_rows_per_hour=144000.0,
            interruptions=3,
            termination_evidence=_valid_termination(),
            prereg_sha="a" * 64,
            checkpoint_step=8750,
            rows_consumed=1_120_000,
            stop_reason="degradation_stop",
            evaluation_interruptions=3)
        assert decision == "CLOSE"
        text = Path(m.VERDICT_PATH).read_text()
        assert "- Final eligible step: 8750 / 15,625" in text
        assert "- Rows consumed: 1120000 / 2,000,000" in text
        assert "- Stop reason: degradation_stop" in text
        assert "- Actual spend: $1245.7987" in text
        assert "- Throughput: 144000 rows/h" in text
        assert "- Training interruptions: 3" in text
        assert "- Evaluation workspace disconnects: 3" in text

    def test_close_when_elo_below_band(self, tmp_path):
        # ELO_BAND = 50; delta = 20 < 50
        machine = self._make_machine(conv_passed=True, wb_passed=True, elo_delta=20.0)
        decision = m.write_verdict(
            checkpoint_id="c", sampler_path="s",
            corpus_report=self._base_corpus_report(),
            eval_machine=machine,
            actual_spend_usd=0.0, throughput_rows_per_hour=None, interruptions=0,
            termination_evidence=_valid_termination(),
            prereg_sha="a" * 64)
        assert decision == "CLOSE"

    def test_recommend_when_all_pass_and_elo_above_band(self, tmp_path):
        machine = self._make_machine(conv_passed=True, wb_passed=True,
                                     elo_delta=m.ELO_BAND + 5)
        decision = m.write_verdict(
            checkpoint_id="c", sampler_path="s",
            corpus_report=self._base_corpus_report(),
            eval_machine=machine,
            actual_spend_usd=350.0, throughput_rows_per_hour=50000.0,
            interruptions=1,
            termination_evidence=_valid_termination(),
            prereg_sha="b" * 64)
        assert decision == "RECOMMEND_SEPARATE_5M_TASK"
        text = Path(m.VERDICT_PATH).read_text()
        assert "RECOMMEND_SEPARATE_5M_TASK" in text
        # Must not say auto-launch
        assert "auto-launch" not in text.lower() or "no auto-launch" in text.lower()

    def test_verdict_updates_campaign_doc(self, tmp_path):
        machine = self._make_machine(conv_passed=False, wb_passed=True)
        m.write_verdict(
            checkpoint_id="c", sampler_path="s",
            corpus_report=self._base_corpus_report(),
            eval_machine=machine,
            actual_spend_usd=5.0, throughput_rows_per_hour=None, interruptions=0,
            termination_evidence=_valid_termination(),
            prereg_sha="c" * 64)
        doc = json.loads(Path(m.CAMPAIGN_PATH).read_text())
        assert doc["state"] == "done"
        assert doc["decision"] == "CLOSE"


def _valid_termination() -> dict:
    return {
        "instance_id": "inst_abc",
        "terminated_at": "2026-08-14T00:00:00Z",
        "confirmed_by": "lambda_api_listing_absent",
        "listing_checked_at": "2026-08-14T00:01:00Z",
    }


# ─────────────────────────────────────────────────────────────────────────────
# Sealed run plan tamper detection
# ─────────────────────────────────────────────────────────────────────────────

class TestSealedRunPlan:
    def _base_plan_kwargs(self, tmp_path: Path) -> dict:
        return dict(
            corpus_report={
                "corpus_sha256": "a" * 64,
                "dataset_key": "dk",
                "source_interval": {"start": 0, "end": 1},
                "base_revision": "",
            },
            smoke_evidence=_valid_smoke(1200.0),
            instance_type="gpu_8x_a100",
            instance_usd_per_hour=14.32,
            budget_proof={"worst_case_total_usd": 300.0},
            snapshot={"default_id": "d1"},
            approval=_valid_approval(),
            prereg_sha="b" * 64,
        )

    def test_seals_new_plan(self, tmp_path):
        kwargs = self._base_plan_kwargs(tmp_path)
        plan = m.seal_run_plan(**kwargs)
        assert "plan_sha256" in plan
        assert Path(m.RUN_PLAN_PATH).exists()

    def test_reuses_identical_plan(self, tmp_path):
        kwargs = self._base_plan_kwargs(tmp_path)
        plan1 = m.seal_run_plan(**kwargs)
        plan2 = m.seal_run_plan(**kwargs)
        assert plan1["plan_sha256"] == plan2["plan_sha256"]

    def test_tamper_raises(self, tmp_path):
        kwargs = self._base_plan_kwargs(tmp_path)
        m.seal_run_plan(**kwargs)
        # Tamper with the file
        plan = json.loads(Path(m.RUN_PLAN_PATH).read_text())
        plan["corpus_sha256"] = "tampered" * 8
        _write(m.RUN_PLAN_PATH, plan)

        # Try to seal with original content -> should detect mismatch
        with pytest.raises(SystemExit, match="tamper protection"):
            m.seal_run_plan(**kwargs)


# ─────────────────────────────────────────────────────────────────────────────
# Provider termination evidence
# ─────────────────────────────────────────────────────────────────────────────

class TestTerminationEvidence:
    def test_passes_valid(self):
        m.assert_provider_termination_evidence(_valid_termination())

    def test_fails_missing_fields(self):
        with pytest.raises(SystemExit, match="missing fields"):
            m.assert_provider_termination_evidence({})

    def test_fails_wrong_confirmed_by(self):
        e = _valid_termination()
        e["confirmed_by"] = "manual"   # must be exact string
        with pytest.raises(SystemExit, match="confirmed_by.*must be exactly"):
            m.assert_provider_termination_evidence(e)

    def test_confirmed_by_exact_string(self):
        e = _valid_termination()
        e["confirmed_by"] = "lambda_api_listing_absent"
        m.assert_provider_termination_evidence(e)  # no raise


# ─────────────────────────────────────────────────────────────────────────────
# Mirrored corpus verification
# ─────────────────────────────────────────────────────────────────────────────

class TestMirroredCorpus:
    def test_fails_missing_dataset_key(self):
        with pytest.raises(SystemExit, match="missing dataset_key"):
            m.verify_mirrored_corpus({"total_rows": m.TOTAL})

    def test_fails_not_in_registry(self, tmp_path):
        with mock.patch("chess_trainer.dataset_registry.get_entry",
                        return_value=None):
            with pytest.raises(SystemExit, match="not in.*dataset_registry"):
                m.verify_mirrored_corpus({
                    "dataset_key": "missing_key", "total_rows": m.TOTAL})

    def test_fails_row_count_mismatch(self, tmp_path):
        with mock.patch("chess_trainer.dataset_registry.get_entry",
                        return_value={"rows": 999, "params": {}}):
            with pytest.raises(SystemExit, match="registry entry rows"):
                m.verify_mirrored_corpus({
                    "dataset_key": "dk", "total_rows": m.TOTAL,
                    "corpus_sha256": "a" * 64})

    def test_passes_matching_rows(self, tmp_path):
        with mock.patch("chess_trainer.dataset_registry.get_entry",
                        return_value={"rows": m.TOTAL,
                                      "params": {"corpus_sha256": "a" * 64}}):
            m.verify_mirrored_corpus({
                "dataset_key": "dk", "total_rows": m.TOTAL,
                "corpus_sha256": "a" * 64})  # no raise

    def test_fails_sha256_mismatch(self, tmp_path):
        with mock.patch("chess_trainer.dataset_registry.get_entry",
                        return_value={"rows": m.TOTAL,
                                      "params": {"corpus_sha256": "b" * 64}}):
            with pytest.raises(SystemExit, match="sha256"):
                m.verify_mirrored_corpus({
                    "dataset_key": "dk", "total_rows": m.TOTAL,
                    "corpus_sha256": "a" * 64})  # different sha


# ─────────────────────────────────────────────────────────────────────────────
# Lambda TTL gate
# ─────────────────────────────────────────────────────────────────────────────

class TestLambdaTTLGate:
    def test_blocks_zero(self, monkeypatch):
        monkeypatch.setattr(m, "LAMBDA_TTL", 0.0)
        with pytest.raises(SystemExit, match="FW2M_LAMBDA_TTL_HOURS"):
            m._lambda_ttl_gate()

    def test_blocks_over_24h(self, monkeypatch):
        monkeypatch.setattr(m, "LAMBDA_TTL", 25.0)
        with pytest.raises(SystemExit, match="24h ceiling"):
            m._lambda_ttl_gate()

    def test_passes_valid(self, monkeypatch):
        monkeypatch.setattr(m, "LAMBDA_TTL", 12.0)
        m._lambda_ttl_gate()



# ─────────────────────────────────────────────────────────────────────────────
# Run controller — injected provider/relay/remote fakes for the PRODUCTION path
# ─────────────────────────────────────────────────────────────────────────────
#
# These fakes stand in for lambda_lab + gpu_box, but they DO exercise the real
# controller code paths: active-IP polling, bootstrap ordering (code+corpus SCP,
# SHA verify, checkpoint restore, trainer start), relay prepare->bind ordering,
# reboot-resume, and provider-confirmed termination. The fakes record calls so
# tests assert on ordering. No fake bypasses the production adapter: the adapter
# gap (real Lambda API + real SSH to a paid box) is documented in the report,
# NOT hidden by the fakes.

import contextlib


class FakeProvider:
    def __init__(self, *, price_cents=1432, region="us-south-1",
                 instance_type="gpu_8x_a100_80gb_sxm4",
                 absent_after_terminate=True, active_after_polls=1,
                 ip="10.0.0.1", ssh_shas=None, ssh_fail_on=None,
                 started_at_epoch=None):
        self.price_cents = price_cents
        self.region = region
        self.instance_type = instance_type
        self.absent_after_terminate = absent_after_terminate
        self.active_after_polls = active_after_polls
        self.ip = ip
        self.started_at_epoch = started_at_epoch
        # ssh command substrings that should return failure (rc=1)
        self.ssh_fail_on = ssh_fail_on or []
        # sha256sum answer for the corpus check
        self.corpus_sha = (ssh_shas or {}).get("corpus", "a" * 64)
        self.launch_calls = 0
        self.inventory_calls = 0
        self.terminate_calls = 0
        self.ssh_calls = []
        self.scp_calls = []
        self._launched_id = None
        self._terminated = False
        self._present = True
        self._status_polls = 0

    def inventory(self):
        self.inventory_calls += 1
        return {self.instance_type: {
            "price_cents_per_hour": self.price_cents,
            "regions": [self.region]}}

    def launch(self, plan, region, gpu_count):
        self.launch_calls += 1
        self._launched_id = f"inst_{self.launch_calls}"
        return {"instance_id": self._launched_id, "ip": None,
                "type": plan["instance_type"], "price_cents": self.price_cents,
                "deadline_epoch": None,
                "provider_start_epoch": self.started_at_epoch}

    def status(self, instance_id):
        if not self._present:
            return {"status": "absent", "ip": None, "present": False}
        self._status_polls += 1
        active = self._status_polls >= self.active_after_polls
        return {"status": "active" if active else "booting",
                "ip": self.ip if active else None, "present": True,
                "started_at_epoch": self.started_at_epoch}

    def terminate(self, instance_id):
        self.terminate_calls += 1
        self._terminated = True
        if self.absent_after_terminate:
            self._present = False
        return {"ok": True}

    def listing_absent(self, instance_id):
        return self._terminated and self.absent_after_terminate

    def ssh(self, ip, command):
        self.ssh_calls.append((ip, command))
        for bad in self.ssh_fail_on:
            if bad in command:
                return 1, f"FAIL:{bad}"
        if "sha256sum" in command:
            return 0, f"{self.corpus_sha}  {m.REMOTE_DATA}\n"
        if "bootstrap.sh" in command:
            return 0, "pinned runtime OK\nbootstrap OK\n"
        if "runtime_fingerprint" in command:
            return 0, json.dumps(_valid_smoke()["runtime_fingerprint"]) + "\n"
        if "nohup" in command or "STARTED" in command:
            return 0, "STARTED 12345"
        return 0, ""

    def scp(self, ip, local, remote, recursive=False):
        self.scp_calls.append((ip, local, remote, recursive))


class FakeRelay:
    def __init__(self, *, prepare_ready=True, bind_active=True,
                  ckpt_step=0, ckpt_age_secs=10, deactivate_after=None,
                   complete_after_restore=False, activity_epoch=None):
        self.prepare_ready = prepare_ready
        self.bind_active = bind_active
        self._ckpt_step = ckpt_step
        self._ckpt_age = ckpt_age_secs
        self.deactivate_after = deactivate_after
        self.complete_after_restore = complete_after_restore
        self.activity_epoch = activity_epoch
        self._active_checks = 0
        self.prepare_calls = 0
        self.bind_calls = 0
        self.pull_calls = []
        self.stop_calls = 0
        self._bound = False
        self._last_calls = 0

    def prepare(self, plan):
        self.prepare_calls += 1
        return {"ready": self.prepare_ready, "mechanism": "gpu_box/relay.py"}

    def bind(self, host, plan):
        self.bind_calls += 1
        self._bound = self.bind_active
        return {"active": self.bind_active, "host": host,
                "key": f"{NAME_ARM}"}

    def is_active(self):
        if self._bound and self.deactivate_after is not None:
            self._active_checks += 1
            if self._active_checks > self.deactivate_after:
                return False
        return self._bound

    def last_checkpoint(self):
        self._last_calls += 1
        if self.complete_after_restore and self._last_calls >= 2:
            return {"step": m.TOTAL_STEPS,
                    "saved_at_epoch": time.time() - self._ckpt_age,
                    "state_key": "final"}
        if not self._ckpt_step:
            return None
        return {"step": self._ckpt_step,
                "saved_at_epoch": 1000.0 - self._ckpt_age,
                "state_key": "k"}

    def last_activity(self):
        if self.activity_epoch is None:
            return None
        return {"at_epoch": self.activity_epoch}

    def pull_checkpoint(self, step, dest):
        self.pull_calls.append((step, dest))
        os.makedirs(dest, exist_ok=True)

    def stop(self):
        self.stop_calls += 1


NAME_ARM = "fullweight2m/one_arm_full_param"


class FakeRemote:
    def __init__(self, *, done=False, failed=False, degraded=False,
                 checkpoint_failed=False, heartbeat_age_secs=10, step=100,
                 phase=None, export_started_at_epoch=None):
        self._done = done
        self._failed = failed
        self._degraded = degraded
        self._checkpoint_failed = checkpoint_failed
        self._age = heartbeat_age_secs
        self._step = step
        self._phase = phase
        self._export_started_at_epoch = export_started_at_epoch

    def status(self, host):
        return {"done": self._done, "failed": self._failed,
                "degraded": self._degraded,
                "checkpoint_failed": self._checkpoint_failed,
                "at_epoch": 1000.0 - self._age, "step": self._step,
                "total_steps": m.TOTAL_STEPS,
                "phase": self._phase,
                "export_started_at_epoch": self._export_started_at_epoch}


def _seal_real_plan(tmp_path, *, price_usd=14.32, approval_spend=0.0,
                    smoke_spend=0.0):
    """Seal a genuine run plan (not mocked) so run-phase revalidation works."""
    _write(m.PREREG_PATH, "# Clean prereg\nall pinned\n")
    _write(m.APPROVAL_PATH, _valid_approval(approval_spend))
    _write(m.SMOKE_PATH, _valid_smoke(1200.0, smoke_spend))
    corpus_sha = "a" * 64
    corpus_report = {
        "total_rows": m.TOTAL, "terse_rows": m.TERSE_ROWS,
        "structured_rows": m.COT_ROWS, "corpus_sha256": corpus_sha,
        "source_interval": {"start": 60_000_000, "end": 61_840_001},
        "dataset_key": "fw2m_dataset_s2000000_sha" + "a" * 16,
        "base_revision": "abc123",
        "token_totals": {"total_tokens": 999, "terse": {}, "structured": {}},
    }
    _write(m.REPORT_PATH, corpus_report)
    _write_jsonl(m.CORPUS_PATH, [{"id": "x"}])

    with mock.patch.object(m, "LAMBDA_TTL", 12.0), \
         mock.patch.object(m, "verify_mirrored_corpus"), \
         mock.patch.object(m, "snapshot_serving_default",
                           return_value={"default_id": "d1"}), \
         mock.patch("chess_trainer.checkpoints.get_default_id", return_value="d1"):
        m.phase_preflight(mock.MagicMock(
            instance_type="gpu_8x_a100_80gb_sxm4",
            instance_usd_per_hour=price_usd))
    return json.loads(Path(m.RUN_PLAN_PATH).read_text())


def _run_args(**kw):
    a = mock.MagicMock()
    a.dry_run = kw.get("dry_run", False)
    a.gpu_count = kw.get("gpu_count", 8)
    a.region = kw.get("region", "us-south-1")
    a.poll_interval = kw.get("poll_interval", 1)
    a.max_polls = kw.get("max_polls", 3)
    a.ip_timeout_s = kw.get("ip_timeout_s", 100.0)
    a._provider = kw.get("provider")
    a._relay = kw.get("relay")
    a._remote = kw.get("remote")
    a._now_fn = kw.get("now_fn")
    a._sleep_fn = kw.get("sleep_fn", lambda *a: None)
    a._test_max_polls_no_terminate = kw.get("test_escape", False)
    return a


def _run_ctx(corpus_sha="a" * 64):
    return [
        mock.patch.object(m, "_acquire_run_lease"),
        mock.patch.object(m, "verify_mirrored_corpus"),
        mock.patch.object(m, "_sha256_file", return_value=corpus_sha),
        mock.patch("chess_trainer.checkpoints.get_default_id", return_value="d1"),
        mock.patch.object(m, "LAMBDA_TTL", 12.0),
    ]


@contextlib.contextmanager
def _revalidation_ok():
    with contextlib.ExitStack() as st:
        for cm in _run_ctx():
            st.enter_context(cm)
        yield


# ── Prior-spend budget accounting ────────────────────────────────────────────

class TestPriorSpendBudget:
    def test_reconcile_sums_approval_smoke_extra(self):
        rec = m.reconcile_prior_spend(
            _valid_approval(30.0), _valid_smoke(1200.0, 12.5), extra_usd=2.0)
        assert rec["total_prior_external_usd"] == pytest.approx(44.5)

    def test_failed_smoke_receipt_is_added_to_prior_spend(self, tmp_path, monkeypatch):
        failures = tmp_path / "failed-smokes"
        failures.mkdir()
        _write(failures / "retry.json", {
            "campaign": m.NAME,
            "receipt_id": "retry",
            "run_id": "retry",
            "termination_confirmed": True,
            "spend_usd": 7.25,
        })
        monkeypatch.setattr(m, "SMOKE_FAILURES_DIR", str(failures))
        failed = m.failed_smoke_receipt_spend(_valid_approval(30.0))
        rec = m.reconcile_prior_spend(
            _valid_approval(30.0), _valid_smoke(1200.0, 12.5),
            failed_smoke_usd=failed["spend_usd"],
        )
        assert rec["failed_smoke_external_spend_usd"] == pytest.approx(7.25)
        assert rec["total_prior_external_usd"] == pytest.approx(49.75)

    def test_unconfirmed_failed_smoke_receipt_blocks(self, tmp_path, monkeypatch):
        failures = tmp_path / "failed-smokes"
        failures.mkdir()
        _write(failures / "unsafe.json", {
            "receipt_id": "unsafe",
            "termination_confirmed": False,
            "spend_usd": 1.0,
        })
        monkeypatch.setattr(m, "SMOKE_FAILURES_DIR", str(failures))
        with pytest.raises(SystemExit, match="unconfirmed termination"):
            m.failed_smoke_receipt_spend(_valid_approval())

    def test_acknowledged_failure_receipts_are_not_double_counted(self, tmp_path,
                                                                   monkeypatch):
        failures = tmp_path / "failed-smokes"
        failures.mkdir()
        entries = [("a", 2.61), ("b", 13.40)]
        acknowledgements = []
        for receipt_id, spend in entries:
            path = failures / f"{receipt_id}.json"
            _write(path, {
                "campaign": m.NAME,
                "receipt_id": receipt_id,
                "run_id": receipt_id,
                "termination_confirmed": True,
                "spend_usd": spend,
            })
            acknowledgements.append({
                "receipt_id": receipt_id,
                "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            })
        approval = _valid_approval(16.01)
        approval["acknowledged_failed_smoke_receipts"] = acknowledgements
        monkeypatch.setattr(m, "SMOKE_FAILURES_DIR", str(failures))
        failed = m.failed_smoke_receipt_spend(approval)
        rec = m.reconcile_prior_spend(
            approval, _valid_smoke(1200.0, 0.0),
            failed_smoke_usd=failed["spend_usd"],
        )
        assert failed["spend_usd"] == 0.0
        assert failed["acknowledged_spend_usd"] == pytest.approx(16.01)
        assert rec["total_prior_external_usd"] == pytest.approx(16.01)

    def test_missing_acknowledged_failure_receipt_blocks(self, tmp_path, monkeypatch):
        monkeypatch.setattr(m, "SMOKE_FAILURES_DIR", str(tmp_path / "missing"))
        approval = _valid_approval()
        approval["acknowledged_failed_smoke_receipts"] = [{
            "receipt_id": "gone",
            "sha256": "a" * 64,
        }]
        with pytest.raises(SystemExit, match="missing from disk"):
            m.failed_smoke_receipt_spend(approval)

    def test_failed_smoke_receipt_identity_mismatch_blocks(self, tmp_path,
                                                           monkeypatch):
        failures = tmp_path / "failed-smokes"
        failures.mkdir()
        _write(failures / "bad-id.json", {
            "campaign": m.NAME,
            "receipt_id": "expected",
            "run_id": "different",
            "termination_confirmed": True,
            "spend_usd": 1.0,
        })
        monkeypatch.setattr(m, "SMOKE_FAILURES_DIR", str(failures))
        with pytest.raises(SystemExit, match="inconsistent receipt_id/run_id"):
            m.failed_smoke_receipt_spend(_valid_approval())

    def test_preflight_budget_includes_prior_spend(self):
        proof = m.preflight_budget_check(
            instance_usd_per_hour=1.0, estimated_train_hours=1.0,
            smoke_steps_per_hour=100000.0, prior_external_usd=50.0)
        assert proof["prior_external_usd"] == 50.0
        assert proof["worst_case_total_usd"] >= 50.0

    def test_preflight_budget_fails_when_prior_spend_blows_cap(self):
        with pytest.raises(SystemExit, match="prior spend"):
            m.preflight_budget_check(
                instance_usd_per_hour=1.0, estimated_train_hours=1.0,
                smoke_steps_per_hour=100000.0, prior_external_usd=1900.0)

    def test_approval_gate_requires_external_spend(self, tmp_path):
        bad = _valid_approval()
        del bad["external_spend_usd"]
        _write(m.APPROVAL_PATH, bad)
        with pytest.raises(SystemExit, match="external_spend_usd"):
            m._approval_gate()

    def test_smoke_gate_requires_external_spend(self, tmp_path):
        bad = _valid_smoke()
        del bad["spend_usd"]
        _write(m.SMOKE_PATH, bad)
        with pytest.raises(SystemExit, match="MISSING: spend_usd"):
            m._smoke_gate()


class TestExternalSpendReceipts:
    def _receipt(self, phase="pre_evaluation"):
        return {
            "schema_version": 1,
            "campaign": m.NAME,
            "as_of_phase": phase,
            "measured_at": "2026-08-22T10:00:00Z",
            "total_external_spend_usd": 12.5,
            "components": {"lambda": 10.0, "fireworks": 2.5},
            "provider_evidence_refs": ["lambda-termination.json", "fw-model"],
        }

    def test_loads_reconciled_receipt(self, tmp_path):
        path = str(tmp_path / "spend.json")
        _write(path, self._receipt())
        out = m.load_external_spend_receipt(
            path, expected_phase="pre_evaluation")
        assert out["total_external_spend_usd"] == 12.5
        assert len(out["receipt_sha256"]) == 64

    def test_rejects_component_mismatch(self, tmp_path):
        path = str(tmp_path / "spend.json")
        receipt = self._receipt()
        receipt["components"]["fireworks"] = 3.0
        _write(path, receipt)
        with pytest.raises(SystemExit, match="does not reconcile"):
            m.load_external_spend_receipt(
                path, expected_phase="pre_evaluation")

    def test_requires_provider_evidence(self, tmp_path):
        path = str(tmp_path / "spend.json")
        receipt = self._receipt()
        receipt["provider_evidence_refs"] = []
        _write(path, receipt)
        with pytest.raises(SystemExit, match="provider evidence"):
            m.load_external_spend_receipt(
                path, expected_phase="pre_evaluation")

    def test_inference_quiescence_exact_contract(self):
        m.assert_inference_quiesced_evidence({
            "provider": "fireworks",
            "deployment": "accounts/a/deployments/d",
            "confirmed_by": "fireworks_api_min_replica_zero",
            "checked_at": "2026-08-22T10:00:00Z",
            "min_replica_count": 0,
            "max_replica_count": 1,
        })

    def test_inference_quiescence_rejects_warm_replica(self):
        with pytest.raises(SystemExit, match="nonzero minimum"):
            m.assert_inference_quiesced_evidence({
                "provider": "fireworks",
                "deployment": "accounts/a/deployments/d",
                "confirmed_by": "fireworks_api_min_replica_zero",
                "checked_at": "2026-08-22T10:00:00Z",
                "min_replica_count": 1,
                "max_replica_count": 1,
            })

    def test_sealed_plan_records_prior_spend(self, tmp_path):
        plan = _seal_real_plan(tmp_path, approval_spend=20.0, smoke_spend=15.0)
        assert plan["prior_external_usd"] == pytest.approx(35.0)
        camp = json.loads(Path(m.CAMPAIGN_PATH).read_text())
        assert camp["billed_external_usd"] == pytest.approx(35.0)


# ── Trainer command (real train_fp.py CLI) ───────────────────────────────────

class TestTrainerCommand:
    def _plan(self):
        return {"base_model": "Qwen/Qwen3-8B", "base_revision": "abc123",
                "corpus_sha256": "a" * 64, "instance_type": "gpu_8x_a100_80gb_sxm4"}

    def test_invokes_train_fp_not_sft_train(self):
        cmd = m.build_trainer_command(self._plan(), {}, gpu_count=8)
        joined = " ".join(cmd["argv"])
        assert "train_fp.py" in joined
        assert "sft_train" not in joined
        assert "torchrun" in cmd["argv"][0]

    def test_real_cli_args_present(self):
        cmd = m.build_trainer_command(self._plan(), {}, gpu_count=8)
        a = cmd["argv"]
        for flag in ("--data", "--expect-sha", "--init", "--init-revision",
                     "--out", "--lr", "--global-batch", "--micro-batch",
                     "--max-len", "--save-every", "--max-steps", "--lora-rank"):
            assert flag in a, f"missing {flag}"

    def test_exact_hyperparams(self):
        cmd = m.build_trainer_command(self._plan(), {}, gpu_count=8)
        a = cmd["argv"]
        assert a[a.index("--lr") + 1] == repr(2e-5)
        assert a[a.index("--global-batch") + 1] == "128"
        assert a[a.index("--max-len") + 1] == "2048"
        assert a[a.index("--save-every") + 1] == "250"
        assert a[a.index("--keep-checkpoints") + 1] == "12"
        assert a[a.index("--max-steps") + 1] == "15625"
        assert a[a.index("--lora-rank") + 1] == "0"
        assert a[a.index("--expect-sha") + 1] == "a" * 64
        assert a[a.index("--init-revision") + 1] == "abc123"

    def test_micro_batch_valid_for_gpu_count(self):
        for gpu in (1, 2, 4, 8, 16):
            cmd = m.build_trainer_command(self._plan(), {}, gpu_count=gpu)
            micro = int(cmd["argv"][cmd["argv"].index("--micro-batch") + 1])
            # global_batch must divide by world*micro exactly (train_fp assert)
            assert 128 % (gpu * micro) == 0
            assert cmd["accum"] * gpu * micro == 128

    def test_resume_from_appended_when_set(self):
        cmd = m.build_trainer_command(self._plan(), {}, gpu_count=8,
                                      resume_from="~/out/fullweight2m/restored_step500")
        assert "--resume-from" in cmd["argv"]
        assert cmd["argv"][cmd["argv"].index("--resume-from") + 1].endswith("step500")

    def test_no_resume_flag_when_fresh(self):
        cmd = m.build_trainer_command(self._plan(), {}, gpu_count=8)
        assert "--resume-from" not in cmd["argv"]

    def test_gpu_count_not_dividing_128_raises(self):
        with pytest.raises(ValueError, match="divisible"):
            m.build_trainer_command(self._plan(), {}, gpu_count=3)

    def test_shell_is_quoted_string(self):
        cmd = m.build_trainer_command(self._plan(), {}, gpu_count=8)
        assert isinstance(cmd["shell"], str)
        assert "train_fp.py" in cmd["shell"]


# ── Dry run ──────────────────────────────────────────────────────────────────

class TestRunControllerDryRun:
    def test_dry_run_does_not_consume_arm_or_launch(self, tmp_path):
        _seal_real_plan(tmp_path)
        arm = Path(m.ARM_FILE); arm.touch()
        provider = FakeProvider()
        with _revalidation_ok():
            rc = m.phase_run(_run_args(dry_run=True, provider=provider,
                                       relay=FakeRelay()))
        assert rc == 0
        assert arm.exists()
        assert provider.launch_calls == 0

    def test_dry_run_blocks_on_tampered_plan(self, tmp_path):
        _seal_real_plan(tmp_path)
        plan = json.loads(Path(m.RUN_PLAN_PATH).read_text())
        plan["corpus_sha256"] = "tampered" * 8
        _write(m.RUN_PLAN_PATH, plan)
        with _revalidation_ok():
            with pytest.raises(SystemExit, match="plan hash mismatch"):
                m.phase_run(_run_args(dry_run=True, provider=FakeProvider(),
                                      relay=FakeRelay()))

    def test_regional_dry_run_constructs_provider_for_live_inventory(
            self, tmp_path, monkeypatch):
        _seal_real_plan(tmp_path)
        provider = FakeProvider()
        monkeypatch.setattr(m, "_default_provider", lambda: provider)
        with _revalidation_ok():
            rc = m.phase_run(_run_args(
                dry_run=True, provider=None, relay=FakeRelay()))
        assert rc == 0
        assert provider.inventory_calls == 1
        assert provider.launch_calls == 0


# ── Launch + bootstrap ordering ──────────────────────────────────────────────

class TestRunControllerLaunchBootstrap:
    def _go(self, tmp_path, *, provider=None, relay=None, remote=None,
            **kw):
        _seal_real_plan(tmp_path)
        Path(m.ARM_FILE).touch()
        provider = provider or FakeProvider()
        remote = remote or FakeRemote(done=True)
        relay = relay or FakeRelay(complete_after_restore=remote._done)
        with _revalidation_ok():
            rc = m.phase_run(_run_args(
                provider=provider, relay=relay, remote=remote,
                now_fn=lambda: 1000.0, **kw))
        return rc, provider, relay, remote

    def test_launch_persisted_before_bootstrap(self, tmp_path):
        rc, provider, relay, remote = self._go(tmp_path)
        assert provider.launch_calls == 1
        # instance recorded in campaign
        camp = json.loads(Path(m.CAMPAIGN_PATH).read_text())
        assert camp["launched_instance"]["instance_id"] == "inst_1"

    def test_waits_for_active_ip_then_binds_relay_then_trains(self, tmp_path):
        provider = FakeProvider(active_after_polls=3)  # boots slowly
        relay = FakeRelay()
        rc, provider, relay, remote = self._go(tmp_path, provider=provider,
                                               relay=relay)
        # Relay prepare happened BEFORE launch; bind AFTER IP.
        assert relay.prepare_calls >= 1
        assert relay.bind_calls == 1
        # Corpus + code SCP'd, corpus sha verified, trainer started (nohup).
        assert any(c[2] == m.REMOTE_DATA for c in provider.scp_calls)
        assert any("sha256sum" in c[1] for c in provider.ssh_calls)
        assert any("nohup" in c[1] for c in provider.ssh_calls)
        launch_cmd = next(
            c[1] for c in provider.ssh_calls if "nohup" in c[1])
        assert "setsid -f" in launch_cmd
        assert "</dev/null" in launch_cmd
        assert "disown" in launch_cmd

    def test_ordering_relay_prepare_before_launch_bind_after(self, tmp_path):
        # Track ordering by wrapping methods.
        events = []
        provider = FakeProvider()
        relay = FakeRelay()
        orig_launch = provider.launch
        orig_prepare = relay.prepare
        orig_bind = relay.bind
        provider.launch = lambda *a, **k: (events.append("launch"), orig_launch(*a, **k))[1]
        relay.prepare = lambda *a, **k: (events.append("prepare"), orig_prepare(*a, **k))[1]
        relay.bind = lambda *a, **k: (events.append("bind"), orig_bind(*a, **k))[1]
        self._go(tmp_path, provider=provider, relay=relay)
        assert events.index("prepare") < events.index("launch") < events.index("bind")

    def test_completion_terminates_confirmed(self, tmp_path):
        rc, provider, relay, remote = self._go(tmp_path,
                                               remote=FakeRemote(done=True))
        assert rc == 0
        assert provider.terminate_calls == 1
        ev = json.loads(Path(f"{m.ART}/{m.NAME}_termination.json").read_text())
        assert ev["confirmed_by"] == "lambda_api_listing_absent"
        assert ev["reason"] == "completion"

    def test_arm_consumed_atomically(self, tmp_path):
        _seal_real_plan(tmp_path)
        arm = Path(m.ARM_FILE); arm.touch()
        with _revalidation_ok():
            m.phase_run(_run_args(provider=FakeProvider(), relay=FakeRelay(),
                                  remote=FakeRemote(done=True),
                                  now_fn=lambda: 1000.0))
        assert not arm.exists()
        assert Path(f"{m.ART}/.arm-{m.NAME}.consumed").exists()


# ── Bootstrap failure teardown ───────────────────────────────────────────────

class TestBootstrapFailureTeardown:
    def _seal_arm(self, tmp_path):
        _seal_real_plan(tmp_path)
        Path(m.ARM_FILE).touch()

    def test_corpus_sha_mismatch_terminates(self, tmp_path):
        self._seal_arm(tmp_path)
        provider = FakeProvider(ssh_shas={"corpus": "b" * 64})  # wrong sha
        with _revalidation_ok():
            with pytest.raises(SystemExit, match="corpus SHA on box"):
                m.phase_run(_run_args(provider=provider, relay=FakeRelay(),
                                      remote=FakeRemote(), now_fn=lambda: 1000.0))
        assert provider.terminate_calls == 1
        ev = json.loads(Path(f"{m.ART}/{m.NAME}_termination.json").read_text())
        assert ev["reason"] == "bootstrap_failure"
        assert ev["confirmed_by"] == "lambda_api_listing_absent"

    def test_trainer_start_failure_terminates(self, tmp_path):
        self._seal_arm(tmp_path)
        provider = FakeProvider(ssh_fail_on=["nohup"])  # trainer start fails
        with _revalidation_ok():
            with pytest.raises(SystemExit, match="trainer start failed"):
                m.phase_run(_run_args(provider=provider, relay=FakeRelay(),
                                      remote=FakeRemote(), now_fn=lambda: 1000.0))
        assert provider.terminate_calls == 1

    def test_ip_timeout_terminates(self, tmp_path):
        self._seal_arm(tmp_path)
        provider = FakeProvider(active_after_polls=10_000)  # never active
        clock = {"t": 0.0}
        def now():
            v = clock["t"]; clock["t"] += 50.0; return v  # advance fast
        with _revalidation_ok():
            with pytest.raises(SystemExit, match="not active with an IP"):
                m.phase_run(_run_args(provider=provider, relay=FakeRelay(),
                                      remote=FakeRemote(), now_fn=now,
                                      ip_timeout_s=100.0))
        assert provider.terminate_calls == 1

    def test_relay_bind_not_active_terminates(self, tmp_path):
        self._seal_arm(tmp_path)
        provider = FakeProvider()
        with _revalidation_ok():
            with pytest.raises(SystemExit, match="relay did not confirm active"):
                m.phase_run(_run_args(provider=provider,
                                      relay=FakeRelay(bind_active=False),
                                      remote=FakeRemote(), now_fn=lambda: 1000.0))
        assert provider.terminate_calls == 1

    def test_relay_prepare_not_ready_no_launch(self, tmp_path):
        self._seal_arm(tmp_path)
        provider = FakeProvider()
        with _revalidation_ok():
            with pytest.raises(SystemExit, match="relay mechanism not ready"):
                m.phase_run(_run_args(provider=provider,
                                      relay=FakeRelay(prepare_ready=False),
                                      remote=FakeRemote(), now_fn=lambda: 1000.0))
        # prepare fails BEFORE arm consume + launch
        assert provider.launch_calls == 0
        assert Path(m.ARM_FILE).exists()


# ── Checkpoint restore / exact resume ────────────────────────────────────────

class TestCheckpointRestore:
    def test_restores_and_passes_resume_from(self, tmp_path):
        _seal_real_plan(tmp_path)
        Path(m.ARM_FILE).touch()
        provider = FakeProvider()
        relay = FakeRelay(ckpt_step=500)  # a mirrored checkpoint exists
        with _revalidation_ok():
            m.phase_run(_run_args(provider=provider, relay=relay,
                                  remote=FakeRemote(done=True),
                                  now_fn=lambda: 1000.0))
        # pull_checkpoint called for step 500, restored dir SCP'd to box
        assert relay.pull_calls and relay.pull_calls[0][0] == 500
        assert any("restored" in c[2] for c in provider.scp_calls)
        assert not Path(relay.pull_calls[0][1]).exists()
        # trainer command included --resume-from
        assert any("--resume-from" in c[1] for c in provider.ssh_calls
                   if "nohup" in c[1])
        campaign = json.loads(Path(m.CAMPAIGN_PATH).read_text())
        assert campaign["launched_instance"]["trainer_started_epoch"] == 1000.0

    def test_fresh_start_no_resume(self, tmp_path):
        _seal_real_plan(tmp_path)
        Path(m.ARM_FILE).touch()
        provider = FakeProvider()
        relay = FakeRelay(ckpt_step=0)  # no checkpoint
        with _revalidation_ok():
            m.phase_run(_run_args(provider=provider, relay=relay,
                                  remote=FakeRemote(done=True),
                                  now_fn=lambda: 1000.0))
        assert relay.pull_calls == []
        assert not any("--resume-from" in c[1] for c in provider.ssh_calls)


# ── Monitor stop conditions ──────────────────────────────────────────────────

class TestMonitorStops:
    def _go(self, tmp_path, *, remote, provider=None, relay=None, now_fn=None,
            **kw):
        _seal_real_plan(tmp_path)
        Path(m.ARM_FILE).touch()
        provider = provider or FakeProvider()
        relay = relay or FakeRelay()
        with _revalidation_ok():
            rc = m.phase_run(_run_args(
                provider=provider, relay=relay, remote=remote,
                now_fn=now_fn or (lambda: 1000.0), **kw))
        return rc, provider

    def test_training_failed_marker_terminates(self, tmp_path):
        rc, provider = self._go(tmp_path,
                                remote=FakeRemote(failed=True, heartbeat_age_secs=5))
        ev = json.loads(Path(f"{m.ART}/{m.NAME}_termination.json").read_text())
        assert ev["reason"] == "training_failed"

    def test_stale_heartbeat_terminates(self, tmp_path, monkeypatch):
        monkeypatch.setattr(m, "HEARTBEAT_STALE", 60)
        ticks = iter([1000.0, 1000.0, 1000.0, 1000.0, 1120.0, 1120.0])
        rc, provider = self._go(tmp_path,
                                remote=FakeRemote(heartbeat_age_secs=120),
                                now_fn=lambda: next(ticks))
        ev = json.loads(Path(f"{m.ART}/{m.NAME}_termination.json").read_text())
        assert ev["reason"] == "stale_heartbeat"

    def test_old_resume_heartbeat_gets_new_trainer_grace(
            self, tmp_path, monkeypatch):
        _seal_real_plan(tmp_path)
        monkeypatch.setattr(m, "HEARTBEAT_STALE", 60)
        monkeypatch.setattr(m, "RELAY_STALE", 60)
        provider = FakeProvider()
        provider._launched_id = "inst_resume"
        relay = FakeRelay(ckpt_step=250, ckpt_age_secs=120)
        relay._bound = True
        launched = {
            "instance_id": "inst_resume",
            "ip": provider.ip,
            "price_cents": provider.price_cents,
            "provider_start_epoch": 0.0,
            "trainer_started_epoch": 1000.0,
            "deadline_epoch": None,
        }
        rc = m._monitor_loop(
            provider=provider, relay=relay,
            remote=FakeRemote(heartbeat_age_secs=120),
            launched=launched, now_fn=lambda: 1010.0,
            sleep_fn=lambda _: None, poll_interval=1, max_polls=1,
            test_escape=True)
        assert rc == 0
        assert provider.terminate_calls == 0

    def test_post_start_heartbeat_can_still_go_stale(
            self, tmp_path, monkeypatch):
        _seal_real_plan(tmp_path)
        monkeypatch.setattr(m, "HEARTBEAT_STALE", 60)
        provider = FakeProvider()
        provider._launched_id = "inst_resume"
        relay = FakeRelay()
        relay._bound = True
        launched = {
            "instance_id": "inst_resume",
            "ip": provider.ip,
            "price_cents": provider.price_cents,
            "provider_start_epoch": 0.0,
            "trainer_started_epoch": 800.0,
            "deadline_epoch": None,
        }
        rc = m._monitor_loop(
            provider=provider, relay=relay,
            remote=FakeRemote(heartbeat_age_secs=90),
            launched=launched, now_fn=lambda: 1000.0,
            sleep_fn=lambda _: None, poll_interval=1, max_polls=1,
            test_escape=True)
        assert rc == 1
        ev = json.loads(Path(f"{m.ART}/{m.NAME}_termination.json").read_text())
        assert ev["reason"] == "stale_heartbeat"

    def test_stale_relay_terminates(self, tmp_path, monkeypatch):
        monkeypatch.setattr(m, "RELAY_STALE", 60)
        relay = FakeRelay(ckpt_step=100, ckpt_age_secs=120)
        ticks = iter([1000.0, 1000.0, 1000.0, 1000.0, 1120.0, 1120.0])
        rc, provider = self._go(tmp_path, relay=relay,
                                remote=FakeRemote(heartbeat_age_secs=5),
                                now_fn=lambda: next(ticks))
        ev = json.loads(Path(f"{m.ART}/{m.NAME}_termination.json").read_text())
        assert ev["reason"] == "stale_relay"

    def test_rebooted_final_relay_uses_fresh_relay_activity(
            self, tmp_path, monkeypatch):
        _seal_real_plan(tmp_path)
        monkeypatch.setattr(m, "RELAY_STALE", 60)
        provider = FakeProvider()
        provider._launched_id = "inst_final_relay"
        relay = FakeRelay(
            ckpt_step=500, ckpt_age_secs=10,
            activity_epoch=3000.0)
        relay._bound = True
        launched = {
            "instance_id": "inst_final_relay",
            "ip": provider.ip,
            "price_cents": provider.price_cents,
            "provider_start_epoch": 0.0,
            "trainer_started_epoch": 0.0,
            "deadline_epoch": None,
        }
        rc = m._monitor_loop(
            provider=provider, relay=relay,
            remote=FakeRemote(
                done=True, step=m.TOTAL_STEPS,
                phase="awaiting_final_relay",
                export_started_at_epoch=1000.0),
            launched=launched, now_fn=lambda: 3000.0,
            sleep_fn=lambda _: None, poll_interval=1, max_polls=1,
            test_escape=True)
        assert rc == 0
        assert provider.terminate_calls == 0

    def test_awaiting_final_relay_still_fails_on_stale_activity(
            self, tmp_path, monkeypatch):
        _seal_real_plan(tmp_path)
        monkeypatch.setattr(m, "RELAY_STALE", 60)
        provider = FakeProvider()
        provider._launched_id = "inst_final_relay"
        relay = FakeRelay(
            ckpt_step=500, ckpt_age_secs=10,
            activity_epoch=2800.0)
        relay._bound = True
        launched = {
            "instance_id": "inst_final_relay",
            "ip": provider.ip,
            "price_cents": provider.price_cents,
            "provider_start_epoch": 0.0,
            "trainer_started_epoch": 0.0,
            "deadline_epoch": None,
        }
        rc = m._monitor_loop(
            provider=provider, relay=relay,
            remote=FakeRemote(
                done=True, step=m.TOTAL_STEPS,
                phase="awaiting_final_relay",
                export_started_at_epoch=1000.0),
            launched=launched, now_fn=lambda: 3000.0,
            sleep_fn=lambda _: None, poll_interval=1, max_polls=1,
            test_escape=True)
        assert rc == 1
        ev = json.loads(Path(
            f"{m.ART}/{m.NAME}_termination.json").read_text())
        assert ev["reason"] == "stale_relay"

    def test_relay_inactive_mid_run_terminates(self, tmp_path):
        # Relay confirmed active at bind, then dies during monitoring.
        relay = FakeRelay(deactivate_after=1)  # first is_active ok (bind), then dead
        rc, provider = self._go(
            tmp_path, relay=relay,
            remote=FakeRemote(heartbeat_age_secs=5), max_polls=0)
        ev = json.loads(Path(f"{m.ART}/{m.NAME}_termination.json").read_text())
        assert ev["reason"] == "relay_inactive"
        assert provider.terminate_calls == 1

    def test_budget_threshold_terminates(self, tmp_path):
        provider = FakeProvider(price_cents=1432, active_after_polls=1)
        # Small steps during launch/bootstrap (so ip-timeout doesn't trip),
        # a huge jump once the monitor loop starts running the clock forward.
        clock = {"t": 1000.0, "n": 0}
        def now():
            clock["n"] += 1
            v = clock["t"]
            # First several calls (launch, poll, bootstrap) advance a little;
            # thereafter (monitor) jump by 1000 hours per poll.
            clock["t"] += 1.0 if clock["n"] < 8 else 3600 * 1000
            return v
        rc, provider = self._go(tmp_path, provider=provider,
                                remote=FakeRemote(heartbeat_age_secs=5),
                                now_fn=now, max_polls=0)
        ev = json.loads(Path(f"{m.ART}/{m.NAME}_termination.json").read_text())
        assert ev["reason"] == "budget_threshold"

    def test_max_polls_exhaustion_terminates_in_production(self, tmp_path):
        # remote never done -> loop runs; production max_polls exhaustion stops.
        rc, provider = self._go(
            tmp_path, remote=FakeRemote(heartbeat_age_secs=5),
            max_polls=2, test_escape=False)
        assert rc == 1
        ev = json.loads(Path(f"{m.ART}/{m.NAME}_termination.json").read_text())
        assert ev["reason"] == "max_polls_exhausted"
        assert provider.terminate_calls == 1

    def test_max_polls_test_escape_does_not_terminate(self, tmp_path):
        rc, provider = self._go(
            tmp_path, remote=FakeRemote(heartbeat_age_secs=5),
            max_polls=2, test_escape=True)
        assert rc == 0
        assert provider.terminate_calls == 0  # test-only escape


# ── Reboot resume ────────────────────────────────────────────────────────────

class TestRebootResume:
    def _seal_and_record_instance(self, tmp_path, *, present, ip="10.0.0.9",
                                  trainer_started=True):
        _seal_real_plan(tmp_path)
        launched = {
            "instance_id": "inst_existing", "ip": ip,
            "price_cents": 1432, "provider_start_epoch": 1000.0,
            "deadline_epoch": None, "plan_sha": "x", "gpu_count": 8,
        }
        if trainer_started:
            launched["trainer_started_epoch"] = 1100.0
        m._update_campaign(state="training", launched_instance=launched)

    def test_existing_present_resumes_monitor_no_relaunch(self, tmp_path):
        self._seal_and_record_instance(tmp_path, present=True)
        provider = FakeProvider()
        provider._launched_id = "inst_existing"
        # status returns present+active by default
        relay = FakeRelay()
        remote = FakeRemote(done=True)
        with _revalidation_ok():
            rc = m.phase_run(_run_args(provider=provider, relay=relay,
                                       remote=remote, now_fn=lambda: 2000.0))
        assert provider.launch_calls == 0, "must NOT relaunch on reboot"
        # resumed monitor -> completion -> terminate
        assert provider.terminate_calls == 1

    def test_existing_present_mid_bootstrap_restores_before_monitor(
            self, tmp_path):
        self._seal_and_record_instance(
            tmp_path, present=True, trainer_started=False)
        provider = FakeProvider()
        provider._launched_id = "inst_existing"
        relay = FakeRelay(
            ckpt_step=500, complete_after_restore=True)
        remote = FakeRemote(done=True, step=m.TOTAL_STEPS)
        with _revalidation_ok():
            rc = m.phase_run(_run_args(
                provider=provider, relay=relay, remote=remote,
                now_fn=lambda: 2000.0))
        assert rc == 0
        assert provider.launch_calls == 0
        assert relay.pull_calls and relay.pull_calls[0][0] == 500
        assert any("restored_step500" in call[2]
                   for call in provider.scp_calls)
        assert any("nohup" in command
                   for _, command in provider.ssh_calls)
        campaign = json.loads(Path(m.CAMPAIGN_PATH).read_text())
        launched = campaign["launched_instance"]
        assert launched["trainer_started_epoch"] == 2000.0
        assert campaign["resume_from"].endswith("restored_step500")

    def test_existing_present_adopts_fresh_unrecorded_trainer(
            self, tmp_path):
        self._seal_and_record_instance(
            tmp_path, present=True, trainer_started=False)
        provider = FakeProvider()
        provider._launched_id = "inst_existing"
        relay = FakeRelay()
        remote = FakeRemote(heartbeat_age_secs=0)
        with _revalidation_ok():
            rc = m.phase_run(_run_args(
                provider=provider, relay=relay, remote=remote,
                now_fn=lambda: 1000.0, max_polls=1, test_escape=True))
        assert rc == 0
        assert provider.launch_calls == 0
        assert provider.scp_calls == []
        assert not any("nohup" in command
                       for _, command in provider.ssh_calls)
        campaign = json.loads(Path(m.CAMPAIGN_PATH).read_text())
        assert (campaign["launched_instance"]["trainer_started_epoch"]
                == 1000.0)

    def test_existing_absent_no_arm_fails_closed(self, tmp_path):
        self._seal_and_record_instance(tmp_path, present=True)
        provider = FakeProvider(absent_after_terminate=True)
        provider._present = False  # instance gone
        with _revalidation_ok():
            with pytest.raises(SystemExit, match="no fresh arm"):
                m.phase_run(_run_args(provider=provider, relay=FakeRelay(),
                                      remote=FakeRemote(), now_fn=lambda: 2000.0))
        assert provider.launch_calls == 0
        camp = json.loads(Path(m.CAMPAIGN_PATH).read_text())
        assert camp["state"] == "instance_absent"

    def test_existing_absent_with_arm_clears_for_relaunch(self, tmp_path):
        self._seal_and_record_instance(tmp_path, present=True)
        Path(m.ARM_FILE).touch()  # fresh arm present
        provider = FakeProvider()
        provider._present = False
        with _revalidation_ok():
            with pytest.raises(SystemExit, match="Re-run"):
                m.phase_run(_run_args(provider=provider, relay=FakeRelay(),
                                      remote=FakeRemote(), now_fn=lambda: 2000.0))
        camp = json.loads(Path(m.CAMPAIGN_PATH).read_text())
        assert camp["launched_instance"] is None
        assert camp["state"] == "preflight_done"


# ── Guest shutdown is never termination ──────────────────────────────────────

class TestGuestShutdownNotTermination:
    def test_write_evidence_requires_provider_absence(self, tmp_path):
        provider = FakeProvider(absent_after_terminate=True)
        ev = m._write_termination_evidence(
            provider, "inst_x", reason="completion",
            now_fn=lambda: 1000.0, sleep_fn=lambda *a: None)
        assert ev["confirmed_by"] == "lambda_api_listing_absent"

    def test_unconfirmed_termination_preserves_evidence_and_raises(self, tmp_path):
        provider = FakeProvider(absent_after_terminate=False)  # never absent
        with pytest.raises(SystemExit, match="TERMINATE UNCONFIRMED"):
            m._write_termination_evidence(
                provider, "inst_y", reason="completion",
                now_fn=lambda: 1000.0, sleep_fn=lambda *a: None)
        ev = json.loads(Path(f"{m.ART}/{m.NAME}_termination.json").read_text())
        assert ev["confirmed_by"] == "TERMINATE_UNCONFIRMED"

    def test_confirmed_termination_reconciles_instance_burn_once(self, tmp_path):
        m._update_campaign(
            billed_external_usd=10.0,
            interruptions=[],
            launched_instance={
                "instance_id": "inst_paid",
                "provider_start_epoch": 100.0,
                "price_cents": 3600,
            },
        )
        provider = FakeProvider(absent_after_terminate=True)
        m._write_termination_evidence(
            provider, "inst_paid", reason="stale_relay",
            now_fn=lambda: 200.0, sleep_fn=lambda *a: None)

        campaign = json.loads(Path(m.CAMPAIGN_PATH).read_text())
        assert campaign["billed_external_usd"] == pytest.approx(11.0)
        assert len(campaign["interruptions"]) == 1
        assert campaign["interruptions"][0]["instance_id"] == "inst_paid"

        # Reboot recovery can observe the same absence again; do not double bill.
        m._reconcile_terminated_instance(
            "inst_paid", absence_epoch=300.0, reason="provider_absent_on_reboot")
        campaign = json.loads(Path(m.CAMPAIGN_PATH).read_text())
        assert campaign["billed_external_usd"] == pytest.approx(11.0)
        assert len(campaign["interruptions"]) == 1


# ── Projection + inventory revalidation ──────────────────────────────────────

class TestRunProjection:
    def test_non_overlapping_from_provider_clock(self):
        proj = m.compute_run_projection(
            price_cents_per_hour=360000, provider_start_epoch=1000.0,
            now_epoch=1010.0, billed_external_usd=5.0,
            seconds_to_safe_checkpoint=2.0)
        assert proj["accrued_unbilled_usd"] == pytest.approx(10.0)
        assert proj["committed_interval_usd"] == pytest.approx(2.0)
        assert proj["spent_external_usd"] == 5.0

    def test_now_before_start_raises(self):
        with pytest.raises(ValueError, match="precedes"):
            m.compute_run_projection(
                price_cents_per_hour=1000, provider_start_epoch=1000.0,
                now_epoch=999.0)


class TestInventoryRevalidation:
    def _plan(self):
        return {"instance_type": "gpu_8x_a100_80gb_sxm4",
                "smoke_steps_per_hour": 2000.0, "instance_price_cents": 1432,
                "prior_external_usd": 0.0}

    def test_capacity_gone_raises(self):
        with pytest.raises(SystemExit, match="no capacity"):
            m._revalidate_inventory(FakeProvider(), self._plan(), "wrong-region")

    def test_price_spike_breaks_budget(self):
        with pytest.raises(SystemExit, match="PREFLIGHT BUDGET FAIL"):
            m._revalidate_inventory(FakeProvider(price_cents=500000),
                                    self._plan(), "us-south-1")

    def test_ok_price_passes(self):
        cents = m._revalidate_inventory(FakeProvider(price_cents=1432),
                                        self._plan(), "us-south-1")
        assert cents == 1432

    def test_revalidate_includes_prior_spend(self):
        plan = self._plan()
        plan["prior_external_usd"] = 1899.0  # nearly exhausts the cap
        with pytest.raises(SystemExit, match="PREFLIGHT BUDGET FAIL"):
            m._revalidate_inventory(FakeProvider(price_cents=1432),
                                    plan, "us-south-1")

    def test_revalidate_includes_new_campaign_interruption_spend(self):
        plan = self._plan()
        plan["prior_external_usd"] = 0.0
        m._update_campaign(billed_external_usd=1899.0)
        with pytest.raises(SystemExit, match="PREFLIGHT BUDGET FAIL"):
            m._revalidate_inventory(FakeProvider(price_cents=1432),
                                    plan, "us-south-1")

    def test_revalidate_accepts_bound_conservative_resume_rate(self):
        plan = self._plan()
        plan["plan_sha256"] = "p" * 64
        plan["prior_external_usd"] = 0.0
        m._update_campaign(billed_external_usd=304.1624)
        _write(f"{m.ART}/{m.NAME}_resume_authorization.json", {
            "campaign": m.NAME,
            "parent_run_plan_sha256": plan["plan_sha256"],
            "hard_cap_usd": m.HARD_CAP,
            "cash_stop_usd": m.STOP_THRESH,
            "campaign_spend_basis_usd": 304.1624,
            "observed_rows_per_hour": 144000.0,
            "planning_rows_per_hour": 100000.0,
        })
        assert m._revalidate_inventory(
            FakeProvider(price_cents=1432), plan, "us-south-1") == 1432

    def test_revalidate_rejects_stale_resume_spend_basis(self):
        plan = self._plan()
        plan["plan_sha256"] = "p" * 64
        m._update_campaign(billed_external_usd=305.0)
        _write(f"{m.ART}/{m.NAME}_resume_authorization.json", {
            "campaign": m.NAME,
            "parent_run_plan_sha256": plan["plan_sha256"],
            "hard_cap_usd": m.HARD_CAP,
            "cash_stop_usd": m.STOP_THRESH,
            "campaign_spend_basis_usd": 304.1624,
            "observed_rows_per_hour": 144000.0,
            "planning_rows_per_hour": 100000.0,
        })
        with pytest.raises(SystemExit, match="resume spend basis"):
            m._revalidate_inventory(
                FakeProvider(price_cents=1432), plan, "us-south-1")


class TestCapacityWait:
    class Provider:
        def __init__(self, inventories):
            self.inventories = list(inventories)
            self.calls = 0

        def inventory(self):
            self.calls += 1
            return self.inventories.pop(0)

    def test_waits_read_only_then_invokes_normal_run(self, tmp_path, monkeypatch):
        monkeypatch.setattr(m, "RUN_PLAN_PATH", str(tmp_path / "plan.json"))
        monkeypatch.setattr(m, "ARM_FILE", str(tmp_path / "arm"))
        Path(m.ARM_FILE).write_text("armed")
        Path(m.RUN_PLAN_PATH).write_text(json.dumps({
            "instance_type": "gpu_8x_a100_80gb_sxm4"}))
        provider = self.Provider([
            {"gpu_8x_a100_80gb_sxm4": {"regions": []}},
            {"gpu_8x_a100_80gb_sxm4": {"regions": ["us-east-1"]}},
        ])
        sleeps = []
        monkeypatch.setattr(m, "phase_run", lambda args: 17)
        args = mock.MagicMock(
            _provider=provider, _sleep_fn=lambda n: sleeps.append(n),
            capacity_poll_interval=5, region="us-east-1")
        assert m.phase_wait_run(args) == 17
        assert provider.calls == 2
        assert sleeps == [5]

    def test_removed_paid_arm_aborts_without_inventory_or_run(
            self, tmp_path, monkeypatch):
        monkeypatch.setattr(m, "RUN_PLAN_PATH", str(tmp_path / "plan.json"))
        monkeypatch.setattr(m, "ARM_FILE", str(tmp_path / "missing-arm"))
        Path(m.RUN_PLAN_PATH).write_text(json.dumps({
            "instance_type": "gpu_8x_a100_80gb_sxm4"}))
        provider = self.Provider([])
        monkeypatch.setattr(
            m, "phase_run",
            lambda args: pytest.fail("run must not be invoked"))
        args = mock.MagicMock(
            _provider=provider, _sleep_fn=lambda n: None,
            capacity_poll_interval=5, region="us-east-1")
        assert m.phase_wait_run(args) == 4
        assert provider.calls == 0

    def test_existing_instance_resumes_after_paid_arm_was_consumed(
            self, tmp_path, monkeypatch):
        monkeypatch.setattr(m, "RUN_PLAN_PATH", str(tmp_path / "plan.json"))
        monkeypatch.setattr(m, "CAMPAIGN_PATH", str(tmp_path / "campaign.json"))
        monkeypatch.setattr(m, "ARM_FILE", str(tmp_path / "missing-arm"))
        Path(m.RUN_PLAN_PATH).write_text(json.dumps({
            "instance_type": "gpu_8x_a100_80gb_sxm4"}))
        Path(m.CAMPAIGN_PATH).write_text(json.dumps({
            "launched_instance": {"instance_id": "live-instance"}}))
        provider = self.Provider([])
        run_calls = []
        monkeypatch.setattr(
            m, "phase_run",
            lambda args: run_calls.append(args) or 23)
        args = mock.MagicMock(
            _provider=provider, _sleep_fn=lambda n: None,
            capacity_poll_interval=5, region="us-east-1")

        assert m.phase_wait_run(args) == 23
        assert run_calls == [args]
        assert provider.calls == 0
