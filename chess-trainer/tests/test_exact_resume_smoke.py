"""
test_exact_resume_smoke.py -- unit tests for the on-box exact-resume smoke
harness's pure comparison logic (no torch / GPU required).
"""
from __future__ import annotations

import json
import os
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "gpu_box"))

from exact_resume_smoke import (
    EVIDENCE_FILE,
    FAILURE_MARKER,
    REFERENCE_FILE,
    RESULT_FILE,
    RESUMED_FILE,
    SMOKE_INIT_ID,
    SMOKE_INIT_REVISION,
    _REQUIRED_EVIDENCE_KEYS,
    _batch_for_step,
    _digest_floats,
    _validate_train_args,
    build_evidence,
    compare_runs,
    orchestration_plan,
    run_compare,
    run_evidence,
    validate_evidence,
)


class _Args:
    """Lightweight args holder for _validate_train_args tests."""

    def __init__(self, **kw):
        self.steps = kw.get("steps", 6)
        self.interrupt_at = kw.get("interrupt_at", 3)
        self.resume_from = kw.get("resume_from", "")
        self.out = kw.get("out", "/tmp/x")
        self.seed = kw.get("seed", 0)


# ──────────────────────────────────────────────────────────────────────────────
# _digest_floats
# ──────────────────────────────────────────────────────────────────────────────

def test_digest_floats_deterministic():
    a = _digest_floats([1.0, 2.5, 3.25])
    b = _digest_floats([1.0, 2.5, 3.25])
    assert a == b


def test_digest_floats_sensitive_to_change():
    a = _digest_floats([1.0, 2.0, 3.0])
    b = _digest_floats([1.0, 2.0, 3.0000001])
    assert a != b


def test_digest_floats_order_matters():
    assert _digest_floats([1.0, 2.0]) != _digest_floats([2.0, 1.0])


# ──────────────────────────────────────────────────────────────────────────────
# compare_runs
# ──────────────────────────────────────────────────────────────────────────────

def _ref(losses, pd="pd", od="od", final=6):
    return {"losses": losses, "param_digest": pd, "opt_digest": od,
            "final_step": final}


def test_compare_runs_exact_match():
    ref = _ref({"3": 1.1, "4": 1.0, "5": 0.9, "6": 0.8})
    res = _ref({"4": 1.0, "5": 0.9, "6": 0.8})
    result = compare_runs(ref, res, overlap_start=4)
    assert result["ok"] is True
    assert result["overlap_steps"] == [4, 5, 6]


def test_compare_runs_loss_mismatch():
    ref = _ref({"4": 1.0, "5": 0.9})
    res = _ref({"4": 1.0, "5": 0.91})   # diverged
    result = compare_runs(ref, res, overlap_start=4)
    assert result["ok"] is False
    assert any("LOSS_MISMATCH" in m for m in result["mismatches"])


def test_compare_runs_param_digest_mismatch():
    ref = _ref({"4": 1.0}, pd="AAA")
    res = _ref({"4": 1.0}, pd="BBB")
    result = compare_runs(ref, res, overlap_start=4)
    assert result["ok"] is False
    assert any("DIGEST_MISMATCH" in m and "param" in m
               for m in result["mismatches"])


def test_compare_runs_opt_digest_mismatch():
    ref = _ref({"4": 1.0}, od="AAA")
    res = _ref({"4": 1.0}, od="BBB")
    result = compare_runs(ref, res, overlap_start=4)
    assert result["ok"] is False
    assert any("DIGEST_MISMATCH" in m and "opt" in m
               for m in result["mismatches"])


def test_compare_runs_no_overlap_fails():
    ref = _ref({"1": 1.0, "2": 0.9})
    res = _ref({"5": 0.5})
    result = compare_runs(ref, res, overlap_start=4)
    assert result["ok"] is False
    assert any("NO_OVERLAP" in m for m in result["mismatches"])


def test_compare_runs_missing_digest_fails():
    ref = {"losses": {"4": 1.0}, "final_step": 6}   # no digests
    res = {"losses": {"4": 1.0}, "param_digest": "x", "opt_digest": "y",
           "final_step": 6}
    result = compare_runs(ref, res, overlap_start=4)
    assert result["ok"] is False
    assert any("MISSING_DIGEST" in m for m in result["mismatches"])


def test_compare_runs_final_step_mismatch():
    ref = _ref({"4": 1.0}, final=6)
    res = _ref({"4": 1.0}, final=7)
    result = compare_runs(ref, res, overlap_start=4)
    assert result["ok"] is False
    assert any("FINAL_STEP_MISMATCH" in m for m in result["mismatches"])


def test_compare_runs_never_raises_on_garbage():
    # Missing keys everywhere -- must not raise, just report not-ok
    result = compare_runs({}, {}, overlap_start=0)
    assert result["ok"] is False


# ──────────────────────────────────────────────────────────────────────────────
# run_compare  (file IO + fail-closed markers)
# ──────────────────────────────────────────────────────────────────────────────

def test_run_compare_pass(tmp_path):
    out = str(tmp_path)
    ref = _ref({"4": 1.0, "5": 0.9})
    res = _ref({"4": 1.0, "5": 0.9})
    with open(os.path.join(out, REFERENCE_FILE), "w") as f:
        json.dump(ref, f)
    with open(os.path.join(out, RESUMED_FILE), "w") as f:
        json.dump(res, f)
    rc = run_compare(out, overlap_start=4)
    assert rc == 0
    assert os.path.exists(os.path.join(out, RESULT_FILE))
    assert not os.path.exists(os.path.join(out, FAILURE_MARKER))


def test_run_compare_fail_writes_marker(tmp_path):
    out = str(tmp_path)
    ref = _ref({"4": 1.0}, pd="AAA")
    res = _ref({"4": 1.0}, pd="BBB")
    with open(os.path.join(out, REFERENCE_FILE), "w") as f:
        json.dump(ref, f)
    with open(os.path.join(out, RESUMED_FILE), "w") as f:
        json.dump(res, f)
    rc = run_compare(out, overlap_start=4)
    assert rc == 1
    assert os.path.exists(os.path.join(out, FAILURE_MARKER))


def test_run_compare_missing_artifact_fails_closed(tmp_path):
    out = str(tmp_path)
    # No reference/resumed files at all
    rc = run_compare(out, overlap_start=0)
    assert rc == 1
    assert os.path.exists(os.path.join(out, FAILURE_MARKER))


def test_run_compare_corrupt_json_fails_closed(tmp_path):
    out = str(tmp_path)
    with open(os.path.join(out, REFERENCE_FILE), "w") as f:
        f.write("not json {{{")
    with open(os.path.join(out, RESUMED_FILE), "w") as f:
        json.dump(_ref({"4": 1.0}), f)
    rc = run_compare(out, overlap_start=4)
    assert rc == 1
    assert os.path.exists(os.path.join(out, FAILURE_MARKER))


def test_run_compare_derives_overlap_from_interrupt(tmp_path):
    """When overlap_start<=0, it is derived from reference.interrupt_at + 1."""
    out = str(tmp_path)
    ref = _ref({"4": 1.0, "5": 0.9})
    ref["interrupt_at"] = 3
    res = _ref({"4": 1.0, "5": 0.9})
    with open(os.path.join(out, REFERENCE_FILE), "w") as f:
        json.dump(ref, f)
    with open(os.path.join(out, RESUMED_FILE), "w") as f:
        json.dump(res, f)
    rc = run_compare(out, overlap_start=0)
    assert rc == 0
    result = json.load(open(os.path.join(out, RESULT_FILE)))
    assert result["overlap_steps"] == [4, 5]


# ──────────────────────────────────────────────────────────────────────────────
# _validate_train_args  (argument validation)
# ──────────────────────────────────────────────────────────────────────────────

def test_validate_reference_ok():
    assert _validate_train_args(_Args(steps=6, interrupt_at=3), True) == ""


def test_validate_reference_zero_steps():
    err = _validate_train_args(_Args(steps=0, interrupt_at=1), True)
    assert "steps" in err


def test_validate_reference_no_interrupt():
    err = _validate_train_args(_Args(steps=6, interrupt_at=0), True)
    assert "interrupt-at" in err


def test_validate_reference_interrupt_ge_steps():
    err = _validate_train_args(_Args(steps=5, interrupt_at=5), True)
    assert "interrupt-at" in err and "steps" in err


def test_validate_reference_interrupt_gt_steps():
    err = _validate_train_args(_Args(steps=5, interrupt_at=9), True)
    assert err != ""


def test_validate_resume_ok():
    assert _validate_train_args(
        _Args(steps=6, resume_from="/some/ckpt"), False) == ""


def test_validate_resume_missing_resume_from():
    err = _validate_train_args(_Args(steps=6, resume_from=""), False)
    assert "resume-from" in err


def test_validate_resume_zero_steps():
    err = _validate_train_args(
        _Args(steps=0, resume_from="/ckpt"), False)
    assert "steps" in err


# ──────────────────────────────────────────────────────────────────────────────
# _batch_for_step  (deterministic data cursor)
# ──────────────────────────────────────────────────────────────────────────────

@pytest.fixture
def _xy():
    # Simple integer "features"/labels via lists-of-lists to avoid torch dep.
    class _Seq:
        def __init__(self, n):
            self._n = n
        @property
        def shape(self):
            return (self._n,)
        def __getitem__(self, idx):
            # idx is a list of ints (rank slice) -> return the list itself
            return list(idx)
    return _Seq(64), _Seq(64)


def test_batch_for_step_partitions_global_batch(_xy):
    x, y = _xy
    world, micro = 2, 4
    # rank 0 and rank 1 together must cover the whole global batch, disjointly
    bx0, _ = _batch_for_step(x, y, step=0, micro_batch=micro,
                             world=world, rank=0)
    bx1, _ = _batch_for_step(x, y, step=0, micro_batch=micro,
                             world=world, rank=1)
    combined = sorted(bx0 + bx1)
    assert combined == list(range(world * micro))
    assert set(bx0).isdisjoint(set(bx1))


def test_batch_for_step_advances_with_step(_xy):
    x, y = _xy
    b0, _ = _batch_for_step(x, y, step=0, micro_batch=4, world=2, rank=0)
    b1, _ = _batch_for_step(x, y, step=1, micro_batch=4, world=2, rank=0)
    assert b0 != b1


def test_batch_for_step_wraps_modulo_dataset(_xy):
    x, y = _xy  # 64 rows
    world, micro = 2, 4  # global batch 8 -> 8 steps fill the set, step 8 wraps
    b_wrap, _ = _batch_for_step(x, y, step=8, micro_batch=micro,
                                world=world, rank=0)
    b0, _ = _batch_for_step(x, y, step=0, micro_batch=micro,
                            world=world, rank=0)
    assert b_wrap == b0  # wrapped back to the beginning


def test_batch_for_step_deterministic(_xy):
    x, y = _xy
    a = _batch_for_step(x, y, step=3, micro_batch=4, world=2, rank=1)[0]
    b = _batch_for_step(x, y, step=3, micro_batch=4, world=2, rank=1)[0]
    assert a == b


# ──────────────────────────────────────────────────────────────────────────────
# Evidence bundle semantics
# ──────────────────────────────────────────────────────────────────────────────

def _full_evidence():
    return {
        "reference_instance_id": "i-AAA",
        "resume_instance_id": "i-BBB",
        "termination_confirmed": True,
        "relayed_pointer": "fullweight2m/smoke/ckpt_step3",
        "relayed_manifest_sha256": "d" * 64,
        "runtime_fingerprint": {"torch": "2.4.0"},
        "reference": {"losses": {"4": 1.0}, "param_digest": "p",
                      "opt_digest": "o", "final_step": 6},
        "resumed": {"losses": {"4": 1.0}, "param_digest": "p",
                    "opt_digest": "o", "final_step": 6},
        "compare_result": {"ok": True},
        "spend_usd": 0.42,
        "throughput": "1234 tok/s",
    }


def test_validate_evidence_complete():
    assert validate_evidence(_full_evidence()) == []


def test_validate_evidence_required_keys_cover_task():
    # Ensure the required set includes every task-mandated evidence element.
    for key in ("reference_instance_id", "resume_instance_id",
                "termination_confirmed", "relayed_pointer",
                "relayed_manifest_sha256", "runtime_fingerprint",
                "reference", "resumed", "compare_result",
                "spend_usd", "throughput"):
        assert key in _REQUIRED_EVIDENCE_KEYS


def test_validate_evidence_missing_key():
    ev = _full_evidence()
    del ev["spend_usd"]
    problems = validate_evidence(ev)
    assert any("spend_usd" in p for p in problems)


def test_validate_evidence_empty_value():
    ev = _full_evidence()
    ev["relayed_pointer"] = ""
    problems = validate_evidence(ev)
    assert any("relayed_pointer" in p for p in problems)


def test_validate_evidence_same_instance_rejected():
    ev = _full_evidence()
    ev["resume_instance_id"] = ev["reference_instance_id"]
    problems = validate_evidence(ev)
    assert any("SAME_INSTANCE" in p for p in problems)


def test_validate_evidence_termination_not_confirmed():
    ev = _full_evidence()
    ev["termination_confirmed"] = False
    problems = validate_evidence(ev)
    assert any("TERMINATION_NOT_CONFIRMED" in p for p in problems)


def test_validate_evidence_compare_not_ok():
    ev = _full_evidence()
    ev["compare_result"] = {"ok": False}
    problems = validate_evidence(ev)
    assert any("COMPARE_NOT_OK" in p for p in problems)


def test_validate_evidence_rejects_unstructured_compare_result():
    ev = _full_evidence()
    ev["compare_result"] = "looks okay"
    problems = validate_evidence(ev)
    assert any("COMPARE_NOT_OK" in p for p in problems)


def test_validate_evidence_rejects_unstructured_resume_artifact():
    ev = _full_evidence()
    ev["resumed"] = {"losses": {"4": 1.0}, "param_digest": ""}
    problems = validate_evidence(ev)
    assert any("RESUMED_INVALID" in p for p in problems)


def test_validate_evidence_non_dict():
    assert validate_evidence("not a dict") != []


def test_build_evidence_pulls_from_artifacts(tmp_path):
    out = str(tmp_path)
    ref = {"losses": {"4": 1.0}, "param_digest": "p", "opt_digest": "o",
           "final_step": 6, "runtime_fingerprint": {"torch": "2.4.0"}}
    res = {"losses": {"4": 1.0}, "param_digest": "p", "opt_digest": "o",
           "final_step": 6}
    with open(os.path.join(out, REFERENCE_FILE), "w") as f:
        json.dump(ref, f)
    with open(os.path.join(out, RESUMED_FILE), "w") as f:
        json.dump(res, f)
    with open(os.path.join(out, RESULT_FILE), "w") as f:
        json.dump({"ok": True}, f)
    ev = build_evidence(out, overrides={"reference_instance_id": "i-A"})
    assert ev["reference"] == ref
    assert ev["resumed"] == res
    assert ev["compare_result"] == {"ok": True}
    assert ev["runtime_fingerprint"] == {"torch": "2.4.0"}
    assert ev["reference_instance_id"] == "i-A"


def test_run_evidence_complete_writes_bundle(tmp_path):
    out = str(tmp_path)
    # Seed the on-disk artifacts referenced by the full evidence.
    ev = _full_evidence()
    with open(os.path.join(out, REFERENCE_FILE), "w") as f:
        json.dump(ev["reference"], f)
    with open(os.path.join(out, RESUMED_FILE), "w") as f:
        json.dump(ev["resumed"], f)
    with open(os.path.join(out, RESULT_FILE), "w") as f:
        json.dump(ev["compare_result"], f)
    overrides = {k: ev[k] for k in (
        "reference_instance_id", "resume_instance_id", "termination_confirmed",
        "relayed_pointer", "relayed_manifest_sha256", "runtime_fingerprint",
        "spend_usd", "throughput")}
    rc = run_evidence(out, overrides, strict=True)
    assert rc == 0
    assert os.path.exists(os.path.join(out, EVIDENCE_FILE))
    assert not os.path.exists(os.path.join(out, FAILURE_MARKER))


def test_run_evidence_incomplete_fails_closed(tmp_path):
    out = str(tmp_path)
    rc = run_evidence(out, overrides={"reference_instance_id": "i-A"},
                      strict=True)
    assert rc == 1
    assert os.path.exists(os.path.join(out, FAILURE_MARKER))


def test_run_evidence_no_strict_skips_validation(tmp_path):
    out = str(tmp_path)
    rc = run_evidence(out, overrides={}, strict=False)
    assert rc == 0
    assert os.path.exists(os.path.join(out, EVIDENCE_FILE))
    assert not os.path.exists(os.path.join(out, FAILURE_MARKER))


# ──────────────────────────────────────────────────────────────────────────────
# Orchestration plan
# ──────────────────────────────────────────────────────────────────────────────

def test_orchestration_plan_has_all_stages():
    plan = orchestration_plan("/tmp/out")
    steps = [p["step"] for p in plan]
    assert steps == [1, 2, 3, 4, 5, 6, 7]


def test_orchestration_plan_cross_box():
    plan = orchestration_plan("/tmp/out")
    wheres = {p["where"] for p in plan}
    assert "box_A" in wheres
    assert "box_B" in wheres
    assert "provider" in wheres  # termination stage


def test_orchestration_plan_reference_then_resume():
    plan = orchestration_plan("/tmp/out", steps=6, interrupt_at=3)
    ref = next(p for p in plan if "phase-reference" in p["cmd"])
    res = next(p for p in plan if "phase-resume" in p["cmd"])
    assert ref["step"] < res["step"]
    assert "--interrupt-at 3" in ref["cmd"]
    assert "--steps 6" in ref["cmd"]


def test_orchestration_plan_includes_relay_pull():
    plan = orchestration_plan("/tmp/out", campaign="fullweight2m",
                              arm="smoke", interrupt_at=3)
    pull = next(p for p in plan if "relay.py pull" in p["cmd"])
    assert "--campaign fullweight2m" in pull["cmd"]
    assert "--step 3" in pull["cmd"]


def test_orchestration_plan_ends_with_evidence():
    plan = orchestration_plan("/tmp/out")
    last = plan[-1]
    assert "evidence" in last["cmd"]


def test_orchestration_plan_uses_same_nproc_both_phases():
    plan = orchestration_plan("/tmp/out", nproc=2)
    train_cmds = [p["cmd"] for p in plan
                  if "phase-reference" in p["cmd"] or "phase-resume" in p["cmd"]]
    assert len(train_cmds) == 2
    for c in train_cmds:
        assert "--nproc_per_node=2" in c


# ──────────────────────────────────────────────────────────────────────────────
# Smoke identity constants
# ──────────────────────────────────────────────────────────────────────────────

def test_smoke_init_identity_pinned():
    assert SMOKE_INIT_ID
    assert SMOKE_INIT_REVISION
