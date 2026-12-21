"""One shared safe-JSON writer for durable artifacts (task #503).

Python's ``json.dump`` emits bare ``NaN``/``Infinity``, which is not JSON:
``JSON.parse`` (the learn artifact, Node tooling) rejects the whole document
and lenient loaders fall back to empty. The NaN-poisons-JS incident produced
exactly one safe writer — ``pointer_file.write_json_atomic`` — while records,
bench rows and meta sidecars kept using default ``json.dump``. These tests pin
the shared helpers and the writers converted to them:

* ``dumps_safe`` sanitizes non-finite floats to null and would fail loudly
  (``allow_nan=False``) rather than emit invalid JSON;
* bench-log rows and mirrored game records are strict JSON even when a metric
  goes non-finite, and the NaN→null rewrite is digest-neutral so game-record
  dedup keeps working across environments and across the fix itself;
* legacy mirrored objects that already carry bare NaN are sanitized on pull;
* a ratchet: the set of modules still calling bare ``json.dump(`` is frozen.
  New durable-artifact writers must go through the shared helpers (or argue
  their way onto the allowlist in review).
"""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

import pytest

import chess_trainer
from chess_trainer import game_records
from chess_trainer import object_store
from chess_trainer import pointer_file
from chess_trainer import run_status


def _strict(text: str):
    """json.loads that fails the test on any bare NaN/Infinity constant."""
    return json.loads(
        text,
        parse_constant=lambda s: pytest.fail(f"bare {s} reached a durable file"),
    )


# --------------------------------------------------------------------------- #
# dumps_safe / sanitize_json
# --------------------------------------------------------------------------- #
def test_dumps_safe_replaces_nonfinite_with_null():
    text = pointer_file.dumps_safe(
        {"a": float("nan"), "b": [float("inf"), 1.5], "c": "x",
         "d": {"e": float("-inf")}}
    )
    assert _strict(text) == {"a": None, "b": [None, 1.5], "c": "x",
                             "d": {"e": None}}


def test_dumps_safe_passes_kwargs_through():
    text = pointer_file.dumps_safe({"b": 1, "a": (1, 2)}, sort_keys=True)
    assert text == '{"a": [1, 2], "b": 1}'


def test_sanitize_json_returns_the_cleaned_object():
    row = {"x": float("nan"), "y": [1.0, float("inf")]}
    assert pointer_file.sanitize_json(row) == {"x": None, "y": [1.0, None]}
    assert row["x"] != row["x"], "input must not be mutated"


# --------------------------------------------------------------------------- #
# bench log rows (git-tracked, read by the learn artifact's JS)
# --------------------------------------------------------------------------- #
def test_append_bench_writes_strict_json(tmp_path, monkeypatch):
    monkeypatch.setenv("RUN_STATUS_DIR", str(tmp_path / "runs"))
    run_status.append_bench("t503", {"step": 1, "legal_rate": float("nan")})
    path = run_status.bench_log_path("t503")
    line = Path(path).read_text().strip()
    doc = _strict(line)
    assert doc["legal_rate"] is None
    assert doc["step"] == 1


# --------------------------------------------------------------------------- #
# game records: mirror + digest + legacy-NaN pull
# --------------------------------------------------------------------------- #
class _FakeBucket:
    def __init__(self):
        self.blobs: dict[str, str] = {}

    def upload_from_text(self, key, text):
        self.blobs[key] = text

    def download_as_text(self, key):
        return self.blobs[key]

    def list(self, prefix=None):
        return [type("Obj", (), {"name": k}) for k in self.blobs
                if prefix is None or k.startswith(prefix)]


@pytest.fixture
def grstore(tmp_path, monkeypatch):
    bucket = _FakeBucket()
    monkeypatch.setenv("GAME_RECORDS_OBJECT_STORAGE", "1")
    monkeypatch.setattr(object_store, "_client", lambda: bucket)
    monkeypatch.setenv("RUN_STATUS_DIR", str(tmp_path / "runs"))
    return bucket


def test_row_digest_unchanged_for_finite_rows():
    """Digests of NaN-free rows must equal the pre-#503 formula — otherwise
    every already-mirrored object would stop deduplicating against its local
    row and pull would double every game."""
    row = {"result": "1-0", "moves": ["e2e4", "e7e5"], "score": 1.0, "ply": 2}
    legacy = hashlib.sha1(
        json.dumps(row, sort_keys=True, default=str).encode()
    ).hexdigest()
    assert game_records.row_digest(row) == legacy


def test_mirror_writes_strict_json_and_digest_survives_sanitization(grstore):
    row = {"event": "game_finished", "moves": ["e2e4"], "result": "white",
           "score": float("nan")}
    assert game_records.mirror("t503run", dict(row)) is True
    [(key, text)] = list(grstore.blobs.items())
    doc = _strict(text)
    assert doc["score"] is None
    # The NaN row and its mirrored null form are the same identity: a later
    # pull in the recording workspace must recognise the row it already has.
    assert game_records.row_digest(row) == game_records.row_digest(doc)
    assert game_records.row_digest(row)[:8] in key


def test_pull_sanitizes_legacy_bare_nan_objects(grstore, tmp_path):
    """Objects mirrored before the fix can carry bare NaN; pulling them must
    write strict JSON locally and stay idempotent across re-pulls."""
    run = "legacyrun"
    legacy_row = {"event": "game_finished", "moves": ["e2e4"],
                  "score": float("nan")}
    key = (f"{game_records.OBJECT_PREFIX}/{run}/"
           f"{game_records.row_digest(legacy_row)}.json")
    grstore.blobs[key] = json.dumps(legacy_row)  # bare NaN, as written pre-fix
    assert "NaN" in grstore.blobs[key]

    assert game_records.pull(run)["merged"] == 1
    local = Path(run_status.bench_log_path(run)).read_text().strip()
    assert _strict(local)["score"] is None

    assert game_records.pull(run)["merged"] == 0, \
        "digest must match across the NaN→null rewrite (no re-merge)"


# --------------------------------------------------------------------------- #
# ratchet: bare json.dump( is frozen to the legacy allowlist
# --------------------------------------------------------------------------- #
# Modules that still call bare json.dump( as of task #503. Several are
# already safe (tmp+rename with finite content — e.g. run_status's pid file,
# phasespec's allow_nan=False report helper, video's index cache); the rest
# are one-shot campaign drivers whose reports are additionally covered by
# push-time validation. Converting a module? Delete its entry — removals are
# free. Adding one is a review decision: new durable-artifact writers use
# pointer_file.write_json_atomic (whole documents) or dumps_safe (jsonl rows).
_ALLOWED_BARE_JSON_DUMP = {
    "bench_elo_fit.py",
    "blunder_sft_run.py",
    "chess_modeling_pipeline.py",
    "chess_modeling_run.py",
    "commentary_archives.py",
    "commentary_cot_video.py",
    "commentary_funnel.py",
    "commentary_harvest_run.py",
    "commentary_index_ab.py",
    "commentary_supply_report.py",
    "commrep_run.py",
    "consumption_ledger.py",
    "conversion_rl_run.py",
    "cot_ab_run.py",
    "cot_blend.py",
    "cotdose_run.py",
    "cotorder_run.py",
    "egsweep_run.py",
    "elo_ladder.py",
    "elo_lanes.py",
    "ensemble_probe.py",
    "experiments/counters_ab.py",
    "experiments/fw_batch_probe.py",
    "experiments/river_ckpt_eval.py",
    "experiments/river_cot_scale.py",
    "experiments/river_sft_ablation.py",
    "experiments/sft_speed_bench.py",
    "fresh2m_run.py",
    "fw4b_run.py",
    "legal_action_rl_run.py",
    "legal_policy_run.py",
    "legal_policy_train.py",
    "mistake_scale_run.py",
    "mix_deep_run.py",
    "mixed_rl_run.py",
    "mixed_sft_run.py",
    "mix_enriched_run.py",
    "mix_frontier_run.py",
    "mix_selfdistill_run.py",
    "native_eval.py",
    "onpolicy_sft_run.py",
    "opening_diversity.py",
    "opus_cot_probe.py",
    "perception_ab_run.py",
    "phasespec_run.py",
    "prodmix_run.py",
    "quiet_blunder_analysis.py",
    "r1zero_v2.py",
    "rank_ab_run.py",
    "rank_probe.py",
    "rawtext_pipeline.py",
    "rawtext_run.py",
    "regret_corpus.py",
    "river_base_audit.py",
    "river_comm_scale.py",
    "river_io.py",
    "river_native_eval.py",
    "run_status.py",
    "scale10m_run.py",
    "scale30m_run.py",
    "scale5x_confirm.py",
    "scale5x_run.py",
    "scale_run.py",
    "search_ab.py",
    "search_probe.py",
    "sft_train.py",
    "shortlist_campaign.py",
    "shortlist_corpus.py",
    "trade_down_probe.py",
    "train_lane_probe.py",
    "value_data_pipeline.py",
    "wide_bench.py",
}

_BARE_DUMP = re.compile(r"(?<![\w.])json\.dump\(")


def test_bare_json_dump_is_frozen_to_the_legacy_allowlist():
    pkg_dir = Path(chess_trainer.__file__).parent
    offenders = set()
    for py in pkg_dir.rglob("*.py"):
        if _BARE_DUMP.search(py.read_text(errors="replace")):
            offenders.add(py.relative_to(pkg_dir).as_posix())
    new = offenders - _ALLOWED_BARE_JSON_DUMP
    assert not new, (
        f"new bare json.dump( in {sorted(new)}: durable JSON artifacts must "
        f"go through chess_trainer.pointer_file.write_json_atomic (whole "
        f"documents: atomic rename + NaN→null + parse-back) or dumps_safe "
        f"(jsonl rows). If this writer truly is a local scratch file, add "
        f"the module to _ALLOWED_BARE_JSON_DUMP with a justification."
    )


def test_converted_data_plane_modules_stay_off_the_allowlist():
    """The core data plane must never regress onto the allowlist."""
    core = {"dataset_registry.py", "game_records.py", "pointer_file.py",
            "rehearsal.py", "frozen_eval.py", "public_data_pipeline.py",
            "tablebase_pipeline.py", "opening_data_pipeline.py",
            "dense_data_pipeline.py", "commentary_cot_pipeline.py",
            "commentary_cot_v2.py", "commentary_cot_v3.py",
            "commentary_cot_books.py", "commentary_cot_merge.py"}
    assert not (core & _ALLOWED_BARE_JSON_DUMP)
