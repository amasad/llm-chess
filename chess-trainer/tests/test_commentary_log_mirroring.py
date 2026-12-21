"""Commentary grading must survive a wiped environment.

Both commentary pipelines mirror their append-only graded logs to object
storage (pull-on-start when the local copy is missing, push at grading
boundaries) so a task merge doesn't force Stockfish to re-grade everything.
These tests stub the object-store layer with the same fake in-memory bucket
the dataset-registry tests use and pin:

* the ALL-mode resume path of ``commentary_cot_pipeline.grade_candidates``
  pulls the mirrored graded log *before* reading it, so already-graded FENs
  are never re-graded after the local log was wiped;
* the periodic and final ``push_log`` calls fire with the expected log names
  in both the base pipeline and ``commentary_cot_v3`` (graded logs + the v3
  crawl log), so a renamed log or a dropped push can't silently reintroduce
  hours of redundant grading.
"""

from __future__ import annotations

import json

import pytest

from chess_trainer import commentary_cot_pipeline as cp
from chess_trainer import commentary_cot_v3 as v3
from chess_trainer import dataset_registry
from chess_trainer import object_store


class _FakeBucket:
    """A minimal in-memory stand-in for the Replit object-storage client."""

    def __init__(self):
        self.blobs: dict[str, bytes] = {}

    def exists(self, key):
        return key in self.blobs

    def upload_from_filename(self, key, src):
        with open(src, "rb") as f:
            self.blobs[key] = f.read()

    def download_to_filename(self, key, dst):
        with open(dst, "wb") as f:
            f.write(self.blobs[key])


class _SerialPool:
    """In-process replacement for mp.Pool (no fork, no Stockfish workers)."""

    def __init__(self, procs, initializer=None, initargs=()):
        pass

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def imap(self, fn, iterable, chunksize=1):
        return (fn(x) for x in iterable)

    def terminate(self):
        pass


@pytest.fixture
def store(tmp_path, monkeypatch):
    """Fake bucket + tmp registry, and mp.Pool swapped for a serial stub."""
    bucket = _FakeBucket()
    monkeypatch.setenv("DATASET_OBJECT_STORAGE", "1")
    monkeypatch.setattr(object_store, "_client", lambda: bucket)
    monkeypatch.setattr(dataset_registry, "_REGISTRY_FILE",
                        str(tmp_path / "datasets.json"))
    monkeypatch.setattr(cp.mp, "Pool", _SerialPool)  # shared mp module (v3 too)
    return bucket


def _write_candidates(path, fens):
    with open(path, "w") as f:
        for i, fen in enumerate(fens):
            f.write(json.dumps({
                "fen": fen, "moves": [], "move": "e2e4",
                "ply": i, "comment": f"comment {i}",
            }) + "\n")


def _record_pushes(monkeypatch, module):
    """Wrap dataset_registry.push_log as seen by *module*, recording names."""
    calls: list[str] = []
    real = dataset_registry.push_log

    def _rec(name, path):
        calls.append(name)
        return real(name, path)

    monkeypatch.setattr(module.dataset_registry, "push_log", _rec)
    return calls


# --------------------------------------------------------------------------- #
# Base pipeline: ALL-mode resume after a wiped local environment
# --------------------------------------------------------------------------- #
def test_all_mode_resume_pulls_graded_log_and_skips_regrading(
        store, tmp_path, monkeypatch):
    fens = [f"fen-{i}" for i in range(4)]
    candidates = tmp_path / "candidates.jsonl"
    _write_candidates(candidates, fens)
    graded_log = tmp_path / "graded.jsonl"

    monkeypatch.setattr(cp, "ALL_MODE", True)
    monkeypatch.setattr(cp, "TARGET", 0)
    monkeypatch.setattr(cp, "CANDIDATES_PATH", str(candidates))
    monkeypatch.setattr(cp, "GRADED_LOG", str(graded_log))

    # A previous environment graded everything and mirrored the log ...
    with open(graded_log, "w") as f:
        for i, fen in enumerate(fens):
            # fen-3 failed grading (null), fen-2 exceeds MAX_CP -> both dropped
            loss = None if i == 3 else (cp.MAX_CP + 10 if i == 2 else i)
            f.write(json.dumps({"fen": fen, "cp_loss": loss}) + "\n")
    assert dataset_registry.push_log(cp.GRADED_LOG_NAME, str(graded_log))
    # ... then a task merge wiped the gitignored artifacts dir.
    graded_log.unlink()

    def _boom(row):
        raise AssertionError(f"re-graded already-graded FEN {row['fen']!r}")

    monkeypatch.setattr(cp, "_grade_one", _boom)
    monkeypatch.setattr(cp, "_worker_init", lambda: None)

    kept, graded = cp.grade_candidates(len(fens))

    assert graded_log.exists(), "resume must pull the mirrored graded log"
    assert graded == len(fens)
    assert sorted(r["fen"] for r in kept) == ["fen-0", "fen-1"]
    assert all(r["cp_loss"] <= cp.MAX_CP for r in kept)


def test_all_mode_wiped_env_without_mirror_regrades(store, tmp_path, monkeypatch):
    """Sanity companion: with an empty bucket the same wiped env *does* grade
    (proves the previous test's no-regrade assertion is doing real work)."""
    fens = ["fen-a", "fen-b"]
    candidates = tmp_path / "candidates.jsonl"
    _write_candidates(candidates, fens)

    monkeypatch.setattr(cp, "ALL_MODE", True)
    monkeypatch.setattr(cp, "TARGET", 0)
    monkeypatch.setattr(cp, "CANDIDATES_PATH", str(candidates))
    monkeypatch.setattr(cp, "GRADED_LOG", str(tmp_path / "graded.jsonl"))

    graded_calls: list[str] = []

    def _fake_grade(row):
        graded_calls.append(row["fen"])
        return row, 3

    monkeypatch.setattr(cp, "_grade_one", _fake_grade)
    monkeypatch.setattr(cp, "_worker_init", lambda: None)

    kept, graded = cp.grade_candidates(len(fens))
    assert sorted(graded_calls) == sorted(fens)
    assert graded == 2 and len(kept) == 2


# --------------------------------------------------------------------------- #
# push_log fires with the expected log names in both pipelines
# --------------------------------------------------------------------------- #
def test_base_pipeline_pushes_graded_log_periodically_and_finally(
        store, tmp_path, monkeypatch):
    fens = [f"fen-{i}" for i in range(5)]
    candidates = tmp_path / "candidates.jsonl"
    _write_candidates(candidates, fens)

    monkeypatch.setattr(cp, "ALL_MODE", True)
    monkeypatch.setattr(cp, "TARGET", 0)
    monkeypatch.setattr(cp, "CANDIDATES_PATH", str(candidates))
    monkeypatch.setattr(cp, "GRADED_LOG", str(tmp_path / "graded.jsonl"))
    monkeypatch.setattr(cp, "GRADED_PUSH_EVERY", 2)
    monkeypatch.setattr(cp, "_grade_one", lambda row: (row, 1))
    monkeypatch.setattr(cp, "_worker_init", lambda: None)
    pushes = _record_pushes(monkeypatch, cp)

    kept, graded = cp.grade_candidates(len(fens))
    assert graded == 5 and len(kept) == 5

    assert pushes, "grading must mirror the graded log"
    assert set(pushes) == {cp.GRADED_LOG_NAME}
    # periodic pushes at graded=2 and 4, plus the final boundary push
    assert len(pushes) == 3
    assert cp.GRADED_LOG_NAME == "commentary_cot_graded_all.jsonl"
    assert "chess-trainer/datasets/logs/commentary_cot_graded_all.jsonl" in store.blobs
    assert store.blobs[
        "chess-trainer/datasets/logs/commentary_cot_graded_all.jsonl"
    ].count(b"\n") == 5


def test_v3_pipeline_pushes_graded_log_periodically_and_finally(
        store, tmp_path, monkeypatch):
    fens = [f"lichess-fen-{i}" for i in range(5)]
    candidates = tmp_path / "candidates_lichess.jsonl"
    _write_candidates(candidates, fens)

    monkeypatch.setattr(v3, "CANDIDATES_PATH", str(candidates))
    monkeypatch.setattr(v3, "GRADED_LOG", str(tmp_path / "graded_lichess.jsonl"))
    monkeypatch.setattr(v3, "GRADED_PUSH_EVERY", 2)
    monkeypatch.setattr(v3.base, "_grade_one", lambda row: (row, 1))
    monkeypatch.setattr(v3.base, "_worker_init", lambda: None)
    monkeypatch.setattr(v3.base, "PROCS", 1)
    pushes = _record_pushes(monkeypatch, v3)

    kept = v3.grade_candidates()
    assert len(kept) == 5

    assert set(pushes) == {v3.GRADED_LOG_NAME}
    assert len(pushes) == 3
    assert v3.GRADED_LOG_NAME == "commentary_cot_graded_lichess.jsonl"
    assert ("chess-trainer/datasets/logs/commentary_cot_graded_lichess.jsonl"
            in store.blobs)


def test_v3_resume_skips_already_graded_after_wipe(store, tmp_path, monkeypatch):
    """The v3 grading resume path also honors a restored graded log."""
    fens = ["lf-0", "lf-1"]
    candidates = tmp_path / "candidates_lichess.jsonl"
    _write_candidates(candidates, fens)
    graded_log = tmp_path / "graded_lichess.jsonl"
    with open(graded_log, "w") as f:
        for fen in fens:
            f.write(json.dumps({"fen": fen, "cp_loss": 2}) + "\n")
    assert dataset_registry.push_log(v3.GRADED_LOG_NAME, str(graded_log))
    graded_log.unlink()
    # v3's pull happens in main(); replicate that boundary, then grade.
    dataset_registry.pull_log(v3.GRADED_LOG_NAME, str(graded_log))
    assert graded_log.exists()

    monkeypatch.setattr(v3, "CANDIDATES_PATH", str(candidates))
    monkeypatch.setattr(v3, "GRADED_LOG", str(graded_log))

    def _boom(row):
        raise AssertionError(f"re-graded already-graded FEN {row['fen']!r}")

    monkeypatch.setattr(v3.base, "_grade_one", _boom)
    monkeypatch.setattr(v3.base, "_worker_init", lambda: None)

    kept = v3.grade_candidates()
    assert sorted(r["fen"] for r in kept) == sorted(fens)


def test_v3_crawl_fetch_pushes_raw_log(store, tmp_path, monkeypatch):
    """The crawl log mirrors under its shared cross-version name."""
    raw = tmp_path / "exports_raw.jsonl"
    monkeypatch.setattr(v3, "RAW_PATH", str(raw))
    monkeypatch.setattr(v3, "RAW_PUSH_EVERY", 1)
    monkeypatch.setattr(v3, "_n_fetched_this_run", 0)
    monkeypatch.setattr(v3, "_get", lambda url, **kw: "1. e4 e5 *")
    pushes = _record_pushes(monkeypatch, v3)

    with open(raw, "a") as log:
        v3._fetch_into_log("study", "abcd1234", "https://example/x.pgn", log)

    assert pushes == [v3.RAW_LOG_NAME]
    assert v3.RAW_LOG_NAME == "lichess_crawl_exports_raw.jsonl"
    assert ("chess-trainer/datasets/logs/lichess_crawl_exports_raw.jsonl"
            in store.blobs)
