"""Video-lane grading consults the union of all graded logs (task #504).

Stockfish time is the money in the video phase, and the graded-log union rule
says: consult every lane's mirrored graded log before grading anything. The
video lane predated that rule -- it only pulled its OWN log, so positions the
crawl/merge/prior-video lanes had already paid for were re-bought on every
run. These tests pin:

* FENs present in any other lane's graded log are never re-graded, and their
  frozen verdicts (keep/reject) are reused;
* the union excludes the video lane's own log (that is resume state,
  consulted separately) while the merge keeps excluding its own;
* a mid-grading crash resumes without re-grading what was already appended;
* removing the arm file stops grading at a flush boundary with the mirror
  caught up, and the resume owes nothing.
"""

from __future__ import annotations

import json
import os

import pytest

from chess_trainer import commentary_cot_merge as M
from chess_trainer import commentary_cot_pipeline as cp
from chess_trainer import commentary_cot_video as V
from chess_trainer import dataset_registry
from chess_trainer import harvest_stop
from chess_trainer import object_store


class _FakeBucket:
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
def env(tmp_path, monkeypatch):
    """Fake bucket + tmp registry/paths for both the video and merge lanes."""
    bucket = _FakeBucket()
    monkeypatch.setenv("DATASET_OBJECT_STORAGE", "1")
    monkeypatch.setattr(object_store, "_client", lambda: bucket)
    monkeypatch.setattr(dataset_registry, "_REGISTRY_FILE",
                        str(tmp_path / "datasets.json"))
    monkeypatch.setattr(cp.mp, "Pool", _SerialPool)  # shared mp module
    monkeypatch.setattr(cp, "_worker_init", lambda: None)
    monkeypatch.setattr(cp, "PROCS", 1)
    # video lane paths
    vdir = tmp_path / "video"
    vdir.mkdir()
    monkeypatch.setattr(V, "DIR", str(vdir))
    monkeypatch.setattr(V, "CANDIDATES_PATH", str(vdir / "candidates.jsonl"))
    monkeypatch.setattr(V, "GRADED_LOG", str(vdir / "graded.jsonl"))
    monkeypatch.setattr(V, "STATS_PATH", str(vdir / "stats.json"))
    # merge-side dirs the union scan touches
    monkeypatch.setattr(M, "ART", str(tmp_path / "art"))
    monkeypatch.setattr(M, "DIR", str(tmp_path / "art" / "merge"))
    monkeypatch.delenv("HARVEST_ARM_FILE", raising=False)
    return bucket


def _write_candidates(fens):
    with open(V.CANDIDATES_PATH, "w") as f:
        for i, fen in enumerate(fens):
            f.write(json.dumps({
                "fen": fen, "move": "e2e4", "ply": i, "comment": f"c{i}",
                "san_line": "1. e4", "video": "vid",
            }) + "\n")


def _push_log(name, rows, tmp_path):
    p = tmp_path / f"seed_{name}"
    with open(p, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    assert dataset_registry.push_log(name, str(p))
    os.remove(p)


def _own_log_fens():
    fens = []
    with open(V.GRADED_LOG) as f:
        for line in f:
            if line.strip():
                fens.append(json.loads(line)["fen"])
    return fens


# ---------------------------------------------------------------------------
# union consult
# ---------------------------------------------------------------------------
def test_other_lanes_grades_are_never_rebought(env, tmp_path, monkeypatch):
    # Another lane (the merge) already paid for three of the candidates:
    # one keeper, one reject, one grading failure.
    _push_log(M.GRADED_NAME, [
        {"fen": "fen-prior-keep", "cp_loss": 3},
        {"fen": "fen-prior-rej", "cp_loss": M.MAX_CP + 50},
        {"fen": "fen-prior-null", "cp_loss": None},
    ], tmp_path)
    # The video lane's own mirror holds one resume row.
    _push_log(V.GRADED_NAME, [{"fen": "fen-own", "cp_loss": 2}], tmp_path)
    _write_candidates(["fen-own", "fen-prior-keep", "fen-prior-rej",
                       "fen-prior-null", "fen-new-1", "fen-new-2"])

    graded_calls: list[str] = []

    def _grade(row):
        graded_calls.append(row["fen"])
        return row, 1

    monkeypatch.setattr(cp, "_grade_one", _grade)
    kept = V.grade_candidates()

    assert sorted(graded_calls) == ["fen-new-1", "fen-new-2"], \
        "only never-graded FENs may reach Stockfish"
    assert sorted(r["fen"] for r in kept) == [
        "fen-new-1", "fen-new-2", "fen-own", "fen-prior-keep"]
    # Prior verdicts are reused verbatim (frozen gate).
    by_fen = {r["fen"]: r["cp_loss"] for r in kept}
    assert by_fen["fen-prior-keep"] == 3
    assert by_fen["fen-own"] == 2
    # Other lanes' rows are NOT copied into the video lane's own log.
    assert sorted(_own_log_fens()) == ["fen-new-1", "fen-new-2", "fen-own"]
    stats = json.load(open(V.STATS_PATH))
    assert stats["prior_skipped"] == 3


def test_union_excludes_own_log_but_not_merges(env):
    names = M.prior_graded_log_names(exclude=V.GRADED_NAME)
    assert V.GRADED_NAME not in names
    assert M.GRADED_NAME in names, \
        "the merge's log is a PRIOR lane from the video phase's viewpoint"
    default = M.prior_graded_log_names()
    assert M.GRADED_NAME not in default
    assert V.GRADED_NAME in default


# ---------------------------------------------------------------------------
# mid-chunk crash: retry resumes, never re-grades
# ---------------------------------------------------------------------------
def test_crash_mid_grading_resumes_without_regrading(env, monkeypatch):
    _write_candidates(["fen-a", "fen-b", "fen-c"])

    first_run: list[str] = []

    def _grade_then_die(row):
        if len(first_run) == 1:
            raise RuntimeError("container reaped mid-chunk")
        first_run.append(row["fen"])
        return row, 1

    monkeypatch.setattr(cp, "_grade_one", _grade_then_die)
    with pytest.raises(RuntimeError):
        V.grade_candidates()
    assert len(first_run) == 1
    appended_first = _own_log_fens()
    assert appended_first == first_run, \
        "every grade must be appended before the crash point"

    second_run: list[str] = []

    def _grade(row):
        assert row["fen"] not in appended_first, \
            f"re-graded already-paid FEN {row['fen']!r}"
        second_run.append(row["fen"])
        return row, 1

    monkeypatch.setattr(cp, "_grade_one", _grade)
    kept = V.grade_candidates()
    assert sorted(first_run + second_run) == ["fen-a", "fen-b", "fen-c"]
    fens = _own_log_fens()
    assert sorted(fens) == ["fen-a", "fen-b", "fen-c"]
    assert len(fens) == len(set(fens)), "no duplicate rows after the retry"
    assert len(kept) == 3


# ---------------------------------------------------------------------------
# arm-file abort at a flush boundary, mirror caught up, clean resume
# ---------------------------------------------------------------------------
def test_arm_removal_stops_grading_at_flush_boundary(env, tmp_path, monkeypatch):
    fens = [f"fen-{i:03d}" for i in range(205)]
    _write_candidates(fens)
    arm = tmp_path / "arm"
    arm.write_text("all\n")
    monkeypatch.setenv("HARVEST_ARM_FILE", str(arm))

    n_calls = {"n": 0}

    def _grade(row):
        n_calls["n"] += 1
        if n_calls["n"] == 150:
            arm.unlink()  # user aborts mid-flight
        return row, 1

    monkeypatch.setattr(cp, "_grade_one", _grade)
    with pytest.raises(harvest_stop.HarvestStopped):
        V.grade_candidates()

    # Stopped at the graded%200 flush boundary, not at the kill instant ...
    local = _own_log_fens()
    assert len(local) == 200
    # ... and the mirror was pushed before propagating, so a wiped
    # environment still owes nothing for what was paid.
    key = f"chess-trainer/datasets/logs/{V.GRADED_NAME}"
    assert key in env.blobs
    assert env.blobs[key].count(b"\n") == 200

    # Re-arm: the resume grades exactly the remaining 5 -- never the 200.
    monkeypatch.delenv("HARVEST_ARM_FILE")
    resumed: list[str] = []

    def _grade2(row):
        assert row["fen"] not in local, \
            f"re-graded already-paid FEN {row['fen']!r}"
        resumed.append(row["fen"])
        return row, 1

    monkeypatch.setattr(cp, "_grade_one", _grade2)
    kept = V.grade_candidates()
    assert len(resumed) == 5
    assert len(kept) == 205
    all_fens = _own_log_fens()
    assert len(all_fens) == 205 and len(set(all_fens)) == 205
