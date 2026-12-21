"""The merge must never re-buy a position any lane already graded.

The v9 harvest paid ~25 minutes of Stockfish time to grade 102,381 positions
and kept 429 -- nearly all rejects had already been graded and rejected by an
earlier slice version, but the merge only deduped against *kept* rows, so
every previously-rejected position was re-bought at full price. These tests
pin the fix: ``grade_candidates`` consults the union of every prior graded
log (mirrored under ``log:commentary_cot_graded_*``) before scheduling
anything for Stockfish, reuses recorded cp_loss directly, and reports the
skips split into previously-kept vs previously-rejected.
"""

from __future__ import annotations

import json

import pytest

from chess_trainer import commentary_cot_merge as m
from chess_trainer import dataset_registry
from chess_trainer import object_store
from chess_trainer.commentary_funnel import Funnel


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
    bucket = _FakeBucket()
    monkeypatch.setenv("DATASET_OBJECT_STORAGE", "1")
    monkeypatch.setattr(object_store, "_client", lambda: bucket)
    monkeypatch.setattr(dataset_registry, "_REGISTRY_FILE",
                        str(tmp_path / "datasets.json"))
    monkeypatch.setattr(m.mp, "Pool", _SerialPool)
    monkeypatch.setattr(m, "ART", str(tmp_path))
    monkeypatch.setattr(m, "DIR", str(tmp_path / "harvest"))
    (tmp_path / "harvest").mkdir()
    monkeypatch.setattr(m, "CANDIDATES_PATH", str(tmp_path / "cands.jsonl"))
    monkeypatch.setattr(m, "GRADED_LOG", str(tmp_path / "harvest/graded.jsonl"))
    monkeypatch.setattr(m, "STATS_PATH", str(tmp_path / "harvest/stats.json"))
    return bucket


def _write_candidates(path, fens):
    with open(path, "w") as f:
        for i, fen in enumerate(fens):
            f.write(json.dumps({
                "fen": fen, "moves": [], "move": "e2e4",
                "ply": i, "comment": f"c{i}", "src": "lane",
            }) + "\n")


def _mirror_log(name, tmp_path, records):
    p = tmp_path / f"_seed_{name}"
    with open(p, "w") as f:
        for fen, loss in records:
            f.write(json.dumps({"fen": fen, "cp_loss": loss}) + "\n")
    assert dataset_registry.push_log(name, str(p))
    p.unlink()


def test_prior_logs_skip_regrading_and_split_kept_vs_rejected(
        env, tmp_path, monkeypatch):
    # Union across two different lanes' logs, rejects included.
    _mirror_log("commentary_cot_graded_all.jsonl", tmp_path,
                [("f-kept", 3), ("f-rej", m.MAX_CP + 50)])
    _mirror_log(f"commentary_cot_graded_merge_v{m.VER - 1}.jsonl", tmp_path,
                [("f-null", None)])
    _write_candidates(m.CANDIDATES_PATH, ["f-kept", "f-rej", "f-null", "f-new"])

    graded_calls: list[str] = []

    def _fake_grade(row):
        graded_calls.append(row["fen"])
        return row, 1

    monkeypatch.setattr(m.base, "_grade_one", _fake_grade)
    monkeypatch.setattr(m.base, "_worker_init", lambda: None)

    funnel = Funnel("test")
    kept = m.grade_candidates(funnel)

    # Only the genuinely never-scored position reached Stockfish.
    assert graded_calls == ["f-new"]
    assert sorted(r["fen"] for r in kept) == ["f-kept", "f-new"]
    # Reused cp_loss carried through unchanged.
    assert next(r for r in kept if r["fen"] == "f-kept")["cp_loss"] == 3
    # Funnel split: previously-kept vs previously-rejected (null counts as
    # rejected -- it was unscorable then and stays unscorable now).
    assert funnel.get("prior_graded_kept") == 1
    assert funnel.get("prior_graded_rejected") == 2
    assert funnel.get("kept") == 2


def test_rerun_of_a_finished_merge_grades_zero_and_keeps_row_count(
        env, tmp_path, monkeypatch):
    """The v9 acceptance shape: every candidate already on a prior log."""
    fens = [f"f-{i}" for i in range(30)]
    # ~v9 distribution: a couple survive the gate, the rest are rejects.
    records = [(fen, 2 if i < 2 else m.MAX_CP + 40)
               for i, fen in enumerate(fens)]
    _mirror_log(f"commentary_cot_graded_merge_v{m.VER - 1}.jsonl",
                tmp_path, records)
    _write_candidates(m.CANDIDATES_PATH, fens)

    def _boom(row):
        raise AssertionError(f"re-graded already-graded FEN {row['fen']!r}")

    monkeypatch.setattr(m.base, "_grade_one", _boom)
    monkeypatch.setattr(m.base, "_worker_init", lambda: None)

    kept1 = m.grade_candidates(Funnel("run1"))
    kept2 = m.grade_candidates(Funnel("run2"))
    assert len(kept1) == len(kept2) == 2
    assert [r["fen"] for r in kept1] == [r["fen"] for r in kept2]


def test_own_resume_log_still_wins_over_prior_logs(env, tmp_path, monkeypatch):
    """This merge's own graded log stays authoritative for its positions."""
    _mirror_log("commentary_cot_graded_all.jsonl", tmp_path,
                [("f-x", m.MAX_CP + 99)])
    with open(m.GRADED_LOG, "w") as f:
        f.write(json.dumps({"fen": "f-x", "cp_loss": 1}) + "\n")
    _write_candidates(m.CANDIDATES_PATH, ["f-x"])
    monkeypatch.setattr(m.base, "_grade_one",
                        lambda row: (_ for _ in ()).throw(AssertionError))
    monkeypatch.setattr(m.base, "_worker_init", lambda: None)

    funnel = Funnel("test")
    kept = m.grade_candidates(funnel)
    assert [r["fen"] for r in kept] == ["f-x"]
    assert funnel.get("prior_graded_kept") == 0


def test_v2_studies_local_only_log_is_consulted_and_migrated(
        env, tmp_path, monkeypatch):
    """The v2 studies lane never mirrored its log; a local-only copy must
    still block re-grading its rejects AND get pushed to object storage."""
    name = "commentary_cot_graded_studies.jsonl"
    with open(tmp_path / name, "w") as f:
        f.write(json.dumps({"fen": "f-v2-rej", "cp_loss": m.MAX_CP + 30}) + "\n")
    _write_candidates(m.CANDIDATES_PATH, ["f-v2-rej"])

    def _boom(row):
        raise AssertionError(f"re-graded v2-rejected FEN {row['fen']!r}")

    monkeypatch.setattr(m.base, "_grade_one", _boom)
    monkeypatch.setattr(m.base, "_worker_init", lambda: None)

    funnel = Funnel("test")
    kept = m.grade_candidates(funnel)
    assert kept == []
    assert funnel.get("prior_graded_rejected") == 1
    # Migration: the local-only historical log is now mirrored + registered.
    assert f"chess-trainer/datasets/logs/{name}" in env.blobs
    assert dataset_registry.get_entry(f"log:{name}")["rows"] == 1


def test_v2_lane_now_mirrors_its_graded_log(env, tmp_path, monkeypatch):
    from chess_trainer import commentary_cot_v2 as v2
    fens = ["s-0", "s-1", "s-2"]
    candidates = tmp_path / "cands_studies.jsonl"
    _write_candidates(candidates, fens)
    monkeypatch.setattr(v2, "CANDIDATES_PATH", str(candidates))
    monkeypatch.setattr(v2, "GRADED_LOG", str(tmp_path / "graded_studies.jsonl"))
    monkeypatch.setattr(v2, "GRADED_PUSH_EVERY", 2)
    monkeypatch.setattr(v2.base, "_grade_one", lambda row: (row, 1))
    monkeypatch.setattr(v2.base, "_worker_init", lambda: None)
    monkeypatch.setattr(v2.mp, "Pool", _SerialPool)

    kept = v2.grade_candidates()
    assert len(kept) == 3
    assert v2.GRADED_LOG_NAME == "commentary_cot_graded_studies.jsonl"
    key = "chess-trainer/datasets/logs/commentary_cot_graded_studies.jsonl"
    assert key in env.blobs and env.blobs[key].count(b"\n") == 3


def test_stale_local_log_does_not_hide_longer_remote_mirror(
        env, tmp_path, monkeypatch):
    """Local and mirrored copies of one log are unioned, never picked by
    existence: a stale short local copy must not cause remote-only rejects
    to be re-graded, and disjoint records from both copies must survive."""
    name = "commentary_cot_graded_all.jsonl"
    # Remote mirror: two records, one of them remote-only.
    _mirror_log(name, tmp_path, [("f-shared", 1),
                                 ("f-remote-only", m.MAX_CP + 40)])
    # Stale local copy: the shared record plus one local-only record.
    with open(tmp_path / name, "w") as f:
        f.write(json.dumps({"fen": "f-shared", "cp_loss": 1}) + "\n")
        f.write(json.dumps({"fen": "f-local-only", "cp_loss": 2}) + "\n")
    _write_candidates(m.CANDIDATES_PATH,
                      ["f-shared", "f-remote-only", "f-local-only"])

    def _boom(row):
        raise AssertionError(f"re-graded already-graded FEN {row['fen']!r}")

    monkeypatch.setattr(m.base, "_grade_one", _boom)
    monkeypatch.setattr(m.base, "_worker_init", lambda: None)

    funnel = Funnel("test")
    kept = m.grade_candidates(funnel)
    assert sorted(r["fen"] for r in kept) == ["f-local-only", "f-shared"]
    assert funnel.get("prior_graded_kept") == 2
    assert funnel.get("prior_graded_rejected") == 1


def test_registry_entries_are_discovered_as_log_names(env, tmp_path):
    _mirror_log("commentary_cot_graded_someday_lane.jsonl", tmp_path,
                [("f-a", 0)])
    names = m.prior_graded_log_names()
    assert "commentary_cot_graded_someday_lane.jsonl" in names
    assert m.GRADED_NAME not in names
    union = m.prior_graded()
    assert union == {"f-a": 0}
