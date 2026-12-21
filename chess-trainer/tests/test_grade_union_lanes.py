"""Grading consults the union of ALL mirrored graded logs, in every lane.

Stockfish time is the money in the commentary lanes, and the graded-log union
rule says: consult every lane's mirrored graded log before grading anything
(each miss re-buys an engine evaluation; rejects are the expensive majority).
The video lane got the rule as code (task #504); the crawl (lichess), studies,
books, and base ALL-mode lanes each still computed their todo against their
OWN log only — the rule was operator discipline. These tests pin it as
construction (task #503):

* lichess crawl (v3): full fake-bucket run — FENs any other lane already paid
  for are never re-graded, frozen verdicts are reused (keep AND reject),
  other lanes' rows are not copied into the lane's own log, and the lane now
  pulls its own mirror before grading (fresh-workspace resume without main());
* studies (v2), books, base ALL-mode: the union is consulted with the lane's
  own log excluded, priors are skipped and their verdicts reused;
* base TARGET mode keeps its legacy semantics untouched: no union consult
  (it predates the graded log, and its unbiased keep-rate sample must stay
  comparable to historical runs).
"""

from __future__ import annotations

import json

import pytest

from chess_trainer import commentary_cot_books as B
from chess_trainer import commentary_cot_merge as M
from chess_trainer import commentary_cot_pipeline as cp
from chess_trainer import commentary_cot_v2 as V2
from chess_trainer import commentary_cot_v3 as V3
from chess_trainer import dataset_registry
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
    """Fake bucket + tmp registry, serial pool, merge dirs under tmp."""
    bucket = _FakeBucket()
    monkeypatch.setenv("DATASET_OBJECT_STORAGE", "1")
    monkeypatch.setattr(object_store, "_client", lambda: bucket)
    monkeypatch.setattr(dataset_registry, "_REGISTRY_FILE",
                        str(tmp_path / "datasets.json"))
    monkeypatch.setattr(cp.mp, "Pool", _SerialPool)  # shared mp module
    monkeypatch.setattr(cp, "_worker_init", lambda: None)
    monkeypatch.setattr(cp, "PROCS", 1)
    monkeypatch.setattr(M, "ART", str(tmp_path / "art"))
    monkeypatch.setattr(M, "DIR", str(tmp_path / "art" / "merge"))
    monkeypatch.delenv("HARVEST_ARM_FILE", raising=False)
    return bucket


def _write_candidates(mod, fens, tmp_path, monkeypatch, name):
    """Point a lane's candidate + graded-log paths at tmp and seed candidates."""
    path = tmp_path / f"cand_{name}.jsonl"
    with open(path, "w") as f:
        for i, fen in enumerate(fens):
            f.write(json.dumps({
                "fen": fen, "move": "e2e4", "ply": i, "comment": f"c{i}",
                "san_line": "1. e4", "source": "t", "video": "vid",
                "study": "s", "book": "b",
            }) + "\n")
    monkeypatch.setattr(mod, "CANDIDATES_PATH", str(path))
    monkeypatch.setattr(mod, "GRADED_LOG", str(tmp_path / f"graded_{name}.jsonl"))


def _push_log(name, rows, tmp_path):
    p = tmp_path / f"seed_{name}"
    with open(p, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    assert dataset_registry.push_log(name, str(p))


def _log_fens(path):
    with open(path) as f:
        return [json.loads(line)["fen"] for line in f if line.strip()]


# ---------------------------------------------------------------------------
# lichess crawl lane (v3): full union behaviour against the fake bucket
# ---------------------------------------------------------------------------
def test_v3_other_lanes_grades_are_never_rebought(env, tmp_path, monkeypatch):
    # Another lane (the merge) already paid for two of the candidates:
    # one keeper, one reject. Verdicts are frozen — reused, not re-bought.
    _push_log(M.GRADED_NAME, [
        {"fen": "fen-prior-keep", "cp_loss": 3},
        {"fen": "fen-prior-rej", "cp_loss": cp.MAX_CP + 50},
    ], tmp_path)
    # The lane's own mirror holds a resume row, and the LOCAL log does not
    # exist: grade_candidates must pull its own mirror first (fresh env that
    # never went through main()'s pull).
    _push_log(V3.GRADED_LOG_NAME, [{"fen": "fen-own", "cp_loss": 2}], tmp_path)
    _write_candidates(V3, ["fen-own", "fen-prior-keep", "fen-prior-rej",
                           "fen-new-1"], tmp_path, monkeypatch, "v3")
    monkeypatch.setattr(V3, "CRAWL_DIR", str(tmp_path))
    monkeypatch.setattr(V3, "STATS_PATH", str(tmp_path / "v3_stats.json"))

    graded_calls: list[str] = []

    def _grade(row):
        graded_calls.append(row["fen"])
        return row, 1

    monkeypatch.setattr(cp, "_grade_one", _grade)
    kept = V3.grade_candidates()

    assert graded_calls == ["fen-new-1"], \
        "only never-graded FENs may reach Stockfish"
    by_fen = {r["fen"]: r["cp_loss"] for r in kept}
    assert sorted(by_fen) == ["fen-new-1", "fen-own", "fen-prior-keep"]
    assert by_fen["fen-prior-keep"] == 3, "prior verdicts reused verbatim"
    assert by_fen["fen-own"] == 2, "own mirror adopted via the new pull"
    # Other lanes' rows are NOT copied into this lane's own log.
    assert sorted(_log_fens(V3.GRADED_LOG)) == ["fen-new-1", "fen-own"]
    stats = json.load(open(V3.STATS_PATH))
    assert stats["prior_skipped"] == 2


def test_v3_own_log_name_is_a_prior_for_other_lanes(env):
    names = M.prior_graded_log_names(exclude=V3.GRADED_LOG_NAME)
    assert V3.GRADED_LOG_NAME not in names
    assert M.GRADED_NAME in names
    assert V2.GRADED_LOG_NAME in M.prior_graded_log_names(
        exclude=B.GRADED_LOG_NAME)


# ---------------------------------------------------------------------------
# studies (v2) and books lanes: union consulted, own log excluded
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("lane", ["studies", "books"])
def test_studies_and_books_consult_the_union(env, tmp_path, monkeypatch, lane):
    mod = {"studies": V2, "books": B}[lane]
    seen: dict = {}

    def _fake_prior(exclude=None):
        seen["exclude"] = exclude
        return {"fen-prior-keep": 3, "fen-prior-rej": cp.MAX_CP + 50}

    monkeypatch.setattr(M, "prior_graded", _fake_prior)
    _write_candidates(mod, ["fen-prior-keep", "fen-prior-rej", "fen-new-1"],
                      tmp_path, monkeypatch, lane)

    graded_calls: list[str] = []

    def _grade(row):
        graded_calls.append(row["fen"])
        return row, 1

    monkeypatch.setattr(cp, "_grade_one", _grade)
    kept = mod.grade_candidates()

    assert graded_calls == ["fen-new-1"]
    assert seen["exclude"] == mod.GRADED_LOG_NAME, \
        "a lane must exclude its OWN log from the prior union"
    by_fen = {r["fen"]: r["cp_loss"] for r in kept}
    assert sorted(by_fen) == ["fen-new-1", "fen-prior-keep"]
    assert by_fen["fen-prior-keep"] == 3
    assert _log_fens(mod.GRADED_LOG) == ["fen-new-1"], \
        "prior rows must not be copied into the lane's own log"


# ---------------------------------------------------------------------------
# base lane: ALL mode consults the union; TARGET mode stays legacy
# ---------------------------------------------------------------------------
def test_base_lane_all_mode_consults_union(env, tmp_path, monkeypatch):
    monkeypatch.setattr(cp, "ALL_MODE", True)
    seen: dict = {}

    def _fake_prior(exclude=None):
        seen["exclude"] = exclude
        return {"fen-prior-keep": 3}

    monkeypatch.setattr(M, "prior_graded", _fake_prior)
    _write_candidates(cp, ["fen-prior-keep", "fen-new-1"],
                      tmp_path, monkeypatch, "all")

    graded_calls: list[str] = []

    def _grade(row):
        graded_calls.append(row["fen"])
        return row, 1

    monkeypatch.setattr(cp, "_grade_one", _grade)
    kept, graded = cp.grade_candidates(n_candidates=2)

    assert graded_calls == ["fen-new-1"]
    assert seen["exclude"] == cp.GRADED_LOG_NAME
    assert {r["fen"] for r in kept} == {"fen-prior-keep", "fen-new-1"}
    assert graded == 2, "covered = own-log resume + prior union + newly graded"


def test_base_lane_target_mode_skips_union(env, tmp_path, monkeypatch):
    """TARGET mode predates the graded log; its unbiased sample semantics
    (and keep-rate comparability with historical runs) stay untouched."""
    monkeypatch.setattr(cp, "ALL_MODE", False)
    monkeypatch.setattr(cp, "TARGET", 1)

    def _boom(exclude=None):
        raise AssertionError("TARGET mode must not consult the union")

    monkeypatch.setattr(M, "prior_graded", _boom)
    _write_candidates(cp, ["fen-a", "fen-b"], tmp_path, monkeypatch, "target")

    def _grade(row):
        return row, 1

    monkeypatch.setattr(cp, "_grade_one", _grade)
    kept, graded = cp.grade_candidates(n_candidates=2)
    assert len(kept) >= 1
