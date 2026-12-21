"""Real games must survive the environment they were played in.

The webapp's finished-game rows are training data that cannot be re-created
(task #391): the published app runs on a VM whose filesystem the workspace
never sees and which is wiped on every redeploy, so a local-only jsonl loses
exactly the games worth keeping -- the ones real visitors played. These tests
pin the durable half of that record:

* recording a game mirrors it to object storage as its own object, so two
  writers (deployed VM + workspace) merge instead of clobbering each other;
* ``pull`` merges remote rows the local log is missing, and is idempotent --
  including for rows this workspace itself recorded and mirrored;
* mirroring is best-effort: a broken bucket must never lose the local row or
  raise into a live game.
"""

from __future__ import annotations

import json

import pytest

from chess_trainer import game_records
from chess_trainer import object_store
from chess_trainer import run_status


class _FakeBucket:
    """Minimal in-memory stand-in for the Replit object-storage client."""

    def __init__(self):
        self.blobs: dict[str, str] = {}
        self.fail = False

    def upload_from_text(self, key, text):
        if self.fail:
            raise RuntimeError("bucket down")
        self.blobs[key] = text

    def download_as_text(self, key):
        if self.fail:
            raise RuntimeError("bucket down")
        return self.blobs[key]

    def list(self, prefix=None):
        if self.fail:
            raise RuntimeError("bucket down")
        return [
            type("Obj", (), {"name": k})
            for k in self.blobs
            if prefix is None or k.startswith(prefix)
        ]


@pytest.fixture
def store(tmp_path, monkeypatch):
    """Fake bucket + a per-test runs directory, with mirroring switched on."""
    bucket = _FakeBucket()
    monkeypatch.setenv("GAME_RECORDS_OBJECT_STORAGE", "1")
    monkeypatch.setattr(object_store, "_client", lambda: bucket)
    monkeypatch.setenv("RUN_STATUS_DIR", str(tmp_path / "runs"))
    return bucket


def _row(moves, outcome="win"):
    return {
        "event": "game_finished",
        "source": "webapp",
        "moves": list(moves),
        "plies": len(moves),
        "result": "white",
        "termination": "checkmate",
        "our_color": "white",
        "outcome": outcome,
        "checkpoint": "ckpt-1",
        "session_id": "sess1",
    }


def _local_rows(run="webapp_games"):
    return [
        r for r in run_status.load_bench(run) if r.get("event") == "game_finished"
    ]


def test_record_writes_locally_and_mirrors(store):
    stored = game_records.record("webapp_games", _row(["e2e4", "e7e5"]))
    game_records.mirror("webapp_games", stored)  # deterministic (no thread race)

    assert len(_local_rows()) == 1
    assert len(store.blobs) == 1
    key = next(iter(store.blobs))
    assert key.startswith("game_records/webapp_games/")
    assert json.loads(store.blobs[key])["moves"] == ["e2e4", "e7e5"]


def test_each_game_gets_its_own_object(store):
    """Two writers must not share one mutable log object."""
    for moves in (["e2e4"], ["d2d4"], ["c2c4"]):
        game_records.mirror("webapp_games", run_status.append_bench("webapp_games", _row(moves)))
    assert len(store.blobs) == 3


def test_pull_merges_rows_missing_locally(store):
    """A row mirrored by another environment lands in the local log."""
    remote = dict(_row(["g1f3", "g8f6"]), ts="2026-08-02T10:00:00Z", run="webapp_games")
    store.blobs[game_records._object_key("webapp_games", remote)] = json.dumps(
        remote, sort_keys=True
    )

    summary = game_records.pull("webapp_games")

    assert summary == {"objects": 1, "merged": 1, "unreadable": 0}
    assert [r["moves"] for r in _local_rows()] == [["g1f3", "g8f6"]]


def test_pull_is_idempotent_for_self_recorded_games(store):
    """The workspace that wrote a game must not duplicate it when pulling."""
    stored = game_records.record("webapp_games", _row(["e2e4"]))
    game_records.mirror("webapp_games", stored)

    first = game_records.pull("webapp_games")
    second = game_records.pull("webapp_games")

    assert first["merged"] == 0  # already present locally
    assert second["merged"] == 0
    assert len(_local_rows()) == 1


def test_pull_skips_unparseable_objects(store):
    store.blobs["game_records/webapp_games/20260802-deadbeef.json"] = "{not json"
    summary = game_records.pull("webapp_games")
    assert summary["merged"] == 0 and summary["unreadable"] == 1


def test_mirror_failure_keeps_the_local_row(store):
    """A broken bucket costs the remote copy, never the game."""
    store.fail = True
    stored = game_records.record("webapp_games", _row(["e2e4"]))
    assert game_records.mirror("webapp_games", stored) is False
    assert len(_local_rows()) == 1


def test_pull_raises_when_listing_fails(store):
    """Silently reporting "no new games" would hide a broken merge."""
    store.fail = True
    with pytest.raises(object_store.ObjectStoreReadError):
        game_records.pull("webapp_games")


def test_disabled_switch_keeps_records_local(store, monkeypatch):
    monkeypatch.setenv("GAME_RECORDS_OBJECT_STORAGE", "0")
    game_records.record("webapp_games", _row(["e2e4"]))
    assert len(_local_rows()) == 1
    assert store.blobs == {}
    with pytest.raises(RuntimeError):
        game_records.pull("webapp_games")


def test_fallback_info_distinguishes_unknown_from_clean():
    """Task #501: absent fields mean *unknown* -- old rows must never read as
    fallback-free -- while explicit zeros mean a trusted clean game."""
    assert game_records.fallback_info(_row(["e2e4"])) is None  # pre-#501 row

    clean = dict(
        _row(["e2e4"]), fallback_fired=False, fallback_count=0, fallback_plies=[]
    )
    assert game_records.fallback_info(clean) == {
        "fired": False, "count": 0, "plies": [],
    }

    fired = dict(
        _row(["e2e4"]), fallback_fired=True, fallback_count=2, fallback_plies=[3, 1]
    )
    assert game_records.fallback_info(fired) == {
        "fired": True, "count": 2, "plies": [1, 3],
    }

    # Malformed provenance reads as unknown, not as a guess.
    assert game_records.fallback_info({"fallback_plies": "junk"}) is None
