"""The one-time Lichess history import must be idempotent and honest.

Task #531: the deployed bridge's early build recorded games only to the VM's
own disk, so hundreds of rated games exist solely on Lichess. The backfill
turns the export into durable game records. These tests pin its contract:

* rows match the bridge's finished-game schema, with serving provenance
  explicitly null (never inferred) and fallback fields absent (unknown);
* re-running adds nothing (game_id skip locally, digest-stable rows for the
  mirror), and games the live bridge already recorded are skipped;
* without object storage the command refuses rather than importing
  local-only rows that would defeat the durability point.
"""

from __future__ import annotations

import json

import pytest

from chess_trainer import game_records, lichess_backfill, object_store, run_status
from tests.test_game_records import _FakeBucket


@pytest.fixture
def store(tmp_path, monkeypatch):
    bucket = _FakeBucket()
    monkeypatch.setenv("GAME_RECORDS_OBJECT_STORAGE", "1")
    monkeypatch.setattr(object_store, "_client", lambda: bucket)
    monkeypatch.setenv("RUN_STATUS_DIR", str(tmp_path / "runs"))
    return bucket


def _export_row(gid="abcd1234", winner="white", status="mate", bot=False):
    return {
        "id": gid,
        "rated": True,
        "variant": "standard",
        "speed": "blitz",
        "status": status,
        "winner": winner,
        "lastMoveAt": 1754130000000,
        "players": {
            "white": {"user": {"name": "ourbot", "title": "BOT"}, "rating": 1230},
            "black": {
                "user": {"name": "opp", **({"title": "BOT"} if bot else {})},
                "rating": 1500,
            },
        },
        "moves": "e4 e5 Nf3",
    }


def _fake_fetch(monkeypatch, rows):
    monkeypatch.setattr(
        lichess_backfill.lichess_audit, "fetch_games", lambda u, max_games: rows
    )


def test_backfill_row_schema_and_null_provenance(store, monkeypatch):
    _fake_fetch(monkeypatch, [_export_row()])
    summary = lichess_backfill.backfill("ourbot")
    assert summary["added"] == 1 and summary["mirror_failed"] == 0

    (row,) = run_status.load_bench("lichess_bot")
    assert row["event"] == "game_finished"
    assert row["source"] == "lichess"
    assert row["backfilled"] is True
    assert row["game_id"] == "abcd1234"
    assert row["moves"] == ["e2e4", "e7e5", "g1f3"]
    assert row["opponent"] == "opp"
    assert row["opponent_rating"] == 1500 and row["our_rating"] == 1230
    assert row["rated"] is True and row["speed"] == "blitz"
    assert row["our_color"] == "white" and row["outcome"] == "win"
    # Provenance rules: explicitly null, never inferred...
    assert row["checkpoint_id"] is None and row["policy"] is None
    # ...and fallback fields absent => unknown, per fallback_info.
    assert game_records.fallback_info(row) is None
    # Deterministic ts = the game's own end time, so digests are stable.
    assert row["ts"] == "2025-08-02T10:20:00Z"
    # Mirrored under the lichess_bot run prefix.
    assert all(k.startswith("game_records/lichess_bot/") for k in store.blobs)


def test_rerun_is_a_noop_and_pull_never_duplicates(store, monkeypatch):
    _fake_fetch(monkeypatch, [_export_row(), _export_row(gid="wxyz9876", winner=None, status="draw")])
    first = lichess_backfill.backfill("ourbot")
    second = lichess_backfill.backfill("ourbot")
    assert first["added"] == 2
    assert second["added"] == 0 and second["skipped_existing"] == 2
    assert len(store.blobs) == 2
    # pull sees its own mirrored rows as already present (digest dedup).
    assert game_records.pull("lichess_bot")["merged"] == 0
    assert len(run_status.load_bench("lichess_bot")) == 2


def test_games_already_recorded_by_the_bridge_are_skipped(store, monkeypatch):
    run_status.append_bench(
        "lichess_bot", {"event": "game_finished", "game_id": "abcd1234"}
    )
    _fake_fetch(monkeypatch, [_export_row()])
    summary = lichess_backfill.backfill("ourbot")
    assert summary["added"] == 0 and summary["skipped_existing"] == 1


def test_opponent_bot_flag_and_unrecordable_rows(store, monkeypatch):
    aborted = dict(_export_row(gid="ab0rt111", status="aborted"), moves="")
    _fake_fetch(monkeypatch, [_export_row(bot=True), aborted])
    summary = lichess_backfill.backfill("ourbot")
    assert summary["added"] == 1 and summary["unrecordable"] == 1
    (row,) = run_status.load_bench("lichess_bot")
    assert row["opponent_is_bot"] is True


def test_refuses_without_object_storage(store, monkeypatch):
    monkeypatch.setenv("GAME_RECORDS_OBJECT_STORAGE", "0")
    _fake_fetch(monkeypatch, [_export_row()])
    with pytest.raises(SystemExit):
        lichess_backfill.backfill("ourbot")
    assert run_status.load_bench("lichess_bot") == []


def test_failed_mirror_is_retried_on_the_next_run(store, monkeypatch):
    """A transient storage failure must never strand a game local-only:
    the next run's verification pass re-uploads whatever is missing."""
    _fake_fetch(monkeypatch, [_export_row()])
    store.fail = True
    first = lichess_backfill.backfill("ourbot")
    assert first["added"] == 1 and first["mirror_failed"] == 1
    assert len(run_status.load_bench("lichess_bot")) == 1 and store.blobs == {}

    store.fail = False
    second = lichess_backfill.backfill("ourbot")
    assert second["added"] == 0 and second["skipped_existing"] == 1
    assert second["mirrored"] == 1 and second["mirror_failed"] == 0
    assert len(store.blobs) == 1
    assert len(run_status.load_bench("lichess_bot")) == 1


def test_verification_pass_heals_bridge_written_rows_too(store, monkeypatch):
    """Rows the live bridge appended but failed to mirror (its upload is
    fire-and-forget) get their durable copy from the next backfill run."""
    bridge_row = run_status.append_bench(
        "lichess_bot",
        {"event": "game_finished", "game_id": "bridge01", "moves": ["e2e4"]},
    )
    _fake_fetch(monkeypatch, [])
    summary = lichess_backfill.backfill("ourbot")
    assert summary["mirrored"] == 1
    key = game_records._object_key("lichess_bot", bridge_row)
    assert key in store.blobs
    # And a second run sees the object present -- no re-upload churn.
    assert lichess_backfill.backfill("ourbot")["mirrored"] == 0


def test_dry_run_writes_nothing(store, monkeypatch):
    _fake_fetch(monkeypatch, [_export_row()])
    summary = lichess_backfill.backfill("ourbot", dry_run=True)
    assert summary["added"] == 1
    assert run_status.load_bench("lichess_bot") == [] and store.blobs == {}
