"""
lichess_backfill -- save the bot's full Lichess history as game records
========================================================================

Why (task #531): the Lichess account has hundreds of rated games, but the
durable game records held only a dozen rows. The deployed VM's bridge ran a
pre-provenance build that recorded to its own disk -- wiped on every redeploy
-- and never mirrored to object storage. Until this backfill, Lichess itself
was the only durable store of those games.

This command is a **one-time, idempotent** import: it exports every finished
game for the bot account through the same read-only API path the audit uses
(:mod:`chess_trainer.lichess_audit`), converts each into a finished-game row
matching the bridge's own schema (:meth:`lichess_bot.LichessBot._record_result`),
and writes it the way :func:`chess_trainer.game_records.record` would -- a
local bench append plus an object-storage mirror -- under the ``lichess_bot``
run, so :func:`game_records.pull` dedups it by content digest like any other
row.

What a backfilled row can and cannot claim:

* ``checkpoint_id`` and ``policy`` are **explicitly null** -- the serving
  checkpoint that played a historical game is unknown, and per the project's
  provenance rules it is never inferred. Consumers that split results by
  checkpoint must treat these rows as unattributed.
* Fallback-provenance fields (``fallback_fired``/``count``/``plies``) are
  **absent**, meaning "unknown", never "fallback-free" -- exactly the
  convention :func:`game_records.fallback_info` documents.
* ``backfilled: true`` marks the row's origin so an audit can always separate
  imported history from natively-recorded games.

Idempotence has two layers:

* locally, a game whose ``game_id`` already appears in the ``lichess_bot``
  bench log (from the live bridge or a previous backfill) is skipped;
* remotely, the mirror key is derived from the row's content digest, and the
  row is built deterministically (its ``ts`` is the game's own end time, not
  "now"), so a re-mirror overwrites the identical object.

Durability is *verified*, not assumed: after appending, the command lists the
run's mirrored objects and uploads every locally-recorded finished game whose
object is missing -- so a transient storage failure on one run is healed by
the next run instead of stranding those games local-only forever.

Run::

    PYTHONPATH=chess-trainer python -m chess_trainer.lichess_backfill

``--dry-run`` reports what would be written without touching anything.
"""

from __future__ import annotations

import argparse
import json
import sys

from chess_trainer import game_records, lichess_audit, object_store, run_status

RUN_ID = "lichess_bot"

# Well past the account's game count; the export streams newest-first and we
# want *all* of it. Lichess streams lazily, so a high cap costs nothing when
# the account has fewer games.
DEFAULT_MAX_GAMES = 10_000


def _opponent_is_bot(raw: dict, our_color: str) -> bool:
    """BOT flag straight from the export row (the bridge records it too --
    a restarted Challenger seeds today's bot-vs-bot budget from these)."""
    side = "black" if our_color == "white" else "white"
    user = ((raw.get("players") or {}).get(side) or {}).get("user") or {}
    return str(user.get("title") or "").upper() == "BOT"


def build_row(raw: dict, username: str) -> dict | None:
    """One export row -> one finished-game record row, or ``None`` when the
    game is not recordable (not ours, non-standard, unfinished, no moves).

    The shape matches the bridge's ``_record_result`` row wherever the export
    can honestly fill it; everything the export cannot know is either
    explicitly null (checkpoint/policy -- never inferred) or absent
    (fallback provenance -- absent means unknown).
    """
    parsed = lichess_audit.parse_game(raw, username)
    if parsed is None:
        return None
    return {
        "step": 0,  # backfilled rows carry no running game count
        "event": "game_finished",
        "source": "lichess",
        "backfilled": True,
        "game_id": parsed["game_id"],
        "url": parsed["url"],
        "opponent": parsed["opponent"],
        "opponent_rating": parsed["opponent_rating"],
        "our_rating": parsed["our_rating"],
        "opponent_is_bot": _opponent_is_bot(raw, parsed["our_color"]),
        "rated": parsed["rated"],
        "speed": parsed["speed"],
        "our_color": parsed["our_color"],
        "outcome": parsed["outcome"],
        "lichess_status": parsed["status"],
        "plies": len(parsed["moves"]),
        "moves": parsed["moves"],
        # Unknown serving provenance: explicitly null, never inferred.
        "checkpoint_id": None,
        "policy": None,
        # Deterministic ts (the game's own end time): re-running the backfill
        # rebuilds byte-identical rows, so digest dedup holds across runs.
        "ts": parsed["ts"],
        "run": RUN_ID,
    }


def backfill(
    username: str | None = None,
    max_games: int = DEFAULT_MAX_GAMES,
    dry_run: bool = False,
) -> dict:
    """Export, convert, and record every missing game. Returns a summary."""
    user = lichess_audit.resolve_username(username)
    if not user:
        raise SystemExit(
            "No username: pass --user, set LICHESS_AUDIT_USER, or start the "
            "bridge once so the lichess_bot run-status doc names the account."
        )
    have = {
        str(r.get("game_id"))
        for r in run_status.load_bench(RUN_ID)
        if r.get("event") == "game_finished" and r.get("game_id")
    }
    print(f"[backfill] {len(have)} game(s) already recorded locally", flush=True)
    print(f"[backfill] exporting up to {max_games} games for {user}...", flush=True)
    raws = lichess_audit.fetch_games(user, max_games=max_games)
    print(f"[backfill] export returned {len(raws)} finished game(s)", flush=True)

    mirror_on = game_records.is_enabled()
    if not mirror_on and not dry_run:
        # The whole point is durability; a silent local-only import would
        # defeat it. Say so loudly and fail.
        raise SystemExit(
            "object storage is unavailable (or GAME_RECORDS_OBJECT_STORAGE=0); "
            "refusing to backfill without the durable mirror"
        )

    seen: set[str] = set()
    added = skipped = unrecordable = 0
    for raw in raws:
        row = build_row(raw, user)
        if row is None:
            unrecordable += 1
            continue
        gid = str(row["game_id"])
        if gid in have or gid in seen:
            skipped += 1
            continue
        seen.add(gid)
        added += 1
        if not dry_run:
            # The local append is authoritative; the mirror happens in the
            # verification pass below, which also retries any earlier
            # append-succeeded-but-upload-failed row, so a transient storage
            # failure never strands a game local-only across re-runs.
            run_status.append_bench(RUN_ID, row)

    mirrored = mirror_failed = 0
    failed_ids: list[str] = []
    if not dry_run:
        # Durability pass: every locally-recorded finished game must have its
        # object in storage. Checked against a fresh listing (not "did my
        # upload call return True"), so re-runs re-mirror anything a previous
        # run failed to upload -- backfilled rows and bridge-written rows
        # alike. The mirror key is content-derived, so this never duplicates.
        try:
            remote = set(object_store.list_keys(f"{game_records.OBJECT_PREFIX}/{RUN_ID}/"))
        except object_store.ObjectStoreReadError as exc:
            # Listing down != nothing to do: assume nothing is mirrored and
            # let the uploads speak for themselves -- each failure is counted,
            # never mistaken for durability.
            print(f"[backfill] WARNING: cannot list mirrored objects ({exc}); "
                  "attempting every upload", file=sys.stderr, flush=True)
            remote = set()
        for row in run_status.load_bench(RUN_ID):
            if row.get("event") != "game_finished":
                continue
            if game_records._object_key(RUN_ID, row) in remote:
                continue
            if game_records.mirror(RUN_ID, row):
                mirrored += 1
            else:
                mirror_failed += 1
                if row.get("game_id"):
                    failed_ids.append(str(row["game_id"]))
    summary = {
        "user": user,
        "exported": len(raws),
        "added": added,
        "skipped_existing": skipped,
        "unrecordable": unrecordable,
        "mirrored": mirrored,
        "mirror_failed": mirror_failed,
        "dry_run": dry_run,
    }
    print(f"[backfill] {json.dumps(summary)}", flush=True)
    if mirror_failed:
        print(
            f"[backfill] WARNING: {mirror_failed} row(s) exist locally but "
            f"could not be mirrored (game ids: {', '.join(failed_ids[:20])}"
            f"{', ...' if len(failed_ids) > 20 else ''}). They stay eligible: "
            "re-run this command after fixing object storage and the "
            "verification pass will upload them.",
            file=sys.stderr, flush=True,
        )
    return summary


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description="One-time idempotent import of the bot's full Lichess "
        "history into the durable game records."
    )
    ap.add_argument("--user", default=None, help="Lichess username (default: resolved like the audit)")
    ap.add_argument("--max-games", type=int, default=DEFAULT_MAX_GAMES)
    ap.add_argument("--dry-run", action="store_true", help="report only; write nothing")
    args = ap.parse_args(argv)
    summary = backfill(args.user, max_games=args.max_games, dry_run=args.dry_run)
    return 1 if summary["mirror_failed"] else 0


if __name__ == "__main__":  # pragma: no cover - CLI entry
    raise SystemExit(main())
