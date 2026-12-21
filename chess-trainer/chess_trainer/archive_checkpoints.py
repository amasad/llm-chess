"""
archive_checkpoints -- soft-retire registry entries out of the UI and sweeps
============================================================================

The checkpoint registry is append-only, but most entries are closed-lane
experiments or superseded scaling rungs: they clutter the app's pickers and
stay in scope for bench reruns and Elo re-rate campaigns that cost real money.
This CLI sets the ``archived`` flag (see :func:`checkpoints.archive_checkpoints`)
on one or more entries in a single locked, all-or-nothing batch. Nothing is
deleted -- ``get_checkpoint`` by exact id still resolves, so run records, the
walkthrough, and research docs keep working.

Usage:
    PYTHONPATH=chess-trainer python -m chess_trainer.archive_checkpoints \
        <id> [<id> ...] --reason "closed lane: ..."
    PYTHONPATH=chess-trainer python -m chess_trainer.archive_checkpoints \
        --unarchive <id> [<id> ...]

The pinned default and the current explain default are refused.
"""

from __future__ import annotations

import argparse

from chess_trainer import checkpoints


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Archive (or unarchive) checkpoint registry entries."
    )
    parser.add_argument("ids", nargs="+", help="registry checkpoint ids")
    parser.add_argument(
        "--reason", default=None, help="why these entries are being archived"
    )
    parser.add_argument(
        "--unarchive", action="store_true", help="clear the archived flag instead"
    )
    args = parser.parse_args()

    if args.unarchive:
        updated = checkpoints.unarchive_checkpoints(args.ids)
    else:
        updated = checkpoints.archive_checkpoints(args.ids, reason=args.reason)
    print(f"{len(updated)} entr{'y' if len(updated) == 1 else 'ies'} updated.")


if __name__ == "__main__":
    main()
