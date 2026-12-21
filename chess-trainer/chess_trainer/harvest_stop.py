"""
harvest_stop.py -- cooperative arm-file stop for harvest phases (task #504)
===========================================================================

The fleet's arm-file contract says removing the arm file aborts the run. For
the trainers that is enforced by their launchers between chunks; the
commentary harvest had nothing mid-run, so ``rm`` of the arm silently did
nothing until the next workflow restart. This module is the missing half of
the contract for long-running harvest phases:

* The launcher exports ``HARVEST_ARM_FILE`` (the arm path it was armed by).
* Long loops call :func:`check` at their chunk boundaries (per TWIC issue,
  per crawled study, per video, per grading flush). When the arm file has
  been removed, :class:`HarvestStopped` is raised; callers let it propagate
  after flushing/pushing whatever append-only state they hold.
* ``commentary_harvest_run.main`` also checks at every phase boundary and
  turns the exception into a dedicated exit code the launcher recognises as
  a clean abort (no retry, no crash).

Standalone runs (env var unset) are completely unaffected: every call here
is a no-op then, so ``python -m chess_trainer.commentary_cot_video`` etc.
keep working outside the launcher.
"""

from __future__ import annotations

import os

ARM_ENV = "HARVEST_ARM_FILE"


class HarvestStopped(RuntimeError):
    """Raised at a chunk boundary after the arm file was removed."""

    def __init__(self, where: str):
        super().__init__(
            f"arm file removed -- stopping at chunk boundary: {where}")
        self.where = where


def stop_requested() -> bool:
    """True when the launcher's arm file existed at start but is now gone."""
    path = (os.environ.get(ARM_ENV) or "").strip()
    return bool(path) and not os.path.exists(path)


def check(where: str) -> None:
    """Raise :class:`HarvestStopped` when a stop was requested (else no-op)."""
    if stop_requested():
        print(f"[stop] arm file removed -- stopping at {where}", flush=True)
        raise HarvestStopped(where)
