"""Shared spawn-context worker pools for trainer lanes.

Every trainer ``ProcessPoolExecutor`` must come from here. The platform
default start method on Linux is *fork*, and a forked child inherits the
parent's provider/grpc state (channels, locks, background threads) in a
half-alive form -- the observed failure is a worker wedged inside grpc with
the whole lane frozen behind it. ``spawn`` starts children from a clean
interpreter, so no provider state leaks in.

Consequences for callers (unchanged from the one lane that already used
spawn): worker functions must be top-level (picklable), and they re-import
what they need inside the child. Children inherit environment variables via
exec, so env-driven config still applies.

A lint test (tests/test_provider_guards.py) enforces that trainer code
constructs pools only through :func:`spawn_pool`.
"""

from __future__ import annotations

import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor


def spawn_pool(max_workers: int, **kwargs) -> ProcessPoolExecutor:
    """Return a ``ProcessPoolExecutor`` with an explicit spawn start method.

    Extra kwargs (``initializer``, ``initargs``, ...) pass through unchanged.
    """
    return ProcessPoolExecutor(
        max_workers=max_workers,
        mp_context=mp.get_context("spawn"),
        **kwargs,
    )
