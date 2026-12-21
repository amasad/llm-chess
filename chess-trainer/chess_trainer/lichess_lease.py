"""
lichess_lease -- only ONE bridge may hold the Lichess bot account
=================================================================

The Lichess bot account tolerates exactly one event-stream consumer. When the
deployed VM's bridge and a dev workspace's Lichess Bot workflow run at the
same time with the same token, they steal each other's stream: endless 429
reconnect loops on one side, a silently wedged bridge and a false-looking
"stale/offline" status on the other (observed 2026-08-02).

This module is the mutual-exclusion guard:

* **Role.** Every bridge declares a role via ``LICHESS_BRIDGE_ROLE``
  (``production`` | ``development``). Default: ``production`` on a Replit
  deployment (``REPLIT_DEPLOYMENT`` set), ``development`` otherwise. The
  development role REFUSES to start unless ``LICHESS_DEV_OVERRIDE=1`` -- the
  workspace workflow existing must never silently fight the deployed VM.

* **Lease.** A tiny JSON doc in Object Storage (shared between dev and prod)
  records who holds the account: holder instance id, role, and a heartbeat
  timestamp renewed every ``LICHESS_LEASE_RENEW_SECS`` [30]. A second bridge
  that finds an actively-renewed lease exits instead of connecting.

* **Priority.** Production always wins: a production bridge may take over a
  live *development* lease (the dev side notices on its next renew and
  exits); a development bridge can never evict a live production lease. A
  stale lease (holder stopped renewing for ``LICHESS_LEASE_STALE_SECS``
  [180]) can be taken over by anyone.

* **Degradation.** When Object Storage is unavailable the lease is a no-op
  (single-instance assumption, loudly logged) -- the guard must never take
  the only bridge offline.

The web app surfaces the lease holder via :func:`peek` (through the bot
status endpoint), so "stale/offline" on one side can't be misread when the
*other* instance is the one playing.
"""

from __future__ import annotations

import json
import os
import socket
import sys
import threading
import time
import uuid

from chess_trainer import object_store

LEASE_KEY = "chess-trainer/lichess/bridge-lease.json"

ROLE_PRODUCTION = "production"
ROLE_DEVELOPMENT = "development"

RENEW_SECS = float(os.environ.get("LICHESS_LEASE_RENEW_SECS", "30"))
STALE_SECS = float(os.environ.get("LICHESS_LEASE_STALE_SECS", "180"))


def bridge_role() -> str:
    """The role this process runs as (env override, else deployment-derived)."""
    raw = os.environ.get("LICHESS_BRIDGE_ROLE", "").strip().lower()
    if raw in (ROLE_PRODUCTION, ROLE_DEVELOPMENT):
        return raw
    if raw:
        raise SystemExit(
            f"LICHESS_BRIDGE_ROLE={raw!r} is not valid: use "
            f"'{ROLE_PRODUCTION}' or '{ROLE_DEVELOPMENT}'."
        )
    return ROLE_PRODUCTION if os.environ.get("REPLIT_DEPLOYMENT") else ROLE_DEVELOPMENT


def dev_override() -> bool:
    """True when the operator explicitly allowed a development bridge."""
    return os.environ.get("LICHESS_DEV_OVERRIDE", "0") == "1"


def _now() -> float:
    return time.time()


class LeaseStoreError(Exception):
    """Lease state could not be READ (storage error, not a missing lease).

    Missing and unknown are very different: a missing lease is free to take;
    an unknown one may belong to a live production bridge, so callers must
    fail closed instead of connecting."""


def read_lease() -> dict | None:
    """The current lease doc, ``None`` when no lease exists.

    Raises :class:`LeaseStoreError` when the read FAILED (as opposed to the
    object being absent) -- callers must not treat that as a free lease."""
    try:
        text = object_store.download_text(LEASE_KEY)
    except Exception as exc:
        raise LeaseStoreError(str(exc)) from exc
    if not text:
        return None
    try:
        doc = json.loads(text)
    except json.JSONDecodeError:
        return None  # torn/garbage doc: treat as absent (writes are whole-object)
    return doc if isinstance(doc, dict) else None


def write_lease(doc: dict) -> bool:
    return object_store.upload_text(LEASE_KEY, json.dumps(doc))


def lease_fresh(lease: dict | None, now: float | None = None) -> bool:
    """True when the lease's holder renewed it within the stale window."""
    if not lease:
        return False
    ts = lease.get("renewed_ts")
    if not isinstance(ts, (int, float)):
        return False
    return ((_now() if now is None else now) - float(ts)) < STALE_SECS


def peek() -> dict | None:
    """Read-side summary of who holds the bot account right now.

    Returns ``None`` when leasing is disabled (no Object Storage), no lease
    has ever been written, or the read failed (this is telemetry -- the
    enforcement path in :meth:`BridgeLease.acquire` handles errors strictly);
    otherwise a dict with holder identity plus a computed ``fresh`` flag."""
    if not object_store.is_enabled():
        return None
    try:
        lease = read_lease()
    except LeaseStoreError:
        return None
    if not lease:
        return None
    return {
        "instance": lease.get("instance"),
        "role": lease.get("role"),
        "host": lease.get("host"),
        "renewed_at": lease.get("renewed_at"),
        "fresh": lease_fresh(lease),
        "stale_secs": STALE_SECS,
    }


class BridgeLease:
    """One bridge's claim on the bot account.

    Usage::

        lease = BridgeLease(role)
        ok, reason = lease.acquire()   # False -> log reason and exit
        lease.start_renewal(on_lost=...)  # daemon heartbeat thread
    """

    def __init__(self, role: str, instance: str | None = None) -> None:
        self.role = role
        self.host = socket.gethostname()
        self.instance = instance or f"{role}-{self.host}-{os.getpid()}-{uuid.uuid4().hex[:6]}"
        self.enabled = object_store.is_enabled()
        self._stop = threading.Event()
        self._renew_fail_since: float | None = None  # first failed renew of the current streak

    # -- doc -----------------------------------------------------------------
    def _doc(self) -> dict:
        now = _now()
        return {
            "schema": "lichess-bridge-lease/1",
            "instance": self.instance,
            "role": self.role,
            "host": self.host,
            "pid": os.getpid(),
            "renewed_ts": round(now, 1),
            "renewed_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(now)),
            "renew_secs": RENEW_SECS,
            "stale_secs": STALE_SECS,
        }

    def snapshot(self) -> dict:
        """Status-doc-shaped view of OUR claim (written into the run doc)."""
        return {
            "enabled": self.enabled,
            "instance": self.instance,
            "role": self.role,
            "host": self.host,
        }

    # -- acquire / renew -------------------------------------------------------
    def acquire(self) -> tuple[bool, str]:
        """Try to take the lease. Returns ``(ok, reason)``.

        Priority: a live lease held by someone else blocks us -- UNLESS we
        are production and the holder is development (production always
        wins). A stale lease is taken over by anyone.

        Storage errors are NOT a free lease. On a read or write failure a
        development bridge fails CLOSED (it cannot prove production isn't
        live); a production bridge proceeds in degraded mode with a loud
        warning -- it owns the account by policy, and any dev bridge hitting
        the same error refuses to start, so no fight is possible."""
        if not self.enabled:
            return True, (
                "object storage unavailable -- lease DISABLED, assuming this is "
                "the only bridge (mutual exclusion cannot be enforced)"
            )
        try:
            lease = read_lease()
        except LeaseStoreError as exc:
            return self._storage_problem(f"lease read failed ({exc})")
        if lease and lease.get("instance") != self.instance and lease_fresh(lease):
            holder_role = lease.get("role") or "?"
            holder = lease.get("instance") or "?"
            if self.role == ROLE_PRODUCTION and holder_role == ROLE_DEVELOPMENT:
                if not write_lease(self._doc()):
                    return self._storage_problem("lease write failed")
                return True, (
                    f"PREEMPTED live development lease held by {holder} "
                    "(production always wins)"
                )
            return False, (
                f"bot account is held by a LIVE {holder_role} bridge "
                f"({holder}, renewed {lease.get('renewed_at')}); refusing to "
                "steal its event stream"
            )
        if not write_lease(self._doc()):
            return self._storage_problem("lease write failed")
        if lease and lease.get("instance") != self.instance:
            return True, (
                f"took over STALE lease from {lease.get('instance')} "
                f"(last renewed {lease.get('renewed_at')})"
            )
        return True, "acquired free lease"

    def _storage_problem(self, why: str) -> tuple[bool, str]:
        """Acquire-time storage error policy: dev fails closed, prod degrades."""
        if self.role == ROLE_PRODUCTION:
            return True, (
                f"WARNING: {why} -- proceeding WITHOUT an enforced lease "
                "(production owns the account by policy; development bridges "
                "fail closed on the same error, so no second consumer can start)"
            )
        return False, (
            f"{why} -- lease state UNKNOWN; failing CLOSED (a live production "
            "bridge may hold the account, refusing to risk stealing its stream)"
        )

    def renew(self) -> tuple[bool, str]:
        """One heartbeat. Returns ``(still_holding, reason)``.

        If another instance holds a fresh lease (a stale-takeover raced us,
        or -- for a dev bridge -- production preempted us), we have LOST the
        account and must exit, never overwriting the new holder. Exception:
        production re-preempts a fresh *development* holder (prod always
        wins). A renew that cannot read OR write is degraded, not a success:
        after a full stale window of consecutive failures our lease is
        expired for everyone else and another bridge may legitimately take
        over, so we yield rather than risk two live consumers."""
        if not self.enabled:
            return True, "lease disabled"
        now = _now()
        try:
            lease = read_lease()
        except LeaseStoreError as exc:
            return self._renew_degraded(now, f"lease read failed ({exc})")
        if lease and lease.get("instance") != self.instance and lease_fresh(lease, now):
            if not (self.role == ROLE_PRODUCTION and lease.get("role") == ROLE_DEVELOPMENT):
                return False, (
                    f"lease was taken by {lease.get('instance')} "
                    f"({lease.get('role')}); yielding the bot account"
                )
            # else: production overwrites a dev holder below (always wins).
        if not write_lease(self._doc()):
            return self._renew_degraded(now, "lease write failed")
        self._renew_fail_since = None
        return True, "renewed"

    def _renew_degraded(self, now: float, why: str) -> tuple[bool, str]:
        """Track a failed-renewal streak; yield once our lease has gone stale
        for everyone else (someone may have legitimately taken over and we
        cannot see it)."""
        if self._renew_fail_since is None:
            self._renew_fail_since = now
        down = now - self._renew_fail_since
        if down >= STALE_SECS:
            return False, (
                f"could not renew the lease for {down:.0f}s ({why}); our lease "
                "is stale to everyone else and may have been taken over -- "
                "yielding rather than risk two live bridges"
            )
        print(
            f"[lichess] lease renew DEGRADED ({why}); our lease goes stale in "
            f"{STALE_SECS - down:.0f}s",
            file=sys.stderr,
            flush=True,
        )
        return True, f"degraded: {why}"

    def start_renewal(self, on_lost) -> None:
        """Start the daemon heartbeat thread. ``on_lost(reason)`` is called
        (once) if the lease is lost; it should log loudly and exit."""
        if not self.enabled:
            return

        def _loop() -> None:
            while not self._stop.wait(RENEW_SECS):
                try:
                    ok, reason = self.renew()
                except Exception as exc:  # storage hiccup: keep trying
                    print(f"[lichess] lease renew error: {exc!r}", file=sys.stderr, flush=True)
                    continue
                if not ok:
                    # A stop() racing the renew must win: on_lost typically
                    # calls os._exit(0), which would kill an unrelated host
                    # process (e.g. a test runner) after the lease was
                    # deliberately released.
                    if self._stop.is_set():
                        return
                    on_lost(reason)
                    return

        threading.Thread(target=_loop, daemon=True, name="lease-renew").start()

    def stop(self) -> None:
        self._stop.set()
