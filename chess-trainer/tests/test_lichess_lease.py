"""Mutual exclusion for the Lichess bot account (no network, no storage).

Only one bridge may hold the account: a second instance must yield to a live
lease, a stale lease can be taken over, production preempts development, and
the development role refuses to start without the explicit override.
"""

import time

import pytest

from chess_trainer import lichess_bot as lb
from chess_trainer import lichess_lease as ll


@pytest.fixture()
def store(monkeypatch):
    """In-memory stand-in for the Object Storage lease key."""
    mem: dict[str, str] = {}
    monkeypatch.setattr(ll.object_store, "is_enabled", lambda: True)
    monkeypatch.setattr(ll.object_store, "upload_text", lambda k, t: mem.__setitem__(k, t) or True)
    monkeypatch.setattr(ll.object_store, "download_text", lambda k: mem.get(k))
    return mem


def _lease(role, name):
    return ll.BridgeLease(role, instance=name)


# --------------------------------------------------------------------------- #
# Acquire semantics
# --------------------------------------------------------------------------- #
def test_free_lease_acquired(store):
    ok, reason = _lease(ll.ROLE_PRODUCTION, "prod-1").acquire()
    assert ok and "free lease" in reason
    assert store  # lease written


def test_second_instance_yields_to_live_lease(store):
    a = _lease(ll.ROLE_PRODUCTION, "prod-1")
    assert a.acquire()[0]
    ok, reason = _lease(ll.ROLE_PRODUCTION, "prod-2").acquire()
    assert not ok
    assert "LIVE" in reason and "prod-1" in reason
    # And the live holder's lease was not overwritten.
    assert ll.read_lease()["instance"] == "prod-1"


def test_dev_cannot_evict_live_production(store):
    assert _lease(ll.ROLE_PRODUCTION, "prod-1").acquire()[0]
    ok, reason = _lease(ll.ROLE_DEVELOPMENT, "dev-1").acquire()
    assert not ok and "production" in reason
    assert ll.read_lease()["instance"] == "prod-1"


def test_production_preempts_live_dev(store):
    assert _lease(ll.ROLE_DEVELOPMENT, "dev-1").acquire()[0]
    ok, reason = _lease(ll.ROLE_PRODUCTION, "prod-1").acquire()
    assert ok and "PREEMPTED" in reason
    assert ll.read_lease()["instance"] == "prod-1"


def test_stale_lease_taken_over(store, monkeypatch):
    a = _lease(ll.ROLE_PRODUCTION, "prod-1")
    assert a.acquire()[0]
    # Age the lease past the stale window: the holder stopped renewing.
    doc = ll.read_lease()
    doc["renewed_ts"] = time.time() - ll.STALE_SECS - 1
    ll.write_lease(doc)
    ok, reason = _lease(ll.ROLE_DEVELOPMENT, "dev-1").acquire()
    assert ok and "STALE" in reason and "prod-1" in reason
    assert ll.read_lease()["instance"] == "dev-1"


def test_lease_noop_without_object_storage(store, monkeypatch):
    monkeypatch.setattr(ll.object_store, "is_enabled", lambda: False)
    lease = _lease(ll.ROLE_DEVELOPMENT, "dev-1")
    ok, reason = lease.acquire()
    assert ok and "DISABLED" in reason
    assert not lease.enabled


# --------------------------------------------------------------------------- #
# Storage errors are NOT a free lease (fail closed / degrade, never steal)
# --------------------------------------------------------------------------- #
def _break_reads(monkeypatch):
    def _boom(_key):
        raise ll.object_store.ObjectStoreReadError("storage down")
    monkeypatch.setattr(ll.object_store, "download_text", _boom)


def test_dev_fails_closed_on_read_error(store, monkeypatch):
    _break_reads(monkeypatch)
    ok, reason = _lease(ll.ROLE_DEVELOPMENT, "dev-1").acquire()
    assert not ok and "CLOSED" in reason
    assert not store  # nothing written: we never claimed anything


def test_prod_degrades_loudly_on_read_error(store, monkeypatch):
    _break_reads(monkeypatch)
    ok, reason = _lease(ll.ROLE_PRODUCTION, "prod-1").acquire()
    assert ok and "WARNING" in reason and "WITHOUT an enforced lease" in reason


def test_dev_fails_closed_on_write_error(store, monkeypatch):
    monkeypatch.setattr(ll.object_store, "upload_text", lambda k, t: False)
    ok, reason = _lease(ll.ROLE_DEVELOPMENT, "dev-1").acquire()
    assert not ok and "CLOSED" in reason


# --------------------------------------------------------------------------- #
# Renew / loss detection
# --------------------------------------------------------------------------- #
def test_renew_keeps_holding(store):
    a = _lease(ll.ROLE_PRODUCTION, "prod-1")
    assert a.acquire()[0]
    ok, _ = a.renew()
    assert ok
    assert ll.read_lease()["instance"] == "prod-1"


def test_renew_detects_preemption_and_does_not_overwrite(store):
    dev = _lease(ll.ROLE_DEVELOPMENT, "dev-1")
    assert dev.acquire()[0]
    prod = _lease(ll.ROLE_PRODUCTION, "prod-1")
    assert prod.acquire()[0]  # preempts
    ok, reason = dev.renew()
    assert not ok and "prod-1" in reason
    # The loser must NOT have clobbered the new holder's lease.
    assert ll.read_lease()["instance"] == "prod-1"


def test_prod_renew_repreempts_fresh_dev_holder(store):
    prod = _lease(ll.ROLE_PRODUCTION, "prod-1")
    assert prod.acquire()[0]
    # A dev bridge (racing takeover) wrote itself over our lease.
    dev = _lease(ll.ROLE_DEVELOPMENT, "dev-1")
    ll.write_lease(dev._doc())
    ok, _ = prod.renew()
    assert ok  # production always wins: it re-takes rather than yields
    assert ll.read_lease()["instance"] == "prod-1"


def test_renew_failures_degrade_then_yield(store, monkeypatch, capsys):
    a = _lease(ll.ROLE_PRODUCTION, "prod-1")
    assert a.acquire()[0]
    monkeypatch.setattr(ll.object_store, "upload_text", lambda k, t: False)
    ok, reason = a.renew()
    assert ok and "degraded" in reason  # first failure: keep trying
    # Past the stale window our lease is dead for everyone else: yield.
    a._renew_fail_since = time.time() - ll.STALE_SECS - 1
    ok, reason = a.renew()
    assert not ok and "yielding" in reason


def test_renew_read_error_degrades_not_success(store, monkeypatch):
    a = _lease(ll.ROLE_PRODUCTION, "prod-1")
    assert a.acquire()[0]
    _break_reads(monkeypatch)
    ok, reason = a.renew()
    assert ok and "degraded" in reason
    assert a._renew_fail_since is not None
    a._renew_fail_since = time.time() - ll.STALE_SECS - 1
    ok, reason = a.renew()
    assert not ok


def test_renew_success_resets_failure_streak(store, monkeypatch):
    a = _lease(ll.ROLE_PRODUCTION, "prod-1")
    assert a.acquire()[0]
    a._renew_fail_since = time.time() - ll.STALE_SECS + 5
    ok, reason = a.renew()
    assert ok and reason == "renewed"
    assert a._renew_fail_since is None


# --------------------------------------------------------------------------- #
# Role + startup guard (main() refuses without the override)
# --------------------------------------------------------------------------- #
def test_role_defaults(monkeypatch):
    monkeypatch.delenv("LICHESS_BRIDGE_ROLE", raising=False)
    monkeypatch.delenv("REPLIT_DEPLOYMENT", raising=False)
    assert ll.bridge_role() == ll.ROLE_DEVELOPMENT
    monkeypatch.setenv("REPLIT_DEPLOYMENT", "1")
    assert ll.bridge_role() == ll.ROLE_PRODUCTION
    monkeypatch.setenv("LICHESS_BRIDGE_ROLE", "development")
    assert ll.bridge_role() == ll.ROLE_DEVELOPMENT
    monkeypatch.setenv("LICHESS_BRIDGE_ROLE", "nonsense")
    with pytest.raises(SystemExit):
        ll.bridge_role()


def test_dev_role_refuses_to_start_without_override(store, monkeypatch, capsys):
    monkeypatch.setattr(lb, "TOKEN", "tok")
    monkeypatch.setenv("LICHESS_BRIDGE_ROLE", "development")
    monkeypatch.delenv("LICHESS_DEV_OVERRIDE", raising=False)
    monkeypatch.setattr(lb.sys, "argv", ["lichess_bot"])
    called = []
    monkeypatch.setattr(lb, "LichessBot", lambda: called.append(1))
    lb.main()  # must return without constructing the bot
    assert not called
    assert "REFUSING TO START" in capsys.readouterr().out


def test_dev_override_starts_but_still_yields_to_live_prod(store, monkeypatch, capsys):
    monkeypatch.setattr(lb, "TOKEN", "tok")
    monkeypatch.setenv("LICHESS_BRIDGE_ROLE", "development")
    monkeypatch.setenv("LICHESS_DEV_OVERRIDE", "1")
    monkeypatch.setattr(lb.sys, "argv", ["lichess_bot"])
    assert _lease(ll.ROLE_PRODUCTION, "prod-1").acquire()[0]
    called = []
    monkeypatch.setattr(lb, "LichessBot", lambda: called.append(1))
    lb.main()  # override lets it try, but the live prod lease blocks it
    assert not called
    out = capsys.readouterr().out
    assert "NOT CONNECTING" in out and "prod-1" in out
    assert ll.read_lease()["instance"] == "prod-1"


def test_dev_override_acquires_free_lease(store, monkeypatch):
    monkeypatch.setattr(lb, "TOKEN", "tok")
    monkeypatch.setenv("LICHESS_BRIDGE_ROLE", "development")
    monkeypatch.setenv("LICHESS_DEV_OVERRIDE", "1")
    monkeypatch.setattr(lb.sys, "argv", ["lichess_bot"])

    class _Bot:
        def __init__(self):
            self.status = type("S", (), {"update": lambda self2, **kw: None})()

        def run(self):
            raise SystemExit(0)  # stop before any network

    monkeypatch.setattr(lb, "LichessBot", _Bot)
    with pytest.raises(SystemExit):
        lb.main()
    assert ll.read_lease()["role"] == ll.ROLE_DEVELOPMENT


# --------------------------------------------------------------------------- #
# Read side (status surfacing)
# --------------------------------------------------------------------------- #
def test_peek_reports_holder_and_freshness(store):
    assert _lease(ll.ROLE_PRODUCTION, "prod-1").acquire()[0]
    p = ll.peek()
    assert p["instance"] == "prod-1" and p["role"] == "production" and p["fresh"]
    doc = ll.read_lease()
    doc["renewed_ts"] = time.time() - ll.STALE_SECS - 1
    ll.write_lease(doc)
    assert ll.peek()["fresh"] is False


def test_load_summary_flags_lease_held_elsewhere(store, monkeypatch):
    assert _lease(ll.ROLE_PRODUCTION, "prod-1").acquire()[0]
    monkeypatch.setattr(
        lb.run_status,
        "load_run",
        lambda run: {"username": "ourbot", "lease": {"instance": "dev-9"}},
    )
    s = lb.load_summary()
    assert s["lease"]["instance"] == "prod-1"
    assert s["lease_held_elsewhere"] is True
