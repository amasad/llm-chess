"""Etiquette guarantees of the outgoing-challenge loop (no network).

The Challenger must: never exceed the hourly cap, pace itself after declines
*without* parking (the streak self-expires), stay inside Lichess's own
bot-vs-bot day budget, cancel unanswered pending challenges, honor
per-opponent cooldowns, count our-side 429s, and refuse a challenge clock
that our own acceptance policy would decline.
"""

import json
import time
import types
import urllib.error

import pytest

from chess_trainer import lichess_bot as lb
from chess_trainer import run_status


@pytest.fixture(autouse=True)
def _isolate_run_status(monkeypatch, tmp_path):
    """The challenger seeds today's bot-game budget from the bench log; keep
    tests off the real (live) run-status directory."""
    monkeypatch.setenv("RUN_STATUS_DIR", str(tmp_path / "runs"))


@pytest.fixture(autouse=True)
def _no_live_lichess(monkeypatch):
    """Hard-block the real Lichess API.

    `_tick()` reaches for `/api/bot/online` and can *send a real challenge*
    from the production BOT account if a pacing gate lets it through -- a test
    must never do that. Anything that wants the API has to stub it explicitly.
    """
    def blocked(*a, **kw):
        raise AssertionError(
            "test tried to reach the live Lichess API -- stub _request / "
            "_stream_ndjson (or gate the tick) instead"
        )

    monkeypatch.setattr(lb, "_request", blocked)
    monkeypatch.setattr(lb, "_stream_ndjson", blocked)
    monkeypatch.setattr(lb, "_post_quietly", blocked)


class _StubStatus:
    def update(self, **kw):
        pass


class _StubBot:
    def __init__(self):
        self.username = "ourbot"
        self.games = {}
        self.status = _StubStatus()


def _challenger():
    return lb.Challenger(_StubBot())


def test_parse_clock():
    assert lb._parse_clock("300+3") == (300, 3)
    with pytest.raises(SystemExit):
        lb._parse_clock("nonsense")


def test_challenge_clock_must_pass_own_policy(monkeypatch):
    monkeypatch.setattr(lb, "CHALLENGE_CLOCK", "60+0")
    with pytest.raises(SystemExit):
        lb.Challenger(_StubBot())


def test_hourly_cap_blocks_sends():
    c = _challenger()
    now = time.time()
    c.sent_times = [now - 10 * i for i in range(lb.CHALLENGE_MAX_PER_HOUR)]
    # No pending, idle bot -> the cap alone must block; _tick returns a wait.
    wait = c._tick()
    assert wait > 0
    assert len(c.sent_times) == lb.CHALLENGE_MAX_PER_HOUR  # nothing new sent


def test_decline_backoff_grows_but_stays_gentle():
    c = _challenger()
    now = time.time()
    c.sent_times = [now]
    c.last_sent_ts = now  # pacing is measured from here, not the cap window
    for _ in range(3):
        c.on_declined("abc")
    wait = c._tick()
    # A streak still slows us down...
    assert wait > lb.CHALLENGE_INTERVAL
    # ...but never parks the loop: a few minutes at most, whatever the streak.
    assert wait <= lb.CHALLENGE_DECLINE_BACKOFF_MAX
    for _ in range(20):
        c.on_declined("abc")
    assert c._tick() <= lb.CHALLENGE_DECLINE_BACKOFF_MAX


def test_stale_decline_streak_resets_itself(monkeypatch):
    """A run of auto-decliners must not park the challenger: once a full
    backed-off interval passes with no new decline, the streak is forgotten
    (the 24h per-opponent cooldown is what stops re-pestering)."""
    c = _challenger()
    for _ in range(5):
        c.on_declined("abc")
    assert c.consecutive_declines == 5
    # Pretend the last decline was long ago.
    c.last_decline_ts = time.time() - lb.CHALLENGE_DECLINE_BACKOFF_MAX - 1
    c.sent_times = [time.time() - lb.CHALLENGE_INTERVAL - 1]
    c.last_sent_ts = c.sent_times[0]
    monkeypatch.setattr(c, "_pick_candidates", lambda: [])
    c._tick()
    assert c.consecutive_declines == 0
    assert c.snapshot()["current_backoff_secs"] == lb.CHALLENGE_INTERVAL


def test_pending_challenge_expires_and_is_cancelled(monkeypatch):
    c = _challenger()
    cancelled = []
    monkeypatch.setattr(lb, "_post_quietly", lambda path, form=None: cancelled.append(path) or True)
    # Also stop the tick from proceeding to a real send afterwards.
    monkeypatch.setattr(c, "_pick_candidates", lambda: [])
    c.pending = ("ch123", time.time() - lb.CHALLENGE_PENDING_TIMEOUT - 1)
    c._tick()
    assert c.pending is None
    assert cancelled == ["/api/challenge/ch123/cancel"]


def test_game_start_clears_pending_and_declines():
    c = _challenger()
    c.pending = ("x", time.time())
    c.consecutive_declines = 4
    c.last_decline_ts = time.time()
    c.on_game_start()
    assert c.pending is None
    assert c.consecutive_declines == 0
    assert c.last_decline_ts == 0.0


def test_busy_bot_never_challenges(monkeypatch):
    c = _challenger()
    c.bot.games["g1"] = object()
    monkeypatch.setattr(c, "_pick_candidates", lambda: pytest.fail("picked while busy"))
    assert c._tick() > 0


def test_opponent_cooldown_and_rating_filters(monkeypatch):
    c = _challenger()
    c.opponent_last["recentbot"] = time.time()
    c.decliner_until["saidno"] = time.time() + 1000
    entries = [
        {"username": "recentbot"},
        {"username": "saidno"},
        {"username": "OurBot"},
        {"username": "stockfishzilla", "perfs": {"blitz": {"rating": 3000}}},
        {"username": "freshbot", "perfs": {"blitz": {"rating": 1400}}},
    ]
    monkeypatch.setattr(lb, "_stream_ndjson", lambda path, timeout=30.0: iter(entries))
    assert c._pick_candidates() == ["freshbot"]


def test_burst_skips_unavailable_and_stops_on_send(monkeypatch):
    """Opponent-side failures must not consume the tick: the burst moves on
    to the next candidate and stops at the first real send."""
    c = _challenger()
    tried = []

    def fake_send(opponent):
        tried.append(opponent)
        return None if opponent != "willing" else lb.CHALLENGE_INTERVAL

    monkeypatch.setattr(c, "_pick_candidates", lambda: ["capped1", "capped2", "willing", "never"])
    monkeypatch.setattr(c, "_send", fake_send)
    monkeypatch.setattr(lb.time, "sleep", lambda s: None)
    assert c._tick() == lb.CHALLENGE_INTERVAL
    assert tried == ["capped1", "capped2", "willing"]


def test_decline_sets_long_opponent_cooldown():
    c = _challenger()
    c.pending = ("ch9", time.time())
    c.pending_opponent = "Grumpy"
    c.on_declined("ch9")
    assert c.decliner_until["grumpy"] > time.time() + lb.CHALLENGE_DECLINER_COOLDOWN - 60


# -- Lichess's own bot-vs-bot day budget ------------------------------------ #
def test_bot_games_counted_once_per_game():
    """Both sides' bot games spend the same Lichess budget, and a resumed
    game (gameFull re-delivered after a stream reconnect) counts once."""
    c = _challenger()
    c.note_bot_game("g1")
    c.note_bot_game("g1")
    c.note_bot_game("g2")
    assert c.snapshot()["bot_games_today"] == 2


def test_exhausted_daily_budget_pauses_sends(monkeypatch):
    c = _challenger()
    monkeypatch.setattr(lb, "CHALLENGE_DAILY_BOT_GAMES", 3)
    monkeypatch.setattr(c, "_pick_candidates", lambda: pytest.fail("sent past the daily budget"))
    for i in range(3):
        c.note_bot_game(f"g{i}")
    wait = c._tick()
    assert wait > 0
    snap = c.snapshot()
    assert snap["budget_exhausted"] is True
    assert snap["bot_games_today"] == 3


def test_budget_reserve_stretches_pacing_then_full_speed(monkeypatch):
    monkeypatch.setattr(lb, "CHALLENGE_DAILY_BOT_GAMES", 100)
    monkeypatch.setattr(lb, "CHALLENGE_DAILY_RESERVE", 10)
    c = _challenger()
    now = time.time()
    # Plenty of budget left -> no extra throttling.
    assert c._budget_pace_locked(now, used=50) == lb.CHALLENGE_INTERVAL
    # Inside the reserve -> the leftovers are spread over the rest of the day.
    stretched = c._budget_pace_locked(now, used=95)
    assert stretched >= lb.CHALLENGE_INTERVAL
    assert stretched >= lb._secs_to_utc_reset(now) / 5 - 1


def test_reserve_mode_spacing_outlives_the_hourly_window(monkeypatch):
    """Regression: pacing must not be read off the hourly-cap window.

    In reserve mode the budget spreads the last few slots over the rest of the
    UTC day, so the gap between sends is routinely > 1h. `sent_times` is pruned
    at 3600s, so pacing off that list would silently let a send through after
    an hour and collapse day-spreading back to hourly behaviour."""
    monkeypatch.setattr(lb, "CHALLENGE_DAILY_BOT_GAMES", 100)
    monkeypatch.setattr(lb, "CHALLENGE_DAILY_RESERVE", 10)
    c = _challenger()
    now = time.time()
    for i in range(95):  # deep into the reserve
        c.bot_games_today[f"g{i}"] = now
    pace = c._budget_pace_locked(now, used=95)
    if pace <= 3600.0:  # too close to the UTC reset for a >1h spread today
        pytest.skip("less than ~5h to the UTC reset; spacing can't exceed an hour")

    monkeypatch.setattr(c, "_pick_candidates", lambda: pytest.fail("sent inside the paced gap"))
    c.sent_times = [now - 10.0]
    c.last_sent_ts = now - 10.0
    assert c._tick() > 0  # paced, nothing sent

    # An hour later the cap window has forgotten the send -- pacing must not.
    later = now + 3601.0
    monkeypatch.setattr(lb.time, "time", lambda: later)
    wait = c._tick()
    assert c.sent_times == [], "hourly window should have pruned the old send"
    assert wait > 0, "budget spacing must still hold past the hourly window"


def test_429_cooloff_escalates_and_gates_sends(monkeypatch):
    """Prod evidence (Aug 2026): Lichess throttles on account history, so a
    429 must stop sends for minutes (doubling on repeats), not just 60s."""
    c = _challenger()
    monkeypatch.setattr(c, "_pick_candidates", lambda: pytest.fail("sent during cool-off"))
    c.note_rate_limited("challenge")
    assert c.cooloff_secs == lb.CHALLENGE_429_COOLOFF_BASE
    wait = c._tick()
    assert 0 < wait <= lb.CHALLENGE_429_COOLOFF_BASE
    assert c.snapshot()["cooloff_secs_left"] > 0
    # A repeat inside the window doubles the cool-off...
    c.note_rate_limited("challenge")
    assert c.cooloff_secs == 2 * lb.CHALLENGE_429_COOLOFF_BASE
    # ...but never past the ceiling.
    for _ in range(10):
        c.note_rate_limited("challenge")
    assert c.cooloff_secs == lb.CHALLENGE_429_COOLOFF_MAX
    # A lone 429 long after the window starts back at the base.
    c.last_429_ts = time.time() - lb.CHALLENGE_429_COOLOFF_WINDOW - 1
    c.note_rate_limited("challenge")
    assert c.cooloff_secs == lb.CHALLENGE_429_COOLOFF_BASE


def test_budget_sync_trusts_lichess_side_counts(monkeypatch):
    """A dev-lease instance on the same account spends budget this process
    never sees locally -- the sync folds Lichess's own records in (BOT
    opponents only, merged by game id, never shrinking the local count)."""
    c = _challenger()
    now = time.time()
    c.bot_games_today = {"local1": now, "shared": now}
    rows = [
        {"id": "shared", "createdAt": now * 1000,  # already known: dedupes
         "players": {"white": {"user": {"name": "OurBot", "title": "BOT"}},
                     "black": {"user": {"name": "otherbot", "title": "BOT"}}}},
        {"id": "leased", "createdAt": now * 1000,  # the other instance's game
         "players": {"white": {"user": {"name": "rival", "title": "BOT"}},
                     "black": {"user": {"name": "ourbot", "title": "BOT"}}}},
        {"id": "human", "createdAt": now * 1000,   # humans don't spend budget
         "players": {"white": {"user": {"name": "ourbot", "title": "BOT"}},
                     "black": {"user": {"name": "somehuman"}}}},
    ]
    seen_paths = []
    monkeypatch.setattr(
        lb, "_stream_ndjson",
        lambda path, timeout=45.0: seen_paths.append(path) or iter(rows))
    c._sync_bot_games_from_lichess(now)
    assert set(c.bot_games_today) == {"local1", "shared", "leased"}
    assert c.last_budget_sync == now
    assert "/api/games/user/ourbot?" in seen_paths[0]


def test_budget_sync_429_is_counted_not_fatal(monkeypatch):
    c = _challenger()

    def limited(path, timeout=45.0):
        raise urllib.error.HTTPError(path, 429, "Too Many Requests", None, None)

    monkeypatch.setattr(lb, "_stream_ndjson", limited)
    c._sync_bot_games_from_lichess(time.time())
    assert c.rate_limited == 1
    assert c.cooloff_secs == lb.CHALLENGE_429_COOLOFF_BASE  # escalation applies here too
    assert c.last_budget_sync == 0.0  # failed sync doesn't count as done


def test_daily_budget_survives_restart(tmp_path, monkeypatch):
    """A restarted bridge must not hand itself a fresh 100-game budget: it
    recovers today's bot games from the append-only bench log."""
    today = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    for i in range(4):
        run_status.append_bench(lb.RUN_ID, {
            "step": i, "event": "game_finished", "game_id": f"g{i}",
            "opponent": "somebot", "opponent_is_bot": True, "ts": today,
        })
    # A human game and a bot game from yesterday must not count.
    run_status.append_bench(lb.RUN_ID, {
        "step": 9, "event": "game_finished", "game_id": "human1",
        "opponent": "carlsen", "opponent_is_bot": False, "ts": today,
    })
    run_status.append_bench(lb.RUN_ID, {
        "step": 10, "event": "game_finished", "game_id": "old1",
        "opponent": "somebot", "opponent_is_bot": True,
        "ts": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(time.time() - 86400 * 2)),
    })
    c = _challenger()
    assert c.snapshot()["bot_games_today"] == 4
    # A game already counted from the log is not double-counted live.
    c.note_bot_game("g0")
    assert c.snapshot()["bot_games_today"] == 4


# -- our-side rate limiting -------------------------------------------------- #
def test_429_is_counted_and_surfaced(monkeypatch):
    c = _challenger()
    assert c.snapshot()["rate_limited_429"] == 0
    c.note_rate_limited("event_stream")
    snap = c.snapshot()
    assert snap["rate_limited_429"] == 1
    assert snap["last_429_at"]
    assert snap["recent"][0]["event"] == "rate_limited"


def test_send_429_counts_and_sleeps_a_full_minute(monkeypatch):
    import urllib.error

    c = _challenger()
    slept: list[float] = []
    monkeypatch.setattr(lb.time, "sleep", lambda s: slept.append(s))

    def boom(method, path, form=None, timeout=30.0, stream=False):
        raise urllib.error.HTTPError(path, 429, "Too Many Requests", {}, None)

    monkeypatch.setattr(lb, "_request", boom)
    c._send("somebot")
    assert c.snapshot()["rate_limited_429"] == 1
    assert 60.0 in slept  # Lichess etiquette stop is intact
