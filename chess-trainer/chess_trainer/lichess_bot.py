"""
lichess_bot -- the shipped engine playing real humans on Lichess
================================================================

Why this exists: our ladder Elo is engine-vs-engine and people (reasonably)
dispute it, and the web app never sees enough human games to anchor a rating.
Lichess's Bot API gives us the most credible human-facing number available:
a BOT account that accepts challenges, plays rated games against real people,
and earns a genuine Lichess rating.

Ground rules (the rating is meaningless otherwise):

* **The bot plays exactly the shipped policy.** Moves come from
  ``webapp.server._engine_move`` -- the same always-score argmax (with the
  opening-variance softmax and the same fallback ladder) the web app plays.
  No opening book, no tablebases, no extra search.
* **Restart-resumable.** The bridge is stateless: on startup it re-streams
  every game Lichess says we're still playing (``/api/account/playing``),
  rebuilds each board from the game's own move list, and picks up where it
  left off. Killing and restarting the workflow mid-game is safe.
* **Cold starts fail politely.** The engine's GPU can take minutes to wake.
  If the very first move of a game can't be produced in time we *abort* the
  game (no rating impact); mid-game we resign rather than stall the
  opponent's clock. We never play a non-policy move to dodge a timeout.
* **Etiquette.** One game at a time by default, standard chess only, no
  bullet (move latency can't safely make it), casual + rated both accepted,
  draw offers accepted only when the position is a claimable draw *and* the
  serving guard does not consider us winning (task #386: one game was agreed
  drawn while we were +10 material with a won position). Every offer
  decision is logged and recorded on the game's bench row.

Reporting: the bridge owns the ``lichess_bot`` run-status doc (rating, game
record, live state) and appends one bench row per finished game -- so the
status CLI, the engine API (``/engine/lichess``), and the web app can all
quote "Lichess rating vs humans: N over M games".

One-time setup (see chess-trainer/LICHESS_BOT.md): create the account,
generate a token with the bot scopes, upgrade it to BOT, store the token as
the ``LICHESS_BOT_TOKEN`` secret.

Run: ``PYTHONPATH=chess-trainer python -m chess_trainer.lichess_bot``
(the "Lichess Bot" workflow). ``--check`` verifies the token and exits.
"""

from __future__ import annotations

import json
import os
import random
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request

import chess

from chess_trainer import game_records, lichess_lease, run_status

# --------------------------------------------------------------------------- #
# Config (env-tunable, safe defaults)
# --------------------------------------------------------------------------- #
LICHESS_API = os.environ.get("LICHESS_API", "https://lichess.org")
TOKEN = os.environ.get("LICHESS_BOT_TOKEN", "").strip()

# Challenge acceptance policy. Standard chess only; no bullet: an engine move
# is typically seconds but a cold start can take minutes, so we require a
# real clock. Correspondence/unlimited is always fine.
MIN_INITIAL = int(os.environ.get("LICHESS_MIN_INITIAL", "300"))       # seconds
MIN_INCREMENT = int(os.environ.get("LICHESS_MIN_INCREMENT", "3"))     # seconds
MAX_GAMES = int(os.environ.get("LICHESS_MAX_GAMES", "1"))
ACCEPT_RATED = os.environ.get("LICHESS_ACCEPT_RATED", "1") == "1"
ACCEPT_CASUAL = os.environ.get("LICHESS_ACCEPT_CASUAL", "1") == "1"

# Per-move ceiling (seconds). Also bounded by a fraction of our remaining
# clock. Past the ceiling on our FIRST move we abort (clean, unrated);
# mid-game we resign. 240s covers the observed worst-case engine wake.
MOVE_BUDGET = float(os.environ.get("LICHESS_MOVE_BUDGET", "240"))
# How often to refresh the account rating into the run-status doc.
RATING_PULL_SECS = float(os.environ.get("LICHESS_RATING_PULL_SECS", "900"))

# Outgoing challenges (opt-in). A fresh BOT account gets few incoming
# challenges, so the bridge *sends* its own to online bots -- paced, polite,
# and only when idle. The binding limit is Lichess's own bot-vs-bot budget
# (see CHALLENGE_DAILY_BOT_GAMES), not our self-imposed throttles: field data
# (task #402) showed ~4.6 sends/hour and zero our-side 429s, i.e. we were
# leaving the daily budget mostly unused.
CHALLENGE_OUT = os.environ.get("LICHESS_CHALLENGE_OUT", "0") == "1"
# Minimum seconds between outgoing challenges (idle-time pacing).
CHALLENGE_INTERVAL = float(os.environ.get("LICHESS_CHALLENGE_INTERVAL", "90"))
# Hard hourly cap on challenges *sent*, regardless of interval.
CHALLENGE_MAX_PER_HOUR = int(os.environ.get("LICHESS_CHALLENGE_MAX_PER_HOUR", "12"))
# Clock we challenge with, "initial+increment" seconds (must pass our own
# acceptance policy or the whole exercise is pointless).
CHALLENGE_CLOCK = os.environ.get("LICHESS_CHALLENGE_CLOCK", "300+3")
CHALLENGE_RATED = os.environ.get("LICHESS_CHALLENGE_RATED", "1") == "1"
# Don't re-challenge the same opponent within this many seconds.
CHALLENGE_OPPONENT_COOLDOWN = float(os.environ.get("LICHESS_CHALLENGE_OPPONENT_COOLDOWN", "21600"))
# An opponent who *declined* gets a much longer cooldown (they told us no).
CHALLENGE_DECLINER_COOLDOWN = float(os.environ.get("LICHESS_CHALLENGE_DECLINER_COOLDOWN", "86400"))
# How many candidates to burn through per attempt when opponents turn out to
# be unavailable (their daily cap, HTTP errors). Only an actually-*sent*
# challenge counts against the hourly cap and pacing.
CHALLENGE_TRIES_PER_TICK = int(os.environ.get("LICHESS_CHALLENGE_TRIES_PER_TICK", "5"))
# Skip bots rated above this (they overwhelmingly auto-decline weak/provisional
# opponents, wasting sends). 0 disables the filter.
CHALLENGE_MAX_RATING = int(os.environ.get("LICHESS_CHALLENGE_MAX_RATING", "2400"))
# Cancel an unanswered outgoing challenge after this long.
CHALLENGE_PENDING_TIMEOUT = float(os.environ.get("LICHESS_CHALLENGE_PENDING_TIMEOUT", "120"))
# Global decline backoff: pacing is multiplied by this per consecutive
# decline, capped below. Softer than the original 2x-up-to-30-minutes (which
# parked the loop), but deliberately NOT negligible: prod 429s (Aug 2026)
# showed Lichess's limiter judges *account history* -- a decline streak feeds
# it even when our instantaneous send rate is tiny. The per-opponent 24h
# decliner cooldown stops re-pestering; this streak backoff is what keeps the
# account's decline history from going chronic.
CHALLENGE_DECLINE_BACKOFF_FACTOR = float(
    os.environ.get("LICHESS_CHALLENGE_DECLINE_BACKOFF_FACTOR", "2.0"))
CHALLENGE_DECLINE_BACKOFF_MAX = float(
    os.environ.get("LICHESS_CHALLENGE_DECLINE_BACKOFF_MAX", "900"))
# A decline streak is forgotten once this many seconds pass with no new
# decline. 0 = auto: one full interval at the streak's own (backed-off) pace,
# so a burst of auto-decliners costs exactly one longer gap.
CHALLENGE_DECLINE_STREAK_TTL = float(
    os.environ.get("LICHESS_CHALLENGE_DECLINE_STREAK_TTL", "0"))
# Lichess caps bot-vs-bot games per account (`bot.vsBot.day`, 100/day). Sends
# beyond it are guaranteed rejections, so the loop counts today's bot games
# and eases off as the budget runs out. 0 disables the awareness.
CHALLENGE_DAILY_BOT_GAMES = int(os.environ.get("LICHESS_CHALLENGE_DAILY_BOT_GAMES", "100"))
# Start easing off with this many slots left: the remainder is spread over
# what's left of the UTC day instead of being burned in one burst.
CHALLENGE_DAILY_RESERVE = int(os.environ.get("LICHESS_CHALLENGE_DAILY_RESERVE", "10"))
# Never sleep longer than this inside one challenger tick: long waits are
# re-evaluated (a finished game, the UTC reset) instead of committed to.
CHALLENGE_MAX_TICK_SLEEP = float(os.environ.get("LICHESS_CHALLENGE_MAX_TICK_SLEEP", "900"))
# Escalating cool-off after an our-side HTTP 429 on challenge creation:
# retrying at normal pacing just extends the throttle, so the first 429 stops
# sends for BASE seconds and repeats within WINDOW double it up to MAX. (The
# flat 60s etiquette sleep at the call site is unchanged; this governs when
# the *next* send may happen.)
CHALLENGE_429_COOLOFF_BASE = float(os.environ.get("LICHESS_CHALLENGE_429_COOLOFF_BASE", "300"))
CHALLENGE_429_COOLOFF_MAX = float(os.environ.get("LICHESS_CHALLENGE_429_COOLOFF_MAX", "3600"))
CHALLENGE_429_COOLOFF_WINDOW = float(
    os.environ.get("LICHESS_CHALLENGE_429_COOLOFF_WINDOW", "1800"))
# Re-sync today's bot-vs-bot game count from Lichess's own records this often
# (seconds; 0 disables). Local counting misses budget consumed by *another*
# process on the same account (e.g. a dev-lease instance), so Lichess-side
# data is authoritative. 429s on this read-only sync are counted but cheap.
CHALLENGE_BUDGET_SYNC_SECS = float(os.environ.get("LICHESS_CHALLENGE_BUDGET_SYNC_SECS", "900"))

RUN_ID = "lichess_bot"

_STANDARD_SPEEDS = {"blitz", "rapid", "classical", "correspondence"}


# --------------------------------------------------------------------------- #
# Tiny Lichess HTTP client (stdlib only -- no new deps)
# --------------------------------------------------------------------------- #
def _request(
    method: str,
    path: str,
    *,
    form: dict | None = None,
    timeout: float = 30.0,
    stream: bool = False,
):
    """One authenticated call. Returns parsed JSON (or the raw response when
    ``stream=True``). Raises ``urllib.error.HTTPError`` on non-2xx."""
    url = LICHESS_API + path
    data = urllib.parse.urlencode(form).encode() if form else None
    req = urllib.request.Request(url, data=data, method=method)
    req.add_header("Authorization", f"Bearer {TOKEN}")
    if stream:
        req.add_header("Accept", "application/x-ndjson")
    resp = urllib.request.urlopen(req, timeout=timeout)
    if stream:
        return resp
    body = resp.read().decode("utf-8", "replace")
    if not body.strip():
        return {}
    try:
        return json.loads(body)
    except json.JSONDecodeError:
        return {"raw": body}


def _post_quietly(path: str, form: dict | None = None) -> bool:
    """POST, swallowing errors (used for abort/resign/decline where the game
    may already be over). Returns True on 2xx."""
    try:
        _request("POST", path, form=form)
        return True
    except Exception as exc:
        print(f"[lichess] POST {path} failed: {exc}", file=sys.stderr, flush=True)
        return False


def _stream_ndjson(path: str, timeout: float = 45.0):
    """Yield decoded NDJSON objects from a streaming endpoint. Lichess sends
    keep-alive newlines every few seconds, so a socket timeout means the
    connection is actually dead and the caller should reconnect."""
    resp = _request("GET", path, stream=True, timeout=timeout)
    try:
        for raw in resp:
            line = raw.decode("utf-8", "replace").strip()
            if not line:
                continue  # keep-alive
            try:
                yield json.loads(line)
            except json.JSONDecodeError:
                continue
    finally:
        try:
            resp.close()
        except Exception:
            pass


# --------------------------------------------------------------------------- #
# Engine bridge: exactly the shipped policy
# --------------------------------------------------------------------------- #
_ENGINE_LOCK = threading.Lock()
_ENGINE_READY = False


def _ensure_engine() -> None:
    """Load the webapp engine module state once (pinned default checkpoint,
    always-score policy, opening variance). Serialized: the sampling client
    cache is not built for concurrent construction."""
    global _ENGINE_READY
    with _ENGINE_LOCK:
        if _ENGINE_READY:
            return
        from chess_trainer.webapp import server as engine_server

        engine_server._load_engine()
        _ENGINE_READY = True


def _engine_move_with_deadline(
    board: chess.Board, budget: float
) -> tuple[chess.Move | None, bool]:
    """Run the shipped policy with a hard deadline.

    Returns ``(move, from_model)``. ``move`` is ``None`` on timeout (caller
    aborts/resigns -- we never play a non-policy stopgap); ``from_model`` is
    False when serving substituted a fallback for the model's decision (no
    legal sample). That signal used to be discarded here, which left the
    bot's finished-game rows blind to random-legal contamination (task #501);
    now it is threaded through to the recorder.

    Mirrors ``server._engine_move_bounded``: the move runs in a daemon worker
    thread; past the budget we abandon it. ``_engine_move`` itself never
    raises (its fallback ladder ends at a legal move), so any exception here
    is treated like a timeout.
    """
    import concurrent.futures

    _ensure_engine()
    from chess_trainer.webapp import server as engine_server

    ex = concurrent.futures.ThreadPoolExecutor(max_workers=1)
    try:
        fut = ex.submit(engine_server._engine_move, board.copy(stack=True), None)
        try:
            move, from_model, _cid, _r, _t = fut.result(timeout=budget)
            return move, bool(from_model)
        except Exception as exc:
            print(f"[lichess] engine move failed/timed out: {exc!r}", file=sys.stderr, flush=True)
            return None, False
    finally:
        ex.shutdown(wait=False)


def _serving_attribution() -> dict:
    """Which model, under which serving flags, is playing right now.

    Recorded on every finished game (task #387) so an audit can attribute
    results to a checkpoint: without it, "the bot is 57% converting" describes
    an unknown mixture of every model the bridge has ever served. Best-effort
    by design -- a game that ends before the engine ever loaded still gets the
    pinned default id, and any failure records nothing rather than crashing
    the result path."""
    out: dict = {"checkpoint_id": None, "policy": None}
    try:
        from chess_trainer.webapp import server as engine_server

        # Live resolution: the webapp no longer caches the default
        # id at startup, so ask the same helper the server itself uses.
        out["checkpoint_id"] = engine_server._current_default_id()
        policy = engine_server.shipped_policy_report()
        # Only the flags that change *which move is played* -- the report also
        # carries benchmark bookkeeping the audit has no use for.
        out["policy"] = {
            k: policy.get(k) for k in (
                "policy", "always_score", "opening_variance", "finishing_guards",
                "mate_guard", "draw_guard", "draw_guard_material",
                "draw_guard_confine", "hang_guard", "n_samples", "temperature",
            ) if k in policy
        }
    except Exception:
        pass
    if not out["checkpoint_id"]:
        try:
            from chess_trainer import checkpoints

            out["checkpoint_id"] = checkpoints.get_default_id()
        except Exception:
            pass
    return out


def _winning_now(board: chess.Board) -> tuple[bool, str]:
    """``(winning, why)`` for the side to move, using the *same* one-ply test
    the serving picker's finishing guards use (task #386). Sharing the test
    keeps the bridge's draw-offer policy consistent with the moves the engine
    is playing: we never agree to a draw in a position the picker is actively
    trying not to draw."""
    from chess_trainer.evaluate import winning_for_side_to_move

    try:
        return winning_for_side_to_move(board)
    except Exception as exc:  # never let etiquette break the game loop
        print(f"[lichess] winning-test failed: {exc!r}", file=sys.stderr, flush=True)
        return False, ""


# --------------------------------------------------------------------------- #
# Challenge policy
# --------------------------------------------------------------------------- #
def _decline_reason(challenge: dict, active_games: int) -> str | None:
    """Return a Lichess decline reason key, or None to accept."""
    if challenge.get("variant", {}).get("key") != "standard":
        return "variant"
    tc = challenge.get("timeControl", {})
    kind = tc.get("type")
    if kind == "clock":
        if int(tc.get("limit") or 0) < MIN_INITIAL or int(tc.get("increment") or 0) < MIN_INCREMENT:
            return "tooFast"
    elif kind not in ("correspondence", "unlimited"):
        return "timeControl"
    rated = bool(challenge.get("rated"))
    if rated and not ACCEPT_RATED:
        return "casual"
    if not rated and not ACCEPT_CASUAL:
        return "rated"
    if active_games >= MAX_GAMES:
        return "later"
    return None


def _parse_clock(spec: str) -> tuple[int, int]:
    """Parse "initial+increment" (seconds) -> (limit, increment)."""
    try:
        limit_s, inc_s = spec.split("+", 1)
        return int(limit_s), int(inc_s)
    except Exception:
        raise SystemExit(
            f"Bad LICHESS_CHALLENGE_CLOCK {spec!r}: expected 'initial+increment' seconds, e.g. '300+3'."
        )

def _secs_to_utc_reset(now: float) -> float:
    """Seconds until the next UTC midnight -- when Lichess's per-day bot
    budget rolls over."""
    return 86400.0 - (now % 86400.0)
class Challenger:
    """Sends a paced stream of outgoing challenges to online bots when we're
    idle. Etiquette first: hourly cap, per-opponent cooldown, a (gentle,
    self-expiring) global backoff on declines, awareness of Lichess's own
    bot-vs-bot daily budget, and at most one pending outgoing challenge at a
    time (cancelled if unanswered).

    The pacing philosophy (task #402, amended after prod 429s): pace against
    the limits Lichess actually enforces -- but its limiter judges *account
    history* (decline streaks, budget pressure, other instances on the same
    token), not our instantaneous rate. So declines are not free (real,
    bounded backoff), our-side 429s start an escalating send cool-off on top
    of the etiquette stop, and the daily budget is re-synced from
    Lichess-side records rather than trusted to local counting."""

    def __init__(self, bot: "LichessBot") -> None:
        self.bot = bot
        self.lock = threading.Lock()
        self.sent_times: list[float] = []          # timestamps of sends (hourly cap)
        # Pacing is tracked separately from the hourly-cap window: that window
        # is pruned at 3600s, and budget spreading can legitimately want gaps
        # longer than an hour -- reading "last send" off the pruned list would
        # silently degrade day-spread pacing back to hourly.
        self.last_sent_ts = 0.0
        self.opponent_last: dict[str, float] = {}  # username(lower) -> last challenge ts
        self.decliner_until: dict[str, float] = {}  # username(lower) -> no-retry-before ts
        self.pending: tuple[str, float] | None = None  # (challenge id, sent ts)
        self.pending_opponent: str = ""
        self.consecutive_declines = 0
        self.last_decline_ts = 0.0                 # streak staleness clock
        self.rate_limited = 0                      # our-side HTTP 429s seen
        self.last_429_ts = 0.0
        self.cooloff_until = 0.0                   # no sends before this ts (429s)
        self.cooloff_secs = 0.0                    # current escalation level
        self.last_budget_sync = 0.0                # Lichess-side budget re-sync clock
        # game id -> ts, for bot-vs-bot games seen today (Lichess's daily
        # budget). Keyed by id so a resumed game is never counted twice.
        self.bot_games_today: dict[str, float] = {}
        self.recent: list[dict] = []               # last N outgoing-challenge events
        self.clock_limit, self.clock_inc = _parse_clock(CHALLENGE_CLOCK)
        if self.clock_limit < MIN_INITIAL or self.clock_inc < MIN_INCREMENT:
            raise SystemExit(
                f"LICHESS_CHALLENGE_CLOCK {CHALLENGE_CLOCK!r} violates our own acceptance "
                f"policy (min {MIN_INITIAL}+{MIN_INCREMENT}); pick a slower clock."
            )
        self._seed_bot_games_today()

    # -- Lichess's own daily bot-vs-bot budget ---------------------------------
    def _seed_bot_games_today(self) -> None:
        """Restart-proof budget: recover today's bot-vs-bot games from the
        append-only bench log (the bridge records every finished game). A
        restart must not hand us a fresh 100-game budget Lichess won't honor."""
        today = _utc_day(time.time())
        try:
            rows = run_status.load_bench(RUN_ID)
        except Exception:
            return
        for row in rows:
            if row.get("event") != "game_finished" or not row.get("opponent_is_bot"):
                continue
            ts = str(row.get("ts") or "")
            gid = row.get("game_id")
            if gid and ts[:10] == today:
                self.bot_games_today[str(gid)] = time.time()
        if self.bot_games_today:
            print(f"[lichess] {len(self.bot_games_today)} bot games already played today "
                  f"(Lichess budget {CHALLENGE_DAILY_BOT_GAMES})", flush=True)

    def _sync_bot_games_from_lichess(self, now: float) -> None:
        """Fold Lichess's own record of today's bot-vs-bot games into the
        budget count. Local counting is a floor, not the truth: a second
        process on the same account (a dev-lease instance) spends budget this
        process never sees, so Lichess-side data is authoritative. Merges by
        game id -- never shrinks the local count. Callers hold no lock."""
        since_ms = int((now - (86400.0 - _secs_to_utc_reset(now))) * 1000)  # last UTC midnight
        username = getattr(self.bot, "username", "") or ""
        if not username:
            return
        seen: dict[str, float] = {}
        try:
            rows = _stream_ndjson(
                f"/api/games/user/{username}?since={since_ms}&max=200"
                "&ongoing=true&moves=false",
                timeout=60.0,
            )
            for row in rows:
                gid = str(row.get("id") or "")
                if not gid:
                    continue
                players = row.get("players") or {}
                us_is_white = (
                    ((players.get("white") or {}).get("user") or {}).get("name", "")
                    .lower() == username.lower()
                )
                opp = (players.get("black" if us_is_white else "white") or {}).get("user") or {}
                if str(opp.get("title") or "").upper() != "BOT":
                    continue
                created = row.get("createdAt")
                seen[gid] = (float(created) / 1000.0) if created else now
        except urllib.error.HTTPError as exc:
            if exc.code == 429:
                self.note_rate_limited("budget_sync")
            print(f"[lichess] budget sync failed: HTTP {exc.code}", file=sys.stderr, flush=True)
            return
        except Exception as exc:
            print(f"[lichess] budget sync failed: {exc!r}", file=sys.stderr, flush=True)
            return
        with self.lock:
            before = len(self.bot_games_today)
            self.bot_games_today.update(seen)
            self._prune_bot_games_locked(now)
            self.last_budget_sync = now
            after = len(self.bot_games_today)
        if after != before:
            print(f"[lichess] budget sync: {after} bot games today per Lichess "
                  f"(local count was {before})", flush=True)
            self.publish()

    def note_bot_game(self, game_id: str) -> None:
        """A game against another BOT started (ours or theirs -- both spend
        the same Lichess ``bot.vsBot.day`` budget)."""
        if not game_id:
            return
        with self.lock:
            known = game_id in self.bot_games_today
            self._prune_bot_games_locked(time.time())
            self.bot_games_today[game_id] = time.time()
        if not known:
            self.publish()

    def _prune_bot_games_locked(self, now: float) -> None:
        cutoff = now - (86400.0 - _secs_to_utc_reset(now))  # last UTC midnight
        for gid in [g for g, ts in self.bot_games_today.items() if ts < cutoff]:
            self.bot_games_today.pop(gid, None)

    def _budget_pace_locked(self, now: float, used: int) -> float:
        """Pacing implied by what's left of today's bot-vs-bot budget. Full
        speed until the reserve, then the remaining slots are spread evenly
        over the rest of the UTC day."""
        if not CHALLENGE_DAILY_BOT_GAMES:
            return CHALLENGE_INTERVAL
        remaining = CHALLENGE_DAILY_BOT_GAMES - used
        if remaining > max(CHALLENGE_DAILY_RESERVE, 0):
            return CHALLENGE_INTERVAL
        if remaining <= 0:
            return _secs_to_utc_reset(now)
        return max(CHALLENGE_INTERVAL, _secs_to_utc_reset(now) / remaining)

    # -- decline backoff (gentle, self-expiring) -------------------------------
    def _effective_interval_locked(self, now: float) -> float:
        """Base pacing including the decline backoff. Callers hold the lock.

        The streak expires on its own: once a full backed-off interval passes
        with no new decline it is forgotten, so a run of auto-decliners costs
        one longer gap rather than parking the challenger (the 24h
        per-opponent decliner cooldown is what actually stops re-pestering)."""
        if not self.consecutive_declines:
            return CHALLENGE_INTERVAL
        backoff = min(
            CHALLENGE_INTERVAL * (CHALLENGE_DECLINE_BACKOFF_FACTOR ** self.consecutive_declines),
            CHALLENGE_DECLINE_BACKOFF_MAX,
        )
        ttl = CHALLENGE_DECLINE_STREAK_TTL or max(backoff, CHALLENGE_INTERVAL)
        if self.last_decline_ts and now - self.last_decline_ts >= ttl:
            self.consecutive_declines = 0  # stale streak: forget it
            self.last_decline_ts = 0.0
            return CHALLENGE_INTERVAL
        return max(CHALLENGE_INTERVAL, backoff)

    def _note_decline_locked(self, now: float) -> None:
        self.consecutive_declines += 1
        self.last_decline_ts = now

    def note_rate_limited(self, source: str) -> None:
        """Record an our-side HTTP 429 and escalate the send cool-off.

        Prod evidence (Aug 2026): Lichess throttles on *account history*
        (decline streaks, budget pressure, multiple instances), so retrying at
        normal pacing just extends the throttle. First 429 stops sends for
        COOLOFF_BASE; repeats within COOLOFF_WINDOW double it up to
        COOLOFF_MAX. The flat 60s etiquette sleep at the call sites stays."""
        now = time.time()
        with self.lock:
            self.rate_limited += 1
            if self.last_429_ts and now - self.last_429_ts < CHALLENGE_429_COOLOFF_WINDOW:
                self.cooloff_secs = min(
                    max(self.cooloff_secs, CHALLENGE_429_COOLOFF_BASE) * 2.0,
                    CHALLENGE_429_COOLOFF_MAX,
                )
            else:
                self.cooloff_secs = CHALLENGE_429_COOLOFF_BASE
            self.cooloff_until = now + self.cooloff_secs
            self.last_429_ts = now
            count = self.rate_limited
            cool = self.cooloff_secs
        print(f"[lichess] HTTP 429 from Lichess ({source}); {count} seen this session, "
              f"cooling off sends for {cool:.0f}s", flush=True)
        self._log_event("rate_limited", source=source)

    # -- telemetry (read by the status doc / monitor UI) -----------------------
    def _log_event(self, event: str, opponent: str = "", challenge_id: str = "",
                   source: str = "") -> None:
        """Append to the rolling event log and publish the challenger's state
        into the run-status doc (so the web app can monitor outgoing
        challenges live). Callers hold no lock."""
        with self.lock:
            row = {
                "at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                "event": event,
                "opponent": opponent,
                "challenge_id": challenge_id,
            }
            if source:
                row["source"] = source
            self.recent.append(row)
            self.recent = self.recent[-20:]
        self.publish()

    def snapshot(self) -> dict:
        """The challenger's current state, status-doc-shaped."""
        now = time.time()
        with self.lock:
            sent_hour = [t for t in self.sent_times if now - t < 3600.0]
            self._prune_bot_games_locked(now)
            used = len(self.bot_games_today)
            pace = max(self._effective_interval_locked(now),
                       self._budget_pace_locked(now, used))
            return {
                "enabled": True,
                "clock": f"{self.clock_limit}+{self.clock_inc}",
                "rated": CHALLENGE_RATED,
                "sent_last_hour": len(sent_hour),
                "hourly_cap": CHALLENGE_MAX_PER_HOUR,
                "consecutive_declines": self.consecutive_declines,
                "current_backoff_secs": pace,
                "base_interval_secs": CHALLENGE_INTERVAL,
                # Lichess's own bot-vs-bot day budget (the real ceiling).
                "bot_games_today": used,
                "daily_bot_game_budget": CHALLENGE_DAILY_BOT_GAMES,
                "budget_exhausted": bool(
                    CHALLENGE_DAILY_BOT_GAMES and used >= CHALLENGE_DAILY_BOT_GAMES
                ),
                # Our-side rate limiting: 0 means we are nowhere near it.
                "rate_limited_429": self.rate_limited,
                "last_429_at": (
                    time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(self.last_429_ts))
                    if self.last_429_ts else None
                ),
                # Non-zero while an escalating 429 cool-off is holding sends.
                "cooloff_secs_left": (
                    round(self.cooloff_until - now) if now < self.cooloff_until else 0
                ),
                "budget_synced_at": (
                    time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(self.last_budget_sync))
                    if self.last_budget_sync else None
                ),
                "pending": (
                    {"challenge_id": self.pending[0], "opponent": self.pending_opponent,
                     "sent_secs_ago": round(now - self.pending[1])}
                    if self.pending else None
                ),
                "recent": list(reversed(self.recent)),
            }

    def publish(self) -> None:
        self.bot.status.update(challenges_out=self.snapshot(), force=True)

    # -- event hooks (called from the bot's event loop) -----------------------
    def on_game_start(self) -> None:
        with self.lock:
            started = self.pending is not None
            opponent = self.pending_opponent
            cid = self.pending[0] if self.pending else ""
            self.pending = None
            self.consecutive_declines = 0
            self.last_decline_ts = 0.0
        if started:
            self._log_event("game_started", opponent, cid)
        else:
            self.publish()

    def on_declined(self, challenge_id: str) -> None:
        with self.lock:
            opponent = ""
            if self.pending and self.pending[0] == challenge_id:
                opponent = self.pending_opponent
                self.pending = None
            if opponent:
                self.decliner_until[opponent.lower()] = time.time() + CHALLENGE_DECLINER_COOLDOWN
            self._note_decline_locked(time.time())
        print(f"[lichess] outgoing challenge {challenge_id} declined "
              f"({self.consecutive_declines} in a row); backing off", flush=True)
        self._log_event("declined", opponent, challenge_id)

    # -- the loop --------------------------------------------------------------
    def loop(self) -> None:
        # Let the event stream settle before the first challenge -- also
        # avoids bursting Lichess right after a (possibly repeated) restart.
        time.sleep(min(CHALLENGE_INTERVAL, 60.0))
        if CHALLENGE_BUDGET_SYNC_SECS:
            # Start from Lichess's own count of today's bot games: the bench
            # log only knows what THIS process recorded.
            self._sync_bot_games_from_lichess(time.time())
        while True:
            try:
                wait = self._tick()
            except Exception as exc:
                print(f"[lichess] challenger loop error: {exc!r}", file=sys.stderr, flush=True)
                wait = CHALLENGE_INTERVAL
            time.sleep(max(15.0, wait))

    def _tick(self) -> float:
        """One pass; returns seconds to sleep before the next."""
        now = time.time()
        expired: tuple[str, str] | None = None
        with self.lock:
            # Expire an unanswered pending challenge.
            if self.pending and now - self.pending[1] > CHALLENGE_PENDING_TIMEOUT:
                expired = (self.pending[0], self.pending_opponent)
                self.pending = None
        if expired:
            cid, opp = expired
            _post_quietly(f"/api/challenge/{cid}/cancel")
            print(f"[lichess] cancelled unanswered outgoing challenge {cid}", flush=True)
            self._log_event("cancelled_unanswered", opp, cid)
        with self.lock:
            if self.pending:
                return 30.0
            # Our-side 429 cool-off: while it runs, no sends at all -- the
            # limiter judges account history and retries only extend it.
            if now < self.cooloff_until:
                return min(self.cooloff_until - now, CHALLENGE_MAX_TICK_SLEEP)
            sync_due = bool(
                CHALLENGE_BUDGET_SYNC_SECS
                and now - self.last_budget_sync >= CHALLENGE_BUDGET_SYNC_SECS
            )
        if sync_due:
            # Lichess-side truth: another instance on this account (dev lease)
            # spends budget this process never sees locally.
            self._sync_bot_games_from_lichess(now)
        with self.lock:
            self._prune_bot_games_locked(now)
            used = len(self.bot_games_today)
            # Lichess's own bot-vs-bot day budget: past it every send is a
            # guaranteed rejection, so wait for the UTC reset instead.
            if CHALLENGE_DAILY_BOT_GAMES and used >= CHALLENGE_DAILY_BOT_GAMES:
                return min(_secs_to_utc_reset(now), CHALLENGE_MAX_TICK_SLEEP)
            # Pacing = base interval, stretched by a (self-expiring) decline
            # streak and by what's left of today's budget.
            pace = max(self._effective_interval_locked(now),
                       self._budget_pace_locked(now, used))
            self.sent_times = [t for t in self.sent_times if now - t < 3600.0]
            # Pace off the dedicated last-send stamp, NOT the pruned hourly
            # window: in reserve mode `pace` is often > 1h, and the window
            # would have forgotten the send by then.
            if self.last_sent_ts and now - self.last_sent_ts < pace:
                return min(pace - (now - self.last_sent_ts), CHALLENGE_MAX_TICK_SLEEP)
            if len(self.sent_times) >= CHALLENGE_MAX_PER_HOUR:
                return min(3600.0 - (now - self.sent_times[0]), CHALLENGE_MAX_TICK_SLEEP)
        # Only pick fights when idle -- incoming games always take priority.
        if len(self.bot.games) >= MAX_GAMES:
            return 60.0
        # Burn through unavailable candidates in one pass: an opponent whose
        # daily cap is full costs us nothing, so don't waste an interval on it.
        # Only an actually-sent challenge ends the burst.
        for opponent in self._pick_candidates()[:CHALLENGE_TRIES_PER_TICK]:
            wait = self._send(opponent)
            if wait is not None:  # sent (pending) -- pace normally
                return wait
            time.sleep(2.0)  # gentle spacing between probe attempts
        return CHALLENGE_INTERVAL

    def _pick_candidates(self) -> list[str]:
        """Online bots we haven't tried recently, likeliest-to-accept first.

        Heuristics: skip ourselves, skip anyone on cooldown (longer for
        past decliners), skip very-high-rated bots (they overwhelmingly
        auto-decline weak/provisional opponents), then prefer the *lower*
        rated half of what remains -- weaker bots accept far more often and
        rated points flow regardless of opponent strength."""
        now = time.time()
        rated: list[tuple[int, str]] = []
        try:
            for entry in _stream_ndjson("/api/bot/online?nb=100", timeout=30.0):
                name = (entry.get("username") or entry.get("id") or "").strip()
                if not name or name.lower() == self.bot.username.lower():
                    continue
                if now - self.opponent_last.get(name.lower(), 0.0) < CHALLENGE_OPPONENT_COOLDOWN:
                    continue
                if now < self.decliner_until.get(name.lower(), 0.0):
                    continue
                perfs = entry.get("perfs") or {}
                ratings = [
                    (perfs.get(k) or {}).get("rating")
                    for k in ("blitz", "rapid", "classical")
                ]
                ratings = [r for r in ratings if isinstance(r, (int, float))]
                r = int(min(ratings)) if ratings else 1500
                if CHALLENGE_MAX_RATING and r > CHALLENGE_MAX_RATING:
                    continue
                rated.append((r, name))
        except Exception as exc:
            print(f"[lichess] could not list online bots: {exc}", file=sys.stderr, flush=True)
            return []
        # Sort ascending by rating, shuffle within a small jitter so we don't
        # hammer the exact same lowest-rated bot from every fresh process.
        random.shuffle(rated)
        rated.sort(key=lambda t: t[0] + random.randint(0, 150))
        return [name for _, name in rated]

    def _send(self, opponent: str) -> float | None:
        """Challenge one opponent. Returns seconds-to-wait when a challenge
        was actually sent, or ``None`` when the opponent was unavailable and
        the caller should try the next candidate."""
        now = time.time()
        form = {
            "rated": "true" if CHALLENGE_RATED else "false",
            "clock.limit": str(self.clock_limit),
            "clock.increment": str(self.clock_inc),
            "variant": "standard",
            "color": "random",
        }
        try:
            resp = _request("POST", f"/api/challenge/{opponent}", form=form)
        except urllib.error.HTTPError as exc:
            try:
                detail = exc.read().decode("utf-8", "replace")[:300]
            except Exception:
                detail = ""
            print(f"[lichess] challenge to {opponent} rejected: HTTP {exc.code} {detail}",
                  file=sys.stderr, flush=True)
            # A 400 carrying a "ratelimit" body means the *opponent* is
            # unavailable (e.g. hit their daily bot-vs-bot cap) -- cool them
            # down but don't punish ourselves with decline backoff.
            opponent_side = exc.code == 400 and "ratelimit" in detail
            with self.lock:
                self.opponent_last[opponent.lower()] = now
                if not opponent_side:
                    self._note_decline_locked(now)  # treat as a decline: back off
            self._log_event("opponent_unavailable" if opponent_side else "rejected_http", opponent)
            if exc.code == 429:
                # A real our-side rate limit (as opposed to an opponent's own
                # daily cap): count it for the monitor, then stop for a full
                # minute per Lichess etiquette.
                self.note_rate_limited("challenge")
                time.sleep(60.0)
                return CHALLENGE_INTERVAL
            return None  # try the next candidate in this tick's burst
        cid = (resp.get("challenge") or resp).get("id") if isinstance(resp, dict) else None
        with self.lock:
            self.sent_times.append(now)
            self.last_sent_ts = now
            self.opponent_last[opponent.lower()] = now
            if cid:
                self.pending = (cid, now)
                self.pending_opponent = opponent
        print(f"[lichess] sent outgoing challenge {cid or '?'} to {opponent} "
              f"({self.clock_limit}+{self.clock_inc}, {'rated' if CHALLENGE_RATED else 'casual'})",
              flush=True)
        self._log_event("sent", opponent, cid or "")
        return CHALLENGE_INTERVAL


# --------------------------------------------------------------------------- #
# The bot
# --------------------------------------------------------------------------- #
class LichessBot:
    def __init__(self) -> None:
        self.username: str = ""
        self.games: dict[str, threading.Thread] = {}   # gameId -> handler thread
        self.lock = threading.Lock()
        self.status = run_status.RunStatus(
            RUN_ID,
            kind="lichess",
            phase="connecting",
            policy="always-score argmax (shipped webapp policy)",
        )
        self.record = {"wins": 0, "losses": 0, "draws": 0, "aborts": 0}
        # Fallback provenance per active game (task #501): gameId ->
        # {"plies": {ply: bool}, "complete": bool}. Which of OUR plies were
        # played by serving's fallback (from_model=False) rather than a model
        # decision. Kept on the bot object -- not in the game loop -- so the
        # chain survives stream reconnects; a process restart loses it, and
        # the recorder then writes "provenance unknown" instead of a fake
        # all-clean row.
        self.fallbacks: dict[str, dict] = {}
        self._load_record()
        self.challenger: Challenger | None = Challenger(self) if CHALLENGE_OUT else None

    # -- persistence of the win/loss record across restarts ------------------
    def _load_record(self) -> None:
        doc = run_status.load_run(RUN_ID) or {}
        rec = doc.get("record")
        if isinstance(rec, dict):
            for k in self.record:
                self.record[k] = int(rec.get(k) or 0)

    # -- account / rating -----------------------------------------------------
    def refresh_account(self) -> dict:
        acct = _request("GET", "/api/account")
        self.username = acct.get("username") or acct.get("id") or ""
        perfs = acct.get("perfs") or {}
        ratings = {
            k: {
                "rating": v.get("rating"),
                "games": v.get("games"),
                "provisional": bool(v.get("prov")),
            }
            for k, v in perfs.items()
            if isinstance(v, dict) and v.get("games")
        }
        self.status.update(
            phase="online",
            username=self.username,
            profile_url=f"https://lichess.org/@/{self.username}" if self.username else None,
            is_bot=acct.get("title") == "BOT",
            ratings=ratings,
            record=dict(self.record),
            active_games=len(self.games),
            force=True,
        )
        return acct

    def _rating_pull_loop(self) -> None:
        while True:
            time.sleep(RATING_PULL_SECS)
            try:
                self.refresh_account()
            except Exception as exc:
                print(f"[lichess] rating pull failed: {exc}", file=sys.stderr, flush=True)

    # -- event stream ----------------------------------------------------------
    def run(self) -> None:
        acct = self.refresh_account()
        if acct.get("title") != "BOT":
            self.status.fail("Account is not a BOT account -- see LICHESS_BOT.md for the upgrade step.")
            raise SystemExit(
                f"Account {self.username!r} is not upgraded to BOT. "
                "Run the one-time upgrade (see chess-trainer/LICHESS_BOT.md) and restart."
            )
        print(f"[lichess] online as BOT {self.username}", flush=True)
        threading.Thread(target=self._rating_pull_loop, daemon=True, name="rating-pull").start()
        if self.challenger:
            print(f"[lichess] outgoing challenges ON: {CHALLENGE_CLOCK} "
                  f"{'rated' if CHALLENGE_RATED else 'casual'}, "
                  f"<= {CHALLENGE_MAX_PER_HOUR}/h, every >= {CHALLENGE_INTERVAL:.0f}s when idle, "
                  f"daily bot-game budget {CHALLENGE_DAILY_BOT_GAMES or 'off'}",
                  flush=True)
            self.challenger.publish()
            threading.Thread(target=self.challenger.loop, daemon=True, name="challenger").start()
        else:
            self.status.update(challenges_out={"enabled": False}, force=True)
        self._resume_ongoing_games()

        backoff = 2.0
        first_connect = True
        while True:
            try:
                if not first_connect:
                    # The stream was down: a game may have started unseen.
                    self._resume_ongoing_games()
                first_connect = False
                for event in _stream_ndjson("/api/stream/event"):
                    backoff = 2.0
                    self._handle_event(event)
            except Exception as exc:
                if isinstance(exc, urllib.error.HTTPError) and exc.code == 429:
                    # Lichess etiquette: after a 429, wait a full minute.
                    backoff = max(backoff, 60.0)
                    if self.challenger:
                        self.challenger.note_rate_limited("event_stream")
                print(f"[lichess] event stream dropped ({exc}); reconnecting in {backoff:.0f}s",
                      file=sys.stderr, flush=True)
                self.status.update(phase="reconnecting", force=True)
                time.sleep(backoff)
                backoff = min(backoff * 2, 120.0)

    def _resume_ongoing_games(self) -> None:
        """Restart-resume: pick up every game Lichess still has us playing."""
        try:
            playing = _request("GET", "/api/account/playing").get("nowPlaying") or []
        except Exception as exc:
            print(f"[lichess] could not list ongoing games: {exc}", file=sys.stderr, flush=True)
            return
        for g in playing:
            gid = g.get("gameId")
            if gid:
                print(f"[lichess] resuming game {gid}", flush=True)
                self._start_game_thread(gid)

    def _handle_event(self, event: dict) -> None:
        etype = event.get("type")
        if etype == "challenge":
            ch = event.get("challenge") or {}
            if (ch.get("challenger") or {}).get("id", "").lower() == self.username.lower():
                return  # our own outgoing challenge echoed back
            reason = _decline_reason(ch, active_games=len(self.games))
            cid = ch.get("id")
            if reason:
                print(f"[lichess] declining challenge {cid}: {reason}", flush=True)
                _post_quietly(f"/api/challenge/{cid}/decline", {"reason": reason})
            else:
                print(f"[lichess] accepting challenge {cid} from "
                      f"{(ch.get('challenger') or {}).get('name')}", flush=True)
                _post_quietly(f"/api/challenge/{cid}/accept")
        elif etype == "challengeDeclined":
            ch = event.get("challenge") or {}
            if (ch.get("challenger") or {}).get("id", "").lower() == self.username.lower():
                if self.challenger:
                    self.challenger.on_declined(ch.get("id") or "")
        elif etype == "gameStart":
            gid = (event.get("game") or {}).get("gameId") or (event.get("game") or {}).get("id")
            if gid:
                if self.challenger:
                    self.challenger.on_game_start()
                self._start_game_thread(gid)
        elif etype == "gameFinish":
            pass  # the game thread records the result from its own stream

    def _start_game_thread(self, game_id: str) -> None:
        with self.lock:
            if game_id in self.games:
                return
            t = threading.Thread(
                target=self._play_game, args=(game_id,), daemon=True,
                name=f"game-{game_id}",
            )
            self.games[game_id] = t
            t.start()
        self.status.update(active_games=len(self.games), force=True)

    # -- one game ---------------------------------------------------------------
    def _play_game(self, game_id: str) -> None:
        try:
            self._game_loop(game_id)
        except Exception as exc:
            print(f"[lichess] game {game_id} handler crashed: {exc!r}", file=sys.stderr, flush=True)
        finally:
            with self.lock:
                self.games.pop(game_id, None)
            self.status.update(active_games=len(self.games), record=dict(self.record), force=True)

    def _game_loop(self, game_id: str) -> None:
        my_color: bool | None = None       # chess.WHITE / chess.BLACK
        opponent = ""
        opponent_is_bot = False
        rated = False
        speed = ""
        backoff = 2.0
        # Draw-offer bookkeeping (task #386): one decision per offer, kept
        # across stream reconnects so a re-delivered offer isn't re-answered.
        draw_offers: list[dict] = []
        offer_open = False

        while True:  # reconnect loop for this game's stream
            try:
                for state in _stream_ndjson(f"/api/bot/game/stream/{game_id}"):
                    backoff = 2.0
                    if state.get("type") == "gameFull":
                        white_id = ((state.get("white") or {}).get("id") or "").lower()
                        my_color = chess.WHITE if white_id == self.username.lower() else chess.BLACK
                        opp = state.get("black") if my_color == chess.WHITE else state.get("white")
                        opponent = (opp or {}).get("name") or (opp or {}).get("id") or "?"
                        # Bot-vs-bot games (incoming or from our own
                        # challenges) all spend Lichess's `bot.vsBot.day`
                        # budget, so the challenger must see them.
                        opponent_is_bot = (opp or {}).get("title") == "BOT"
                        if opponent_is_bot and self.challenger:
                            self.challenger.note_bot_game(game_id)
                        rated = bool(state.get("rated"))
                        speed = state.get("speed") or ""
                        inner = state.get("state") or {}
                    elif state.get("type") == "gameState":
                        inner = state
                    else:
                        continue  # chatLine / opponentGone etc.

                    status = inner.get("status") or "started"
                    board = chess.Board()
                    for u in (inner.get("moves") or "").split():
                        board.push_uci(u)

                    if status != "started":
                        self._record_result(game_id, inner, my_color, opponent, rated,
                                            speed, board, draw_offers, opponent_is_bot)
                        return
                    if my_color is None or board.turn != my_color:
                        continue

                    # Opponent offered a draw. Decline while the serving
                    # guard says we are winning (task #386: the audit found a
                    # draw agreed at +10 material in a won position),
                    # otherwise accept a genuinely claimable draw. Answered
                    # once per offer; the flag stays set in the stream until
                    # the offer is withdrawn or our move implicitly declines.
                    offered = bool(inner.get("bdraw") if my_color == chess.WHITE
                                   else inner.get("wdraw"))
                    if not offered:
                        offer_open = False
                    elif not offer_open:
                        offer_open = True
                        winning, why = _winning_now(board)
                        claimable = board.can_claim_draw()
                        if winning:
                            decision, detail = "declined", why
                            _post_quietly(f"/api/bot/game/{game_id}/draw/no")
                        elif claimable:
                            decision, detail = "accepted", "claimable draw"
                            _post_quietly(f"/api/bot/game/{game_id}/draw/yes")
                        else:
                            # Not claimable and not winning: play on, which
                            # declines the offer implicitly (as before).
                            decision, detail = "ignored", "not a claimable draw"
                        print(f"[lichess] draw offer in {game_id} {decision} "
                              f"({detail}) at ply {len(board.move_stack)}", flush=True)
                        draw_offers.append({
                            "ply": len(board.move_stack),
                            "decision": decision,
                            "reason": detail,
                        })
                        if decision == "accepted":
                            continue

                    # Our move. Budget: never more than MOVE_BUDGET, never more
                    # than a fraction of our remaining clock (keep reserve).
                    my_ms = inner.get("wtime") if my_color == chess.WHITE else inner.get("btime")
                    budget = MOVE_BUDGET
                    if isinstance(my_ms, (int, float)) and my_ms > 0:
                        budget = max(5.0, min(MOVE_BUDGET, (my_ms / 1000.0) * 0.5))
                    ply = len(board.move_stack)  # index our move will occupy
                    move, from_model = _engine_move_with_deadline(board, budget)
                    if move is None:
                        # Engine unavailable (cold start / provider outage).
                        if not any(
                            (i % 2 == 0) == (my_color == chess.WHITE)
                            for i in range(len(board.move_stack))
                        ):
                            # We never moved: abort cleanly (no rating impact).
                            print(f"[lichess] engine not ready; aborting game {game_id}", flush=True)
                            if not _post_quietly(f"/api/bot/game/{game_id}/abort"):
                                _post_quietly(f"/api/bot/game/{game_id}/resign")
                        else:
                            print(f"[lichess] engine stalled mid-game; resigning {game_id}", flush=True)
                            _post_quietly(f"/api/bot/game/{game_id}/resign")
                        continue  # the stream will deliver the terminal state

                    # Task #501: note whether this ply was a model decision
                    # *before* posting it -- the game can end the instant the
                    # move lands, and the recorder reads the chain then.
                    self._note_move_provenance(game_id, ply, from_model, board, my_color)

                    # If the resulting position is a claimable draw for the
                    # opponent anyway, offering alongside the move is polite.
                    ok = _post_quietly(f"/api/bot/game/{game_id}/move/{move.uci()}")
                    if not ok:
                        # Illegal per Lichess (shouldn't happen: python-chess
                        # validated) or the game just ended -- re-sync from stream.
                        print(f"[lichess] move {move.uci()} rejected in {game_id}", file=sys.stderr, flush=True)
                return  # stream closed without terminal status: reconnect
            except Exception as exc:
                # Game may be over; check before reconnecting forever.
                print(f"[lichess] game stream {game_id} dropped ({exc}); retrying in {backoff:.0f}s",
                      file=sys.stderr, flush=True)
                time.sleep(backoff)
                backoff = min(backoff * 2, 30.0)
                try:
                    playing = _request("GET", "/api/account/playing").get("nowPlaying") or []
                    if not any(g.get("gameId") == game_id for g in playing):
                        print(f"[lichess] game {game_id} no longer active", flush=True)
                        return
                except Exception:
                    pass

    # -- fallback provenance (task #501) --------------------------------------
    _FALLBACKS_CAP = 128  # games that never reach _record_result must not leak

    def _note_move_provenance(
        self,
        game_id: str,
        ply: int,
        from_model: bool,
        board: chess.Board,
        my_color: bool | None,
    ) -> None:
        """Note whether OUR move at ``ply`` was a model decision.

        ``board`` is the position *before* our move (the loop rebuilds it from
        the stream). Keyed by ply so a re-delivered state or a rejected POST
        retried at the same ply overwrites instead of double-counting."""
        with self.lock:
            entry = self.fallbacks.get(game_id)
            if entry is None:
                # First move we track for this game. If OUR moves already sit
                # on the board, the bridge (re)started mid-game: earlier plies
                # are unknowable and the finished row must say so.
                prior_ours = my_color is None or any(
                    (i % 2 == 0) == (my_color == chess.WHITE)
                    for i in range(len(board.move_stack))
                )
                entry = {"plies": {}, "complete": not prior_ours}
                self.fallbacks[game_id] = entry
                while len(self.fallbacks) > self._FALLBACKS_CAP:
                    self.fallbacks.pop(next(iter(self.fallbacks)))
            entry["plies"][int(ply)] = not from_model

    def _game_fallback_row_fields(
        self, game_id: str, board: chess.Board, my_color: bool | None
    ) -> dict:
        """Fallback-provenance fields for a finished game's row.

        Returns ``{}`` when provenance is unknown (the bridge restarted
        mid-game, so earlier plies were never tracked): a row without the
        keys reads as "unknown" downstream, never as fallback-free. A game
        we never moved in (e.g. aborted before our first move) is known
        clean and gets explicit zeros."""
        with self.lock:
            entry = self.fallbacks.pop(game_id, None)
        n = len(board.move_stack)
        if entry is None:
            we_moved = n > 0 and (
                my_color is None
                or any((i % 2 == 0) == (my_color == chess.WHITE) for i in range(n))
            )
            if we_moved:
                return {}  # we moved but never tracked it: unknown
            plies: list[int] = []  # we never moved: trivially fallback-free
        elif not entry.get("complete"):
            return {}
        else:
            # Drop plies that never landed on the board (a move rejected by
            # Lichess just before the game ended).
            plies = sorted(p for p, fb in entry["plies"].items() if fb and p < n)
        return {
            "fallback_fired": bool(plies),
            "fallback_count": len(plies),
            # 0-based indices into the game's move list (our plies only).
            "fallback_plies": plies,
        }

    def _record_result(
        self,
        game_id: str,
        inner: dict,
        my_color: bool | None,
        opponent: str,
        rated: bool,
        speed: str,
        board: chess.Board,
        draw_offers: list[dict] | None = None,
        opponent_is_bot: bool = False,
    ) -> None:
        status = inner.get("status") or ""
        winner = inner.get("winner")  # "white" | "black" | None
        if status == "aborted":
            outcome = "abort"
            self.record["aborts"] += 1
        elif winner is None:
            outcome = "draw"
            self.record["draws"] += 1
        elif (winner == "white") == (my_color == chess.WHITE):
            outcome = "win"
            self.record["wins"] += 1
        else:
            outcome = "loss"
            self.record["losses"] += 1
        print(f"[lichess] game {game_id} over: {outcome} ({status}) vs {opponent}", flush=True)
        n_games = sum(v for k, v in self.record.items() if k != "aborts")
        attribution = _serving_attribution()
        row = {
            "step": n_games,
            "event": "game_finished",
            # Task #501: name the surface, so one consumer can read webapp
            # ("webapp") and bot ("lichess") rows from a shared schema.
            "source": "lichess",
            "game_id": game_id,
            "url": f"https://lichess.org/{game_id}",
            "opponent": opponent,
            # Bot-vs-bot games spend Lichess's daily budget; recording it
            # lets a restarted bridge recover today's usage (task #402).
            "opponent_is_bot": opponent_is_bot,
            "rated": rated,
            "speed": speed,
            "our_color": "white" if my_color == chess.WHITE else "black",
            "outcome": outcome,
            "lichess_status": status,
            "plies": len(board.move_stack),
            # Task #501: the full move list, matching the webapp rows -- a
            # harvest can replay the game without fetching Lichess.
            "moves": [m.uci() for m in board.move_stack],
            # Task #386: how each draw offer was answered, so the monitor's
            # game record explains an agreed draw instead of hiding it.
            "draw_offers": list(draw_offers or []),
            # Task #387: which model and which serving flags played it, so
            # the conversion audit can split results before/after a change.
            "checkpoint_id": attribution.get("checkpoint_id"),
            "policy": attribution.get("policy"),
            # Task #501: fallback provenance (fired / count / 0-based plies).
            # Absent keys mean "unknown" -- e.g. the bridge restarted
            # mid-game -- never "fallback-free".
            **self._game_fallback_row_fields(game_id, board, my_color),
        }
        # game_records.record = the same bench append as before *plus* a
        # best-effort object-storage mirror (task #501): bot games now share
        # the webapp's recording mechanism, and everything that read the
        # bench jsonl keeps working because record() still writes it.
        try:
            game_records.record(RUN_ID, row)
        except Exception as exc:
            # The append is the part that must not be lost quietly; if even
            # that failed, say so loudly but never crash the stream handler.
            print(f"[lichess] recording game {game_id} failed: {exc!r}",
                  file=sys.stderr, flush=True)
        self.status.update(record=dict(self.record), force=True)
        try:
            self.refresh_account()  # pull the post-game rating promptly
        except Exception:
            pass


# --------------------------------------------------------------------------- #
# Read side (server endpoint + status CLI use this)
# --------------------------------------------------------------------------- #
_GAMES_CACHE_TTL = float(os.environ.get("LICHESS_GAMES_CACHE_SECS", "60"))
_GAMES_CACHE_LOCK = threading.Lock()
_games_cache: dict = {"ts": 0.0, "user": None, "games": None, "refreshing": False}


def _iso_from_ms(ms) -> str | None:
    try:
        return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(int(ms) / 1000))
    except Exception:
        return None


def _fetch_lichess_games(username: str, max_games: int = 10) -> list[dict] | None:
    """Recent + ongoing games straight from Lichess's public export API.

    The bridge's local bench log only records games *it* saw finish -- games
    played while the bridge was down (or from another instance) are invisible
    to it. Lichess itself is the source of truth, so the monitor's game list
    comes from here: ``?ongoing=true`` includes up to 3 in-progress games
    (status ``started``), which the UI links as live "watch" views.

    Returns ``None`` on any failure (caller falls back to the local log).
    Cached for ``LICHESS_GAMES_CACHE_SECS`` so a 15s-polling UI doesn't
    hammer Lichess. Stale-while-refresh with single-flight: once a cache
    exists, an expired entry is served immediately while ONE background
    thread refreshes it -- concurrent pollers never stack blocking fetches
    on the synchronous ``/engine/lichess`` route.
    """
    now = time.time()
    with _GAMES_CACHE_LOCK:
        cached = (
            _games_cache["games"]
            if _games_cache["user"] == username and _games_cache["games"] is not None
            else None
        )
        fresh = cached is not None and now - _games_cache["ts"] < _GAMES_CACHE_TTL
        if cached is not None and not fresh and not _games_cache["refreshing"]:
            _games_cache["refreshing"] = True
            threading.Thread(
                target=_refresh_games_cache, args=(username, max_games), daemon=True
            ).start()
    if cached is not None:
        return cached  # fresh, or stale-while-refreshing
    # No cache yet (first request since process start): fetch inline.
    return _refresh_games_cache(username, max_games)


def _refresh_games_cache(username: str, max_games: int) -> list[dict] | None:
    try:
        resp = _request(
            "GET",
            f"/api/games/user/{urllib.parse.quote(username)}"
            f"?max={max_games}&ongoing=true&moves=true&sort=dateDesc",
            stream=True,
            timeout=10.0,
        )
        rows: list[dict] = []
        try:
            for raw in resp:
                line = raw.decode("utf-8", "replace").strip()
                if not line:
                    continue
                try:
                    g = json.loads(line)
                except json.JSONDecodeError:
                    continue
                players = g.get("players") or {}

                def _name(side: str) -> str | None:
                    p = players.get(side) or {}
                    user = p.get("user") or {}
                    if user.get("name"):
                        return user["name"]
                    if p.get("aiLevel") is not None:
                        return f"Stockfish level {p['aiLevel']}"
                    return None

                white, black = _name("white"), _name("black")
                lower = username.lower()
                if (white or "").lower() == lower:
                    our_color, opponent = "white", black
                elif (black or "").lower() == lower:
                    our_color, opponent = "black", white
                else:
                    continue  # not our game (shouldn't happen)
                status = g.get("status")
                winner = g.get("winner")
                playing = status in ("created", "started")
                if playing:
                    outcome = None
                elif status in ("aborted", "noStart"):
                    outcome = "abort"
                elif winner:
                    outcome = "win" if winner == our_color else "loss"
                else:
                    outcome = "draw"
                moves = (g.get("moves") or "").split()
                rows.append({
                    "ts": _iso_from_ms(g.get("lastMoveAt") or g.get("createdAt")),
                    "game_id": g.get("id"),
                    "url": f"https://lichess.org/{g.get('id')}",
                    "opponent": opponent,
                    "rated": bool(g.get("rated")),
                    "speed": g.get("speed"),
                    "our_color": our_color,
                    "outcome": outcome,
                    "lichess_status": status,
                    "plies": len(moves) if moves else None,
                    "playing": playing,
                })
        finally:
            try:
                resp.close()
            except Exception:
                pass
    except Exception as exc:
        print(f"[lichess] game export fetch failed: {exc}", file=sys.stderr, flush=True)
        with _GAMES_CACHE_LOCK:
            _games_cache["refreshing"] = False
        return None
    with _GAMES_CACHE_LOCK:
        _games_cache.update(ts=time.time(), user=username, games=rows, refreshing=False)
    return rows


def load_summary() -> dict | None:
    """Compact summary for the web app: username, profile URL, ratings,
    win/loss record, and whether the bridge looks alive. ``None`` when the
    bot has never run."""
    doc = run_status.load_run(RUN_ID)
    if not doc or not doc.get("username"):
        return None
    rec = doc.get("record") or {}
    games = sum(int(rec.get(k) or 0) for k in ("wins", "losses", "draws"))
    # Last few finished games from the append-only bench log (newest first),
    # for the monitor UI's "recent games" list.
    bench = doc.get("bench") or []
    recent_games = [
        {k: row.get(k) for k in
         ("ts", "game_id", "url", "opponent", "rated", "speed", "our_color",
          "outcome", "lichess_status", "plies")}
        for row in bench if row.get("event") == "game_finished"
    ][-10:][::-1]
    # Prefer Lichess's own game list (source of truth): it includes games the
    # local bridge never saw (played vs humans while this instance's bridge
    # was down, or from the other instance) plus ongoing games for live
    # "watch" links. Fall back to the local log if the fetch fails.
    live_games: list[dict] = []
    games_source = "local"
    fetched = _fetch_lichess_games(doc["username"])
    if fetched is not None:
        live_games = [g for g in fetched if g.get("playing")]
        recent_games = [g for g in fetched if not g.get("playing")][:10]
        games_source = "lichess"
    # Who holds the bot account right now (cross-instance, from Object
    # Storage). Without this, a live bridge on the OTHER instance (deployed VM
    # vs dev workspace) makes the local doc look "stale/offline" when the bot
    # is actually playing fine -- just not from here.
    lease = None
    try:
        lease = lichess_lease.peek()
    except Exception:
        pass
    # Finishing numbers from the last Stockfish audit of these games (task
    # #387). Read-only and mtime-cached; absent until the audit has been run.
    audit = None
    try:
        from chess_trainer import lichess_audit

        audit = lichess_audit.summary()
    except Exception:
        pass
    ours = (doc.get("lease") or {}).get("instance")
    lease_held_elsewhere = bool(
        lease and lease.get("fresh") and ours and lease.get("instance") != ours
    )
    return {
        "lease": lease,
        "lease_held_elsewhere": lease_held_elsewhere,
        "challenges_out": doc.get("challenges_out") or {"enabled": False},
        "recent_games": recent_games,
        "live_games": live_games,
        "games_source": games_source,
        "active_games": doc.get("active_games"),
        "username": doc.get("username"),
        "url": doc.get("profile_url") or f"https://lichess.org/@/{doc.get('username')}",
        "ratings": doc.get("ratings") or {},
        "record": rec,
        "audit": audit,
        "games": games,
        "state": doc.get("state"),
        "stale": bool(doc.get("stale")),
        "updated_at": doc.get("updated_at"),
    }


# --------------------------------------------------------------------------- #
# Entry points
# --------------------------------------------------------------------------- #
def check_token() -> int:
    """Verify the token works against the bot endpoints; print what we find."""
    if not TOKEN:
        print("LICHESS_BOT_TOKEN is not set. See chess-trainer/LICHESS_BOT.md.")
        return 1
    try:
        acct = _request("GET", "/api/account")
    except urllib.error.HTTPError as exc:
        print(f"Token rejected by Lichess: HTTP {exc.code} ({exc.reason}).")
        return 1
    name = acct.get("username")
    title = acct.get("title")
    print(f"Token OK: account {name!r}, title={title!r}.")
    if title != "BOT":
        print("Account is NOT a BOT yet. Upgrade (irreversible, needs zero played games):")
        print(f'  curl -d "" https://lichess.org/api/bot/account/upgrade '
              f'-H "Authorization: Bearer $LICHESS_BOT_TOKEN"')
        return 2
    return 0


def main() -> None:
    if "--check" in sys.argv:
        raise SystemExit(check_token())
    if not TOKEN:
        # Workflow-friendly: exit 0 with instructions instead of crash-looping.
        print(
            "LICHESS_BOT_TOKEN is not set -- the Lichess bot stays offline.\n"
            "One-time setup lives in chess-trainer/LICHESS_BOT.md."
        )
        return
    # -- mutual exclusion: only ONE bridge may hold the bot account ----------
    # (The account tolerates a single event-stream consumer; two bridges with
    # the same token steal each other's stream: 429 loops on one side, a
    # silently wedged bridge on the other. Observed 2026-08-02.)
    role = lichess_lease.bridge_role()
    if role != lichess_lease.ROLE_PRODUCTION and not lichess_lease.dev_override():
        print(
            "=" * 72 + "\n"
            "[lichess] REFUSING TO START: this bridge runs as role "
            f"'{role}' and the deployed VM owns the bot account.\n"
            "[lichess] Two bridges on one token steal each other's event "
            "stream (429 loops / wedged bridge).\n"
            "[lichess] For intentional local testing set LICHESS_DEV_OVERRIDE=1 "
            "(the dev bridge still yields to a live production lease).\n"
            + "=" * 72,
            flush=True,
        )
        return
    lease = lichess_lease.BridgeLease(role)
    ok, reason = lease.acquire()
    if not ok:
        print(
            "=" * 72 + "\n"
            f"[lichess] NOT CONNECTING (role={role}, instance={lease.instance}):\n"
            f"[lichess] {reason}\n"
            "[lichess] The other bridge keeps the account; this process exits.\n"
            + "=" * 72,
            flush=True,
        )
        return
    print(f"[lichess] bridge lease: {reason} (role={role}, instance={lease.instance})",
          flush=True)

    def _lease_lost(why: str) -> None:
        print(
            "=" * 72 + "\n"
            f"[lichess] LEASE LOST: {why}\n"
            "[lichess] Another bridge (production wins) now owns the bot "
            "account; exiting to free the event stream.\n"
            + "=" * 72,
            flush=True,
        )
        os._exit(0)

    lease.start_renewal(on_lost=_lease_lost)

    try:
        bot = LichessBot()
        bot.status.update(lease=lease.snapshot(), force=True)
        try:
            bot.run()
        except SystemExit:
            raise
        except Exception as exc:
            bot.status.fail(f"bridge crashed: {exc}")
            raise
    finally:
        # Stop the renewal heartbeat when the bridge stops for ANY reason.
        # A leaked daemon renewal thread outliving main() calls os._exit(0)
        # when the lease goes stale -- inside pytest this silently killed the
        # whole suite mid-run with exit status 0.
        lease.stop()


def _utc_day(now: float) -> str:
    return time.strftime("%Y-%m-%d", time.gmtime(now))


# Keep this guard LAST: ``python -m chess_trainer.lichess_bot`` executes the
# module top to bottom, so anything defined below it does not exist yet when
# main() runs (a helper stranded down here once made Challenger start-up raise
# NameError with outgoing challenges enabled).
if __name__ == "__main__":
    main()
