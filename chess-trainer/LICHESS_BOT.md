# Lichess bot: the shipped engine vs. real humans

The `lichess_bot` bridge (chess_trainer/lichess_bot.py, the **Lichess Bot**
workflow) connects the shipped engine — the pinned default checkpoint under
the always-score policy, exactly what the web app plays — to a Lichess BOT
account. It accepts casual + rated standard-chess challenges, plays games
over the Bot API, and pulls the account's live rating back into
`chess-trainer/artifacts/runs/lichess_bot.json` so the engine API
(`/engine/lichess`) and the chess web app can quote
"Lichess rating vs humans: N over M games".

No opening books, no tablebases, no extra search: if the bot played anything
but the shipped policy, the rating would describe a different engine.

## One-time setup (manual, ~5 minutes)

1. **Create a fresh Lichess account** for the bot at https://lichess.org/signup.
   Use a name that makes the project obvious (e.g. `chess-llm-trainer-bot`).
   The account must have played **zero games** — the BOT upgrade is refused
   otherwise, and it is irreversible.
2. **Generate a personal API token** while logged in as that account:
   https://lichess.org/account/oauth/token/create — enable at least the
   `bot:play` scope (`challenge:read`/`challenge:write` are included in the
   bot flow). Copy the token once; Lichess never shows it again.
3. **Store it as the `LICHESS_BOT_TOKEN` secret** (never in code or chat).
4. **Upgrade the account to BOT** (irreversible; needs the token):
   ```bash
   curl -d "" https://lichess.org/api/bot/account/upgrade \
     -H "Authorization: Bearer $LICHESS_BOT_TOKEN"
   ```
5. **Verify**:
   ```bash
   PYTHONPATH=chess-trainer python -m chess_trainer.lichess_bot --check
   ```
   prints the account name and whether the BOT title is in place.
6. **Fill in the profile** (etiquette): set the bot's profile bio to name
   this project and the model behind it, e.g. "LLM chess engine trained with
   SFT on public game data — plays its raw policy, no search, no book."
7. Restart the **Lichess Bot** workflow. Without the secret it idles with a
   setup message; with it, it connects and starts accepting challenges.

## What the bridge does

* **Challenge policy** — standard chess only; rated and casual both accepted;
  no bullet (clock must be ≥ `LICHESS_MIN_INITIAL` [300s] initial with
  ≥ `LICHESS_MIN_INCREMENT` [3s] increment, or correspondence/unlimited);
  one game at a time (`LICHESS_MAX_GAMES`). Everything else is declined with
  the matching reason, never ignored.
* **Moves** — `webapp.server._engine_move`, i.e. the shipped always-score
  argmax with the same opening-variance and fallback ladder as the app.
* **Cold starts** — an engine move gets `LICHESS_MOVE_BUDGET` [240s] but
  never more than half our remaining clock. If the engine can't answer our
  *first* move of a game (GPU waking), the game is **aborted** (unrated,
  clean); a mid-game stall **resigns** rather than running the opponent's
  clock down. The bot never plays a non-policy stopgap move.
* **Draws** — accepts an opponent's draw offer only when the position is a
  claimable draw (threefold / fifty-move); never offers otherwise. It does
  not resign lost-but-legal positions — the policy plays them out.
* **Outgoing challenges (opt-in)** — off by default. With
  `LICHESS_CHALLENGE_OUT=1` the bridge also *sends* a paced stream of
  challenges to online bots (from `/api/bot/online`) so a fresh account
  accumulates rated games and the rating converges faster. Etiquette is
  built-in: at most one pending outgoing challenge at a time (cancelled after
  `LICHESS_CHALLENGE_PENDING_TIMEOUT` [120s] unanswered), an hourly cap
  (`LICHESS_CHALLENGE_MAX_PER_HOUR` [12]), a per-opponent cooldown
  (`LICHESS_CHALLENGE_OPPONENT_COOLDOWN` [6h], 24h for anyone who declined),
  a gentle backoff on consecutive declines, and challenges only go out when
  the bot is idle — incoming games always take priority. The clock
  (`LICHESS_CHALLENGE_CLOCK` [300+3], rated by default) must satisfy our own
  acceptance policy; the bridge refuses to start otherwise. Games started
  this way flow through the exact same game handler, recording, and
  reporting as incoming ones.
* **Pacing philosophy** — the binding limit is Lichess's own bot-vs-bot day
  budget (`bot.vsBot.day`, 100 games/day), not our throttles. The loop counts
  today's bot games (recovered from the bench log across restarts, so a
  restart can't hand itself a fresh budget), runs at full speed until
  `LICHESS_CHALLENGE_DAILY_RESERVE` [10] slots remain, then spreads the
  leftovers over the rest of the UTC day and pauses outright when the budget
  is gone (resuming at 00:00 UTC). Incoming *human* challenges are never
  affected — the budget only paces our own outgoing bot challenges. The
  daily count is periodically re-synced from Lichess's own game records
  (`LICHESS_CHALLENGE_BUDGET_SYNC_SECS` [15min]) because a second instance on
  the same account (a dev lease) spends budget this process never sees. The
  decline backoff is real but bounded: prod 429s (Aug 2026) showed Lichess's
  limiter judges *account history* — decline streaks feed it even at a tiny
  instantaneous send rate — so it doubles per consecutive decline
  (`LICHESS_CHALLENGE_DECLINE_BACKOFF_FACTOR` [2×]), caps at
  `LICHESS_CHALLENGE_DECLINE_BACKOFF_MAX` [15min], and the streak is
  forgotten once one full backed-off interval passes with no new decline —
  a run of auto-decliners still can't park the challenger for good (the 24h
  per-opponent decliner cooldown is what stops re-pestering). A real
  our-side HTTP 429 stops everything for the etiquette minute AND starts an
  escalating send cool-off (`LICHESS_CHALLENGE_429_COOLOFF_BASE` [5min],
  doubling on repeats within `..._WINDOW` [30min] up to `..._MAX` [1h]) —
  retrying a throttle at normal pacing only extends it. Every 429 is counted
  into the status doc (`rate_limited_429`, plus `last_429_at` and
  `cooloff_secs_left`), which the web monitor shows — that counter, not our
  own throttles, is the signal that we are pushing too hard.
* **Restart-resume** — the bridge is stateless: on start it re-streams every
  ongoing game from `/api/account/playing` and rebuilds boards from the
  server's own move lists. The win/loss record persists in the run-status doc.
* **Single-bridge lease** — the bot account tolerates ONE event-stream
  consumer; two bridges on the same token steal each other's stream (429
  loops on one side, a wedged bridge on the other). A renewable lease in
  Object Storage (`chess-trainer/lichess/bridge-lease.json`) enforces mutual
  exclusion: each bridge runs as role `production` (default on a deployment)
  or `development` (default in a workspace). The development role refuses to
  start unless `LICHESS_DEV_OVERRIDE=1`; even then it yields to a live
  production lease. Production preempts a live development lease; a stale
  lease (no renewal for `LICHESS_LEASE_STALE_SECS`) can be taken over by
  anyone. The web app's monitor shows who holds the lease, so "stale/offline"
  on one instance isn't misread while the other one is playing.
* **Reporting** — owns the `lichess_bot` run-status doc (rating, record,
  liveness) and appends one row per finished game (with the game URL, the
  serving **checkpoint id**, and the live **policy flags**) to
  `lichess_bot.bench.jsonl`. `python -m chess_trainer.status` shows it like
  any other run; `/engine/lichess` serves the compact summary to the web app.

## Auditing the games (does it *convert*?)

The record says what happened; it does not say whether it should have. The
bot's real games are the clearest evidence we have about finishing ability —
so a separate, read-only command re-analyses them with Stockfish:

```bash
PYTHONPATH=chess-trainer python -m chess_trainer.lichess_audit          # everything
PYTHONPATH=chess-trainer python -m chess_trainer.lichess_audit --max 20 # last 20 games
```

It exports the account's games from Lichess (GET only — the audit never
plays, resigns, or writes anything to Lichess), analyses every position with
the shared Stockfish pool at a fixed depth, and reports:

* **conversion** — of the games that reached **+300** (and **+900**), how many
  were actually won, and how the rest ended;
* **mate in one** — chances delivered vs missed, plus how often the bot
  *walked into* one it could have avoided;
* **blunder rate bucketed by how good the position already was** — the flat
  rate hides that the engine blunders most when it is already winning;
* a **severe-blunder taxonomy** (allowed mate / stalemate thrown / missed mate
  / hung piece / dropped pawn) and **draw mechanics** (repetition, fifty-move,
  stalemate, agreement) with the material on the board at the end;
* **performance rating** against the opponents actually faced, next to the
  official Lichess rating.

Per-game analysis is cached under `artifacts/lichess_audit/`, keyed by game id
*and* depth, so re-running after a batch of games only analyses the new ones.
The report is written to `docs/research/lichess_audit.json` (tracked, so the
walkthrough and the deployed monitor can quote it) and its headline numbers —
conversion, mate-conversion, blunder rate, performance rating — are served by
`/engine/lichess` and shown on the bot monitor page.

Because every finished game now records which checkpoint and which policy
flags played it, the report also splits by both (`by_checkpoint`,
`by_policy`), which is how a serving change is judged after the fact:

```bash
python -m chess_trainer.lichess_audit --checkpoint sft-xyz   # one model
python -m chess_trainer.lichess_audit --policy 'always_score+guards=mate+draw'
```

A filtered run prints its slice and never overwrites the shared report.

The same finishing metrics are computed by the standard bench
(`conversion_rate`, `mate_conversion_rate` next to match and blunder rates),
so a training arm can be compared on finishing ability before it is ever
served — both readouts call the same primitive, so they cannot disagree.

## Knobs

| env | default | meaning |
| --- | --- | --- |
| `LICHESS_BOT_TOKEN` | — | the BOT account's API token (secret) |
| `LICHESS_MIN_INITIAL` | 300 | minimum initial clock (s) to accept |
| `LICHESS_MIN_INCREMENT` | 3 | minimum increment (s) to accept |
| `LICHESS_MAX_GAMES` | 1 | concurrent games |
| `LICHESS_ACCEPT_RATED` / `LICHESS_ACCEPT_CASUAL` | 1 / 1 | challenge kinds |
| `LICHESS_MOVE_BUDGET` | 240 | hard per-move ceiling (s) |
| `LICHESS_BRIDGE_ROLE` | auto | `production` on a deployment, else `development` |
| `LICHESS_DEV_OVERRIDE` | 0 | let a development bridge start (still yields to live prod) |
| `LICHESS_LEASE_RENEW_SECS` | 30 | lease heartbeat period (s) |
| `LICHESS_LEASE_STALE_SECS` | 180 | takeover window after the holder stops renewing |
| `LICHESS_RATING_PULL_SECS` | 900 | rating refresh period |
| `LICHESS_CHALLENGE_OUT` | 0 | **opt-in**: send outgoing challenges to online bots |
| `LICHESS_CHALLENGE_INTERVAL` | 90 | minimum seconds between outgoing challenges |
| `LICHESS_CHALLENGE_MAX_PER_HOUR` | 12 | hard hourly cap on challenges sent |
| `LICHESS_CHALLENGE_CLOCK` | 300+3 | clock we challenge with ("initial+increment" s) |
| `LICHESS_CHALLENGE_RATED` | 1 | send rated (1) or casual (0) challenges |
| `LICHESS_CHALLENGE_OPPONENT_COOLDOWN` | 21600 | seconds before re-challenging the same opponent |
| `LICHESS_CHALLENGE_DECLINER_COOLDOWN` | 86400 | seconds before re-challenging someone who declined |
| `LICHESS_CHALLENGE_PENDING_TIMEOUT` | 120 | cancel an unanswered outgoing challenge after this |
| `LICHESS_CHALLENGE_DECLINE_BACKOFF_FACTOR` | 2.0 | pacing multiplier per consecutive decline |
| `LICHESS_CHALLENGE_DECLINE_BACKOFF_MAX` | 900 | ceiling (s) on the decline backoff |
| `LICHESS_CHALLENGE_DECLINE_STREAK_TTL` | 0 | forget a decline streak after this long (0 = one full backed-off interval) |
| `LICHESS_CHALLENGE_429_COOLOFF_BASE` | 300 | send cool-off (s) after an our-side 429 |
| `LICHESS_CHALLENGE_429_COOLOFF_WINDOW` | 1800 | 429s this close together (s) double the cool-off |
| `LICHESS_CHALLENGE_429_COOLOFF_MAX` | 3600 | ceiling (s) on the escalating 429 cool-off |
| `LICHESS_CHALLENGE_BUDGET_SYNC_SECS` | 900 | re-sync today's bot-game count from Lichess this often (0 = local only) |
| `LICHESS_CHALLENGE_DAILY_BOT_GAMES` | 100 | Lichess's `bot.vsBot.day` budget we pace against (0 = ignore) |
| `LICHESS_CHALLENGE_DAILY_RESERVE` | 10 | slots left when we start spreading sends over the rest of the UTC day |
| `LICHESS_CHALLENGE_TRIES_PER_TICK` | 5 | candidates to burn through per tick when opponents are unavailable |
| `LICHESS_CHALLENGE_MAX_RATING` | 2400 | skip bots rated above this (0 = no filter) |
