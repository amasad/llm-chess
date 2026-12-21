# Webapp game records

Every game finished against the web app is appended to
`chess-trainer/artifacts/runs/webapp_games.bench.jsonl` (task #391) — one
`game_finished` row per game, the same append-only pattern the Lichess bot
uses in `artifacts/runs/lichess_bot.bench.jsonl`. The engine server itself is
stateless; the record is written at the moment a final position is rendered,
with an in-process dedup guard so a game is recorded once.

Row shape (plus the standard `ts`/`run` fields `run_status.append_bench`
adds):

```json
{
  "event": "game_finished",
  "source": "webapp",
  "moves": ["e2e4", "e7e5", "..."],   // full UCI move list from the start position
  "plies": 42,
  "result": "white",                  // "white" | "black" | "draw"
  "termination": "checkmate",         // python-chess Termination name (lowercase)
  "our_color": "black",               // the ENGINE's color (mirrors the Lichess rows)
  "outcome": "win",                   // engine's perspective: win | loss | draw
  "checkpoint": "commscale5_sft-...", // registry id that played (default resolved)
  "session_id": "k3j9...",            // anonymous browser-local token, or null
  "fallback_fired": false,            // did serving's random-legal fallback play any ply?
  "fallback_count": 0,                //   how many times
  "fallback_plies": []                //   at which plies (0-based indices into `moves`)
}
```

Privacy: no PII. The only identifier is `session_id`, a random token the
browser generates and keeps in localStorage purely so games from one visitor
can be grouped. `ENGINE_RECORD_GAMES=0` disables recording entirely.

## Fallback provenance (task #501)

When the engine's policy produces no legal move, serving substitutes a
fallback so the game stays playable. The browser response has always carried
that per-move as `engineFallback`; the persisted rows now carry it per game,
because a fallback move recorded indistinguishably from a model move is a
garbage training label for the on-policy harvest and quietly props up any
strength conclusion drawn from the records.

* The three fields are written **even when zero fallbacks fired** — explicit
  zeros are what make a clean game trustworthy from the row alone.
* **Absent fields mean "provenance unknown", never "fallback-free"**: rows
  written before the fields existed, and games whose in-process tracking
  chain was interrupted (a server/bridge restart mid-game), simply omit them.
  Read the fields through `game_records.fallback_info(row)` — it returns
  `None` for unknown rows and `{"fired", "count", "plies"}` otherwise, so a
  consumer cannot accidentally treat an old row as clean.
* The webapp server is stateless across requests, so per-game history is
  accumulated in-process, keyed by the game's move prefix after each engine
  move; the Lichess bridge keys the same bookkeeping by game id (surviving
  stream reconnects, not process restarts).

## Lichess bot rows

Finished bot games (`artifacts/runs/lichess_bot.bench.jsonl`) are recorded
through the same `game_records.record()` mechanism: the bench append is
unchanged (everything that read the jsonl keeps working — the bot's budget
recovery, the monitor's record line), and each row is now *also* mirrored as
its own object under `game_records/lichess_bot/`. Bot rows carry
`"source": "lichess"`, the full UCI `moves` list, and the same three
fallback-provenance fields (covering the bot's own plies), so a single
consumer can read provenance from both surfaces:

```bash
PYTHONPATH=chess-trainer python -m chess_trainer.game_records pull --run lichess_bot
```

## Games played on the deployed app

The local jsonl alone would only ever capture games played in the workspace
preview. The published app runs the same server on a deployment VM
(`scripts/prod_run.sh`) whose filesystem the workspace cannot see and which is
wiped on every redeploy — so the games that matter most (real visitors, not us
testing) would be written and then thrown away.

`chess_trainer/game_records.py` therefore gives every recorded game a second
home in object storage: `record()` appends the row locally and mirrors it, on a
daemon thread, as **its own object** under
`game_records/webapp_games/<ts>-<digest8>.json`.

One object per game, rather than mirroring the whole log the way
`dataset_registry.push_log` does, because there are several independent writers
— the deployment VM, the dev workspace, and briefly two VMs during a rolling
redeploy — that never see each other's local file. A whole-file push would let
the last writer clobber everyone else's games; immutable per-game objects
merge instead.

Before a harvest, merge the mirrored games into the local log:

```bash
PYTHONPATH=chess-trainer python -m chess_trainer.game_records pull
# --run <id> for another record (default: webapp_games)
```

`pull` is idempotent: rows are deduped by a content digest, so games this
workspace recorded (and mirrored) itself are not re-added, and the command can
be re-run freely. It fails loudly if the bucket cannot be listed rather than
reporting "0 new games". `GAME_RECORDS_OBJECT_STORAGE=0` disables the remote
copy and leaves the local jsonl untouched.

## Ingestion by the on-policy harvester

`onpolicy_sft_run.py` ingests the Lichess bot's real games by reading
`game_finished` rows from a bench jsonl and replaying moves, keeping the
positions where `our_color` was to move. Webapp rows support the same path
with less work — the moves are already in the row (UCI, standard start
position), so no export-API fetch is needed:

```python
rows = [r for r in run_status.load_bench("webapp_games")
        if r.get("event") == "game_finished"]
for r in rows:
    fb = game_records.fallback_info(r)
    if fb is None:
        continue  # provenance unknown -- do not train on it blindly
    board = chess.Board()
    want_white = r["our_color"] == "white"
    for i, uci in enumerate(r["moves"]):
        if (board.turn == chess.WHITE) == want_white and i not in fb["plies"]:
            harvest(board.fen())   # engine-to-move, and the reply was the model's
        board.push_uci(uci)
```

Dedup games by the `moves` tuple (there is no external game id). The
`fallback_info` gate is the point of task #501: fallback plies (or whole
unknown-provenance games) are excluded by reading the record, with no
inference.
