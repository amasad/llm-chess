# Calibration serialization-validation repair

Calibration attempt 1 stopped while validating opening `k07`. Its legal history
ends in `d7d5`: full-FEN rendering retains the uncapturable en-passant target,
while the frozen FEN correctly uses python-chess's default legal-en-passant
rendering (`-`). This was a serialization comparison defect, not a changed
position, policy, engine setting, move, or outcome.

Before changing the collector, its source, the local execution manifest, and a
deterministic tar of the complete attempt directory were preserved under
`initial_instruments/`. The tar was round-trip stored content-addressably; its
receipt is `calibration_attempt1.receipt.json`. The original live directory is
also retained as `artifacts/native_ceiling/calibration_attempt1_live`, while the
immutable snapshot used for adoption is
`artifacts/native_ceiling/calibration_attempt1`.

The repair tool independently validates every completed transcript and archive
receipt in that snapshot. It copies the game and receipt bytes without changing
moves, outcomes, timing, or metadata, records every old SHA in a hash-bound
`repair_adoption.json`, and starts the repaired directory with all other
attempt-1 partial evidence separated under `attempt1_incomplete/`. The collector
accepts an old-identity record only when that exact SHA is named by the mapping.
The mapping itself is content-addressed in ceiling storage and the collector
requires its round-trip receipt before accepting any adopted game.
It then continues only missing schedule entries. Thus completed games are
reused explicitly and never silently replayed.

The adopted inventory is generated from all sealed files, not the stale
eight-game state counter. At repair preparation time it contains 11 games.
Those exact games are:

- `calibration-1700-1900-k24-white`
- `calibration-1700-2000-k05-black`
- `calibration-1900-2000-k20-black`
- `calibration-1900-2100-k17-black`
- `calibration-2000-2100-k02-white`
- `calibration-2100-2300-k02-white`
- `calibration-2100-2500-k19-black`
- `calibration-2300-2500-k16-black`
- `calibration-2500-2700-k12-white`
- `calibration-2500-2900-k12-white`
- `calibration-2700-2900-k28-white`

`plan.frozen.json`, `openings.json`, the 704-game schedule, Stockfish binary,
0.05-second limit, Threads=1, Hash=16, rung endpoints, and engine policy are
unchanged.