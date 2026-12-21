# Finishing guards: converting won games at serving time (task #386)

## The motivating audit

A Stockfish depth-12 audit of **all 94 Lichess games** (every one of our 3,802
moves) said the engine's problem is not legality, time, openings or shuffling.
It is **finishing**:

- it reached a winning position (≥ +300) in **75 of 94 games** and won only
  **57%** of them — 22 losses and 14 draws came out of won positions;
- it had **mate in one available 59 times and played it 26 times (44%)**;
- it stalemated one won game and repeated positions where it had a forced mate;
- blunder risk was *highest* while winning: **29.5%** of moves played in
  forced-mate positions lost ≥100cp, and it played a **median of 15 more moves**
  after first reaching +900 — every extra move in a won game is another blunder
  roll;
- **36%** of severe blunders were "hung the piece we just moved";
- the merged draw guard (task #373) worked — no post-deploy repetition draws
  while materially ahead — but only fired at ≥ +4 **material**, and the Lichess
  bridge separately accepted *any* claimable draw offer, including one game at
  +10 material in a won position.

Every one of those is a **one-ply fact** python-chess can check for free at
serving time. This task adds the safety net and measures it.

## What ships

`evaluate.finishing_guard_keep(board, candidates)` — one hook inside
`constrained_terse_argmax` (both the Tinker `compute_logprobs` and the
Fireworks echo-scoring branch), so every consumer of the shared move path gets
it: the webapp, the Lichess bridge, the Elo ladder and the argmax benches.

It runs four stages over the model's **own scored legal moves**. A stage may
only *narrow* the candidate set — no move is ever invented, and when no stage
narrows anything the ply is byte-identical to the unguarded argmax:

| stage | flag (default) | what it does |
|---|---|---|
| mate delivery | `ENGINE_MATE_GUARD` (**on**) | if any candidate is mate in one, rank only the mating moves |
| mate avoidance | `ENGINE_MATE_GUARD` (**on**) | drop candidates that allow the opponent mate in one, while a safe alternative remains |
| draw avoidance | `ENGINE_DRAW_GUARD` (**on**) | in a winning position, drop candidates that draw or hand over a claimable draw (task #373, widened below) |
| hang filter | `ENGINE_HANG_GUARD` (**off**) | drop candidates whose moved piece can be captured for free next ply — **benched, falsified, left off**; see below |

Every stage steps aside when it has nothing safe to offer (every candidate
mates → ranking unchanged; every alternative allows mate → keep the draw; every
candidate hangs → filter nothing), which is what makes the guards safe to ship
without touching training.

**The widened winning test** (`winning_for_side_to_move`) no longer depends on
material alone. The side to move counts as winning when *any* of:

1. it has a **mate in one** on the board (the audit's stalemate-in-a-won-game
   and repeat-with-mate-available cases);
2. material ≥ `ENGINE_DRAW_GUARD_MATERIAL` (default +4), as before;
3. the opponent is **confined** to ≤ `ENGINE_DRAW_GUARD_CONFINE` (default 2)
   legal replies while we are not worse on material — a mating attack with
   level material, which the material-only test missed.

No engine calls, no search, no books: one ply of python-chess per candidate.
Measured cost is ~7–12 ms per ply against ~1.2 s of network scoring per move.

**Lichess draw offers.** The bridge now answers an offer with the *same*
winning test the picker uses: **decline** (`/draw/no`) while we are winning,
**accept** a genuinely claimable draw otherwise, and otherwise play on (which
declines implicitly, as before). Each decision is logged and recorded on the
game's bench row (`draw_offers`), so an agreed draw is explained instead of
hidden.

**Disclosure.** `shipped_policy_report()` (and therefore `/engine/health`)
reports every flag; the Elo ladder's policy label carries the live guard set,
so a rating earned under a different safety net is never quoted for this one —
adding the guards forced a full six-rung replay rather than reusing cached
rungs.

## Targeted check: the guards change exactly the moves they target

Same checkpoint, same positions, guards off vs on. Every ply of the 50-game
guards bench where a guard *could* matter was re-asked with all guards disabled
(`scripts/finishing_guard_replay.py`, results in
`finishing_guards_replay.json`):

| measurement | unguarded argmax | shipped (guards on) |
|---|---|---|
| mate in one played, when available (29 plies) | **19/29 (66%)** | **29/29 (100%)** |
| walked into mate in one, when a safe alternative existed (60-ply seeded sample) | **7/60 (12%)** | **0/60 (0%)** |

The unguarded model *finds* most mates on its own — 66%, well above the 44% the
Lichess audit measured against real opponents — but it still threw away one
mate in three, and one ply in eight of the risky sample handed the opponent a
mate that a safe alternative would have avoided. Both are now zero-cost fixes.

## Bench: each arm at standard size

50-game wide argmax bench (`WIDE_BENCH_ARGMAX=1`, the shipped always-score
policy, vs Stockfish skill 0) on the shipped default `commscale5_sft-3e25da17`.
Each arm pins **all** guard flags (`evaluate.GUARD_ARMS`), so no arm inherits a
stray env var:

| metric | baseline (shipped before #386) | guards (mate + widened draw) | hang (guards + hang filter) |
|---|---|---|---|
| completion | 100% | 100% | 100% |
| match score | 0.72 (W29/D14/L7) | **0.75** (W29/D17/L4) | **0.78** |
| blunder rate | 15.93% | **15.75%** | 17.15% |
| severe blunders | 5.35% | 4.94% | **4.52%** |
| avg game plies | 114.3 | 120.4 | 102.4 |
| fallback rate | **0.87%** | 1.06% | 1.52% |
| guard fires | — | 107 mate, 9 draw | 42 mate, 7 draw, ≥921 hang |

Baseline = the registry's `wide_bench_argmax` (run 2026-08-02, material-only
draw guard, no mate guard). Guards = `wide_bench_argmax_guards`
(2026-08-02T18:07→20:23Z). Hang = `wide_bench_argmax_hang`
(2026-08-02T20:25→22:20Z; the hang guard fired on ~37% of plies — a lower
bound, since a mid-run reap cleared part of the console).

The guards arm beats the baseline on every headline metric. The hang arm is
**mixed**: better match score and fewer severe blunders, but *more* ordinary
blunders and more fallback fires. And it is genuinely inside the noise floor —
the same arm was benched twice (a reap forced a resumed second pass over part
of the field) and the two passes disagreed by 0.03 match score and 2pp of
blunder rate, about the size of the gap being argued over (SE of a 50-game
match-score difference ≈ 0.065).

The audit's own lesson is that a filter which looks good on aggregate move
quality can still be suppressing the sacrifices that win games — the
anti-blunder *training* lane was falsified exactly that way. So the hang arm
was not shipped on the bench; it went to the ladder (300 games, six opponent
strengths) as the tiebreak.

## The hang filter loses: flag stays off

Same checkpoint, same six rungs, 50 games each, guard arm `hang`
(registry `elo_ladder_hang`):

| rung | shipped (mate + draw) | hang arm |
|---|---|---|
| sfmix-20 | 0.98 | 1.00 |
| sfmix-10 | 0.94 | 0.95 |
| 1320 | **0.66** | **0.53** |
| 1500 | **0.46** | **0.33** |
| 1700 | 0.29 | 0.22 |
| 1900 | 0.22 | 0.15 |
| **ladder Elo** | **1523 (CI 1470–1576)** | **1445 (CI 1393–1498)** |

The hang filter is **−78 Elo**. It wins slightly against the weakest opponents
(who hang pieces back) and loses badly from 1320 up, exactly where tactics
decide games. The 50-game bench vs Stockfish skill 0 pointed the other way:
shorter games and fewer *severe* blunders bought a *worse* player, because a
move whose piece can be captured is very often the right move — a sacrifice, a
trade the opponent cannot take, a check, or the only defence. Filtering ~37% of
plies removes those too.

**Verdict: `ENGINE_HANG_GUARD` stays off** (default `0`). The code and its
tests stay in the tree as a documented negative result — the arm can be rerun
with `WIDE_BENCH_ARM=hang` / `ELO_GUARD_ARM=hang`, but nothing should turn it
on without beating 1523 on the ladder. This is the second falsification of the
same idea: the anti-blunder *training* curriculum (BLUNDER_CURRICULUM_VERDICT)
also failed to buy strength by avoiding hangs.

The shipped configuration is therefore **mate guard + widened draw guard**.

## Conversion metrics

`bench_forensics` now tallies **conversion** from the archived per-game records
(python-chess only — a material proxy, no engine calls), so any arm can be
compared on finishing and not only on move quality:

| metric | Lichess audit (before, real opponents, Stockfish depth 12) | shipped guards bench (after, 50 games vs SF skill 0, material proxy) |
|---|---|---|
| games reaching a winning position | 75/94 | 34/50 |
| converted to a win | **57%** | **79%** (W27/D5/L2) |
| mate in one played when available | **44%** | **100%** (29/29) |
| stalemates delivered while ahead | 1 | 0 |
| moves played after the position was crushing | median 15 (after +900) | median 8 (after +9 material) |

The two columns are **not the same experiment** — different opponents,
different thresholds (centipawns vs material), and the bench's 200-ply cap
turns 5 of its won positions into "draws while winning" that a real game would
have played out. The honest same-harness before/after is the targeted replay
above; this table is the audit's own metrics recomputed on the arm that ships,
so the next audit of real games has a like-for-like number to move.

## Elo re-rating

The shipped configuration was re-rated on the full ladder (six rungs × 50
games, all replayed under the new policy label, zero fallback games):

| | before (#373 draw guard only) | after (finishing guards) |
|---|---|---|
| ladder Elo | 1433 (95% CI 1381–1485) | **1523 (95% CI 1470–1576)** |
| policy label | shipped argmax-legal on every move (always-score) | shipped argmax-legal on every move (always-score) + finishing guards (mate, draw) |

Per rung (W/D/L): sfmix-20 49/0/1 · sfmix-10 46/2/2 · 1320 29/8/13 ·
1500 17/12/21 · 1700 11/7/32 · 1900 9/4/37.

+90 Elo from a serving-side change with no training, though the confidence
intervals overlap slightly (1470 vs 1485), so read it as "clearly not a
regression, most likely a real gain" rather than a precise +90.

## Unit tests

`tests/test_finishing_guards.py` (31 tests, with `tests/test_draw_guard.py`):
mate delivery beats a higher-scored quiet move; mate delivery outranks draw
avoidance; mate-allowing candidates dropped only while a safe alternative
exists; quiet positions are a no-op (identical ranking); the widened winning
test (mate-in-one branch, material branch, confinement branch isolated with
`ENGINE_DRAW_GUARD_MATERIAL=100`); stalemate-while-winning avoided; hang filter
on/off, all-candidates-hang, check-exempt, even-trade and king-move cases; arm
pinning and unknown-arm `SystemExit`; the policy label text; and the bridge's
draw-offer test agreeing with the picker's.

## Caveats and scope

- **One decoding mode.** The plan asked for both decoding modes per arm. The
  guards only exist in `constrained_terse_argmax` (the shipped always-score
  path), so greedy and sampled benches are no-ops by construction and would
  have cost ~5 h of wall clock per arm to re-measure unchanged numbers. Each
  arm was benched at standard size in the mode that ships.
- **Material proxy.** Bench conversion uses material, not centipawns; the
  Lichess audit used Stockfish. The planned conversion-audit task replaces the
  proxy with real evaluations against real opponents.
- **No conversion tally for the hang arm.** Its per-game archive holds only the
  games played after a mid-run resume: the archiver replaces the previous
  archive instead of appending, so a reaped-and-resumed bench keeps only its
  last session's records. Its headline bench numbers (from the run doc) are
  complete; only the post-hoc conversion tally is missing, and the ladder
  settled that arm anyway.
- **Ladder tiebreak, not bench tiebreak.** Reading the hang arm off the 50-game
  bench would have shipped a −78 Elo regression. Serving-side arms that change
  which moves are *reachable* need the ladder before they ship.
- **Serving-side only.** No training run, dataset change or model swap; the
  policy is still the model's argmax over its own scored legal moves.
- **Deployment.** The guards are live for the workspace engine, the Lichess
  bridge and the benches. The published app picks them up on its next publish.
