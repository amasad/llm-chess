# Repetition-averse draw guard (task #542) — verdict: SHIP (ladder MATCH)

## The gap
Task #530 let the draw guard steer in winning positions, but its "winning"
test was material-based (+4 pawns, `ENGINE_DRAW_GUARD_MATERIAL`) plus a
confine term. The Lichess audit's repetition draws from >= +300cp positions
all happened at **-1..+2 pawns of material** (positional wins, attacks, a
runaway passer) — the guard never fired in any of them, and Lichess
adjudicates threefold at the 3rd occurrence.

## The fix (serving-side, no engine eval)
Two new terms in `winning_for_side_to_move` (chess_trainer/evaluate.py):

- **ahead on material** — balance >= `ENGINE_DRAW_GUARD_SOFT_MATERIAL`
  (default 1 pawn; `off` disables). Being a pawn up is reason enough to
  refuse to hand the opponent a claimable draw.
- **pawn race won** — our most advanced passed pawn on the 6th relative rank
  or beyond, two or more ranks past the opponent's best passer, while at most
  2 pawns down (`ENGINE_DRAW_GUARD_PAWN_RACE=0` disables).

The terms are part of `finishing_guard_label()` (`draw/soft1/race`) so ladder
rung caches never silently mix winning tests. The Lichess bridge shares the
test, so the bot also declines draw offers when a pawn up.

## Replay evidence (docs/research/DRAW_GUARD_REPLAY.json)
`python -m chess_trainer.draw_guard_replay` replays every audited drawn game
and asks, at each ply where our move handed over a claimable draw, whether
the winning test fires before (pre-#542 flags) and after (defaults):

- **>= +300cp repetition draws: 0/4 before -> 4/4 after** (position-101 +723 via
  the pawn-race term; position-130 +578, position-266 +320, position-271 +314 via the
  soft-material term).
- Draws that *saved* lost positions: 0/28 fire before, 1/28 after — the one
  fire is position-112 (+1 material but -333cp), the audited known cost:
  statically, +320cp at +1 pawn and -333cp at +1 pawn are indistinguishable.
  The trade is ~3-4 kept wins vs 1 lost saving draw.
- One neutral extra fire: position-082 (+120cp, +1 material) — playing on in a
  mildly better position.

## Ladder gate (docs/research/guard_ab_results.json)
`chess_trainer.guard_ab` (armed via `.arm-guard-ab` through the Elo Ladder
workflow) rated the pinned default `commscale5_sft-3e25da17` under both arms,
40 games x rungs 1320/1500/1700/1900, concurrent lanes, no registry
annotation:

| arm | flags | Elo |
| --- | --- | --- |
| guards (shipped #386-#542) | soft=off, race=0 | **1439** (95% CI 1373-1503) |
| repdraw (this task) | soft=1, race=1 | **1399** (95% CI 1332-1465) |

Delta -40 Elo with heavily overlapping CIs -> **MATCH**. Unlike the hang
filter (which lost 78 Elo and was flagged off — see
FINISHING_GUARDS_VERDICT.md), the ladder shows no resolvable cost, and the
ladder's Stockfish opponents rarely offer the +300cp-repetition shape this
guard targets; the audited Lichess draws are direct evidence of the benefit.

## Decision
Ship with defaults on (`ENGINE_DRAW_GUARD_SOFT_MATERIAL=1`,
`ENGINE_DRAW_GUARD_PAWN_RACE=1`); the `guards` arm in `GUARD_ARMS` pins them
off so historical comparisons stay honest, and the new `repdraw` arm is the
current shipped policy. Re-audit live games after the next publish (task
#544) to confirm the repetition draws actually disappear.
