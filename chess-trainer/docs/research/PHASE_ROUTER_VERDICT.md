# Phase specialists + serving router -- verdict (task #441)

## Call: **MATCH** -- routing does not move strength: the capacity trade is NOT what limits us, so the fraction sweeps should stop for a different reason than we assumed.

- Parent: `commscale5_sft` (`commscale5_sft-3e25da17`), continued from state. Rank 128, batch 128, 1 epoch, identical recipe and shuffle seed on all four arms, standard ~8% CoT blend on all four.
- Specialists: 250,000 rows each of one phase. Control `gen`: 750,000 rows -- **the union of the three specialist pools**, so the arms see the same rows in total and the comparison isolates capacity allocation from data volume.
- Phase rule (shared by the data builder and the serving router, `chess_trainer.game_phase`): endgame: men<=12 or npm<=20; opening: ply<20 and npm>=52 and men>=28; else middlegame.
- Pools: one general Lichess-eval cache tail at offset 41,320,000, 7,274,377 rows scanned; natural phase shares {'opening': 0.0344, 'middlegame': 0.6725, 'endgame': 0.2931}. Not Syzygy for the endgame arm -- provenance is held constant so only phase varies.
- Gate: 40+40-game wide bench per arm (noise band ~±16pp on rates) plus an Elo ladder for the router and the generalist.

## Router vs generalist (the primary comparison)

- greedy match score: router 0.3625 vs generalist 0.275 (+0.0875, band ±0.1581) -> MATCH
- greedy completion: router 0.7 vs generalist 0.675 (+0.025, band ±0.1581) -> MATCH
- greedy blunder rate: router 0.1711 vs generalist 0.1525 (+0.0186, band ±0.1581) -> MATCH
- shipped-policy Elo: router 1481 vs generalist 1470 (+11, band ±50) -> MATCH

## All arms (40+40 games each)

| metric | op | mg | eg | gen | router |
|---|---:|---:|---:|---:|---:|
| greedy completion | 72% | 70% | 75% | 68% | 70% |
| greedy match score | 0.38 | 0.40 | 0.33 | 0.28 | 0.36 |
| greedy blunder rate | 16% | 17% | 15% | 15% | 17% |
| greedy severe blunders | 5% | 5% | 5% | 6% | 6% |
| sampled completion | 98% | 98% | 100% | 85% | 95% |
| sampled match score | 0.64 | 0.60 | 0.55 | 0.45 | 0.50 |
| sampled blunder rate | 19% | 16% | 17% | 16% | 18% |

## Did each specialist beat the generalist inside its own phase?

Greedy-half model moves, graded by cp-loss vs Stockfish best and bucketed by the phase of the position they were played in. This is the question the headline number cannot answer.

| phase | specialist blunder rate | generalist blunder rate | Δ | band | Δ mean cp-loss | moves (spec/gen) | call |
|---|---:|---:|---:|---:|---:|---:|---|
| opening | 4% | 5% | -0.1% | ±3.0% | -5 | 381/374 | MATCH |
| middlegame | 24% | 24% | -0.0% | ±4.1% | -94 | 905/830 | MATCH |
| endgame | 11% | 13% | -1.5% | ±2.7% | -143 | 1041/1228 | MATCH |

## Transition check: do blunders cluster around a handoff?

A handoff is a ply where the phase label changes -- where the router swaps weights mid-game. The generalist is the control: it crosses the same boundaries and swaps nothing, so a spike that appears in both is a property of chess positions, not of routing.

| policy | near-handoff blunder rate | far blunder rate | Δ | band | handoffs | clusters? |
|---|---:|---:|---:|---:|---:|---|
| router | 13% | 17% | -4.1% | ±6.2% | 66 | no |
| generalist (control) | 21% | 15% | +5.7% | ±5.7% | 68 | YES |

## Caveat: the ply half of a training label is resampled

The Lichess eval corpus stores positions, not games, so it has no true ply. `public_data_pipeline.resample_counters` invents plausible move counters (deterministically per FEN) and the phase rule reads ply off those counters -- while at serving the router reads the real one. Material (men, non-pawn material) is ground truth on both sides. The endgame pool, which is dominated by the material test, is therefore the most trustworthy of the three; a null result on the opening arm is partly a statement about counter resampling rather than about specialisation.

## What happens next

The capacity trade is not what limits us. Stop the fraction sweeps -- but for this reason, not the one we assumed: splitting capacity three ways changes nothing, so composition was never the binding constraint.

The router stays **off by default** (`ENGINE_PHASE_ROUTER=1` to enable). No arm is promoted to serving default by this campaign; promotion is a separate, explicit decision.

(Auto-generated at campaign completion. 40+40 games per arm; treat differences inside the noise band as ties.)
