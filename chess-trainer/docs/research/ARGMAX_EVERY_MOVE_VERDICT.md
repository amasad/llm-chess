# Argmax-legal on every move vs the shipped greedy+rescue policy

**Question.** The shipped policy is greedy (1 sample @ T=0) + constrained
argmax-legal rescue on illegal moves only. Token-by-token greedy decoding does
not maximize sequence logprob, so echo-scoring every legal move on EVERY ply
and playing the argmax can pick a different (possibly better) move even when
greedy is legal. Is that a free strength gain?

**Setup.** 50-game wide bench, shipped default `rl-03569907` (vote11 outcome-RL
full-weight merge on Fireworks), vs Stockfish skill 0, same suite as the
greedy+rescue h2h bench. Runs: `widebench_argmax_rl-03569907` vs
`widebench_h2h_rl-03569907` (greedy arm).

## Results

| metric | greedy+rescue (shipped) | argmax-legal every move |
|---|---|---|
| completion | 100% | 100% (by construction) |
| match score | 0.31 | **0.41** |
| blunder rate (>=100cp) | 21.0% (2881 moves) | **16.8%** (3508 moves) |
| severe (>=300cp) | 7.0% | **5.8%** |
| avg game plies | 115.4 | 140.4 |
| greedy-illegal plies | 14.8% (rescue fires) | 13.3% |
| divergence vs legal greedy | — | **36.0%** (1095/3041 plies) |
| inference cost / move | ~1 gen + rescue echo on ~15% (~4 calls avg) | ~21 echo calls (73,815 total) |

The blunder-rate gap is the solid signal (~3000 graded moves per arm, SE ~0.7pp
→ >4σ); the +0.10 match score on 50 games (~1.4σ) points the same way. The
policy diverges from legal greedy on over a third of plies — greedy decoding
really is leaving sequence-logprob (and strength) on the table.

## Verdict

**Adopt for the live app** — SHIPPED (task #265). ~5× the per-move inference
cost of greedy+rescue, but echo-score calls run concurrently (measured ~1.2 s
per warm move on the live server), and the strength gain is real at zero
training cost. The webapp plays always-score on every terse ply behind the
`ENGINE_ALWAYS_SCORE` switch (default on; `=0` restores greedy+rescue; scoring
failures and River checkpoints degrade to greedy+rescue per-move). The Elo
ladder reads the same switch and labels rungs
`shipped argmax-legal on every move (always-score)`, so ratings recorded under
the old policy are replayed, never mixed. Benches keep reporting greedy+rescue
(and plain greedy) for lineage comparability.

Reproduce: `echo 'rl-03569907 argmax fireworks' > chess-trainer/artifacts/.arm-wide-bench`,
restart the Wide Bench workflow (`WIDE_BENCH_ARGMAX=1` path in `wide_bench.py`,
policy in `evaluate.argmax_legal_policy`).
