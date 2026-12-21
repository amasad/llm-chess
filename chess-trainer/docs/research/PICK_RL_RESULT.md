# Harness-enumerated moves + verifiable-reward RL — result

**Lane:** `pick_` (isolated prefix). **Run:** `pick_rl`. **Date:** 2026-07-20.
**Status: PICK FORMAT — YES (finishes games); RL ON TOP — NO-GO (buys nothing).**

## The idea

Both dense-lane attempts died on the same wall (`DENSE_RL_NO_GO.md`): when the
model must *write* the legal-move list itself, the ~195-token trace tax
compounds a ~95% per-move legality rate into near-certain greedy forfeit. This
lane flips the objective. The **harness (python-chess) enumerates the legal
moves into the prompt** (sorted ascending UCI) and the model only has to
*choose* one:

```
...Legal moves: a2a3 a2a4 b1a3 b1c3 ... g1f3 g1h3
Best move: <move>e2e4</move>
```

Illegality disappears by construction, so the entire reward budget can go at
*strength*: a short format-teaching SFT warm-up from the best terse 10M
checkpoint's training state, then one bounded RL chunk with the verifiable
centipawn-loss-vs-best reward already proven in the RL stack.

**This is a different engine design, not an improvement of the shipped one.**
Its completion is ~100% by construction, so its numbers are a separate
policy class and are never merged with the raw greedy/majority-vote legality
benchmarks, never promoted, never the app default.

## Setup

- **Warm-up SFT:** 40k pick-format rows re-rendered from the same Stockfish-
  labeled Lichess-eval positions the 10M run trained on (`pick_data_pipeline`),
  one epoch from `SFT_INIT_FROM=scale10m_sft` (the 10M final training state) at
  LR 1e-4. Format-teaching only — the strength lives in the warm-start weights.
- **RL:** one bounded chunk of 24 steps, run as 3×8 sub-chunks with a 20-game
  pick bench between them (stop on a degrading trend: cp-loss up AND match
  score down vs the previous sub-chunk). On-policy games, cp-loss-vs-best
  reward, `RL_LR=4e-5`, opponent Stockfish skill 0.
- **Benchmark:** `pick_benchmark` — headline metrics are **avg cp-loss per
  move** and **match score** vs Stockfish skill 0 (completion is trivially
  ~100%), plus an **off-list rate** (a wrong answer: the harness substitutes a
  seeded random legal move so the game finishes, tallies the miss, and excludes
  that ply from cp-loss). Wide bench = 40 games for the verdict.

## Numbers (vs Stockfish skill 0)

| policy                    | games | match score | avg cp-loss | median cp-loss | off-list |
|---------------------------|:-----:|:-----------:|:-----------:|:--------------:|:--------:|
| pick warm-up (pre-RL)     |  40   |   0.19      |   205.6     |     36.0       |  2.9%    |
| pick RL chunk 1 (8 steps) |  20   |   0.18      |   347.0     |     36.0       |  2.1%    |
| pick RL chunk 2 (16)      |  20   |   0.15      |   223.9     |     33.0       |  2.3%    |
| pick RL chunk 3 (24)      |  20   |   0.15      |   243.9     |     40.0       |  2.7%    |
| **pick post-RL (final)**  |  40   |   0.21      |   210.3     |     41.0       |  2.9%    |

**RL delta (40-game wide bench, warm-up → post-RL): match score +0.025,
avg cp-loss +4.7.** Both are inside 40-game noise; median cp-loss actually
rose (36 → 41). The per-sub-chunk 20-game probes never showed a durable gain —
chunk 1 spiked cp-loss to 347, later chunks drifted back toward the warm-up.
The run completed all 3 chunks (no early trend stop fired), and the final
verdict is a wash.

**Reference — same lineage playing *terse* (raw-legality, DIFFERENT policy
class, shown only for context):** the 10M terse checkpoint the warm-up was
seeded from scores match **0.03–0.06** vs skill 0 on wide bench (greedy 30% /
sampled 66% completion) — because it *forfeits* most full games on an illegal
move. The pick policy scores **~0.20** on the same opponent purely because it
**never forfeits**.

## Verdict

1. **The pick format works — but only as a completion crutch, not as a
   strength gain.** Handing the model the legal list lifts full-game match
   score from ~0.05 (terse, forfeit-dominated) to ~0.20 (pick, finishes every
   game). That entire gain comes from *eliminating illegality*, exactly as the
   design predicted. The moves themselves are mediocre: avg cp-loss ~205 (a
   long tail of blunders) even though the median pick is a reasonable 36–41 cp.
   It still loses ~75% of games to Stockfish skill 0.

2. **RL on top is a NO-GO.** One bounded verifiable-reward chunk moved neither
   headline metric outside noise, matching the terse-lane finding that per-move
   cp-loss RL has nothing left to surface on the 10M base (vote7). The reward
   is already near-saturated on legal picks (mean reward ~0.85–0.90 from step
   0), so GRPO has almost no quality gradient to climb — the same saturation
   that produced lazy-but-legal collapse in the raw lanes, here with legality
   already free. **Do not invest further RL in this lane.**

3. **The residual ~3% off-list rate is notable:** even with every legal move
   printed in the prompt, the model still occasionally emits a UCI not on the
   list. So "pick from a provided list" is *not* a fully solved sub-skill for
   these weights — but it is close enough that completion is effectively 100%.

**Recommendation: close the RL investment in the pick lane.** The format is a
cheap, reliable way to get a *legal, game-finishing* engine out of weak
warm-start weights, and could be offered as a clearly-labeled
"harness-assisted" engine if a non-forfeiting opponent is ever wanted — but its
ceiling is the warm-start weights' move quality, which RL does not lift. The
strength lever remains SFT data composition / scale, not RL, and not the
prompt format. Checkpoints registered (never default): `pick_sft-*`
(warm-up) and `pick_rl-*` (post-RL).
