# Chapter 11 — Where we are

The previous chapters told the story of how we got here. This one is the current
state: what the live engine can and can't do, what the Elo ladder says, what the
blunder numbers look like, and what is being scaled now.

## The live engine

The chess app currently serves the **commscale5 SFT checkpoint**
(`commscale5_sft-3e25da17`): a pure supervised fine-tune on 2M rows with the
~8% grounded chain-of-thought blend that is now standard at corpus-build time,
at LoRA rank 128, served from **Tinker**. Two things about that sentence would
have surprised earlier chapters:

- **There is no RL in the shipped lineage anymore.** The outcome-reward RL
  engine on the 30M base held the default for a stretch, but its gains did not
  survive the move to the current serving policy — re-benched under it, the RL
  child lost to its own SFT parent — so the RL stage was removed from the
  release process and checkpoints are now promoted purely on SFT merit
  ([Chapter 10](10-vote-preserving-rl.md)'s postscript has the full story).
- **Fireworks serving is retired.** The full-weight merges and dedicated-GPU
  deployments were shut down in July 2026; the engine ships straight from its
  Tinker checkpoint.

Its playing style changed too. The shipped policy is **always-score argmax**:
on *every* ply the server scores each legal move with the model (teacher
forcing) and plays the model's own highest-scored legal one — one
deterministic, model-derived choice per move, never a random fallback, never a
forfeit. Greedy decoding + constrained argmax-legal rescue remains only as the
per-move degradation path if scoring fails, and a small opening-variance
softmax on the first few plies keeps games from being identical. On top of
that ranking sit the **finishing guards**: one ply of free python-chess that
plays a mate when the model's own scored moves contain one, refuses moves that
allow mate in one, and refuses to draw a position it is winning
(`FINISHING_GUARDS_VERDICT.md` — worth ~90 Elo, no retrain; a fourth "don't
hang the piece you just moved" guard was benched, cost 78 Elo, and stays off).
The live engine **cannot lose a game by producing an illegal move**; every
game reaches a real chess conclusion. (The chain-of-thought engines keep a small vote — the
constrained scorer only supports the terse move format.)

For most of this walkthrough the shipped policy was different: first a
**best-of-8 legal majority vote** with a random-legal last-ditch fallback, then
**greedy + rescue** (constrained scoring only when the greedy attempt was
illegal). The vote existed because sampling integrates over greedy decoding's
knife-edge top-1 flips ([Chapter 5](05-scaling-sft.md)); the rescue retired it
head-to-head (match score 0.31 vs 0.26 at one sample per move instead of
eight), and always-score is the natural completion of the same idea — if
constrained scoring recovers the model's best legal move when greedy misses,
let it pick the move on every ply.

Why does constrained scoring work at all? The engine's illegal attempts were
never random noise: ~86% are *pseudo-legal moves that leave the king in
check* — near-misses one legality check away from a good legal move the model
itself prefers. The greedy-vs-vote completion gap the campaigns fought over
was a **decoding artifact**, not a model-strength wall. *Unassisted* greedy
completion (70% on the current default's wide bench) remains the
model-strength axis that only training can move.

The engine also plays in public: a **Lichess bot** bridges the same webapp
move path — the identical always-score policy — onto a BOT account, so you
can challenge the shipped engine on Lichess as well as in the app.

Those public games are also the only place we can measure *conversion* rather
than move quality. `lichess_audit.py` re-analyses every game the bot has
played with Stockfish; over the first 125 games (W59/D22/L44, performance
1262):

| finishing metric | value |
|---|---|
| games reaching +300 that were won | **56%** (58 of 104) |
| games reaching +900 that were won | 80% (of 66) |
| mate-in-one chances delivered | **60%** (52 of 87) |
| blunder rate (≥100cp), all moves | 16% (severe ≥300cp: 6%) |
| severe blunder rate when *crushing* (≥+900) | **14%** — vs 3% when balanced |

The engine is at its worst exactly when it is winning: the severe-blunder rate
in crushing positions is more than four times the rate in balanced ones, which
is why nearly half the won positions leak away (19 threefold repetitions, 2
stalemates). Match rate and blunder rate never showed this — they grade moves
in isolation, and a won game thrown away is made of individually reasonable
moves. Conversion and mate-conversion are now reported by the standard bench
too, so a training arm can be judged on finishing before it is ever served.

Finishing has since been attacked from both sides, with one clear winner. The
serving-side guards fixed the mate half for free — mate-in-one is now **100%**
on the bench, up from 60% in the audit above. The training side did not: a
one-chunk RL experiment with a purpose-built conversion reward, trained on a
corpus of nothing but won positions, tied its SFT parent on the wide bench,
shaved the crushing-position blunder rate (10.7% → 8.4%) only to hand it back
one bucket lower, and lost the 1500-rung Elo score outright (0.46 → 0.27, the
comparison's only significant number). It was not promoted; the story is in
[Chapter 10](10-vote-preserving-rl.md) and
[research/CONVERSION_RL_VERDICT.md](research/CONVERSION_RL_VERDICT.md).

## Where it sits on the Elo ladder

The Elo ladder (`elo_ladder.py`, [Chapter 4](04-eval.md)) plays the shipped
policy against calibrated Stockfish opponents and fits a single literature-comparable
rating. The current default and its notable predecessors:

| checkpoint | Elo | 95% CI | notes |
|---|---|---|---|
| 10M SFT base | 988 | 864–1092 | below 1320 floor; vote-era policy |
| 10M outcome-RL merge | 933 | 789–1050 | below 1320 floor; vote-era policy |
| Vote-preserving RL v11 (Tinker) | 1139 | 1084–1192 | rated under the retired vote |
| Outcome-RL on 30M base (previous engine) | 1061 | 1004–1116 | rated under greedy+rescue |
| Commscale5 SFT (pre-guard policy) | 1433 | 1381–1485 | on-ladder, always-score policy |
| **Commscale5 SFT (live engine)** | **1523** | 1470–1576 | always-score **+ finishing guards** |

The live engine is the first to sit comfortably *above* the 1320 calibration
floor — a real on-ladder rating against opponents Stockfish deliberately
plays at strength, not an extrapolation below the scale. The jump from the
~1060–1140 lineage of the previous engine reflects both stronger weights and
the always-score policy; ratings measured under different shipped policies are
not directly comparable, which is why the ladder discards rather than merges
old-policy rungs. The remaining gap to ChessLLM's published 1788 is ~265
points — real, and mostly a data question: ChessLLM trained on tens of
billions of tokens.

The Elo scoreboard rendered on this page ([Chapter 4](04-eval.md)) updates
automatically whenever a new ladder run completes and the site is rebuilt, so the
number above may already be out of date. Treat the live scoreboard in Chapter 4 as
the authoritative figure — and the benchmark table (not bundled) as the complete,
always-current record of every checkpoint's measured results.

## Blunder rates

A blunder bench (`bench_ckpt.py`) grades the model's *played* legal moves —
greedy and sampled, fallback excluded — by their centipawn loss against
Stockfish's best: ≥100 cp loss is a blunder, ≥300 cp loss is severe.

Current default (commscale5 SFT, 50+50 wide bench):

| policy | blunder rate | severe-blunder rate | completion | match score |
|---|---|---|---|---|
| greedy | 15.0% | 5.1% | 70% | 0.34 |
| sampled | 16.7% | 5.4% | 100% | 0.62 |

About one in six or seven legal moves is still a blunder, and roughly one in
twenty is catastrophic — hanging a piece for nothing, or walking into a forced
mate. Both rates are down from the previous engine's ~19–22% / ~6–7% baseline,
and they are the target the next rounds of data composition must keep moving.

## The completion wall — and where it comes from

The shipped engine finishes every game (constrained scoring removed forfeits
entirely), and unassisted greedy completion — the model-strength axis the
harness does not touch — now sits at 70%. The gap between "legal" and
"strong" is data:

- **ChessLLM** (a 3B model) reaches **1788 Elo** after ~20B tokens of pure SFT —
  orders of magnitude more than our epochs.
- Their biggest single lever was **long-round (endgame) data**, worth +350 Elo —
  and now that every game reaches its conclusion, the engine regularly plays
  endgames it hasn't been shown how to convert.

The implication is straightforward: more data and better composition are the levers,
not a cleverer algorithm.

## What is being scaled now

The frontier is **SFT data scale and composition**. The current default came
from the *commscale* lineage — terse corpora carrying the ~8% grounded
chain-of-thought blend (the human-commentary CoT slice proved the strongest
free regularizer). That blend is now settled on both of its knobs for the way
corpora are actually built — as continuations from a trained parent: **8% is
the peak fraction**, and **where the commentary sits does not matter** — a
commentary-first stage and a front-weighted decaying dose both failed to beat
plain interleaving at an identical token budget, so the only commentary lever
left in that regime is *supply*. Ordering from a *fresh base* has since been
measured too, at 1M rows per arm from an untrained 8B: the commentary-first
stage tied plain interleaving on sampled completion and the front-weighted
decay came in **below** its noise band, so placement is not a lever there
either and one ordering is actively worse (see
`docs/research/COTORDER_VERDICT.md` and `COTORDER_FRESH_VERDICT.md`). The
retired lanes
are retired for cause: vote-preserving
and outcome-reward RL (gains didn't transfer to the shipped policy), value
distillation (flat scaling at this budget), and Fireworks serving (unused
after the Tinker default). Promotion is mechanical now: wide always-score
bench plus an Elo ladder run, and the pinned default only moves when both
agree.

The blunder-rate bench exists specifically to track whether the blunder
percentages fall as the base gets stronger. The expectation: more SFT data,
especially endgame composition, keeps driving blunder rates down and the
on-ladder Elo up.

## The honest picture

The engine is far stronger than any general chat model at chess — it finishes
every game and now holds a calibrated ~1520 Elo. That is genuine club-beginner
territory: a casual player will lose to it, and a ~1400 club player finally
has a real game on their hands rather than a walkover. It is still no match
for a strong club player or any real engine, and its one-in-six blunder rate
is what separates it from the next rating band. The interesting question is
unchanged: can we keep moving the blunder rate and the Elo at this pace?

The scaling curve says yes. Data is the lever, and there's a lot of it.

Next: [Appendix A — Chain-of-thought: a good idea that hasn't won (yet)](appendix-a-chain-of-thought.md).
