# Chapter 5 — Scaling SFT with public data: breaking the completion wall

Every campaign so far has run into the same wall: the engine plays a handful of
sensible moves, then emits an illegal one and **forfeits mid-game**. The previous
default at the time of this work still forfeited ~95% of its games, and Chapter 9
showed that piling on *RL steps* does not fix it — legality is a **data** problem,
not a reward-shaping one. The ChessLLM literature agrees: a 3B model reaches ~1788
Elo with pure SFT once it sees enough labelled positions, and its long-round
*endgame* data is the single biggest lever for finishing games.

This chapter tests that hypothesis directly, on a strict budget: **no self-play,
no Stockfish self-scoring, no RL, no chain-of-thought.** Just *more, better-composed
supervised data — pulled entirely from public sources* — and a bigger LoRA adapter.
It then keeps pulling that lever until the engine finishes 70% of its games under
the shipped policy.

## The recipe: two public sources, one format

Both sources emit the exact `(prompt → best-move)` rows the terse SFT trainer
already consumes, so `sft_train` needed **zero changes** — only new *sources* of
labels.

| source | module | what it gives | rows |
|---|---|---|---|
| **General corpus** | `public_data_pipeline.py` | Deep-Stockfish best moves streamed from the public **Lichess evaluations DB** (CC0). The first move of the best PV *is* the label — downloaded, not computed. | 60,000 |
| **Endgame slice** | `tablebase_pipeline.py` | **Perfect Syzygy tablebase** labels for generated ≤5-man positions. Each move ranked by WDL, tie-broken by DTZ (win → convert fastest; loss → resist longest). ~75% winning-to-move, to teach *conversion*. | 20,000 (25%) |

`build_public_corpus.py` streams, dedupes by FEN, and reports composition. The
combined 80k-row corpus spans the whole game: a piece-count histogram from 3-man
(5.8k rows) through full 32-man opening positions (8.2k rows), with **31k
positions at ≤7 men** — the endgame density the human-game corpus is thin on.

Key data facts learned building this (see `public_data_pipeline` / `tablebase_pipeline`):

- Lichess eval FENs carry only **4 fields** (no move clocks); they must be
  normalised before python-chess will parse them.
- The public positions have no move history, so every prompt renders
  "Moves so far: (none)". That is a *feature*: a FEN is a complete snapshot, and
  legality/best-move depend only on the current position — matching the paper's
  FEN-only recommendation.
- Syzygy tables live at `tablebase.lichess.ovh/tables/standard/3-4-5-wdl/` and
  `.../3-4-5-dtz/` (split WDL/DTZ dirs), a fast ~1GB one-time download.

## First scale run (80k rows): data doubles completion

| checkpoint | greedy completion | greedy forfeit ply (median / avg game len) | sampled completion | sampled forfeit ply (median) |
|---|---|---|---|---|
| **Baseline** (prod_div SFT) | 0% | 8.5 / 9.8 | **10%** | 27.5 |
| **Arm G** (60k general) | 0% | 13.0 / 13.6 | **20%** | 32.5 |
| **Arm G+E** (60k + 20k endgame) | 0% | 13.5 / **14.3** | **20%** | 30.5 |

Match score was **0.00 across the board** — every arm still *loses* to Stockfish
skill 0 even when it finishes. That is expected and important: SFT-at-scale buys
**legality and survival, not winning strength**. So the honest signal is
completion rate and forfeit ply (per the eval discipline from Chapter 4), not the
win/draw score.

**What the general corpus bought:** going from ~3k-position SFT baseline to 60k
public positions, sampled completion doubled (10% → 20%) and greedy games got ~40%
longer before the first illegal move (median forfeit ply 8.5 → 13). That is a
clear, reproducible win from *downloaded* labels alone — no self-play, no Stockfish
worker pool.

**What the endgame slice bought (at this scale): almost nothing extra.** Adding the
20k Syzygy endgame rows on top of the general corpus did not improve whole-game
completion. The reason is a **reachability** problem: the engine forfeits in the
opening/middlegame (median forfeit ply ~13), so it almost never *reaches* a ≤5-man
position where perfect endgame technique could pay off. The tablebase slice is
correct data and will matter — but only once the general corpus pushes the forfeit
point deep enough into the game.

## Does RL on top of this base help? (No — it trades diversity for greedy)

A natural follow-up: warm-start the RL legality campaign from *this* stronger base.
We ran the v3 RL recipe unchanged (30 on-policy cp-loss steps, `RL_INIT_FROM=pub_ge_sft`)
and benchmarked all three checkpoints on one harness (20 games vs SF skill 0):

| checkpoint | greedy completion (forfeit ply) | sampled completion (forfeit ply) |
|---|---|---|
| Public-SFT base (`pub_sft-bf40fdff`) | 0% (14.0) | **5% (33.0)** |
| Default v3 RL (`rl-0fe33540`) | 0% (17.0) | 5% (19.0) |
| **Public-SFT + 30-step RL** (`rl-c71b14e0`) | 0% (**15.0**) | **0% (18.5)** |

**RL is not additive here.** It nudged *greedy* survival up but **collapsed the
sampled diversity** that was this base's whole advantage — sampled completion fell
5% → 0% and sampled forfeit ply 33 → 18.5. The stronger base does **not** make
the cp-loss RL recipe pay off; the completion lever stays *more/deeper SFT data*,
not more greedy RL.

## Keep pulling the lever: the 2×2 ablation at scale

Chapter 9 established the direction; this section answers how far it goes by
systematically attributing the gains to data volume and adapter capacity.

Two things changed between the 80k-row engine and the first 1M-row engine at once:
the corpus grew ~12× *and* the LoRA rank doubled (64 → 128). To know which
mattered — and whether more of either still pays — we ran three lanes alongside
the existing result:

| lane | corpus | rank | what it isolates |
|---|---|---|---|
| `ab_rank` | 80k general + 20k Syzygy | 128 | **capacity without data** |
| `ab_data` | 1M general (1.02M rows) | 64 | **data without capacity** |
| `scale2m` | 2M general + 40k Syzygy (2% endgame) | 128 | **both, doubled again** |
| *(reference)* | 1M + 20k Syzygy | 128 | the first scale-up result |

Everything else held fixed: same Qwen3 base, 1 epoch, batch 128, LR 2e-4, and
**20 greedy + 20 sampled games vs Stockfish skill 0** as the benchmark.

## The 2M verdict table

| run | corpus | rank | greedy completion | sampled completion |
|---|---|---|---|---|
| original scale | 1M general + endgame | 128 | **25%** | 50% |
| `ab_rank` | 80k + 20k Syzygy | 128 | 0% | 5% |
| `ab_data` | 1M (1.02M rows) | 64 | 5% | 60% |
| `scale2m` | 2M + 40k Syzygy | 128 | 10% | **70%** |

Three attributions fall straight out:

- **Capacity without data is worthless.** `ab_rank` gave the 80k corpus double the
  adapter and got *nothing* — 0% greedy, 5% sampled. The rank-128 adapter is not
  where the 1M-run's gains came from.
- **Data without capacity gets most of the way.** `ab_data` at rank 64 reached 60%
  sampled completion — within striking distance of the flagship — off the corpus
  alone. Data is the lever; the adapter just has to be big enough not to be the
  bottleneck.
- **Doubling data moved only the sampled policy.** 1M → 2M took the shipped sampled
  vote from 50% → 70% (and pushed its median forfeit ply to 44.5, average game to
  51.6 plies). Greedy went *down*, 25% → 10%. More data keeps buying the policy
  players actually face; it does not buy deterministic decoding.

## Greedy is a knife-edge, not a capability

That greedy regression deserves its own section, because the mid-training
trajectory explains it. The bench watcher's `scale2m` timeline:

| step | greedy completion | greedy median forfeit ply | sampled completion | sampled forfeit ply |
|---|---|---|---|---|
| 250 | 0% | 2.5 | 0% | 32.5 |
| 1,250 | 0% | 13.0 | 75% | 52.0 |
| **8,000** | **25%** | 51.5 | 25% | 43.0 |
| **11,000** | **25%** | 58.5 | 100% | *(no forfeits)* |
| 15,000 | 12.5% | 34.0 | 0% | 44.5 |

Greedy completion hit **25% twice mid-epoch** — exactly matching the original scale
run's final number — and had **decayed by the end of training** (10% at the final
20-game bench). Meanwhile sampled completion, for all its point-to-point noise,
trends unmistakably upward and lands at its best-ever value on the big final bench.

The reading: **greedy decoding is a knife-edge**. A single top-1 flip at any ply
kills a greedy game, so greedy completion wanders as the argmax reshuffles under
continued training — it is not a capability that accumulates with data. The sampled
best-of-N vote integrates over that noise, which is why it (and only it) scales.
At the time this vindicated shipping the sampled vote, and it remains a warning
against ever selecting checkpoints on greedy numbers. (A later result reframed
the knife-edge itself: most illegal greedy attempts are near-misses that a
constrained legality check can recover, which eventually let constrained
scoring — first greedy + rescue, now always-score argmax on every ply —
replace the vote entirely — see [Chapter 11](11-where-we-are.md).)

## Ops post-mortem: the run that lied about its own length

Two things went wrong operationally, and both are worth recording.

**The recorded wall-clock was fiction.** The registry says `scale2m` trained for
5.31 hours. The true wall-clock was **~16.8 hours**. The gap: two container crashes
forced resumes, and the `train_time_hours` metric is a *per-process* timer, so it
only counted the final resumed process. Resume-safe training needs resume-safe
*metrics*; a timer that resets on crash silently under-reports by 3× and would have
poisoned any future throughput comparison.

**Concurrency saved nothing and cost 3.3× throughput.** The lanes ran concurrently
against one training backend. In the contended window, `scale2m` crawled at ~530
steps/h; once it ran solo it cruised at **~1,750 steps/h** (peaks ~2,600). The
lanes shared a throughput budget; interleaving them bought zero calendar time and
made every lane slower. Sequential lanes from now on.

## Where this leaves us

The scale campaign answered its question: **data scales the shipped policy** — 70%
sampled completion is the strongest engine yet on the axis players experience — but
it is running out of cheap runway:

- **We are ~2 orders of magnitude below the published regime.** Our epoch was ~200M
  tokens; ChessLLM's pure-SFT 3B model reaches **1788 Elo at ~20B tokens**. At
  that distance, match score 0.0 is not a surprise — it is the expected reading on
  their curve.
- **Composition is the untouched lever.** The same paper attributes **+350 Elo to
  long-round endgame data** — and our corpus is 2% endgame. At 70% sampled
  completion with forfeits pushed past ply 44, the endgame slice can now start to
  bite.
- **RL has to earn its place on this base.** Chapter 5's RL add-on showed cp-loss
  RL collapses exactly the sampled diversity that makes this engine work. Any RL on
  the 2M base has to be judged by — and must preserve — the sampled vote, or it is
  a downgrade dressed as training.

Finishing is solved-ish. Winning is untouched. The next chapter pulls every lever
learned so far and tries to make RL genuinely additive.

## The fitted scaling law: what would 100M rows buy?

The lever eventually got pulled through 10M and 30M rows (the campaigns are
recorded in the registry and in `docs/research/`). With bench points spanning
four orders of magnitude, the diminishing returns can be made quantitative: a
saturating curve fitted to every comparable final-epoch checkpoint, with a
bootstrap confidence band and an honest extrapolation to 100M.

<!-- scaling:law -->

The full analysis — fit parameters, exclusion list, per-point provenance
flags, and the equivalent-rows arithmetic for the mixed-format vintages — is
in the scaling-law research note at `docs/research/SFT_SCALING_LAW.md`,
regenerated any time by:

```bash
PYTHONPATH=chess-trainer python chess-trainer/scripts/sft_scaling_law.py
```

## Reproduce it

```bash
# 1. Build the corpus (streams Lichess evals + generates Syzygy endgames).
PUBLIC_MAX_POSITIONS=60000 PUBLIC_MIN_DEPTH=20 ENDGAME_POSITIONS=20000 \
  PYTHONPATH=chess-trainer python -m chess_trainer.build_public_corpus

# 2. Train (general+endgame arm, 80k rows) — resumable, or run as a workflow
PYTHONPATH=chess-trainer CKPT_PREFIX=pub_ge_ \
  DATASET_PATH=chess-trainer/artifacts/public_sft_dataset.jsonl \
  SFT_BATCH_SIZE=128 SFT_EPOCHS=1 LORA_RANK=64 \
  python -m chess_trainer.sft_train

# 3. Benchmark any checkpoint (greedy + shipped sampled), 20 games vs SF skill 0
PYTHONPATH=chess-trainer BENCH_CKPT_ID=pub_sft-bf40fdff BENCH_GAMES=20 \
  python -m chess_trainer.bench_ckpt
```

Next: [Chapter 6 — Reinforcement learning](06-rl.md).
