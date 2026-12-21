# Move-counter A/B: do normalised FEN counters cost play-time strength?

**Task #155** · follows up docs/research/PICK_OFFLIST_NOTE.md · 2026-07-23

## Question

Every lane trained on the public Lichess-eval corpus (including the shipped
terse 10M engine) sees FENs whose halfmove/fullmove counters are normalised —
`0 1` on literally every row — while play-time FENs count up to 90+. Is that
train/play token-distribution gap costing strength?

## Setup

`chess_trainer.experiments.counters_ab` (arm-file workflow "Counters A/B"):

- **Same 120,000 rows in the same order** in both arms, drawn from the standard
  public corpus cache (`public_eval_d20`, min depth 20, seeded shuffle).
- **norm** arm: rows exactly as always rendered (counters `0 1`).
- **real** arm: the norm rows re-rendered by
  `public_data_pipeline.resample_counters` — deterministic per-FEN plausible
  counters (fullmove floor grows with captured material + uniform 0–60 offset;
  halfmove small-skewed, ≤ plies played, 0 when an ep square is set). The
  counter tokens are the **only** difference between the two datasets.
- Fresh rank-32 LoRA from base per arm, identical hyperparameters
  (batch 64, lr 2e-4, 1 epoch = 1,875 steps), Tinker.
- Standard 20+20 decision bench per arm (greedy + shipped best-of-8 sampled
  policy, Stockfish skill 0).

## Result

| arm  | greedy completion | sampled completion | med. forfeit ply (g/s) |
|------|------------------:|-------------------:|-----------------------:|
| norm | 5% (1/20)         | 10% (2/20)         | 20 / 26.5               |
| real | 10% (2/20)        | 15% (3/20)         | 16 / 27                 |

Match score 0.00 in all four cells (expected at 120k rows — far below the 1M+
scale where match starts moving).

## Reading

- **The gap does not measurably matter at this scale.** The real arm is one
  game better on each axis — well inside 20-game binomial noise (±~10pp).
  There is no evidence that counter-normalised training data *hurts*, and
  certainly no large effect hiding here.
- Realistic counters were **at worst neutral, possibly mildly positive** — and
  they are free. New raw-legality corpus builds get them **by default** since
  task #183 (opt out with `PUBLIC_REALISTIC_COUNTERS=0`), but retraining
  existing checkpoints just for this is not justified.
- This closes the open question from PICK_OFFLIST_NOTE.md: the counter
  mismatch was already ruled out as the off-list *driver*; it is now also
  measured as a non-driver of completion at small SFT scale.

## Artifacts

- Flag: default ON since task #183 — `PUBLIC_REALISTIC_COUNTERS=0` (or
  `realistic_counters=False`) opts out of
  `public_data_pipeline.generate_examples`; flows through the pick pipeline.
  Applied after the cache layer, so one cache slice serves both variants.
  Orchestrators that must stay byte-reproducible with pre-#183 builds
  (e.g. `scale10m_run` resume paths) pin `PUBLIC_REALISTIC_COUNTERS=0`.
- Results JSON: `chess-trainer/artifacts/counters_ab_results.json`
- Run docs / bench history: `counters_ab_norm`, `counters_ab_real`
  (`python -m chess_trainer.status --all`)
- Checkpoints (registry, isolated `ctrab_*` pointer namespace):
  `ctrab_norm_sft-3840e968`, `ctrab_real_sft-980be79c`
