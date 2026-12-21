# Plateau mission: frozen evaluation protocol

*Frozen 2026-11-24, before any candidate rating was read.*

This file fixes how the mission compares a candidate with the incumbent, so
the comparison cannot be adjusted after the results arrive.

## The incumbent

- Registry id `commscale5_sft-3e25da17` (Qwen3-8B, LoRA rank 128), sampler
  `tinker://sample-6e8185402d17:train:0/sampler_weights/chess-sft-sampler-e73ece06`.
- Serving policy: the policy shipped in this environment's default config.
  That means always-score argmax over every legal move, opening variance (12
  plies, 1.0 nat margin), the mate guard, and the draw guard (material 4.0,
  confine 2). The hang guard is off. There is no search and no ensemble.
- The historical rating is 1523 (CI 1470–1576). The FRESHCONT parent control
  re-rated the same checkpoint at 1492, so neither figure is used. The
  baseline is the fresh ladder in `m1_baseline_elo.json`.

## The ladder (the comparison runner)

- Runner: `python -m chess_trainer.elo_ladder`, Stockfish 17 at 0.05 s per
  move, Threads 1, and a fresh engine per ladder run.
- Rungs are `sfmix-20, sfmix-10` (calibrated sub-1320 rungs), then UCI_Elo
  `1320, 1500, 1700, 1900, 2100, 2300`. A candidate also plays
  `2500, 2700, 2900, 3190` so a strong policy is bracketed, not capped.
- 50 games per rung, colours alternating, with `ELO_EARLY_STOP=0`.
- The fit is a maximum-likelihood logistic fit with a profile-likelihood 95%
  CI. There is no extrapolation past the ladder.
- CPU fairness: Stockfish runs on its own cores. The native model's workers
  are pinned with `taskset` to separate cores, one thread each, so the
  time-limited opponent is never starved.

## Development ladder vs held-out confirmation

1. **Development.** The rungs above are played from the standard start
   position, with the incumbent's own opening variance as the only source of
   game diversity. Candidate selection may look at these results.
2. **Held-out confirmation.** It runs only for the candidate that development
   selects, plus the incumbent as a matched re-measure. It uses the same rungs
   and opponents. Every game starts from one of the 32 curated openings in
   `heldout_openings.json` (14 families; sha256
   `661bd099a454cbdfaf9040340cfa9f28ecff5aeaf2bd495d864e389b8328b076`), and
   each history is played once with each colour. No candidate in this
   mission was trained, tuned or selected on these openings. Set them with
   `ELO_OPENINGS=chess-trainer/docs/research/plateau_mission/heldout_openings.json`.
   The rung cache keys on the opening file, so held-out games never mix with
   development games.

## The decision rule

- **Gain** = candidate held-out Elo minus incumbent held-out Elo.
- **95% interval for the gain:** a parametric bootstrap over both fits. Each
  rung score is resampled from its observed W/D/L, the fits are recomputed,
  and the difference is taken. It uses 2,000 draws with seed 20261124.
- **+200 is met** only if the held-out gain is at least 200 **and** the lower
  end of the 95% interval is above 0. The development ladder must agree in
  direction. A rating reported as `> top rung` counts as its lower bracket
  only, which is conservative.
- If the candidate saturates the top rung (score ≥ 0.95), the gain is reported
  as a lower bound, not as a point estimate.

## Cost and stopping

- Every paid run goes through `chess_trainer.experiment_loop` with a positive
  `cap_usd`. The loop reserves the cap against `spend_ledger.jsonl` (ceiling
  $900, which keeps $100 of the $1,000 as shutdown margin). It stops a child
  that reaches its cap, the mission ceiling, a 30-minute stall or its wall
  clock. It writes the result and books the metered spend.
- Lambda hosts are launched only with a TTL of 24 hours or less. Teardown is
  verified by API listing.
