# Scale-SFT Experiment — 16× Corpus + Rank-128 LoRA

**Milestone:** `scale_sft-07822463` (registry stage `scale_sft`) · July 14, 2026
**Question:** Does scaling the public SFT corpus ~16× (60k → 1M general positions) and doubling
LoRA rank (64 → 128) move the full-game completion wall — especially *greedy* completion,
which had been pinned at 0% across every prior SFT and RL campaign?

**Answer: yes.** This is the first checkpoint in the project to finish full games under
greedy decoding. Data volume, not RL, broke the legality wall.

## Setup

| | Baseline (`pub_sft-bf40fdff`) | Scale run (`scale_sft-07822463`) |
|---|---|---|
| General corpus (Lichess evals) | 60,000 | **1,000,000** |
| Endgame slice (Syzygy) | 20,000 | 20,000 (2.0% of rows) |
| LoRA rank | 64 | **128** |
| Epochs / batch / LR | 1 / 128 / 2e-4 | 1 / 128 / 2e-4 |
| Total steps | ~625 | 7,969 |

Same base model, same prompt format, same training recipe otherwise. Benchmarks are
full games vs Stockfish skill 0, 20 games per policy: greedy decoding, and the shipped
policy (best-of-8 legal majority vote @ T=0.5). "Completion" = reaching a real game
result without ever running out of legal-move attempts (no forfeit).

## Results (20 games per policy)

| Metric | Baseline | Scale run | Δ |
|---|---|---|---|
| **Greedy completion** | 0% | **25%** | first nonzero ever |
| Greedy median forfeit ply | 13.5 | 30 | ~2.2× |
| **Sampled completion** | 20% | **50%** | 2.5× |
| Sampled median forfeit ply | 30.5 | 50.5 | ~1.7× |
| Sampled avg game length | ~34 plies | 63 plies | ~1.9× |

Match score is still 0.00 (W0/D0/L20 both policies) — the model completes games but loses
them; strength-vs-Stockfish is the next frontier, separate from the legality/completion wall.

## The completion cliff appeared late in training

Live-bench trajectory during the run (6 games each, noisier):

| Step (of 7,969) | Greedy completion | Sampled completion |
|---|---|---|
| 2,750 | 17% (1/6) | 33% |
| 4,250 | 17% (1/6) | 33% |
| 5,250 | 0% (0/6) | 33% |
| **7,969 (final)** | **50% (3/6)** | **67%** |

Through step ~5,250 (two-thirds of the corpus) greedy was still ~0–17% and sampled was flat
at 33%. The decisive jump landed in the final third of the epoch. **Do not judge an SFT
scale run before the full epoch finishes** — mid-run benchmarks systematically understate
the endpoint.

## Takeaways

1. **The legality/completion wall is a data-volume problem.** Months of RL campaigns moved
   median forfeit ply from ~6 to ~17 but never got greedy completion off 0%. A 16× larger
   corpus did it in one epoch of plain SFT — consistent with the ChessLLM paper's finding
   that legality is bought with data, not RL.
2. **Sampled (shipped) policy doubled too** — 20% → 50%, with games nearly twice as long.
3. **Rank 128 is a confound** — this run changed corpus size and adapter rank together;
   attribution between the two is not isolated. Given the paper's scaling curves, data is
   the likely driver, but a rank-64-at-1M ablation would settle it.
4. **Completion ≠ strength.** All completed games are losses. Next levers: more data
   (scaling curve is not saturated), longer training, and strength-oriented RL *on top of*
   a completion-capable base — with guardrails so RL doesn't erase survival (see existing
   task list).

## Reproduce / artifacts

- Orchestrator: `chess_trainer/scale_run.py` (workflow "Scale SFT Run"); resumes from the
  durable state checkpoint (`scale_sft_status.json`) after any interruption.
- Periodic benchmark during training: `chess_trainer/scale_bench_live.py` (workflow "Live Bench").
- Final results JSON: `chess-trainer/artifacts/scale_run_results.json` (regenerated on rerun).
- Registry: `chess-trainer/artifacts/checkpoints.json` → entry `scale_sft-07822463`
  (playable from the app's checkpoint picker; `default` remains `pub_sft-bf40fdff`).
- Mid-run playable snapshot: `sft-88c1514e` (step 3,500) — superseded by the final milestone.

---

# 10M-Row Run (July 2026) — the scale curve keeps paying on sampled, greedy stays brittle

Corpus: 10.0M general Lichess-eval rows + 200k Syzygy endgame rows (1.96% endgame),
LoRA rank 128, batch 128, LR 2e-4, one full epoch = 79,690 steps in 5 chained ~2.04M-row
shards on Tinker (23.0 h train time, ~460–470k ex/h). Run ID `scale10m_sft`; live bench
every ~3,000 steps (8 greedy + 4 sampled games) via the Bench Watcher.

## Final 20+20-game benchmark (vs Stockfish skill 0)

| Policy | 2M (baseline) | 10M (final ckpt) |
|---|---|---|
| Greedy completion | 10% | **20%** |
| Sampled (shipped best-of-N vote) completion | 70% | **80%** |
| Match score | 0 | 0 (both policies) |
| Median forfeit ply (greedy / sampled) | — | 42 / 95.5 |

## Scale curve (sampled completion): 80k→1M→2M→10M = 5% → 50–60% → 70% → 80%

- **Sampled keeps climbing but is decelerating** — +10 pts for 5× more data. The curve is
  flattening; the next 5× likely buys less than 10 pts. Data alone won't reach 100%.
- **Greedy finally moved off the 10% floor** (20% final; trajectory benches oscillated
  0–75% with 8-game noise, best single point 75% @ step 56,696). Greedy remains brittle
  and high-variance — the best trajectory checkpoint, not the final step, is the candidate.
- **Match score is still 0 at 20 games** — completion ≠ strength, unchanged from 2M.
- **Endgame data still looks dormant**: 200k Syzygy rows (2%) produced no visible match-score
  or completion signature distinct from the general-scale effect.

## Trajectory notes

- Peaks landed mid-epoch again (best watcher point @ 56,696 of 79,690: greedy 75%,
  sampled 100%, sampled score 0.25). Never judge only the final step.
- Nonzero game *scores* (draw-ish points vs skill-0) appeared for the first time on the
  scale curve at ~step 19k and recurred sporadically (sampled 0.25 at steps 38,922, 56,696,
  68,916, 76,360) — first sign of any strength signal from pure SFT data scale.
- Loss stayed flat (~250–300 per batch) across the whole epoch — loss is not the metric.

## Registry

- Milestone: `scale10m_sft-2e7157aa` (final ckpt, metrics attached); per-shard auto entries
  pruned; `default` untouched.
- Results JSON: `chess-trainer/artifacts/scale10m_results.json`.

## Best-trajectory candidate (20+20 games): step 56,696 beats the final step on greedy

| Policy | Final ckpt (79,690) | Candidate @56,696 |
|---|---|---|
| Greedy completion | 20% | **30%** |
| Greedy match score | 0.00 | **0.03 (W0/D1/L19 — first-ever draw at n=20)** |
| Sampled (shipped vote) completion | 80% | 75% |
| Median forfeit ply (greedy / sampled) | 42 / 95.5 | 51 / 93 |

Registered as `scale10m_sft-057113c7`. Mid-epoch peaks are real; promotion candidates
should be judged from the whole benched trajectory under the shipped policy.
