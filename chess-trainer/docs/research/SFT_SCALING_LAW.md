# The SFT scaling law: what the checkpoint history says 100M rows would buy

*Generated inputs: `sft_scaling_law.json`, `sft_scaling_completion.svg`,
`sft_scaling_match.svg` — all produced by `scripts/sft_scaling_law.py`, which
reads only recorded registry benchmarks (no new games were played).*

## The question

The registry holds benchmarks across four orders of magnitude of pure-scale
terse SFT — 80k, 1M, 2M, 10M and 30.2M rows — plus the mixed-format vintages
that departed from that lane. This note fits the curve those points imply and
answers the standing question: **does the trend justify a 100M-row run?**

## The data that went into the fit

Selection rule: **final-epoch checkpoints only**, rank-128, one epoch, terse
format, benched with 20+ games per policy vs Stockfish skill 0 (greedy and
the shipped best-of-N legal majority vote). Best-of-trajectory checkpoints
(10M step-56,696, 30M step-147,712) are plotted as hollow annotations but
**excluded from the fit** — selecting a maximum over a noisy trajectory and
then fitting it would bake selection bias into the curve.

| rows | checkpoint | greedy | shipped vote | games | flags |
|---:|---|---:|---:|---:|---|
| 80,000 | `ab_rank_sft-22d171fa` | 0% | 15% | 20 | 25% endgame composition (others ~2%) |
| 1,020,000 | `scale_sft-07822463` | 25% | 50% | 20 | |
| 2,040,000 | `scale2m_sft-addce69c` | 10% | 70% | 20 | |
| 10,200,000 | `scale10m_sft-2e7157aa` | 20% | 80% | 20 | |
| 30,198,229 | `scale30m_sft-1a6511f0` | 35% | 80% | 20 | warm-started from 10M lineage; cumulative 21.5% endgame |

Excluded (with reasons recorded in the JSON): rank-64 arms (`pub_sft`,
`ab_data_sft` — capacity-confounded), the 74%-epoch `eg15_sft`, every CoT /
value / pick / provider-speed lane, and all RL-stage checkpoints.

## The fitted curves

Both metrics were fitted with a saturating logistic in log₁₀(rows),
`y = L / (1 + exp(−(t−m)/s))`, by weighted least squares (binomial-variance
weights), with 95% bands from a 400-draw parametric binomial bootstrap. A
log-linear fit is reported as a reference.

| metric | asymptote L | midpoint (rows) | R² | @100M (95% CI) | gain vs 30M on-curve |
|---|---:|---:|---:|---:|---:|
| shipped-vote completion | **0.85** | ~500k | 0.99 | **84% (75–98%)** | **+1.5 pts** |
| greedy completion | **0.40** | ~5.6M | 0.81 | **36% (20–79%)** | **+4.6 pts** |

![completion scaling](sft_scaling_completion.svg)

Reading:

- **The shipped policy is already at its fitted ceiling.** The vote curve
  saturates at ~85% and the 30M point already sits on the asymptote. 100M
  rows buys ~1.5 points of shipped-vote completion — statistically invisible
  at 20-game benches.
- **Greedy is the only axis with headroom on the curve, and not much.** The
  central estimate is +4–5 points at 100M, with a CI wide enough to include
  zero improvement. Greedy is also the knife-edge metric (Chapter 5): it
  wobbles ±15 points between mid-run benches, so the residual scatter
  (R² 0.81) is real bench noise, not lack of data.
- **Match score is a threshold, not a curve.** It is 0.00 at every fitted
  scale until 30M (final-epoch shipped vote: 0.10). One non-zero point cannot
  anchor a fit; extrapolating it would be numerology. The JSON flags it as
  not-fitted rather than inventing a slope.
- **Blunder rate has no pure-scale cells at all** — the metric was introduced
  with the mix-family benches. Flagged missing; nothing backfilled.

![match threshold](sft_scaling_match.svg)

## The mix vintages are off the curve — far off

Overlaying the mixed-format vintages (terse + ~8% grounded CoT, warm-started
from the 30M lineage, ~30.7–30.9M cumulative rows) against the pure-scale
curve:

| vintage | greedy | shipped vote | equivalent pure-scale rows |
|---|---:|---:|---|
| `mix_sft` | 55% | 85% | greedy: **unreachable** (above the 40% asymptote); vote: at asymptote |
| `mixd_sft` | 65% | 85% | greedy: **unreachable** |
| `mixf_sft` | 50% | 90% | both **above asymptote** |
| `mixf3_sft` | 55% | 90% | both **above asymptote** |

Every mix vintage's greedy completion sits **above the fitted pure-scale
asymptote**. On the fitted curve, *no amount* of additional terse rows reaches
55–65% greedy — the composition change bought something scale cannot. The
same holds for shipped-vote match score: the mix family records 0.30–0.575
where the pure-scale lane never exceeded 0.10.

## Verdict on the 100M question

**The fitted curve does not justify a 100M pure-scale run for the metrics we
care about.**

- Shipped-vote completion (the axis players face): +1.5 points, at the
  asymptote. Not worth ~3× the 30M campaign's 47 training hours.
- Greedy completion: +4.6 points central, CI includes ~0. The mix vintages
  already sit 15–25 points above the *asymptote*, achieved with ~0.5–0.7M
  incremental rows instead of 70M.
- Match score and blunder rate: no fitted basis for any 100M prediction.

Honest caveats: five fitted points, one selection rule, 20-game benches; the
30M point is itself composition-shifted (21.5% endgame), which flatters the
curve's tail; and the 30M *best-trajectory* checkpoint (46% greedy, 50 games)
shows the trajectory can exceed the final-epoch curve — the earlier
SCALE30M_VERDICT's gate ("GO") was cleared on exactly that point. Both
readings are consistent: a 100M run would probably clear a 40%-greedy gate
somewhere in its trajectory, but the *expected value per row* is now an order
of magnitude worse than composition work. The next dollar goes to data
composition (mixed-format / endgame weighting), not another decade of scale.

## Reproduce

```bash
PYTHONPATH=chess-trainer python chess-trainer/scripts/sft_scaling_law.py
```
