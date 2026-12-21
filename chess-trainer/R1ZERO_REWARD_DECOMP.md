# R1-Zero reward decomposition — per-chunk best checkpoints

Post-hoc measurement of every reward component the GRPO campaign actually
trained on (they were never logged separately during training — transcripts
only carry the blended total). For each chunk's end-of-chunk sampler
checkpoint we re-ran one training-style rollout batch under the attempt-3
campaign config and split the shaped reward exactly.

**Setup:** 128 candidates per checkpoint (16 on-policy positions × group 8),
training temperatures (explore 1.0, harvest 0.8, greedy continuations),
**fixed outcome window 24** across all checkpoints for comparability.
Components are exactly additive — their sum equals the shaped reward GRPO saw
pre-centering (asserted per sample against the production reward path).
Variance share = Cov(component, total) / Var(total), so shares sum to 100%.

- Harness: `chess-trainer/scripts/r1zero_reward_decomp.py` (resume-safe per chunk)
- Raw data (per-sample rows + summaries): `chess-trainer/artifacts/runs/r1zero_reward_decomp.json`

## Component definitions

| component | meaning |
|---|---|
| legality floor | −1.0 flat on the illegal branch, else 0 |
| cp-loss | (1−w) · 2·winprob(−cp_loss) for legal moves (full weight when the move immediately ends the game and the blend is skipped) |
| CoT shaping | (1−w) · (reason bonus − format/length penalty) |
| completion (terminal) | w · outcome term when the greedy continuation reached a real end (win/draw/loss) |
| survival / forfeit ramp | w · outcome term when the continuation survived the window, or the capped ramp `min(survive, loss) · plies/budget` on forfeit |
| entropy bonus | rl_entropy_coef (0.01) · per-token surprisal, exactly as shaped into the advantage in attempt 3 |

w = 0.5 (outcome blend weight).

## Results

| component | chunk1 | chunk2 | chunk3 | chunk4 |
|---|---|---|---|---|
| **legality floor** — mean | −0.227 | −0.172 | −0.203 | −0.242 |
| std | 0.419 | 0.377 | 0.402 | 0.428 |
| min / max | −1.00 / 0 | −1.00 / 0 | −1.00 / 0 | −1.00 / 0 |
| **var share** | **63.2%** | **62.2%** | **62.1%** | **63.3%** |
| **cp-loss** — mean | +0.320 | +0.357 | +0.305 | +0.306 |
| std | 0.200 | 0.178 | 0.198 | 0.195 |
| min / max | 0 / +0.50 | 0 / +0.50 | 0 / +0.50 | 0 / +0.50 |
| var share | 28.9% | 28.9% | 28.5% | 27.9% |
| **survival/forfeit ramp** — mean | +0.058 | +0.060 | +0.065 | +0.062 |
| std | 0.059 | 0.067 | 0.069 | 0.065 |
| min / max | 0 / +0.22 | 0 / +0.30 | 0 / +0.30 | 0 / +0.30 |
| var share | 5.7% | 6.2% | 6.9% | 6.2% |
| **CoT shaping** — mean | +0.024 | +0.019 | +0.019 | +0.023 |
| std | 0.043 | 0.062 | 0.063 | 0.052 |
| min / max | −0.20 / +0.05 | −0.20 / +0.05 | −0.20 / +0.05 | −0.20 / +0.05 |
| var share | 2.5% | 2.9% | 2.7% | 2.7% |
| **completion (terminal)** — mean | 0.000 | 0.000 | 0.000 | +0.002 |
| var share | 0.0% | 0.0% | 0.0% | 0.3% |
| **entropy bonus** — mean | +0.015 | +0.014 | +0.014 | +0.016 |
| std | 0.008 | 0.005 | 0.005 | 0.007 |
| var share | −0.3% | −0.1% | −0.2% | −0.3% |
| **total** — mean | +0.190 | +0.278 | +0.200 | +0.165 |
| std | 0.648 | 0.591 | 0.622 | 0.663 |
| sampled legal rate | 77% | 83% | 80% | 76% |
| continuations (forfeit / survived / terminal) | 99 / 0 / 0 | 103 / 3 / 0 | 100 / 2 / 0 | 95 / 1 / 1 |

("continuations" counts legal, non-terminal candidates; the remainder of the
128 are illegal moves, which get no continuation.)

## Findings

1. **The gradient was ~63% "be legal" at every chunk.** The −1 illegal floor
   dominates variance start to finish; cp-loss is a steady ~28%. The ordering
   never changes across the campaign — chunk 2's brief legality gain (83%)
   shows up as slightly lower legality variance and the highest mean total,
   and chunk 4 gives some of it back.
2. **The outcome term barely registers.** Only ~6% of variance, and virtually
   all of it is the *forfeit ramp*, not real finishes: at window 24, 95–103 of
   the continuations forfeit, 0–3 survive, and exactly one (chunk 4) reached a
   real terminal. The ramp compresses into a narrow +0…+0.30 band —
   consistent with the reward-saturation problem fought mid-campaign.
3. **Entropy bonus is pure tie-break, as designed:** mean +0.015, var share
   ≈ 0 (slightly negative — mildly anti-correlated with total, i.e. it pays
   rarer/worse moves a hair more).
4. **CoT shaping is small and stable (~3%),** so the reason bonus/penalty
   neither eroded nor took over.

## Caveats

- The fixed window 24 makes forfeit ramps directly comparable across
  checkpoints but understates the outcome term chunks 1–2 actually trained
  with (as-trained windows were 8/8/24/12 — the adaptive schedule).
- One rollout batch per checkpoint (n=128); means are tight but tail stats
  (min/max) are single-batch observations.
- Ops note: sampling an *old session's* sampler checkpoint cold-starts
  server-side — first calls die at ~195s ("heartbeat lost [CANCELLED]") then
  warm up; a full checkpoint pass takes ~50 min.
