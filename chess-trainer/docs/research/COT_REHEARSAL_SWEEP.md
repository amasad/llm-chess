# CoT rehearsal recipe sweep (task #323)

## Question

Which rehearsal recipe (share, loss weighting, or ordering of commentary CoT rows) keeps the mixed-format parent's CoT explanation interface within the 5pp guard through a fixed 4,096-row terse-heavy continuation? The standard ~8% interleaved blend (task-297 control) is the anchor and is known to FAIL.

## Fixed budget

- Parent `commscale_sft-bf6c5d9c`; 4096 logical rows; batch 4; rank 128; identical static terse rehearsal (`rehearsal_commscale_n1000_cp40`); commentary `commentary_cot_cp15_all`.
- CoT holdout: the frozen 120-position task-297 pack; guard thresholds: legal/format <= 5% drop, regret <= 25cp worse, groundedness <= 10% drop.
- Parent baseline (fresh, same pipeline): greedy legal 63.3%, format 64.2%, mean regret 201.4cp.

## Arms

| recipe | share | weight | ordering | greedy legal | format | guard |
|---|---:|---:|---|---:|---:|---|
| anchor_f8_w1_interleave (anchor, reused) | 8% | x1 | interleaved | 52.5% | 56.7% | FAIL |
| s25 | 25% | x1 | interleaved | 77.5% | 77.5% | FAIL |
| s50 | 50% | x1 | interleaved | 85.8% | 85.8% | FAIL |
| tail | 8% | x1 | tail | 33.3% | 34.2% | FAIL |
| w4 | 8% | x4 | interleaved | 1.7% | 0.8% | FAIL |

## Verdict

**No recipe passed the guard.** Continuation-style training on mixed-format checkpoints remains unsafe at this budget; the hard gate stays mandatory.

Per-arm guard details live in `docs/research/cot_rehearsal_sweep_results.json`. The CoT guard is enforced as a hard gate in continuation-style trainers (`legal_policy_run`); `COT_GUARD_ENFORCE=0` is the explicit opt-out for deliberately destructive experiments.

(Auto-generated at sweep completion.)

## Findings (manual addendum)

- **Share is the legality lever, and only that.** 25-50% commentary share
  keeps -- and improves -- CoT greedy legal/format (77.5% / 85.8% vs parent
  63.3%), but paired regret on the both-legal position intersection is still
  +173 / +156cp and groundedness drops 24 / 18pp. The quality regression is
  real, not a survival confound (the paired comparison removes it).
- **Loss-weighting commentary (x4) is catastrophic** (legal 1.7%) and
  **tail ordering breaks legality** (33.3%) despite better regret. Both
  falsified as recipes.
- The guard now uses **paired regret** (frozen_eval `per_position` records)
  whenever both sides have aligned per-position data; unpaired means remain
  the fallback for older results.
- Consequence: `cot_guard.CONTINUATION_DEFAULTS` stays the standard ~8%
  interleaved / weight-1 blend, and safety comes from the **enforced hard
  gate** in continuation-style trainers, not from a rehearsal recipe.
