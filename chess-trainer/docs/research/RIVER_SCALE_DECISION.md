# River 1M-row scale run — go/no-go decision (2026-07-18)

## Decision: **NO-GO** on the 1M-row River SFT run.

The original gate ("budget fix raises greedy to 40%+") was refuted by the
confirmed eval (`docs/research/RIVER_DIAGNOSTIC.md`,
`artifacts/river_ckpt_eval.json`): the 100k-row checkpoint is 5% greedy /
55% sampled-legal regardless of sampling params — a data-volume limit, not a
sampling bug. Re-deciding on the correct basis (provider parity + expected
sampled-axis gains) still lands on no-go:

### Expected outcomes if we ran it anyway

| axis | expectation | basis |
|---|---|---|
| sampled completion | ~40–60% | ab_data ablation: 1M rows @ rank-64 → sampled 60%; data alone moves the sampled axis |
| greedy completion | ≤10% | greedy needs rank ≈128 *and* 1M+ rows (rank-64 @ 1M gave only 5% greedy); **River hard-caps LoRA rank at 32** (`river_io.py`), below the rank-64 arm that already failed the greedy axis |
| match score | 0 | SFT-at-scale buys legality/survival, never wins, on every provider |
| wall time | **~62h** (1M rows ÷ ~16k ex/h) | measured provider speed bench; River is ~3.5× slower than Fireworks. A 62h run spans multiple task merges/reboots; auto-resume exists but each interruption costs re-arm + warm-up |

### Why no-go

1. **The rank ceiling forecloses the only open axis.** Data scale lifts
   sampled completion, but that result is already proven — and exceeded —
   on faster providers (2M @ Fireworks-speed: sampled 70%). Greedy is the
   axis still worth buying, and rank-32 cannot buy it (rank-64 at the same
   data volume already couldn't).
2. **No shipping value.** River uses a different base model; its checkpoints
   are not interchangeable with the 8B serving lanes, so even a good result
   never reaches the app.
3. **Provider parity doesn't need a 1M SFT.** The hedge value of River is
   the RL-loop port (separate task). The existing 100k checkpoint (55%
   sampled-legal) is a sufficient, already-paid-for base to validate that
   port end-to-end. Spending ~62h to reproduce a known curve at lower rank
   proves nothing the speed bench and the ablations haven't.

### What would change this call

- River raises the LoRA rank cap to ≥64 (re-run the rank question there), or
- River becomes a serving target for the app (parity then has shipping
  value), or
- the RL port needs a stronger River base than 55% sampled-legal to get
  non-zero rollout signal — in that case size the run to the *smallest*
  corpus that historically moved the sampled axis (~250k–500k rows,
  ~16–31h), not 1M.

No run launched; no arm file touched.
