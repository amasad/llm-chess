# CoT A/B verdict (task #242 fixed-budget reasoning-mix test; task #263 human-commentary arm)

- Parent: `scale30m_sft`; per-arm budget 160,000 rows, 1 epoch, rank 128, batch 128, same shuffle seed.
- Arm A (terse, `abt_sft-e7053704`): all-terse tail rows [24,880,000, +160,000).
- Arm B (mix, `abm_sft-2f132e5f`): same first 147,727 terse rows + 12,273 CoT rows from `mixfrontier2_cot_gpt-5.6-luna_cp15_mp40_s20000` (7.7%).
- Arm C (syn, `abs_sft-a95710fe`): same first 147,727 terse rows + 12,273 CoT rows from `mixed_cot_d12_k3_mp40_s5000_sub12273_seed0` (7.7%).
- Arm D (commentary, `abc_sft-e6c79e15`): same first 147,727 terse rows + 12,273 CoT rows from `commentary_cot_cp15_s12273` (7.7%).
- Arm E (v2commentary, `abv_sft-f060a9ce`): same first 147,727 terse rows + 12,273 CoT rows from `commentary_cot_cp15_v2_sub12273_seed0` (7.7%).
- Arm F (v3commentary, `ab3_sft-1c2e98f3`): same first 147,727 terse rows + 12,273 CoT rows from `commentary_cot_cp15_v3_sub12273_seed0` (7.7%).
- Arm G (dose16, `abd16_sft-a2715bc9`): same first 134,400 terse rows + 25,600 CoT rows from `commentary_cot_cp15_v3_sub25600_seed0` (16.0%).
- Arm H (dose24, `abd24_sft-3743ecdf`): same first 121,600 terse rows + 38,400 CoT rows from `commentary_cot_cp15_v3_sub38400_seed0` (24.0%).
- Arm I (openings, `abo_sft-391afed1`): same first 147,727 terse rows + 12,273 opening-book rows from `openings_elite_cp15_p16_s12273` (7.7%, task #326).
- Gate: 50+50-game wide bench, terse prompt, both policies.

## Verdict: **COT-AS-REGULARIZER IS REAL -- at a fixed budget, swapping 12,273 terse rows for CoT rows lifted sampled match score by +0.21 (> 0.14 noise); future terse corpora should include a ~8% CoT slice.**

### ARM SYN (`mixed_cot_d12_k3_mp40_s5000_sub12273_seed0`): sampled match +0.13 vs terse, -0.09 vs the gpt mix arm (noise +/-0.14) -- does NOT replicate the CoT lift beyond noise -- keep the engine-templated/gpt slices.


### ARM OPENINGS (`openings_elite_cp15_p16_s12273`): sampled match +0.06 vs terse, -0.15 vs the gpt mix arm (noise +/-0.14) -- does NOT replicate the CoT lift beyond noise -- keep the engine-templated/gpt slices.

- mix vs terse: sampled match +0.213 (noise +/-0.141), greedy match +0.043, sampled completion +0.347
- syn vs terse: sampled match +0.127 (noise +/-0.141), greedy match +0.090, sampled completion +0.147
- openings vs terse: sampled match +0.060 (noise +/-0.141), greedy match +0.150, sampled completion +0.200

### ARM V3COMMENTARY (`commentary_cot_cp15_v3_sub12273_seed0`): sampled match +0.21 vs terse, -0.00 vs the gpt mix arm (noise +/-0.14) -- matches the gpt slice within noise -- a free, equivalent source for future corpora.

### ARM DOSE16 (`commentary_cot_cp15_v3_sub25600_seed0`): sampled match +0.16 vs terse, -0.05 vs the gpt mix arm (noise +/-0.14) -- matches the gpt slice within noise -- a free, equivalent source for future corpora.

### ARM DOSE24 (`commentary_cot_cp15_v3_sub38400_seed0`): sampled match +0.32 vs terse, +0.11 vs the gpt mix arm (noise +/-0.14) -- matches the gpt slice within noise -- a free, equivalent source for future corpora.

- mix vs terse: sampled match +0.213 (noise +/-0.141), greedy match +0.043, sampled completion +0.347
- syn vs terse: sampled match +0.127 (noise +/-0.141), greedy match +0.090, sampled completion +0.147
- commentary vs terse: sampled match +0.340 (noise +/-0.141), greedy match +0.320, sampled completion +0.340
- v2commentary vs terse: sampled match +0.220 (noise +/-0.141), greedy match +0.340, sampled completion +0.320
- v3commentary vs terse: sampled match +0.210 (noise +/-0.141), greedy match +0.170, sampled completion +0.340
- dose16 vs terse: sampled match +0.160 (noise +/-0.141), greedy match +0.150, sampled completion +0.240
- dose24 vs terse: sampled match +0.320 (noise +/-0.141), greedy match +0.210, sampled completion +0.320

## Wide-bench side-by-side (step-0 mix_sft included for reference)

| metric | A terse | B mix | C syn | D commentary | E v2commentary | F v3commentary | G dose16 | H dose24 | I openings | mix_sft (step 0) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| greedy completion | 34% | 49% | 47% | 72% | 72% | 64% | 50% | 68% | 52% | 54% |
| greedy match score | 0.11 | 0.15 | 0.20 | 0.43 | 0.45 | 0.28 | 0.26 | 0.32 | 0.26 | 0.26 |
| greedy blunder rate | 21% | 17% | 19% | 16% | 14% | 16% | 18% | 16% | 19% | 17% |
| greedy severe blunders | 7% | 5% | 6% | 5% | 4% | 5% | 6% | 5% | 6% | 5% |
| sampled completion | 60% | 95% | 75% | 94% | 92% | 94% | 84% | 92% | 80% | 96% |
| sampled match score | 0.20 | 0.41 | 0.33 | 0.54 | 0.42 | 0.41 | 0.36 | 0.52 | 0.26 | 0.49 |
| sampled blunder rate | 21% | 17% | 18% | 16% | 18% | 18% | 17% | 16% | 20% | 17% |
| sampled severe blunders | 8% | 5% | 5% | 5% | 6% | 5% | 6% | 5% | 8% | 5% |

## Step-0 context

- `mix_sft-35d76d5f` (460k terse + 40k *synthetic templated* CoT, different budget/lineage) wide bench is the last column: it separates gpt-vs-synthetic slices from the extra-terse-rows confound.

(Auto-generated at campaign completion.)

## Synthetic vs gpt CoT slice (task #262)

- Arm C (syn, `abs_sft-a95710fe`): same first 147,727 terse rows + 12,273 *synthetic templated* CoT rows (`mixed_cot_d12_k3_mp40_s5000_sub12273_seed0`, a seed-0 subsample of `mixed_cot_d12_k3_mp40_s5000`). Identical budget, parent, hyperparameters, and shuffle seed as arms A/B.
- Gate: same 50+50-game wide bench, terse prompt.

### Verdict: **INCONCLUSIVE -- synthetic neither clearly matches gpt (syn-gpt -0.09) nor beats terse beyond noise (syn-terse +0.13, noise +/-0.14); gpt traces stay the standard until a bigger bench says otherwise.**

- sampled match syn-gpt: -0.087 (noise +/-0.141)
- sampled match syn-terse: +0.127
- greedy match syn-gpt: +0.047
- sampled completion syn-gpt: -0.200

| metric | A terse | B gpt mix | C syn mix |
|---|---:|---:|---:|
| greedy completion | 34% | 49% | 47% |
| greedy match score | 0.11 | 0.15 | 0.20 |
| greedy blunder rate | 21% | 17% | 19% |
| greedy severe blunders | 7% | 5% | 6% |
| sampled completion | 60% | 95% | 75% |
| sampled match score | 0.20 | 0.41 | 0.33 |
| sampled blunder rate | 21% | 17% | 18% |
| sampled severe blunders | 8% | 5% | 5% |

(Auto-appended at syn-arm completion, task #262.)
## Commentary dose A/B (task #324)

- Same fixed budget (160,000 rows), parent, hyperparameters, and shuffle seed; every arm's slice is drawn from `commentary_cot_cp15_v3` (seed-0 order-preserving subsamples), so the arms differ ONLY in the commentary share.
- Arm v3commentary (`ab3_sft-1c2e98f3`): 12,273 CoT rows (`commentary_cot_cp15_v3_sub12273_seed0`, 7.7%).
- Arm dose16 (`abd16_sft-a2715bc9`): 25,600 CoT rows (`commentary_cot_cp15_v3_sub25600_seed0`, 16.0%).
- Arm dose24 (`abd24_sft-3743ecdf`): 38,400 CoT rows (`commentary_cot_cp15_v3_sub38400_seed0`, 24.0%).
- Gate: same 50+50-game wide bench (terse prompt) + greedy CoT-interface bench on the frozen pack.

### Verdict: **DOSE IS NOT THE BINDING CONSTRAINT -- no dose arm beats the 8% control beyond +/-0.14 noise; keep the ~8% default and record the dose curve.**

- dose16 vs v3commentary: sampled match -0.050 (noise +/-0.141), greedy match -0.020, sampled completion -0.100
- dose24 vs v3commentary: sampled match +0.110 (noise +/-0.141), greedy match +0.040, sampled completion -0.020

| metric | v3commentary (8%) | dose16 (16%) | dose24 (24%) |
|---|---:|---:|---:|
| greedy completion | 64% | 50% | 68% |
| greedy match score | 0.28 | 0.26 | 0.32 |
| sampled completion | 94% | 84% | 92% |
| sampled match score | 0.41 | 0.36 | 0.52 |
| sampled blunder rate | 18% | 17% | 16% |
| CoT greedy legal rate | 82% | 96% | 84% |
| CoT greedy format ok | 82% | 96% | 85% |
| CoT avg reason chars | 996 | 138 | 824 |
| CoT grounded claims | 42% | 100% | 19% |

### CoT-interface guard

- dose16: greedy CoT legal rate 96% vs control 82% (drop -14.5%, guard <= 5%) -- PASS
- dose24: greedy CoT legal rate 84% vs control 82% (drop -2.5%, guard <= 5%) -- PASS

(Auto-appended at dose-arm completion, task #324.)


## v5 at production scale (commscale5, task #328)

The exhausted `commentary_cot_cp15_v5` slice (162,687 rows) was consumed nearly
whole in a 2,000,000-row production continuation of the champion lineage at the
standard ~8% blend (160,000 CoT rows, zero repetition) — the largest single
test of the blend standard so far.

Gate: 50+50-game wide bench, `commscale5_sft-3e25da17` vs the pure-terse-equivalent
champion `commscale_sft-bf6c5d9c`.


### Verdict: **PASS — the blend holds at 2M-row production scale: sampled match 0.62 vs 0.52, sampled completion 100% vs 96%, greedy completion 70% vs 62%; blunder rates slightly better across the board.**

| metric | champion (baseline) | commscale5 (v5 @8%) |
|---|---:|---:|
| greedy completion | 62% | 70% |
| greedy match score | 0.34 | 0.34 |
| sampled completion | 96% | 100% |
| sampled match score | 0.52 | 0.62 |
| sampled blunder rate | 18% | 17% |
| sampled severe blunders | 7% | 5% |

Full numbers: `commscale5_results.json` / `COMMSCALE5_VERDICT.md`. The checkpoint
is registered as a promotion candidate; the registry default remains
`commscale_sft-bf6c5d9c` pending an explicit promotion decision.
