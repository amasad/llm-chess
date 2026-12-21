# Verdict: commentary placement for a FROM-SCRATCH model (task #479)

**REGRESSION** -- placement can HURT from scratch: front -0.220 (band ±0.199) on sampled completion -- that ordering is actively WORSE than interleaving; staged lands inside the band; no ordering beats interleaving, so the interleaved default stands.

Pre-registered in `COTORDER_FRESH_PREREG.md` (budget, primary metric, noise band, decision rule and escalation trigger were all fixed before the first arm trained); this doc only reports against it.

## What was run

Three orderings of ONE 1,000,000-row multiset (920,000 terse public-eval rows at cache offset 42,720,000 + 80,000 `commentary_cot_cp15_v3` commentary-CoT rows = 8%, ~16% of tokens), each trained from a FRESH `Qwen/Qwen3-8B` LoRA (rank 128, batch 128, 1 epoch, 7,813 steps) with `SFT_SHUFFLE=0` so the file's order is the training order.

Identical-multiset digest (all arms): `sample-a1c26269a537`. A mismatch would have hard-failed the build -- "same rows, different order" is a gate here, not an intention.

| arm | placement | CoT share: first segment -> last |
|---|---|---|
| `inter` | uniform shuffle (production default) | 0.080 -> 0.083 |
| `staged` | all CoT rows first, then all terse rows | 1.000 -> 0.000 |
| `front` | linearly decaying CoT density over 20 segments | 0.152 -> 0.008 |

## Results (50+50-game wide bench)

| arm | sampled completion | sampled legality (moves) | sampled match | greedy completion | argmax match | blunder rate |
|---|---|---|---|---|---|---|
| `inter` | 0.560 | 0.987 (1,731) | 0.020 | 0.100 | 0.210 | 0.308 |
| `staged` | 0.560 | 0.989 (1,963) | 0.070 | 0.120 | 0.240 | 0.279 |
| `front` | 0.340 | 0.979 (1,536) | 0.020 | 0.120 | 0.190 | 0.315 |

## The decision rule, applied

| arm vs `inter` | completion delta | band | legality delta | band | outcome |
|---|---|---|---|---|---|
| `staged` | +0.000 | ±0.199 | +0.0015 | ±0.0072 | inside_band |
| `front` | -0.220 | ±0.199 | -0.0088 | ±0.0090 | regression |

Bands are 2x the pooled two-proportion SE of the *difference*, recomputed from the observed rates and counts.

**Not escalated:** the pre-registered trigger (completion inside the band AND legality separating the same way beyond its band) did not fire.

## The commentary stage on its own (descriptive)

`staged`'s commentary-stage checkpoint (`cfstaged_sft-e8ac4cb7`, 80,000 CoT rows and nothing else) benched at the stage boundary, before terse training began:

* sampled completion 0.100, greedy completion 0.000 (20+20 games)
* CoT interface: greedy legal 0.215, grounded claims 0.328

Descriptive only -- never a gate.

## CoT interface (guard, reference = `inter`)

| arm | guard vs `inter` | detail |
|---|---|---|
| `inter` | reference | greedy legal 0.840 |
| `staged` | FAIL | {'legal_rate_drop': -0.15, 'format_rate_drop': 0.905, 'cp_regret_worse': -32.479, 'grounded_rate_drop': None, 'paired': True, 'paired_positions': 167, 'changed_decisions': {'n': 137, 'better': 63, 'worse': 74, 'tied': 0, 'mean_delta_cp': -39.6, 'median_delta_cp': 6.0, 'warning': 'NEAR-EVEN SPLIT: 63 better / 74 worse (sign-test z = -0.94 < 2). A good mean here is carried by a fat tail of rare rescues, not a per-decision edge, and the two-ply search lane proved that shape is worth zero Elo in games (task #449). Do not pass a gate on the mean alone.'}, 'split_warning': 'NEAR-EVEN SPLIT: 63 better / 74 worse (sign-test z = -0.94 < 2). A good mean here is carried by a fat tail of rare rescues, not a per-decision edge, and the two-ply search lane proved that shape is worth zero Elo in games (task #449). Do not pass a gate on the mean alone.'} |
| `front` | FAIL | {'legal_rate_drop': 0.085, 'format_rate_drop': 0.06, 'cp_regret_worse': 43.273, 'grounded_rate_drop': 0.115261, 'paired': True, 'paired_positions': 128, 'changed_decisions': {'n': 106, 'better': 50, 'worse': 56, 'tied': 0, 'mean_delta_cp': 52.3, 'median_delta_cp': 9.0, 'warning': 'NEAR-EVEN SPLIT: 50 better / 56 worse (sign-test z = -0.58 < 2). A good mean here is carried by a fat tail of rare rescues, not a per-decision edge, and the two-ply search lane proved that shape is worth zero Elo in games (task #449). Do not pass a gate on the mean alone.'}, 'split_warning': 'NEAR-EVEN SPLIT: 50 better / 56 worse (sign-test z = -0.58 < 2). A good mean here is carried by a fat tail of rare rescues, not a per-decision edge, and the two-ply search lane proved that shape is worth zero Elo in games (task #449). Do not pass a gate on the mean alone.'} |

All three arms carry the identical CoT dose, so a guard failure here is a *finding about placement* (an ordering that spends its commentary early leaves the interface to decay), not a veto on the placement decision.

## Scope

* This is a research A/B. No checkpoint here is promotable and the production interleaved default is unchanged by any outcome.
* The corpus deliberately carries **no Syzygy endgame slice** (the production recipe blends ~30%), so these arms sit on the public-data scale lineage, not the production one. Every arm carries the same deviation, which is what makes them comparable to each other.
* Placement was tested at 1M rows from scratch. A null here does not prove a null at 10M+ rows, where the from-scratch curve is still climbing.

## Cross-reference

This answers the caveat the continuation-placement verdict left open on purpose: [`COTORDER_VERDICT.md`](COTORDER_VERDICT.md) settled ordering for *continuations from a commentary-saturated parent* and explicitly did not test placement as an **initialization**. That is what this run measured, and that verdict's "left open on purpose" bullet now points back here.
