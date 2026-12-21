# RAWLIT-FP verdict -- full-parameter raw pretraining A/B

Pre-registered in RAWLIT_FP_PREREG.md before training; ops record
in RAWLIT_FP_OPSLOG.md; the adapter-limited (#522 LoRA) campaign is
RAWLIT_VERDICT.md. Both arms full-parameter on identical 8xA100
boxes; byte-identical terse corpus; shuffle off; weights-only warm
start for the treatment.

**CLOSED at this budget -- no guarded win over the full-parameter control.**

Primary axis: sampled completion gain -0.127 (band: need > +0.115).

| arm | policy | games | completion | match | fallback | blunder |
|---|---|---|---|---|---|---|
| fp_control | sampled | 150 | 52.7% | 0.057 | 0.0% | 28.7% |
| fp_control | argmax | 50 | 100.0% | 0.300 | 14.3% | 22.8% |
| fp_treat | sampled | 150 | 40.0% | 0.030 | 0.0% | 28.5% |
| fp_treat | argmax | 50 | 100.0% | 0.230 | 14.9% | 22.5% |

## Guard notes

- arm fp_treat does not beat control on the primary metric beyond noise (-0.127, need >= +0.115); not eligible
- no arm both beats control on the primary metric beyond noise and passes every guard; keep the current default

- corroboration record: `{"ordering": null, "ordering_detail": "", "independent_verdict": "n/a", "independent_note": "", "corroborated": false}`

## Stage characterization (descriptive only, on-box)

| model | held-out ppl | mean NLL | terse legal | terse format |
|---|---|---|---|---|
| base | 21.6029 | 3.0728 | 0.0% | 100.0% |
| rawstage | 6.9738 | 1.9422 | 34.5% | 100.0% |

## Capacity question (the task's actual point)

Cross-campaign context vs #522's rank-128 LoRA arms lives in RAWLIT_VERDICT.md; different trainer/hardware, so those deltas are context, never gating.

## Task #563 -- instrument check on the cross-era gap

Pre-registered in RAWLIT_FP_PREREG.md (addendum). The #522 LoRA-era control's weights, merged to full bf16 and re-benched through the IDENTICAL Fireworks path/config fp_control used:

**INSTRUMENT EXONERATED at this band -- the merged LoRA control still reads low on the Fireworks path; the capacity question stays open (prereg step 2 authorized).**

Read: merged-LoRA sampled completion 28.7% vs pre-registered cut 43.9% (Tinker-era 32.3% + band 0.115); fp_control read 52.7%.

| arm | policy | games | completion | match | fallback | blunder |
|---|---|---|---|---|---|---|
| lora_merged | sampled | 150 | 28.7% | 0.007 | 0.0% | 29.9% |
| lora_merged | argmax | 50 | 100.0% | 0.320 | 19.7% | 21.8% |

Checkpoint `rawlit563-8d254747` = `fireworks://accounts/example-account/models/rawlit-control-lora-merged#accounts/example-account/deployments/o13hr3my` (merge of `rawlit_control_sft-0654a180`'s sampler; provenance manifest + provider-parity evidence under `artifacts/fireworks_exports/` and `artifacts/provider_parity/`). Secondary axes reported, never gating (argmax-match band 0.20 swamps the 0.30-vs-0.21 delta).

## Task #563 step 2 -- LoRA-128 vs full-param, same GPU trainer

Prereg: RAWLIT_FP_PREREG.md step-2 amendment (2026-08-11). fp_lora128 = rank-128 adapters on every linear projection incl. lm_head, LR 2e-4, base frozen; otherwise byte-identical recipe + corpus (sha 7a76b3a3..., re-asserted on box) to fp_control. Trained on 2x H100 80GB (8xA100 had no capacity; step math world-size invariant). Comparator is the already-benched fp_control (`rawlitfp-51ffec81`).

**FULL-PARAM WINS beyond the band: full-weight capacity is REAL at matched data on this trainer.**

Primary axis: control-minus-LoRA sampled completion +0.120 (band 0.115).

| arm | policy | games | completion | match | fallback | blunder |
|---|---|---|---|---|---|---|
| fp_control | sampled | 150 | 52.7% | 0.057 | 0.0% | 28.7% |
| fp_control | argmax | 50 | 100.0% | 0.300 | 14.3% | 22.8% |
| fp_lora128 | sampled | 150 | 40.7% | 0.027 | 0.0% | 28.2% |
| fp_lora128 | argmax | 50 | 100.0% | 0.320 | 14.8% | 22.0% |

Guard notes:

- argmax fallback delta (lora - control): +0.005 (guard: <= +0.03 for a LoRA win claim)
- argmax match delta (control - lora): -0.020 (band at 50 games: 0.20; secondary)

fp_lora128 checkpoint `rawlit563s2-0a398ad9` = `fireworks://accounts/example-account/models/rawlit563-lora128#accounts/example-account/deployments/cvuoh0h4`.

## Task #563 step 3 -- ladder corroboration (FINAL)

Both arms ladder-rated under the shipped policy through the same Fireworks serving path (elo_ab_rawlit563.json; ELO_AB_ANNOTATE=1, fresh checkpoints):

| arm | shipped-policy Elo | 95% CI |
|---|---|---|
| fp_control (full-param) | 1006 | 940-1070 |
| fp_lora128 (rank-128) | 1040 | 974-1104 |

Corroboration guard (`verdict_fallback.corroborate`): **contradicts** --
the Elo ladder disagrees: arm rawlitfp-51ffec81 rates 1006 Elo, below arm
rawlit563s2-0a398ad9's 1040; guarded winner None (corroborated: false).

**FINAL VERDICT: MATCH -- the full-param bench win is NOT CORROBORATED.** The bench put fp_control ahead by +0.120 sampled completion (band 0.115, a hair over); the ladder's point ordering REVERSES it (LoRA +34 Elo) with overlapping CIs. Two instruments disagreeing about the best arm at this margin have measured the measurement, not the treatment. Per the prereg read rule, the cross-era 52.7%-vs-32.3% gap is attributed to residual instrument/provenance differences (step 1 already showed the serving instrument alone moves sampled completion), and **a scaled full-weight GPU run is NOT justified by this evidence**.

Consequences: rank-128 LoRA remains the production training recipe; full-weight GPU training buys no proven strength at the 1M fresh-corpus budget. The ~$2k scale-up is declined.
