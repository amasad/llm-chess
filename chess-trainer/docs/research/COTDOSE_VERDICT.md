# Commentary-dose ceiling: 8% vs 16% vs 24% (task #426)

**Recommended corpus-build default: `8%` CoT rows** (UNCHANGED -- `cot_blend.DEFAULT_COT_FRACTION` stays where it was).

- Parent: `commscale5_sft` (`commscale5_sft-3e25da17`), continued from state; 400,000-row corpus per arm, of which the first 160,000 examples (1,250 steps) were trained -- the same exposure for every arm, and the same per-arm budget COT_AB/COMMREP used. Rank 128, batch 128, identical hyperparameters, one shuffle seed (426).
- Terse pool: ONE shuffled pool of 400,000 rows (`egsweep_eg30_dataset_s400000` with its own 8% blend stripped, topped up from `egsweep_ctl_dataset_s400000`), ~28% endgame; identical across arms.
- CoT rows: nested prefixes of ONE shuffled 96,000-row pool drawn from `commentary_cot_cp15_v7` (162,883 unique rows), so cot8's rows are the first rows of cot16's, which are the first rows of cot24's -- dose is not confounded with commentary source.
- Gate per arm: 50+50-game wide bench (noise band ~±0.14 on rates/match) + a 50-game always-score argmax bench (the shipped policy) + the frozen-pack CoT interface run through `cot_guard` against the parent.
- `*` = control (the incumbent 8% default). Raising the default requires beating it beyond noise, not merely tying it.

## Dose response: rows AND tokens

A CoT row is not a terse row. At the same *row* budget a higher fraction spends a much larger share of the training tokens on commentary, and that cost is the thing a flat curve is buying nothing with.

| | cot08 (8%*) | cot16 (16%) | cot24 (24%) |
|---|---:|---:|---:|
| CoT rows | 32,000 | 64,000 | 96,000 |
| CoT row fraction | 8.0% | 16.0% | 24.0% |
| **CoT token share** | 19.8% | 35.1% | 47.3% |
| corpus tokens | 48,692,608 | 54,941,216 | 61,189,824 |

Measured on the actual corpora (tokenizer, 2,000-row sample): a commentary row costs 301.4 tokens vs 106.1 for a terse row (x2.84).

## Wide bench (50+50 games per arm)

| metric | cot08 (8%*) | cot16 (16%) | cot24 (24%) |
|---|---:|---:|---:|
| sampled match score | 0.55 | 0.43 | 0.40 |
| sampled completion | 92% | 96% | 98% |
| sampled blunder rate | 16% | 20% | 17% |
| sampled severe blunders | 5% | 8% | 6% |
| greedy match score | 0.37 | 0.38 | 0.43 |
| greedy completion | 70% | 76% | 74% |
| greedy blunder rate | 15% | 18% | 16% |
| greedy median forfeit ply | 106 | 82 | 125 |

Move-quality numbers are survival-confounded across arms that finish different fractions of their games: read them next to completion rate and forfeit ply, not alone.

## Shipped policy: always-score argmax (50 games per arm)

| metric | cot08 (8%*) | cot16 (16%) | cot24 (24%) |
|---|---:|---:|---:|
| argmax match score | 0.74 | 0.72 | 0.69 |
| argmax completion | 100% | 100% | 100% |
| argmax blunder rate | 17% | 17% | 16% |
| argmax severe blunders | 5% | 5% | 5% |

Forfeit-free by construction (every ply plays a scored legal move), so this half is NOT survival-confounded -- it is the honest cross-arm read of how the app would actually play.

## CoT interface (frozen pack; the regularizer's own health)

| metric | parent | cot08 | cot16 | cot24 |
|---|---:|---:|---:|---:|
| greedy legal rate | 96% | 96% | 97% | 98% |
| greedy format ok | 96% | 96% | 98% | 98% |
| sampled legal rate (serving temp) | 100% | 100% | 100% | 100% |
| grounded claim rate | 83% | 100% | 98% | 94% |
| avg reason chars | 255 | 198 | 234 | 192 |
| mean regret (cp) | 677 | 528 | 643 | 561 |

| arm | cot_guard vs parent | detail |
|---|---|---|
| cot08 | PASS | {'legal_rate_drop': 0.005, 'format_rate_drop': 0.005, 'cp_regret_worse': -155.109, 'grounded_rate_drop': -0.174757, 'paired': True, 'paired_positions': 183} |
| cot16 | PASS | {'legal_rate_drop': -0.01, 'format_rate_drop': -0.01, 'cp_regret_worse': -137.688, 'grounded_rate_drop': -0.159606, 'paired': True, 'paired_positions': 186} |
| cot24 | PASS | {'legal_rate_drop': -0.025, 'format_rate_drop': -0.02, 'cp_regret_worse': -151.989, 'grounded_rate_drop': -0.114151, 'paired': True, 'paired_positions': 189} |

## Decision

- arm cot16 does not beat control on the primary metric beyond noise (-0.120, need >= +0.141); not eligible.
- arm cot24 does not beat control on the primary metric beyond noise (-0.150, need >= +0.141); not eligible.
- no arm both beats control on the primary metric beyond noise and passes every guard; keep the current default.
- dose-response is FLAT at this budget: no fraction above cot08 earns its extra tokens, so the builder default stays at 8%.

## What this changes

- Nothing in the builder: `cot_blend.DEFAULT_COT_FRACTION` stays at 8%. `COT_FRACTION=` still overrides per run.
- The fraction axis is CLOSED: at this parent and budget, more commentary rows buy nothing beyond noise, so the remaining commentary lever is SUPPLY (unlocking the big annotated classics with OCR), not fraction.

## Interactions to carry forward

- **Supply.** 162,883 unique commentary rows cover 8% of a corpus only up to 2,036,037 rows. A 2M-row production build at 8% needs 160,000 rows = x1 of current supply, i.e. repeat-fill (cap x4, COMMREP_VERDICT). This sweep ran entirely on UNIQUE rows, so it measures dose, not dose-under-repetition -- the OCR supply unlock is what would let a higher dose ship unique at production scale.
- **Endgame composition.** CoT rows displace terse rows proportionally, so at 24% the pool's ~28% endgame share falls to ~21% of the corpus. Any future dose change moves the endgame fraction too (EGSWEEP_VERDICT owns that axis).
- **Capacity pilot.** Its corpus recipe should take 8% as the blend default; if the pilot changes rank or row budget, the token-share column above is the number to hold constant when comparing.

## Prior evidence this reconciles with

- The original 8% adoption (COT_AB_VERDICT) was 8% vs 0% at a fixed budget: it proved the regularizer exists, not that 8% is optimal.
- An earlier, smaller dose probe (160k rows, an older parent, the v3 slice) also found 16%/24% inside its noise band. This sweep repeats that question at 2.5x the budget, from the current default parent, on the largest commentary slice, and with the shipped-policy bench the older probe did not run.

## Caveats

- 50+50 games per arm: differences inside ±0.14 are ties. This sweep is powered to catch a dose that clearly moves strength, not to split hairs between two working ones.
- One parent, one budget, one epoch. A dose that is flat as a *continuation* of an already-CoT-trained parent could still differ when training from scratch -- untested here.
- Fractions above 24% were not tried; the curve is only mapped over the range that current supply can fill unique at this budget.

No arm is promoted to serving default by this campaign; promotion is a separate, explicit decision.

## Methodology: interruptions, supply headroom, and lane concurrency

### Interruption record

The sweep is a fixed-budget A/B/C: all three arms draw from one identical
terse pool, build 400,000-row corpora, and train under the same
hyperparameters, seed and 1,250-step exposure cap. Only the commentary-CoT
row fraction differs (8% / 16% / 24%).

Three infrastructure interruptions hit the campaign. They cost wall clock;
this section records whether any of them can bias the comparison.

| arm | interruption | effect on training |
|---|---|---|
| cot08 | none | clean |
| cot16 | workflow restart + container reboot mid-arm; resumed from a mid-arm durable save | ~150-200 optimizer updates replayed on already-seen examples |
| cot24 | container reboot at the arm boundary, then a wedged provider session at arm-local step 66; resumed from the arm's durable save at step 0 | 66 steps discarded (weights rolled back, not replayed) -- no extra exposure |

**Unique-example exposure is identical across arms.** The only asymmetry is
cot16's replayed updates: roughly 150-200 of its 1,250 optimizer steps were
applied twice to the same examples. Extra optimization on identical data can
only help that arm, so the confound points one way:

- A cot16 win **inside noise** should be read as a tie, not a win.
- A cot16 **loss** is clean -- the confound was working in its favour.
- cot08 vs cot24 is unaffected by this and is the cleanest comparison in the
  sweep.

cot24's rollback discarded work rather than duplicating it, so it carries no
exposure advantage; it simply cost ~10 minutes of wall clock.

### Supply headroom (all three arms are repeat-free)

The campaign's supply pre-flight reports **162,883 unique rows** available in
`commentary_cot_cp15_v7`. The arms drew 32,000 / 64,000 / 96,000 rows -- all
unique, no repeats anywhere, so the x4 repeat-fill cap never engaged and no
arm was degraded by duplication.

At this corpus size (400,000 rows) current supply would cover a row-fraction
up to roughly 40% before repeats become necessary. The 24% arm consumed 59%
of available supply. The OCR supply unlock therefore does **not** gate this
sweep; it gates fractions above ~40%, or the same fractions at a larger
corpus size.

### Lane concurrency

Out-of-band bench lanes ran alongside training for much of the campaign.
Concurrency changes throughput only -- benches read a frozen checkpoint and
cannot influence training results.

(Auto-generated at campaign completion.)
