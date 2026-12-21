# Scarce-commentary fill verdict (task #403)

**Default when the CoT blend budget exceeds unique supply: `repeat`** (`cot_blend.DEFAULT_FILL_STRATEGY`; the others stay available via `COT_FILL=`).

- Parent: `commscale5_sft` (`commscale5_sft-3e25da17`), continued from state; 160,000 rows/arm, 1 epoch, rank 128, batch 128, identical hyperparameters, same shuffle seed.
- Budget: 8% of 160,000 = 12,800 CoT rows; simulated unique supply 3,200 rows (x4 shortfall) from `commentary_cot_cp15_v7`.
- Terse rows: one shared pool from `egsweep_eg30_dataset_s400000` (32,000 pre-existing CoT rows stripped), identical across arms.
- Gate: 50+50-game wide bench per arm (noise band ~±0.14 on rates/match) + the frozen-pack CoT interface run through `cot_guard` against the parent.
- `*` = reference arm: `fresh` shows what the same budget buys when supply is NOT short, so it is measured but can never be the default.

## Wide bench (50+50 games per arm)

| metric | rep4 (repeat) | shrink (shrink) | fresh (unique*) |
|---|---:|---:|---:|
| sampled match score | 0.45 | 0.52 | 0.49 |
| sampled completion | 98% | 98% | 100% |
| sampled blunder rate | 16% | 17% | 20% |
| sampled severe blunders | 6% | 6% | 6% |
| greedy match score | 0.32 | 0.30 | 0.27 |
| greedy completion | 64% | 76% | 70% |
| greedy blunder rate | 15% | 16% | 15% |
| greedy median forfeit ply | 86 | 84 | 70 |

Move-quality numbers are survival-confounded across arms that finish different fractions of their games: read them next to completion rate and forfeit ply, not alone.

## CoT interface (frozen pack; the blend's actual job)

| metric | parent | rep4 | shrink | fresh |
|---|---:|---:|---:|---:|
| greedy legal rate | 96% | 98% | 86% | 96% |
| greedy format ok | 96% | 98% | 88% | 96% |
| sampled legal rate (serving temp) | 100% | 98% | 99% | 98% |
| grounded claim rate | 83% | 85% | 63% | 72% |
| avg reason chars | 255 | 191 | 577 | 330 |
| mean regret (cp) | 677 | 780 | 594 | 600 |

| arm | cot_guard vs parent | detail |
|---|---|---|
| rep4 | PASS | {'legal_rate_drop': -0.015, 'format_rate_drop': -0.02, 'cp_regret_worse': -30.898, 'grounded_rate_drop': -0.020118, 'paired': True, 'paired_positions': 187} |
| shrink | FAIL | {'legal_rate_drop': 0.095, 'format_rate_drop': 0.085, 'cp_regret_worse': -93.5, 'grounded_rate_drop': 0.199494, 'paired': True, 'paired_positions': 168} |
| fresh | FAIL | {'legal_rate_drop': 0.0, 'format_rate_drop': 0.0, 'cp_regret_worse': 18.027, 'grounded_rate_drop': 0.100666, 'paired': True, 'paired_positions': 184} |

## Decision

- shrink DISQUALIFIED: CoT interface guard failed vs the parent ({'legal_rate_drop': 0.095, 'format_rate_drop': 0.085, 'cp_regret_worse': -93.5, 'grounded_rate_drop': 0.199494, 'paired': True, 'paired_positions': 168}).
- only rep4 cleared the interface guard.

Cost of scarcity: the `fresh` reference (12,800 unique rows) is +0.04 sampled match vs the winning strategy (within the ±0.14 noise band).

## What changed in the builder

- `cot_blend.DEFAULT_FILL_STRATEGY = "repeat"`; `COT_FILL=repeat|shrink|pad` overrides per run, `COT_MAX_REPEATS` caps repetition (default 4), `COT_PAD_KEY` names the padding slice (padding hard-fails without one).
- Every build prints unique supply vs budget and the fill strategy, and records them in the dataset registry under `blend:<corpus>`.

## Caveats

- Scarcity is simulated: 3,200 unique rows repeated to a 12,800-row budget reproduces the *repetition factor* of the real regime (~163k unique rows in a >2M-row corpus), not its absolute diversity. A 4x repeat of 163k distinct rows is strictly more diverse than what was tested here, so this is the conservative end.
- 50+50 games per arm: differences inside ±0.14 are ties, and this campaign is powered to detect a strategy that *breaks* the blend, not to split hairs between two working ones.

No arm is promoted to serving default by this campaign; promotion is a separate, explicit decision.

(Auto-generated at campaign completion.)
