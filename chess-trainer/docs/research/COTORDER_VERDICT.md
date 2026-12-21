# Commentary placement: interleaved vs commentary-first vs front-weighted

**Recommended ordering: `mixed`** (UNCHANGED -- interleaving stays the builder default; placement is closed FOR CONTINUATIONS, the regime every production corpus build runs in. Ordering from a FRESH BASE is deliberately left open -- see Caveats).

- Parent: `commscale5_sft` (`commscale5_sft-3e25da17`), continued from state. Every arm trains the SAME 160,000 rows for exactly one epoch (1,250 steps x batch 128) at rank 128 and a constant learning rate -- no warmup, no decay, so ordering is not confounded by a schedule (and front-loading cannot borrow a high-LR head start).
- **Same rows, to the byte.** All three arms hash to one row multiset (`eeff1b85511f20f7...`): 147,200 terse + 12,800 commentary rows drawn from `commentary_cot_cp15_v7`. The control is built by the production builder (`cot_blend`); the other two arms are re-orderings of the control's own lines, and the campaign refuses to train if the digests differ.
- **The corpus file order IS the training order** (`SFT_SHUFFLE=0`). The trainer normally reshuffles before batching, which would have made all three arms the interleaved control.
- Gate per arm: 150+150-game wide bench (noise band ~±0.08) + a 50-game always-score argmax bench (the shipped policy) + the frozen-pack CoT interface run through `cot_guard` against the parent.
- `*` = control (today's interleaved standard). Arms ran one at a time.

## Pre-registered rule

> Primary axis: wide-bench SAMPLED match score vs the interleaved control. A placement arm wins only if it beats the control by at least the bench's noise band (~2 SE) at the resolved game count. Hard guard: its always-score argmax match score may not be below the control's by more than that band. The frozen-pack CoT interface guard is REPORTED for every arm but does not disqualify -- the staged arm is expected to lose the interface by construction, and the question is about the terse residue; what the guard decides is where a placement win may be APPLIED. If the leader's margin lands inside the band at 50 games, the leader and the control alone are re-benched at 150 games and the rule is re-applied there. If no arm wins, placement is neutral: the interleaved default stands and the placement axis is closed.

## The three orderings

| | mixed* | staged | frontload |
|---|---:|---:|---:|
| ordering | interleaved | commentary block first | front-weighted, decaying |
| commentary centre of mass | 0.50 | 0.04 | 0.33 |
| commentary rows | 12,800 | 12,800 | 12,800 |
| corpus tokens | 19,477,043 | 19,477,043 | 19,477,043 |
| commentary token share | 19.8% | 19.8% | 19.8% |

Measured on the actual corpora (tokenizer, 2,000-row sample): a commentary row costs 301.4 tokens vs 106.1 for a terse row (x2.84) -- which is why the budget is stated in tokens and held identical, not in rows.

Commentary ROW share by decile of the run (this is the whole experiment):

| arm | d1 | d2 | d3 | d4 | d5 | d6 | d7 | d8 | d9 | d10 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| mixed | 8% | 8% | 8% | 8% | 8% | 8% | 8% | 8% | 8% | 8% |
| staged | 80% | 0% | 0% | 0% | 0% | 0% | 0% | 0% | 0% | 0% |
| frontload | 15% | 14% | 12% | 10% | 9% | 7% | 6% | 4% | 2% | 1% |

## Wide bench (150+150 games per arm)

| metric | parent | mixed* | staged | frontload |
|---|---:|---:|---:|---:|
| games | 50 | 150 | 50 | 150 |
| **sampled match score** | 0.62 | 0.47 | 0.35 | 0.50 |
| sampled completion | 100% | 95% | 94% | 94% |
| sampled blunder rate | 17% | 18% | 18% | 19% |
| sampled severe blunders | 5% | 6% | 5% | 7% |
| greedy match score | 0.34 | 0.42 | 0.25 | 0.43 |
| greedy completion | 70% | 79% | 58% | 73% |
| greedy blunder rate | 15% | 17% | 18% | 16% |
| greedy median forfeit ply | 100 | 80 | 96 | 72 |

Move-quality numbers are survival-confounded across arms that finish different fractions of their games: read them next to completion rate and forfeit ply, not alone.

## Shipped policy: always-score argmax (50 games per arm)

| metric | parent | mixed* | staged | frontload |
|---|---:|---:|---:|---:|
| argmax match score | 0.72 | 0.71 | 0.62 | 0.69 |
| argmax completion | 100% | 100% | 100% | 100% |
| argmax blunder rate | 16% | 16% | 16% | 18% |
| argmax severe blunders | 5% | 5% | 6% | 6% |

Forfeit-free by construction (every ply plays a scored legal move), so this half is NOT survival-confounded -- it is the honest cross-arm read of how the app would actually play.

## The commentary stage on its own (the staged arm's midpoint)

Benched after the commentary-only phase and BEFORE the terse phase, so the staged arm's starting point is measured rather than assumed. Pure-commentary diets have collapsed models before (60% -> 25% -> 10% legality on two other bases), which is why this column exists.

| metric | parent | after the commentary stage |
|---|---:|---:|
| sampled match score | 0.62 | 0.48 |
| sampled completion | 100% | 94% |
| greedy match score | 0.34 | 0.36 |
| greedy completion | 70% | 68% |
| argmax match score | 0.72 | 0.78 |
| CoT greedy legal rate | 96% | 98% |

## CoT interface (frozen pack; reported, not disqualifying)

| metric | parent | mixed | staged | frontload | staged_cot |
|---|---:|---:|---:|---:|---:|
| greedy legal rate | 96% | 95% | 32% | 92% | 98% |
| greedy format ok | 96% | 96% | 0% | 92% | 98% |
| sampled legal rate (serving temp) | 100% | 98% | 68% | 100% | 100% |
| grounded claim rate | 83% | 83% | -- | 88% | 93% |
| avg reason chars | 255 | 244 | 1436 | 260 | 168 |
| mean regret (cp) | 677 | 749 | 853 | 530 | 729 |

| arm | cot_guard vs parent | detail |
|---|---|---|
| mixed | FAIL | {'legal_rate_drop': 0.01, 'format_rate_drop': 0.01, 'cp_regret_worse': 63.967, 'grounded_rate_drop': -0.008091, 'paired': True, 'paired_positions': 182, 'changed_decisions': {'n': 105, 'better': 46, 'worse': 59, 'tied': 0, 'mean_delta_cp': 110.9, 'median_delta_cp': 5.0, 'warning': 'NEAR-EVEN SPLIT: 46 better / 59 worse (sign-test z = -1.27 < 2). A good mean here is carried by a fat tail of rare rescues, not a per-decision edge, and the two-ply search lane proved that shape is worth zero Elo in games (task #449). Do not pass a gate on the mean alone.'}, 'split_warning': 'NEAR-EVEN SPLIT: 46 better / 59 worse (sign-test z = -1.27 < 2). A good mean here is carried by a fat tail of rare rescues, not a per-decision edge, and the two-ply search lane proved that shape is worth zero Elo in games (task #449). Do not pass a gate on the mean alone.'} |
| staged | FAIL | {'legal_rate_drop': 0.64, 'format_rate_drop': 0.96, 'cp_regret_worse': -132.574, 'grounded_rate_drop': None, 'paired': True, 'paired_positions': 61, 'changed_decisions': {'n': 37, 'better': 15, 'worse': 22, 'tied': 0, 'mean_delta_cp': -218.6, 'median_delta_cp': 12.0, 'warning': 'NEAR-EVEN SPLIT: 15 better / 22 worse (sign-test z = -1.15 < 2). A good mean here is carried by a fat tail of rare rescues, not a per-decision edge, and the two-ply search lane proved that shape is worth zero Elo in games (task #449). Do not pass a gate on the mean alone.'}, 'split_warning': 'NEAR-EVEN SPLIT: 15 better / 22 worse (sign-test z = -1.15 < 2). A good mean here is carried by a fat tail of rare rescues, not a per-decision edge, and the two-ply search lane proved that shape is worth zero Elo in games (task #449). Do not pass a gate on the mean alone.'} |
| frontload | PASS | {'legal_rate_drop': 0.045, 'format_rate_drop': 0.04, 'cp_regret_worse': -181.602, 'grounded_rate_drop': -0.049757, 'paired': True, 'paired_positions': 176, 'changed_decisions': {'n': 107, 'better': 44, 'worse': 63, 'tied': 0, 'mean_delta_cp': -298.7, 'median_delta_cp': 11.0, 'warning': 'NEAR-EVEN SPLIT: 44 better / 63 worse (sign-test z = -1.84 < 2). A good mean here is carried by a fat tail of rare rescues, not a per-decision edge, and the two-ply search lane proved that shape is worth zero Elo in games (task #449). Do not pass a gate on the mean alone.'}, 'split_warning': 'NEAR-EVEN SPLIT: 44 better / 63 worse (sign-test z = -1.84 < 2). A good mean here is carried by a fat tail of rare rescues, not a per-decision edge, and the two-ply search lane proved that shape is worth zero Elo in games (task #449). Do not pass a gate on the mean alone.'} |
| staged_cot | PASS | {'legal_rate_drop': -0.025, 'format_rate_drop': -0.02, 'cp_regret_worse': 19.286, 'grounded_rate_drop': -0.100433, 'paired': True, 'paired_positions': 189, 'changed_decisions': {'n': 99, 'better': 35, 'worse': 64, 'tied': 0, 'mean_delta_cp': 36.8, 'median_delta_cp': 11.0, 'warning': 'NEAR-EVEN SPLIT: 35 better / 64 worse (sign-test z = -2.91 < 2). A good mean here is carried by a fat tail of rare rescues, not a per-decision edge, and the two-ply search lane proved that shape is worth zero Elo in games (task #449). Do not pass a gate on the mean alone.'}, 'split_warning': 'NEAR-EVEN SPLIT: 35 better / 64 worse (sign-test z = -2.91 < 2). A good mean here is carried by a fat tail of rare rescues, not a per-decision edge, and the two-ply search lane proved that shape is worth zero Elo in games (task #449). Do not pass a gate on the mean alone.'} |

## Decision

- mixed: CoT interface guard vs the parent FAILED ({'legal_rate_drop': 0.01, 'format_rate_drop': 0.01, 'cp_regret_worse': 63.967, 'grounded_rate_drop': -0.008091, 'paired': True, 'paired_positions': 182, 'changed_decisions': {'n': 105, 'better': 46, 'worse': 59, 'tied': 0, 'mean_delta_cp': 110.9, 'median_delta_cp': 5.0, 'warning': 'NEAR-EVEN SPLIT: 46 better / 59 worse (sign-test z = -1.27 < 2). A good mean here is carried by a fat tail of rare rescues, not a per-decision edge, and the two-ply search lane proved that shape is worth zero Elo in games (task #449). Do not pass a gate on the mean alone.'}, 'split_warning': 'NEAR-EVEN SPLIT: 46 better / 59 worse (sign-test z = -1.27 < 2). A good mean here is carried by a fat tail of rare rescues, not a per-decision edge, and the two-ply search lane proved that shape is worth zero Elo in games (task #449). Do not pass a gate on the mean alone.'}) -- reported, not disqualifying; it limits where this ordering may be applied.
- staged: CoT interface guard vs the parent FAILED ({'legal_rate_drop': 0.64, 'format_rate_drop': 0.96, 'cp_regret_worse': -132.574, 'grounded_rate_drop': None, 'paired': True, 'paired_positions': 61, 'changed_decisions': {'n': 37, 'better': 15, 'worse': 22, 'tied': 0, 'mean_delta_cp': -218.6, 'median_delta_cp': 12.0, 'warning': 'NEAR-EVEN SPLIT: 15 better / 22 worse (sign-test z = -1.15 < 2). A good mean here is carried by a fat tail of rare rescues, not a per-decision edge, and the two-ply search lane proved that shape is worth zero Elo in games (task #449). Do not pass a gate on the mean alone.'}, 'split_warning': 'NEAR-EVEN SPLIT: 15 better / 22 worse (sign-test z = -1.15 < 2). A good mean here is carried by a fat tail of rare rescues, not a per-decision edge, and the two-ply search lane proved that shape is worth zero Elo in games (task #449). Do not pass a gate on the mean alone.'}) -- reported, not disqualifying; it limits where this ordering may be applied.
- arm frontload does not beat control on the primary metric beyond noise (+0.027, need >= +0.082); not eligible.
- arm staged does not beat control on the primary metric beyond noise (-0.123, need >= +0.082); not eligible.
- no arm both beats control on the primary metric beyond noise and passes every guard; keep the current default.
- PLACEMENT IS NEUTRAL at this budget: neither a commentary-first stage nor a front-weighted decaying dose beats interleaving beyond noise, so the builder keeps interleaving and the placement axis is CLOSED -- the remaining commentary lever is supply, not position.

- Escalated: `frontload` and the control were re-benched at 150 games because the 50-game margin (-0.09) sat inside that bench's ±0.14 band. The rule was re-applied at the larger count.

## What this changes

- Nothing in the builder: commentary stays interleaved and `SFT_SHUFFLE` stays at its default (reshuffle ON). The staged mode and the ordering knob remain available for future curriculum work; nothing depends on them.
- **Placement is CLOSED for continuations.** Position was worth nothing beyond noise at this budget, so no future *continuation* should re-open it by intuition. In this regime the remaining commentary lever is SUPPLY (more unique rows), not POSITION and not FRACTION (COTDOSE_VERDICT closed that at 8%).
- **Left open on purpose: ordering from a fresh base.** Every arm here continues from a parent that already absorbed ~8% interleaved commentary across its whole lineage, so a commentary-first block is a tail on a saturated model, not an initialization. That version of the question is untested and expensive (see Caveats); it is parked for a future run, not closed by this one.
  - **ANSWERED (August 2026) -- see [`COTORDER_FRESH_VERDICT.md`](COTORDER_FRESH_VERDICT.md).** Three arms of 1M rows each from a fresh `Qwen/Qwen3-8B`, graded on sampled completion with legality as the tie-break: staged tied the interleaved control (0.560 vs 0.560) while front-weighting came in **below its band** (0.340, band ±0.199), which is that pre-registration's REGRESSION clause. So from scratch, placement is not a lever upward and one ordering is actively worse; interleaving stands in both regimes, and the caveat above now applies only to budgets far past 1M rows.

## Caveats

- 150+150 games per arm: differences inside ±0.08 are ties. The leading arm was escalated when its margin fell inside the 50-game band, which is the only way a small real effect could have been caught here.
- One parent, one budget, one epoch, one seed. A single-seed A/B cannot separate a small placement effect from run-to-run variance; what it can do -- and did -- is bound how large any effect can be.
- **A continuation, not a from-scratch run.** Every arm starts from `commscale5_sft`, matching the whole family of fixed-budget commentary A/Bs (the CoT A/B, the dose sweep, the fill A/B and the raw-text A/B are all 160k-400k-row continuations) so these numbers sit beside the existing 8% control. Re-running the three orderings on a fresh base is not a drop-in swap: the from-scratch lineage reads sampled match 0.04 at 10M rows, so at this budget all three arms would sit on the bench floor and resolve nothing. That experiment needs millions of rows per arm and completion/legality as its primary metric -- which is why it is parked rather than run.
- The commentary stage is 8% of the run by construction (that is the settled dose). A LONGER commentary stage is not what this measured, and prior pure-commentary scaling says it would collapse the model, not help it.
- Terse-first / commentary-last was deliberately not run: the final phase is known to dominate the interface, so that ordering trades terse strength for chain-of-thought and answers a different question.

No arm is promoted to serving default by this campaign; promotion is a separate, explicit decision.

Cross-ref: the ADDITIVE variant of the fresh-base question — a raw
chess-literature pretraining stage prepended on top of the terse budget
rather than a placement change inside it — was tested by the rawlit campaign
(task #522). The pre-registered rule returned CLOSED at the 1M terse budget
(+0.100 sampled completion vs the ≥+0.115 band at 150 games), but the owner
recorded the result as a genuine SUCCESS: the lane is OPEN and escalates to
full-parameter GPU pretraining — see `RAWLIT_VERDICT.md` ("Owner decision").

(Auto-generated at campaign completion.)
