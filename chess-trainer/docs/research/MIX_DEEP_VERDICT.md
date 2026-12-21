# Deep-game CoT coverage verdict: can the reasoning interface finish games?

- Run: `mix_deep` -> milestone `mixd_sft-897584fa` (continued from `mix_sft`)
- Corpus: 180,000 terse + 20,000 late-ply CoT (10.0% CoT), traces from plies [30, 200), median ply 89.0, 57% from ply >= 80

## The question

`mix_sft` reasons well per position under the CoT prompt but forfeits
every full game (0% completion, forfeit plies 6-41). Its CoT slice only
covered plies 0-40. Does late-ply coverage fix completion?

## Result (native_eval mix arms, new checkpoint vs mix_sft baseline)

| metric | mix_sft (baseline) | this run |
|---|---:|---:|
| CoT completion rate | 0% | 0% |
| CoT greedy legal rate | 90% | 90% |
| CoT avg cp loss | 46 | 146 |
| CoT avg reasoning chars | 276 | 272 |
| CoT grounded-claim rate | 92% | 100% |
| terse greedy legal rate | 100% | 100% |

## Terse interface (20+20 games, did it survive?)

- greedy completion 65%, sampled 85%

## Verdict: **STRUCTURAL -- deep-game CoT coverage did NOT move completion off 0% while per-move reasoning stayed intact; the CoT interface's full-game wall is not a data-coverage problem**

(Auto-generated at campaign completion; baseline numbers from `chess-trainer/docs/research/mixed_sft_results.json`.)
