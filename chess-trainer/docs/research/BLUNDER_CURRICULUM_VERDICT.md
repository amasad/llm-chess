# Anti-Blunder Curriculum — Verdict (Task: blunder SFT campaign, July 2026)

## Verdict: NEUTRAL — completion holds, blunder rate did not clear the STRONG bar; no finisher chunk run.

## Setup
- Base: `mix_sft-35d76d5f` (30M-lineage mix champion), continued SFT via `blunder_sft_run` (Tinker, rank-128).
- Curriculum: **sharp slice** `sharp_gap200_d20_r2000000` (2M rows, best-vs-second-best eval gap ≥200cp, Stockfish-best labels, deduped) + **mistake slice** `mistake_mix_sft_35d76d5f_cp100_g1000` (9,256 own-blunder positions from 1000 champion self-play games, cp-loss ≥100, Stockfish-correct labels, ×4 upweight).
- Total corpus 13.7M rows / 7 shards; curriculum ≈ 15% of the diet. Trained to 106,543 steps with mid-run benching (no stop signal ever fired).
- Final checkpoint: **`blun_sft-73e72512`** (state `tinker://sample-c6001eb84da6:train:0/weights/chess-sft-final`).

## Pre-registered STRONG criteria
Blunder rate −2pp on ≥1 policy, not +1pp worse on the other, completion within 12pp of baseline on both.

## Results (50+50 wide bench, always-score policy)
| metric | baseline (mix_sft) | blun_sft | Δ |
|---|---|---|---|
| greedy completion | 42% | **50%** | +8pp |
| greedy blunder / severe | 17.2% / 6.2% | 17.8% / 5.6% | +0.6 / −0.7pp |
| greedy match score | — | 0.29 | |
| sampled completion | 90% | 80% | −10pp (within 12pp guard) |
| sampled blunder / severe | 19.2% / 6.4% | 17.8% / 6.0% | **−1.4** / −0.4pp |
| sampled match score | — | 0.42 | |

- Sampled blunder improved −1.4pp but missed the −2pp bar; greedy blunder flat (+0.6pp).
- Completion guard holds on both policies (greedy actually improved).
- Per the pre-registered gate, the outcome-reward finisher chunk was **not** run.

## Interpretation
- The curriculum is safe (no regression; greedy completion up, severe blunders slightly down on both) but the sharp/mistake diet at 15% does not move the headline blunder rate meaningfully. Blunder rate appears less data-composition-sensitive than completion was.
- The mistake slice landed at 9,256 rows (below the 20–50k target) — 1000 self-play games simply didn't produce more ≥100cp positions; a bigger harvest would need many more games.
- No promotion decision here; serving default unchanged.

## Artifacts
- Campaign doc: `chess-trainer/artifacts/blunder_sft_campaign.json` (`baseline_wide`, `final_wide`, `verdict`).
- Registry: `blun_sft-73e72512` annotated with wide bench + verdict; flat pointers `blun_sft` / `blun_sft_sampler` set.
- Datasets registered: `sharp_gap200_d20_r2000000`, `mistake_mix_sft_35d76d5f_cp100_g1000` (Object Storage mirrored).

## Follow-up (task #286)

The mistake slice was re-harvested at scale (36,871 rows) and isolated in a fixed-budget A/B: see MISTAKE_SCALE_VERDICT.md.
