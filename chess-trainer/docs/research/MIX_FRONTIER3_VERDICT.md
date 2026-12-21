# Frontier-distilled mix SFT verdict (task: swap the CoT slice)

- Run: `mix_frontier3` -> milestone `mixf3_sft-7f114281` (continued from `mix_sft`)
- Corpus: 180,000 terse + 12,273 frontier CoT (6.4% CoT), plies {'min_ply': 0, 'median_ply': 11, 'max_ply': 39, 'frac_ply_ge_20': 0.2951, 'frac_ply_ge_30': 0.1411}
- Slice generation: acceptance 1.0 over 0 frontier prompts; tokens in/out 0/0 (model gpt-5.6-luna)

## Gate vs mix_sft baseline (pre-#212 numbers)

- FAIL  terse within noise: legal 100% vs 100% (>= -5pp), completion 33% vs 83% (>= -2 games)
- PASS  CoT legal >= baseline: 95% vs 90%
- FAIL  CoT avg cp loss <= 50: 146
- FAIL  CoT grounded-claim rate >= 90%: 82%

## Verdict: **GATE FAILED -- frontier-distilled slice did not hold the mix baseline**

## Side-by-side (native_eval arms; this run vs mix_sft-35d76d5f)

| metric | frontier mix | baseline mix |
|---|---:|---:|
| terse legal | 100% | 100% |
| terse completion | 33% | 83% |
| terse avg cp loss | 64 | 91 |
| CoT legal | 95% | 90% |
| CoT avg cp loss | 146 | 46 |
| CoT completion (structural 0%) | 0% | 0% |
| CoT grounded-claim rate | 82% | 92% |
| CoT avg reasoning chars | 187 | 276 |
| CoT avg completion tokens | 50.3 | 95.3 |

## Terse benches (this checkpoint)

- 20+20: greedy 55%, sampled 90% (baseline mix_sft 20+20: greedy 55%, sampled 85%)
- wide bench (50+50): greedy 40%, sampled 84%

## Trace quality: what the templates never said

Baseline (templated) sample, for contrast:

> Black to move in the opening. The strongest try is h6 (the pawn goes from h7 to h6), a rook-pawn push. After it, it leaves Black with a slight edge (+0.35); play might continue h6 Bf4 e6 e3. e6 is a close second, but this is cleaner. I commit to it. <move>h7h6</move>

New-checkpoint greedy CoT samples:

> 3...h6 attacks the bishop and forces it to move, gaining space and forcing it to retreat or exchange the bishop. The move is preferable to 3...Nf6, which is playable but allows 4.e4 and gives White a comfortable centre without being challenged. <move>h7h6</move>
> 5.h3 attacks the bishop and forces it to retreat, gaining space and forcing it to retreat or exchange the bishop. The move also prevents Black from gaining space with ...dxe4 and leaves Black’s bishop on g4. <move>h2h3</move>
> White should play bxa5, removing the loose pawn and winning a pawn before Black can consolidate or capture on b4. The capture is safe because the pawn on a5 is clear and Black’s queen is protected by the queen. <move>b4a5</move>

Training-slice frontier traces (deterministic sample):

1. 9...Rg8 moves the rook to safety and leaves the knight’s exchange with Bxe7 Qxe7 available. <move>h8g8</move>
2. 8.Qxf7+ gives check, and it is mate because the queen cannot be interposed or captured, while every king escape square is occupied or controlled. <move>h5f7</move>
3. ...Nf6 develops with tempo by attacking e4 and makes White spend time defending or clarifying the centre. It also prepares ...d5 under better circumstances while improving kingside development. <move>g8f6</move>
4. 4...d5 establishes a protected central pawn, opens the queen and c8-bishop, and threatens ...d4, chasing the c3-knight. <move>d7d5</move>
5. White should play d4, immediately challenging the c5 pawn and claiming a strong central foothold before Black can consolidate. The move also exploits Black’s lost tempi and undeveloped position by opening lines while the king remains in the center. <move>d2d4</move>
6. 3...e6 prepares ...d5, reinforces the d5-square, and develops the f8-bishop while safely neutralizing the pressure on f7. <move>e7e6</move>
7. White should exploit this fork by capturing the queen with exf6, winning the most valuable attacked piece. Black can recapture the pawn with Nxf6, but that still leaves White a queen ahead. <move>e5f6</move>
8. Black should play Nd4, saving the attacked knight while forcing the queen to respond and establishing a strong central outpost. <move>c6d4</move>
9. 8.Nxc4 simply wins back the pawn, develops the knight to an active square, and removes Black’s only advanced foothold. <move>d2c4</move>
10. 3.Nxd5 captures this pawn, and if Black tries Qxd5, exd5 wins the queen, so the knight cannot be recaptured directly. This exploits the tactical protection of the knight while preserving White’s e-pawn and winning a pawn. <move>c3d5</move>
11. Black should play **Bxd6**, removing the checking knight and eliminating its threats while safely resolving the check. <move>b4d6</move>
12. 18.Bxd2 removes the dangerous rook and wins material while eliminating the double attack on the knight. <move>e3d2</move>

(Auto-generated at campaign completion.)

## Lane closed: frontier distillation for the mix CoT slice is over

Three attempts, three gate failures on CoT avg cp loss vs the templated
baseline's 46:

1. Loose gate (cp<=40 labels, rich traces): 101
2. Strict gate (cp<=15 labels, same rich style): 81
3. Condensed traces (same cp<=15 labels, traces cut to the 1-2 sentence
   causal core, ~187 chars vs 451): **146 — the worst of the three** — and
   grounded-claim rate dropped to 82%.

Condensation removed the scene-setting/contrast context that made the rich
traces grounded, and move strength got *worse*, not better. Neither label
quality (attempt 2) nor trace length (attempt 3) rescues the recipe: the
templated slice wins because its prose is generated *from* the engine
analysis of the chosen move, so every token is move-predictive. Frontier
prose — long or short — is written about the move, not derived from it.

**The frontier-distillation lane for the mix CoT slice is closed for good.**
Do not spend further frontier budget, condensation passes, or slice-share
sweeps on this recipe.
