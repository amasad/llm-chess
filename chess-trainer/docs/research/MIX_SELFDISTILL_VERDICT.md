# Self-distilled mix SFT verdict (STaR-style: teach the model from its own best moves)

- Run: `mix_selfdistill` -> milestone `mixsd_sft-5cd7210b` (continued from `mix_sft`)
- Corpus: 180,000 terse + 14,000 self-distilled CoT (7.2% CoT), plies {'min_ply': 0, 'median_ply': 12.0, 'max_ply': 59, 'frac_ply_ge_20': 0.3121, 'frac_ply_ge_30': 0.1363}
- Slice generation (zero OpenAI): source `mix_sft_sampler`, acceptance 0.7511 over 21,290 on-policy positions (115,096 candidates @ T=0.8, gate <= 15cp); slice grounded-claim rate 0.986

## Gate vs mix_sft baseline (pre-#212 numbers)

- FAIL  terse within noise: legal 100% vs 100% (>= -5pp), completion 33% vs 83% (>= -2 games)
- PASS  CoT legal >= baseline: 90% vs 90%
- FAIL  CoT avg cp loss <= 50: 140
- PASS  CoT grounded-claim rate >= 90%: 92%

## Verdict: **GATE FAILED -- self-distilled slice did not hold the mix baseline**

## Side-by-side (native_eval arms; this run vs mix_sft-35d76d5f)

| metric | self-distill mix | baseline mix |
|---|---:|---:|
| terse legal | 100% | 100% |
| terse completion | 33% | 83% |
| terse avg cp loss | 70 | 91 |
| CoT legal | 90% | 90% |
| CoT avg cp loss | 140 | 46 |
| CoT completion | 0% | 0% |
| CoT grounded-claim rate | 92% | 92% |
| CoT avg reasoning chars | 270 | 276 |
| CoT avg completion tokens | 93.2 | 95.3 |

## Secondary signal: CoT full-game completion + forfeit plies

- native_eval CoT forfeit plies: this run [8, 11, 20, 25, 27, 30] vs baseline [6, 14, 17, 18, 39, 41]
- CoT game bench (12+12): greedy completion 8% (forfeits [17, 22, 22, 23, 28, 29, 29, 30, 35, 38, 104]), sampled completion 8% (forfeits [18, 23, 32, 33, 44, 65, 69, 71, 76, 89, 116])

## Terse benches (this checkpoint)

- 20+20: greedy 70%, sampled 90% (baseline mix_sft 20+20: greedy 55%, sampled 85%)
- wide bench (50+50): greedy 52%, sampled 94%

## Trace quality (the model's own accepted traces)

Baseline (templated) sample, for contrast:

> Black to move in the opening. The strongest try is h6 (the pawn goes from h7 to h6), a rook-pawn push. After it, it leaves Black with a slight edge (+0.35); play might continue h6 Bf4 e6 e3. e6 is a close second, but this is cleaner. I commit to it. <move>h7h6</move>

New-checkpoint greedy CoT samples:

> Black to move in the opening. The strongest try is d5 (the pawn goes from d7 to d5), fighting for the centre. After it, it leaves White with a slight edge (+0.30); play might continue d5 cxd5 Nxd5 Nf3. h6 is a close second, but this is cleaner. That's my move. <move>d7d5</move>
> White to move in the opening. The strongest try is e5 (the pawn goes from e4 to e5), fighting for the centre. After it, it leaves White with a clear advantage (+1.06); play might continue e5 d4 exd4 Nxd4. d4 is a close second, but this is cleaner. That's my move. <move>e4e5</move>
> White to move in the opening. The strongest try is bxa5 (the pawn goes from b4 to a5, taking the pawn on a5), a flank pawn advance. It leaves black with a large advantage (+2.69), with a likely line bxa5 d5 b6 Qd7. bxa5 is a close second, but this is cleaner. That's my move. <move>b4a5</move>

Training-slice self-distilled traces (deterministic sample):

1. It is Black's turn (the opening). The strongest try is e5 (the pawn goes from e7 to e5), fighting for the centre. Then the position stays about level (-0.31), for example e5 c4 e4 Bb5+. Nf6 is a close second, but this is cleaner. I commit to it. <move>e7e5</move>
2. White is on move here in the opening. I like e4 (the pawn goes from e2 to e4), striking in the centre. It leaves black with a slight edge (+0.34), with a likely line e4 Qf6 Nc3 d5. Nf3 is also fine; I'll take the top choice. So I'll play it. <move>e2e4</move>
3. White is on move here in the middlegame. The strongest try is Kc3 (the king goes from b4 to c3). After it, it leaves Black with a winning position (+6.64); play might continue Kc3 e4fxe5 Bb2. Kd2 is a close second, but this is cleaner. I commit to it. <move>b4c3</move>
4. White to move in the opening. The best move looks like b5 (the pawn goes from b4 to b5), a flank pawn advance. After it, the position stays about level (+0.04); play might continue b5 Bd6 e4 Nf6. bxa5 is also fine; I'll take the top choice. So I'll play it. <move>b4b5</move>
5. White to move in the middlegame. The strongest try is d4 (the pawn goes from d2 to d4), fighting for the centre. It leaves black with a winning position (+6.43), with a likely line d4 exd4 Qb3 Bd6. d3 is also fine; I'll take the top choice. So I'll play it. <move>d2d4</move>
6. Black to move in the middlegame. The strongest try is e4 (the pawn goes from e5 to e4), fighting for the centre. After it, it leaves White with a large advantage (+3.04); play might continue e4 Ng4 h6 f6. Nd6 is a close second, but this is cleaner. I commit to it. <move>e5e4</move>
7. White is on move here in the opening. The best move looks like Nxc3 (the knight goes from b1 to c3, taking the pawn on c3), getting a minor out. After it, it leaves Black with a large advantage (+4.65); play might continue Nxc3 c5 Nf3 Bxg1. Nxc3 is also fine; I'll take the top choice. That's my move. <move>b1c3</move>
8. It is Black's turn (the opening). I like d6 (the pawn goes from d7 to d6), striking in the centre. Then it leaves White with a clear advantage (+1.75), for example d6 Qf4 Ng8 Qe2. d5 is a close second, but this is cleaner. So I'll play it. <move>d7d6</move>
9. White is on move here in the middlegame. I like a4 (the pawn goes from a3 to a4), a flank pawn advance. Then it leaves Black with a winning position (+11.07), for example a likely line a4 Bxg5 Nxc3 Bxg5. The alternative gxf4 is worse, giving up about 1.76 pawns. So I'll play it. <move>a3a4</move>
10. Black to move in the opening. I like d5 (the pawn goes from d7 to d5), fighting for the centre. It leaves white with a slight edge (+0.78), with a likely line d5 Nc4 Nf6 e4. The alternative Nc6 is worse, giving up about 1.65 pawns. So I'll play it. <move>d7d5</move>
11. White is on move here in the opening. I like Bg2 (the bishop goes from f1 to g2), bringing a piece into play. After it, it leaves Black with a clear advantage (+1.88); play might continue Bg2 d4 g5 Ne8. Qc2 is a close second, but this is cleaner. I commit to it. <move>f1g2</move>
12. It is Black's turn (the opening). The best move looks like Nf6 (the knight goes from g8 to f6), getting a minor out. It leaves white with a large advantage (+2.69), with a likely line Nf6 Nc2 O-O dxe5. d6 is a close second, but this is cleaner. That's my move. <move>g8f6</move>

(Auto-generated at campaign completion.)
