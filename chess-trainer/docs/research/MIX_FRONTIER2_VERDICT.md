# Frontier-distilled mix SFT verdict (task: swap the CoT slice)

- Run: `mix_frontier2` -> milestone `mixf2_sft-ac642915` (continued from `mix_sft`)
- Corpus: 180,000 terse + 12,083 frontier CoT (6.3% CoT), plies {'min_ply': 0, 'median_ply': 11, 'max_ply': 39, 'frac_ply_ge_20': 0.2952, 'frac_ply_ge_30': 0.141}
- Slice generation: acceptance 0.6911 over 12,891 frontier prompts; tokens in/out 7,336,189/23,622,134 (model gpt-5.6-luna)

## Gate vs mix_sft baseline (pre-#212 numbers)

- PASS  terse within noise: legal 100% vs 100% (>= -5pp), completion 67% vs 83% (>= -2 games)
- FAIL  CoT legal >= baseline: 85% vs 90%
- FAIL  CoT avg cp loss <= 50: 81
- PASS  CoT grounded-claim rate >= 90%: 96%

## Verdict: **GATE FAILED -- frontier-distilled slice did not hold the mix baseline**

## Side-by-side (native_eval arms; this run vs mix_sft-35d76d5f)

| metric | frontier mix | baseline mix |
|---|---:|---:|
| terse legal | 100% | 100% |
| terse completion | 67% | 83% |
| terse avg cp loss | 63 | 91 |
| CoT legal | 85% | 90% |
| CoT avg cp loss | 81 | 46 |
| CoT completion (structural 0%) | 0% | 0% |
| CoT grounded-claim rate | 96% | 92% |
| CoT avg reasoning chars | 451 | 276 |
| CoT avg completion tokens | 129.4 | 95.3 |

## Terse benches (this checkpoint)

- 20+20: greedy 55%, sampled 70% (baseline mix_sft 20+20: greedy 55%, sampled 85%)
- wide bench (50+50): greedy 40%, sampled 82%

## Trace quality: what the templates never said

Baseline (templated) sample, for contrast:

> Black to move in the opening. The strongest try is h6 (the pawn goes from h7 to h6), a rook-pawn push. After it, it leaves Black with a slight edge (+0.35); play might continue h6 Bf4 e6 e3. e6 is a close second, but this is cleaner. I commit to it. <move>h7h6</move>

New-checkpoint greedy CoT samples:

> There are no checks, pins, or immediate captures; the position is quiet, with White’s bishop on g5 eyeing the e7-pawn and Black’s knight on c6 somewhat exposed. 3...h6 immediately attacks the bishop and gains a tempo while forcing it to spend a tempo relocating. The move also prevents White from consolidating comfortably with e4, whereas 3...e6 is solid but less active than the bishop’s development. By contrast, 3...h6 merely drives the bishop away and allows White to consolidate with e3, so it 
> There are no immediate checks; Black’s bishop on g4 attacks the knight on f3, while White’s e4-pawn attacks the d5-pawn, and Black’s bishop on g4 attacks the knight on f3. White should play h3, attacking the bishop and gaining a tempo while preserving the option of developing. The move is safe because the bishop on e2 cannot be challenged by Black’s bishop, while Black’s bishop on g4 eyes the knight on f3. By contrast, 5.e5? dxe4 simply loses the e4-pawn without a clean recapture, while 5.Bg4 me
> There are no immediate checks; Black’s a5-pawn attacks the b4-pawn, while White’s rook on e3 attacks the e5-pawn, which is defended by the bishop on b7. 7.Rxb5 wins the loose pawn, and after ...axb4 Black can recapture with the a-pawn, White has exchanged a rook for a pawn. The alternative 7.bxa5 merely wins a pawn but leaves the b5-pawn alive and allows Black to consolidate with ...a4, so it is less effective. <move>e3b3</move>

Training-slice frontier traces (deterministic sample):

1. There are no immediate checks, but White’s bishop on f6 attacks both the rook on h8 and the knight on e7, while the knight is defended by the queen on d8. Black must save the rook, since otherwise Bxh8 wins it outright. 9...Rg8 moves the rook to safety and leaves the knight’s exchange with Bxe7 Qxe7 available. Moving the knight instead, such as 9...Ng8, fails to 10.Bxh8, while 9...h6 also allows the bishop to take the rook. <move>h8g8</move>
2. Black’s king is exposed, the f7-pawn is capturable, and the knight on d5 is attacked by the bishop on c4; White’s knight on g5 protects f7. 8.Qxf7+ gives check, and it is mate because the queen cannot be interposed or captured, while every king escape square is occupied or controlled. For example, 8.Bxd5 misses this forced mate and allows Black to consolidate, whereas the immediate queen capture ends the game. <move>h5f7</move>
3. There are no immediate checks or hanging pieces; White’s bishop pressures f7, while the e4-pawn is Black’s key target. ...Nf6 develops with tempo by attacking e4 and makes White spend time defending or clarifying the centre. It also prepares ...d5 under better circumstances while improving kingside development. By contrast, ...Bc5 develops but does not challenge e4, letting White consolidate with d3 and c3. <move>g8f6</move>
4. There are no immediate checks, and no pieces are currently hanging; the key feature is White’s extra, advanced f5-pawn and Black’s need to strike in the centre. 4...d5 establishes a protected central pawn, opens the queen and c8-bishop, and threatens ...d4, chasing the c3-knight. 4...e5? is inferior because the pawn is inadequately defended and White can simply take it with 5.Nxe5. Thus Black should play the active central break immediately. <move>d7d5</move>
5. There are no immediate checks, pins, or hanging pieces; the position is quiet, with Black’s early h-pawn advance weakening the kingside while the center remains open. White should play d4, immediately challenging the c5 pawn and claiming a strong central foothold before Black can consolidate. The move also exploits Black’s lost tempi and undeveloped position by opening lines while the king remains in the center. Developing with Nf3 is sound but less urgent, allowing Black to play d5 and meet White’s center on more favorable terms. <move>d2d4</move>
6. There are no checks or immediate captures; the position is relatively quiet, though White’s bishop attacks the defended f7-pawn and White may soon play d4 to build a strong center. 3...e6 prepares ...d5, reinforces the d5-square, and develops the f8-bishop while safely neutralizing the pressure on f7. By contrast, 3...Nc6 allows 4.d4 cxd4 5.Nxd4, giving White rapid central development and an easier initiative before Black has secured the center. <move>e7e6</move>
7. There are no immediate checks; White’s e5-pawn forks the queen on f6 and bishop on d6, while Black’s knight e4 and queen both attack the f2-pawn. White should exploit this fork by capturing the queen with exf6, winning the most valuable attacked piece. Black can recapture the pawn with Nxf6, but that still leaves White a queen ahead. By contrast, exd6 only wins the bishop temporarily because Qxd6 recaptures the pawn while saving the queen. <move>e5f6</move>
8. The position is tactically sharp: White’s pawn on d5 attacks the knight on c6, while Black’s knight can move with tempo by attacking the queen on e2; there are no immediate checks. Black should play Nd4, saving the attacked knight while forcing the queen to respond and establishing a strong central outpost. Castling is inferior because 15...O-O? allows 16.dxc6, simply winning the knight. The alternatives 15...Nb4 or 15...Ne7 retreat without gaining time, whereas 15...Nd4 develops the most active counterthreat. <move>c6d4</move>
9. There are no immediate checks, but Black’s advanced c4-pawn is hanging to the knight on d2, while White’s h2-pawn is loosely attacked by the queen on c7. 8.Nxc4 simply wins back the pawn, develops the knight to an active square, and removes Black’s only advanced foothold. The capture is safe because the pawn has no adequate defender, whereas 8.e4?! allows 8...fxe4 and gives Black useful central counterplay while leaving c4 intact. Therefore White should take immediately: <move>d2c4</move>
10. White has the check 3.Bb5+, while Black’s d5-pawn attacks the e4-pawn and is itself attacked by both Nc3 and e4. 3.Nxd5 captures this pawn, and if Black tries Qxd5, exd5 wins the queen, so the knight cannot be recaptured directly. This exploits the tactical protection of the knight while preserving White’s e-pawn and winning a pawn. By contrast, 3.exd5 Qxd5 simply allows Black to recover the pawn with an active queen, achieving much less. <move>c3d5</move>
11. The black king is in check from the white knight on d6, which also attacks b7, f7 and c8; meanwhile the bishop on b4 is attacked by White’s bishop on d2. Black should play **Bxd6**, removing the checking knight and eliminating its threats while safely resolving the check. A king move such as **Kf8** leaves the bishop on b4 hanging to Bxb4 and allows the knight to remain active. <move>b4d6</move>
12. There are no immediate checks; White’s knight on e2 is attacked by both the rook on d2 and bishop g4, while the rook on d2 is undefended and can be captured by the bishop on e3. 18.Bxd2 removes the dangerous rook and wins material while eliminating the double attack on the knight. For example, 18.Bxa7? Rxe2+ loses the knight, and the capture is safe because bishop g4 protects e2. <move>e3d2</move>

(Auto-generated at campaign completion.)

## Postscript: condensed-trace retry also failed — lane closed

The remaining lever (condense each strict-gate trace to its 1-2 sentence
causal core, zero OpenAI cost) was tried as `mix_frontier3`: CoT avg cp loss
146 (worst of the three attempts), grounded 82%. See
`MIX_FRONTIER3_VERDICT.md`. The frontier-distillation lane is closed for good.
