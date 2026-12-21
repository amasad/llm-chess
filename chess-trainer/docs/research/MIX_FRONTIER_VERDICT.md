# Frontier-distilled mix SFT verdict (task: swap the CoT slice)

- Run: `mix_frontier` -> milestone `mixf_sft-b6b6e54f` (continued from `mix_sft`)
- Corpus: 180,000 terse + 13,152 frontier CoT (6.8% CoT), plies {'min_ply': 0, 'median_ply': 11.0, 'max_ply': 39, 'frac_ply_ge_20': 0.2827, 'frac_ply_ge_30': 0.1353}
- Slice generation: acceptance 0.3034 over 94,267 frontier prompts; tokens in/out 53,404,187/168,781,424 (model gpt-5.6-luna)

## Gate vs mix_sft baseline (pre-#212 numbers)

- PASS  terse within noise: legal 100% vs 100% (>= -5pp), completion 50% vs 83% (>= -2 games)
- PASS  CoT legal >= baseline: 95% vs 90%
- FAIL  CoT avg cp loss <= 50: 101
- PASS  CoT grounded-claim rate >= 90%: 95%

## Verdict: **GATE FAILED -- frontier-distilled slice did not hold the mix baseline**

## Side-by-side (native_eval arms; this run vs mix_sft-35d76d5f)

| metric | frontier mix | baseline mix |
|---|---:|---:|
| terse legal | 100% | 100% |
| terse completion | 50% | 83% |
| terse avg cp loss | 74 | 91 |
| CoT legal | 95% | 90% |
| CoT avg cp loss | 101 | 46 |
| CoT completion (structural 0%) | 0% | 0% |
| CoT grounded-claim rate | 95% | 92% |
| CoT avg reasoning chars | 421 | 276 |
| CoT avg completion tokens | 120.8 | 95.3 |

## Terse benches (this checkpoint)

- 20+20: greedy 50%, sampled 90% (baseline mix_sft 20+20: greedy 55%, sampled 85%)
- wide bench (50+50): greedy 42%, sampled 92%

## Trace quality: what the templates never said

Baseline (templated) sample, for contrast:

> Black to move in the opening. The strongest try is h6 (the pawn goes from h7 to h6), a rook-pawn push. After it, it leaves Black with a slight edge (+0.35); play might continue h6 Bf4 e6 e3. e6 is a close second, but this is cleaner. I commit to it. <move>h7h6</move>

New-checkpoint greedy CoT samples:

> There are no checks, and the position is otherwise quiet, but White’s bishop on g5 attacks the knight on c6 and the knight on c6 is the key feature. 3...h6 attacks the bishop, gaining a tempo and forcing it to retreat before White can consolidate. The bishop must retreat, since 4...Nf6 would leave the bishop on g5 vulnerable to ...hxg5. The alternative 3...f6 also attacks the bishop but weakens the king and allows White to consolidate with e4. <move>h7h6</move>
> There are no checks; Black’s bishop on g4 attacks the knight on f3, while the bishop on g4 attacks the knight on f3, and the knight on f3 is the key feature. 5.h3 attacks the bishop, gaining a tempo and forcing it to retreat before Black can consolidate. The knight must retreat, since 5...Bxf3 6.gxf3 leaves White with the bishop pair and active lines for the bishop. By contrast, 5.e5 allows 5...Nxe5, simply losing the knight for a pawn. <move>h2h3</move>
> There are no checks; Black’s a5-pawn is attacked by the b4-pawn, while the bishop on b7 is attacked by the rook on e3. White should play bxa5, removing the advanced pawn and gaining a useful tempo while forcing Black to spend a move retreating. The alternative 7.bxa5 is less accurate because 7...Bxa5 simply wins the bishop for a pawn, while 7.bxa5? loses the b-pawn to 7...Bxa5. <move>b4a5</move>

Training-slice frontier traces (deterministic sample):

1. There are no immediate checks, and the position is relatively quiet: Black’s queen attacks the b2-pawn, but it is adequately defended by the queen on b1, while no piece is hanging or pinned. **8.e4** strikes at the d5-pawn, claims the center, and prepares e5 to gain space against the knight on f6; if Black captures, **dxe4** restores the pawn and opens White’s central position. The alternative **8.e3** is solid but passive, allowing Black to consolidate with ...Bd6 or ...Be7 and leaving White without this timely central break. <move>e2e4</move>
2. White’s knight on d5 attacks Black’s knight on e7, so the e7-knight must be addressed; there are no immediate checks. Black should exchange it with 5...Nxd5, eliminating the advanced knight and forcing White’s bishop to recapture if White wants to maintain material equality. Retreating with 5...Ng8 or 5...Ng6 concedes space and leaves White’s knight strongly posted, while 5...Nf5 loses the knight to exf5. <move>e7d5</move>
3. Black has no immediate check, but White’s queen on c3 can be pinned to the king by ...Bb4 and is then attacked. ...Bb4 exploits this alignment, leaving White unable to save the queen without allowing ...Bxc3. After 9...Bb4, 10.Qxb4 loses to 10...Qxb4+, while a move such as 9...Qxb5 merely wins a pawn and misses the decisive tactic. <move>e7b4</move>
4. There are no checks; White’s e4-pawn is undefended, while Black’s e5-pawn is attacked by the knight on f3. 3...Nxe4 exploits this tactical imbalance by removing the loose pawn and centralizing the knight before White can consolidate. White can answer Nxe5, but then the central pawns are simply exchanged and Black retains active piece play. By contrast, 3...d5 allows 4.exd5 Nxd5 without winning anything immediately and gives White the more comfortable central resolution. <move>f6e4</move>
5. Black’s queen is attacked by the bishop on f4, while White’s knight on e6 and bishop on h3 are also vulnerable, the latter being attacked by the g4-pawn. The best move is **Qxe6**, removing the dangerous knight while moving the queen to safety; if White recaptures with Qxe6, the f7-pawn recaptures, forcing a favorable queen trade. By contrast, **Qxe2+** fails to Kxe2 because the queen on e2 is not protected, simply losing Black’s queen for White’s queen. <move>e5e6</move>
6. Black’s pawn on d4 attacks White’s e3-pawn, while White’s king is exposed on e2; the immediate tactical check is **d4-d3+**, since the pawn on d3 attacks e2. This forcing advance drives the king away and leaves the c2-pawn vulnerable, while the pawn cannot be captured because the queen on d8 protects d3 along the open d-file. The tempting **d4xe3** is inferior because White can simply answer Kxe3, recovering the pawn safely. Therefore Black should exploit the exposed king with the checking advance. <move>d4d3</move>
7. There are no immediate checks; Black’s advanced pawn on d3 is the key tactical feature, blocking d2 and threatening to capture any queen placed on c2 or e2. 9.Qb3 attacks the d3-pawn along the third rank, and the pawn has no safe advance or adequate protection, so White threatens to win it. 9.Qe2? fails tactically to dxe2+, sacrificing the queen, while quieter moves such as 9.f4 leave the dangerous pawn intact. <move>d1b3</move>
8. There are no checks, pins, or immediate captures; the position is quiet, with both sides’ central pawns still unmoved and White slightly behind in development after a4. 3.e4 claims the centre, supports a later d4 advance, and opens the f1-bishop and queen. It also prevents Black from obtaining an entirely free central build-up with ...d5. 3.Nf3 is sensible but less ambitious, while 3.c4 allows Black to meet the position comfortably with ...d5 without White occupying e4. <move>e2e4</move>
9. Black’s queen on c6 is directly attacked by the bishop on b5, while White’s queen on f4 and the advanced e6-pawn create further pressure around the black king; Black’s knight g4 also eyes f2 and e3. Bxc6+ removes the queen with check, forcing Black to answer immediately, and after ...bxc6 or ...Nxc6 White has exchanged a bishop for the much more valuable queen. The tempting Qxb8 merely wins a rook and allows the queen to escape, whereas Bxc6+ wins the decisive material and keeps the initiative. <move>b5c6</move>
10. White’s bishop on b5 gives check along b5–c6–d7–e8, and the f5-pawn attacks Black’s g6-pawn, though ...Rxg6 can recapture after fxg6. The best block is to develop the b8-knight to d7, keeping the active f6-knight in place and allowing ...Qxd7 if White exchanges on d7. This also avoids structural damage: 7...Nc6 permits Bxc6+ bxc6, while 7...Qd7 simply loses the queen to Bxd7+. <move>b8d7</move>
11. There are no checks, and the position is otherwise quiet, but White’s advanced d5-pawn is attacked by both knights while defended by the c4-pawn. 6...e6 immediately adds another attack to d5, prepares ...exd5, and challenges White’s space before White can consolidate with Bb2 and e4. The direct capture 6...Nxd5? fails to 7.cxd5, simply losing a knight, while 6...e5 would unnecessarily lock the center and concede White the useful plan e4. <move>e7e6</move>
12. No checks are available; Black’s knight on f6 attacks the undefended white pawn on e4, while no black piece is currently hanging or pinned. 3...Nxe4 exploits this loose pawn and wins material immediately without creating a tactical weakness. The knight can retreat if chased by d3, while Black has gained a pawn and White has no forcing reply. A move such as 3...d6 is safer but slower, allowing White to preserve e4 and develop. <move>f6e4</move>

(Auto-generated at campaign completion.)

## Addendum: one RL chunk from mixf_sft (user-requested)

One 4-step GRPO chunk (v2 regret reward + reason bonus 0.1 + outcome term, `mixfrl_` namespace) from `mixf_sft-b6b6e54f`, benched with the native_eval mix arms (6 games / 20 positions):

| metric | pre-RL (mixf_sft) | post-RL chunk 1 |
|---|---:|---:|
| CoT avg cp loss | 101 | **113** |
| CoT legal | 95% | 100% |
| CoT reason chars / grounded | 421 / 95% | 451 / 88% |
| CoT completion | 0% | 0% |
| terse completion / cp loss | 50% / 74 | 67% / 74 |

**RL did not recover the cp-loss regression** (101 → 113; baseline mix was 46). Consistent with the standing finding that RL cannot exceed what the SFT data encoded: the weak move labels came from the 40cp rejection tolerance, and a cp-loss-shaped reward on top of them does not restore the templated slice's move quality. The fix remains data-side (tighter rejection gate — follow-up task). No further chunks were run (single-chunk scope; terse held, no reason collapse).
