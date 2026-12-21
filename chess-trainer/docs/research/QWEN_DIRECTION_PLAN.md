# Surgical edits inside the eight attention heads

17 December 2026. Offline Qwen3-8B `commscale5_sft-3e25da17`. No
promotion. Use the existing $100 cumulative ceiling and reserve before any
GPU launch. No search or additional rules at decision time.

## Data and split

Draw from the next 64 MiB of the same Lichess puzzle snapshot, rejecting
all previously scanned qualifying puzzle games. Use the same legal,
same-last-mover, same-capture, mate-in-two counterfactual design and cold
Stockfish 17 filter as in QWEN_SAC_PLAN.md. In a fixed shuffle, take
512 fit, 160 validation, and up to 544 more for confirmation. Recheck
confirmation at 40k nodes before model evaluation, discarding failures.
Use separate game indices beyond the August positions used previously:
256 ordinary anchors, 768 ordinary test positions, 256/128/512 different-
file queen-safety pairs for fit, validation and confirmation respectively.
One use per source game within each source; exclude overlapping boards.
Use no previous model scores as labels. An original puzzle has only one
ply of supplied history; the August positions have complete histories.

## Development only

Start at the unmodified reconstructed model. Restrict every update to the
outgoing columns of the four safety heads (26:7, 26:6, 26:20, 27:16)
and four context heads (35:26, 34:28, 29:6, 29:11). Use gradients through
the frozen suffix to measure how each column affects *whole move* scores.
No optimizer over the base, no model-wide tuning. Estimate uncentered
input second moments on ordinary positions, including the prompt. Compare:

1. **Contrast:** take one singular direction per head from the signed
   offer-vs-alternative contrast between matched boards.
2. **Protected:** keep four directions per head, reduce changes along
   directions common in ordinary games, and add a quiet queen-safety
   objective. Use the same pair contrast.
3. **Legal competition:** apply the same protection, but now increase the
   winning offer's probability among all eligible legal moves. Penalize
   losing offers relative to the paired reference. Include queen safety.

Try relative Frobenius radii 2%, 7.5%, 20% of the eight original blocks,
rounded once as static BF16 weights. At the best development setting,
recompute the legal-competition direction at the edited weights for one
residual correction, trying 2% and 7.5% more. Rank is measured prior to
rounding. Choose one edit across the resulting eleven candidates, then
freeze it before opening the test scores. Cast and apply even when a move
isn't a check. The matching sham permutes the input axis of the final
update independently in each head, preserving its singular values.

For selection, maximize the number of valid sacrifices played minus 1.5
times the number of bad offers played under the full legal policy, plus
0.5 times the number of complete quiet safety pairs. Break ties by more
complete tactical pairs, then smaller update. Do not choose from the test.

## Confirmation

Compare the frozen edit, original, old doubled safety heads and matched
sham. The main score is playing the right sacrifice and refusing the same
bad one on the paired board, with every legal move available and ordinary
finishing guards. Require positive paired sign tests against original and
sham (two-sided p<.025 each). Separately require at least the original
number of forced finishes, no more bad offers than the original, and
at least the original number of complete quiet safety pairs. Grade any
replacement move on the broken board and ordinary sample with a fresh
40k-node Stockfish search. Report ≥300 cp errors and paired uncertainty.
Require no increase over original in ordinary severe mistakes, not just
a similar mean. Missing any gate means no joint repair. If a component
improves, report it separately. Report exact prior tactical line overlap
and a disjoint slice. Neither this nor a successful static test proves Elo.
