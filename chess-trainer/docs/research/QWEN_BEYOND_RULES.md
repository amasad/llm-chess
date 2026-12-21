# Decision rules, fixed before projections

Ordinary positions: rank all guard-eligible moves by their original summed
log probability. Label the top three (or fewer) per June board with 40k
node cold Stockfish evaluations clipped to ±1000 cp. Fit within-position
contrasts: center the vectors, subtract the best available score, divide
by 200 cp, clip to [−2,0], then center the targets too. Ridge penalty
equal to mean diagonal of the Gram matrix. Write the two rows as ±w.
Primary intervention adds the resulting logit difference to the original
score within that same shortlist. Shuffle targets within each board as
a sham. For a non-neural comparison, reject short material losses of
three pawn units or more when an alternative exists. Also measure a
stronger 3× bonus as a sensitivity check only. Require a positive paired
change in +200 retention at p < .05/3 vs each control and no increase
in severe drops. Play the first 64 September boards for 48 plies, two
arms (original, 1×) against a shared fixed opponent (cold Stockfish
at 1,000 nodes per reply, no skill weakening). Third repetition or an
ordinary terminal stops; unresolved isn't a win. Re-evaluate open games
at 40k. No picking the sample after observing edits.

Pawns: fit centered ridge on all eligible states. Penalty .001 times the
mean Gram diagonal. Outcomes ±1 and 0. For progress, replace +1 by
1 + log(22/(2+DTZ)). Draws and losses remain distinct. Match random
perturbation to the progress edit's distance from the original rows;
permute the entire progress target for the shuffle. Use the same
progress target on held-out files, trained only on files a/c and their
reflections. Geometry = Black's distance to White's pawn minus White's
distance to Black's pawn. No search adjustment from repetitions.
Tie choice first legal UCI. Search has 5 plies in the blockade; the
common lone pawn finisher uses 7 plies, with rank bonus and safe
queen promotion. Queen ending: 5 plies, full-distance queen fit.
Prioritize captures in the blockade over nonterminal leaves (then
common pawn value); a capturable or stalemating promotion is a draw.
Prove successful captures separately from whole-game outcomes.
