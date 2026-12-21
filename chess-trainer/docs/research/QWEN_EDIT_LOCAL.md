# Localize the change to completed moves

Follow-up, not the original confirmatory test. The competing row damaged
prefixes: the median penalty before the newline was 11.68 nats across the
1,024 May verification candidates. The final boundary's median was only 0.97.
The 149 flagged positions, 120 ordinary boards and 512 May pairs are now
development tests. Keep the first edit's failure and all comparators.

**Mechanism.** Start the replacement with Qwen's existing effective newline
row, not a fitted approximation to a constant. The old newline probability
is almost one at the intended boundary and small elsewhere. Add a trained
correction to that copy, leaving the original newline row in place. Fit
*absolute* targets on individual states; a pairwise objective does not
constrain common-mode drift. Shrink toward the original newline row with
ridge penalty equal to one mean Gram diagonal. Use exactly the same 2,048
May pairs, never the live games. Target an extra logit of −3 for the
better move, rising linearly to +3 at a 400 cp disadvantage. Require zero
correction on all earlier prefixes, weighted to match the final states in
aggregate. Retain randomized and shuffled controls. Apply the same advance
criteria as before. Check the entire prefix penalty distribution, not
just how often the chosen move changes.

**Independent check.** Before looking at any further results, reserve
512 other ordinary human boards, one per game from October 2026, after
the randomized opening. Exclude overlaps with both earlier samples and
May. Compare only frozen versions against the unchanged local copy, the
rule and shams. Fixed 40,000-node Stockfish 17, fresh single-thread search
at the root and after distinct choices, ±1,000 cp cap. Keep all decision
histories. Count ≥300 cp harms as well as rescues. A net reduction without
paired evidence is not a positive result. This measures decisions, not
game wins. No version of this edit goes into the app or bot.
