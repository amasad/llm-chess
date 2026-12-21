# Can one output row recognize a bad sacrifice?

The earlier screen passed (112/149). Do not fit to the Qwen games. Freeze
the following local experiment before computing any Qwen activations.

Use a disposable copy of the pinned rank-128 chess adapter on the exact
public Qwen3-8B release, effective projections including the output head.
Require ≥95% raw top-move agreement on all 120 November boards with the
archived hosted scores and ≥99% agreement where the hosted gap is ≥0.5 nat.
Report differences. This permits local diagnosis, **not** interchangeable
hosting. Keep the entire move history, prompt/completion split, trailing
newline, sum of log probabilities and existing mate/draw guards. No opening
sampling after ply 12. Do not give the model a flag, engine score or reply.

## Fit without access to test decisions

May 2026 Lichess standard rated CC0 games, first 16 MiB compressed. Draw
one position each after 12–55 plies. Exclude duplicate boards and positions
from the November and archived challenge sets. Retain one flagged move and
a nonflagged alternative from the same board, preferring a matching piece,
capture status and checking status. Prefer the human move as the flag where
possible. Label the two continuations independently at 12,000 Stockfish
nodes from the original mover's perspective. This is **not** a guarantee
the remote model has never encountered the games in pretraining.

For 2,048 pairs, regress the signed difference in clipped evaluation
(400 cp = 1, clip to ±1) on the difference between the two final hidden
states. This state has read the complete candidate but not its newline.
Use ridge regression, penalty 0.01 times the mean Gram diagonal, no intercept.
The fit should distinguish an unsound offer from a compensated one, not just
imitate the rule. Check on a separate 512 May pairs. Compare the same fit
to permuted labels and a random direction of matched norm. As an additional
confound test, compare to always preferring the unflagged candidate.

Write the direction into one **unused in UCI** output row (` unsafe`),
with negative sign so a worse candidate makes the competing token more
likely. Set its scale and offset on the fit data alone. Approximate a
constant with the mean state direction. Match a median penalty of about
one nat at the average of each candidate pair's scores and a four-nat
increase in the competing logit per predicted unit. Report the actual
penalties. Preserve normalization over the entire vocabulary at **every**
token of every candidate, not only the newline. All other weights frozen.
This targets the effective output matrix of a reconstruction; it makes no
claim the hosted LoRA can represent an arbitrary new row.

## Transfer and stop

On the 149 flagged advantageous decisions score every legal move. Compare
the full-vector score of the reported move to its replacement, the frequency
of still choosing a flagged move, and agreement with the independent
Stockfish root choice. Distinguish a change of move from a genuine fix:
score changed choices with fresh 40k-node searches. Include the simple rule,
the no-op and sham edits. On the 120 ordinary boards use the fixed labels.
Reject for play if the edit rescues fewer than 15 severe mistakes net on
the 149, does not beat both shams, creates more than two new severe misses
on ordinary boards, or loses more than two of the 13 near-best offers
to ≥300 cp losses. Report the price paid on ordinary boards even on failure.
These are development decisions, not a claim about the population.

No promotion. A positive diagnosis still requires representative independent
game outcomes and a check against an inexpensive rule under matched play.
The raw two-row Inkling endgame recipe can be tested separately as a
replication on the already published 512 starts. It does not measure the
shipped Qwen player. Do not add either method to the engine.
