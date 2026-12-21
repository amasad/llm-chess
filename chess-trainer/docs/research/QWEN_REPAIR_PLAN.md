# Can a small internal edit repair hanging pieces?

17 Dec 2026. No production changes. Use the exact exported Qwen3-8B
champion and its unadapted base. Use the existing cumulative $100 cap.
This is a diagnostic of a real internal mechanism, not another material
filter or a claim that synthetic decisions measure Elo.

## One decision, two legal histories

From a real Lichess game prefix, vary only the last move of one opposing
piece. Choose two quiet, non-checking moves of our **same piece to the
same file**. In A, X can immediately be taken for ≥3 pawns net and Y
cannot be taken at all. In B, the reverse. Require the last mover to be
the unique legal taker. Account for a legal recapture; no promotions,
en passant or checks in the tested moves. Retain every token of the
real history. Never equate a material loss with a bad sacrifice.

This controls for liking a particular board or move. The completion
prefixes are identical through the destination file. The destination
rank is the first point at which Qwen must distinguish the choices.
The newline could still change the ordering. Score both. Define the
interaction as the mean safe-minus-exposed log probability across
the two boards; ties are half. Count **both correct** per source pair,
not four independent observations. Also inspect equal-rank cues and
repeat on legal transpositions where the attacker did not just move.

* January 2026: 768 pairs for localization. February: 256 for choosing
  gain. March: 512 for confirmation, including ≥128 legal history
  transpositions if available. April: independently reserved harder
  transpositions. August: 512 ordinary boards not chosen by failure.
  Deduplicate boards ignoring clocks and remove earlier evaluations.
  One prefix per game. Use the first 16 MiB compressed per month.
* Fit basic danger probes on the two-by-two contrast of completed-move
  hidden states (native and base separately) at several depths. Also
  trace the rank logit difference through the layers and decompose the
  direct contribution of attention heads at the shared decision prefix.
  Probe accuracy need not imply the policy uses that information.
* Choose a **single head** by largest positive mean direct contribution
  on January, before seeing intervened choices. At its output projection
  scale the corresponding input columns by 1.5, 2 or 3 globally. Pick by
  February both-correct rate, then paired sign, then smaller change.
  Include deletion, a nearby same-layer head of comparable norm, and
  a head selected using shuffled signs. Test causality separately by
  exchanging just its activation between boards at the decision token,
  compared with a sham exchange and deletion. Recompute downstream layers.
  Verify against the unmodified forward path and hosted parity panel.
* Confirm improvement only if the fixed edit gains ≥5 percentage points
  on March both-correct, exact paired p < .05/3 vs native and both shams,
  and improves the independent April transposed condition. Check all
  candidates under the real guards on ordinary August boards, and on
  the earlier archive of 466 flagged decisions including compensated
  offers. Use 40k-node cold Stockfish 17 evaluations; verify that the
  old severe blunders actually improve instead of just changing moves.
  Also score a sample of March offers with the same referee. Count severe
  losses (≥300 cp), near-best (≤50 cp), and newly induced mistakes.
  A preference shift, even a significant one, is not a general repair.
  No release or scale-up without representative game evidence.
