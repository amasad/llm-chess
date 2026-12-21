# Can we protect a sacrifice without letting ordinary blunders through?

17 Dec 2026. Offline copy of `commscale5_sft-3e25da17`. The previous
four-head edit improved queen safety, but sometimes avoided the better
move when the queen was offered deliberately. Test the mechanism with
the same dangerous move and the same opposing capture on two boards.
No production writes, no additional budget beyond the existing Qwen cap.

## Freeze before scoring Qwen

* First 32 MiB of the Lichess CC0 puzzle database. From the same initial
  FEN, vary the destination of the same last mover, retaining the same
  capture status and halfmove clock. Both branches permit the same
  checking offer and the very same legal capture costing ≥3 pawns net.
  On one board every reply allows immediate mate (prove by enumeration).
  On the other, taking escapes mate in one and costs the offering side
  ≥300 cp versus a fixed legal alternative, confirmed by cold Stockfish
  17. Both moves must survive the ordinary guards. Exclude immediate
  mate on either root. Use the puzzle history available (one ply) and
  separately test removing that ply from the prompt. Do not invent a PGN.
* One pair per puzzle game. Drop duplicate boards including previous
  assays. Use the first third of the eligible shuffled pool for
  localization, the next sixth for multiplier selection and the rest for
  confirmation (caps 384 / 128 / 512). Recheck confirmation at 40k nodes
  rather than screening's 8k. Freeze all cases and record exclusions.
* Separate controls: 384 new two-choice pairs with two queen destinations
  on **different files**; 768 ordinary August boards, both from unused
  games with full histories. Do not select by original mistakes.

## Intervention

Keep the four safety heads doubled. On discovery boards project each
other head onto the logit contrast between the offer and the fixed
alternative at their first differing token. Select the four heads with
the largest mean **difference between boards**, not those with the
highest absolute preference for checking. Double matched controls
using the same chosen gain; match each by layer and weight norm.
Fit gain from 1.5, 2 and 3 on development, ranking by fraction of
correct pairs, then positive interactions, then smaller gain. Do not
consult case labels, chess rules or Stockfish to activate an edit at
inference. A projected contribution is a hypothesis; test the actual
global BF16 weight changes through the rest of the network.

Compare original, four safety heads, combined and matched control.
Primary: prefer the offer over the fixed alternative on the mating
board AND reject it on the costly board. Score complete legal UCI
strings including newline; half credit for ties on each board. Require
positive gain vs all three with paired two-sided exact sign p < .05/3.
Separately check **all legal moves** after normal finishing guards;
verify real offered mates and costly offers separately. Not choosing
the bad sacrifice is not proof of finding a good move. Measure that
with a cold 40k-node search on all distinct choices on the broken
tactic and ordinary panels. On the sound board also measure any forced
mate in two. Keep the frozen two-choice gate distinct from these safety
checks. No claim of overall improvement without games.
