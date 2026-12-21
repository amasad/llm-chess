# Second test: can a contrasting direction cancel the extra false offers?

17 December 2026. The first direction experiment has been scored. Its
winning-offer count increased 75→90 but losing offers increased 26→33.
The first selection cannot be rescued retrospectively. Treat that panel
as spent. Test a new, explicit hypothesis on different examples.

On the first development set, the original legal-competition edit D raised
the offer's margin against its best rival by 0.248 nats on winning boards
and 0.161 on losing boards. But contrast C at 2% moved those margins by
−0.101 and −0.233; protected contrast P at 7.5% moved them by −0.085 and
−0.202. Try adding directions **in weight space before rounding**. They
may not compose linearly. Use only the archived factors; no further
derivatives, classifier, board-conditioned logic or model-side search.

Choose among D+C, D+2C, D+P, D+2P, D+0.5(C+P), D+C+P on
192 previously unused tactical pairs and 128 new quiet pairs. Compare
original and D for calibration, not as candidate edits. Utility equals
complete tactical pairs minus twice any excess bad offers over original
minus the shortfall in quiet pairs vs original. Break ties by fewer bad
offers, then more quiet pairs, then smaller edit. Seal before scoring.

Use the untouched portion of the original screened records after row 1216
plus a new 32 MiB continuation of the CC0 puzzle snapshot. Exclude games
from preceding source ranges. Confirm up to 864 additional tactical pairs
at 40k nodes. One new game per August board or quiet pair, after index
7599; 768 ordinary positions and 512 quiet test pairs. Enforce the same
held-out criteria as the first study: the new composition must beat both
original and its permuted control on complete tactical pairs under
two-sided paired sign tests (p<.025 each), preserve at least the original
forced finishes and quiet score, not increase losing offers or severe
ordinary mistakes. Report D on the same fresh positions so that the
contribution of the extra direction can be judged separately. Remeasure
the first edit's effect, don't pool data to pick a model. No promotion.
