# Add-on: test attack selectivity while always moving the queen

Exploratory question raised by **January** discovery. No results on these
new boards used to choose the heads. Keep the original single-head verdict
separate. Restrict to 96 unused pairs per attacking piece P/B/N/R/Q where
**our moving piece is always a queen**. Use the reserved remainder of the
March and April pools. No interventions on the live engine.

The head contributing most to the destination-rank contrast on January,
separately for pawn, bishop, knight and rook attacks, was respectively
26:7, 26:6, 26:20 and 27:16 (zero based). Compare exchanging each at the
rank decision between the two histories, not between unrelated games.
Include 26:30 as an unrelated swap control. For each head test whether
the decrease in **mean safe margin** on its selected group is greater
than its average decrease on the other three groups; independent paired
bootstrap within each group, 98.75% intervals (four contrasts). A
piece-specific mechanism should also affect actual switches, not just
confidence. This is not proof of an abstract piece detector: pawn and
bishop attacks share diagonals, rooks and queens share ranks, and the
source distributions need not be equally difficult. Queen attack is an
unassigned fifth group. Do not drop failures or reassign heads.

Test a separate additive repair: multiply all four selected projection
blocks by 2 globally; use the four nearest distinct same-layer Frobenius
norms outside that set as controls. Measure decisions on the fresh
queen-move cases, including failures and regressions. Also replay all legal
moves on the same historical flags and ordinary August boards as an
exploratory safety check, **not** independent confirmation of a new policy.
