# Can a fixed amount of lookahead use the edited weights?

Secondary test specified before seeing the primary model game results.
This is **not** the primary one-ply test in INKLING_ENDGAMES.md. Use the same
two independent cross-material edits with no further fitting or selection.
No new paid calls. Score all arms even if the primary fails.

Use exactly **seven plies**, starting with White's choice. Score Black-to-move
leaves by the same network as in the primary. Back up the worst legal Black
reply and best legal White continuation, three times. Treat an actual mate as
better than any neural score and prefer shorter mates. Treat stalemate and
capturing the last piece as worse than any score. Do not search repetitions;
the actual referee and opponent remain those of the primary experiment.
Use the same search for native, matched-noise, label-shuffle and edited
weights. Also show a constant evaluation (search only), and the primary
geometry heuristic. Neither uses weights. Include the no-search edit on these
same starts. No Syzygy access in building the search graph or backing up scores.

Sample 256 new symmetry classes per piece, seed 4152027, Q then R, same
permutation procedure, excluding the primary starts and **all mates inside
the horizon** (minimum distance nine plies). Starts are different; lines
can converge. All games count. Test for at least a 10 percentage point gain
against each neural control **and** search alone, with paired two-sided exact
p < 0.05 / 8. Report both domains separately. This can demonstrate that a
weight edit helps a lookahead player, not that the unassisted LM plays chess.
