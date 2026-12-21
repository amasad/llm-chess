# Can the same two output rows help with long rook mates?

Exploratory work used the whole domain's certification counts and old
starts. The original cross-piece five-ply result of 24 vs 2 rook mates
missed its effect-size target. A shuffled direction even certified more
states than the edit against worst-case defense. Keep that failure.

## Freeze before drawing new starting boards

Use the original, frozen Qwen activations. No further GPU. Two comparisons:

1. Repeat the exact **queen → rook** recipe on new starts. No refit or
   change to search depth. Does the small effect persist?
2. Test a different question: **short rook → long rook**. Instead of
   assuming progress with a queen means the same thing as progress with
   a rook, fit on rook wins requiring **2 to 16 plies** with Black to move.
   The same linear target `-log(d+2)`, ridge multiplier 1 rather than .001,
   fixed seed 87217. A development sweep looked at caps 12,16,20,24,32
   and multipliers .001,.1,1,10. Cap 16 leaves a sizeable long-distance
   test population. Multiplier 1 had the most certificates at that cap.
   This is deliberately a **selected** recipe, not independent evidence
   from the certification counts. Never use other labels to fit it.

Start from 512 random distinct symmetry classes with White to move and
optimal distance **≥25 plies**. Even the best direct successor requires
≥24 plies. Exclude every decision in the earlier Inkling and Qwen games,
including rotations and reflections. Seed 863120. Randomize orientation.
Keep the same five-ply search, repetition, tie-breaking and terminal rules
as the replication. A difficult start need not stay in the long-distance
range: later moves and some leaves of the search tree may be fit states.
The claim is not a disjoint set of complete game trees.

Use the same Syzygy defender for all games (last tie). The attacker never
queries a tablebase. Keep the six shams for each edit, native, search only
and simple geometry. Include the short-distance edit without search. Require
≥10 percentage points more mates at five plies vs each of the nine controls
per edit and an exact paired two-sided p < .05/18 against each. The p-values
only describe this conditional comparison, not generalization across tasks
or the choice of the recipe. Report any losses, not just gains.

Also count conservative forced mates in the long-distance population
against **every** reply and **any** tied choice within 32 White moves.
Require more than each control. These are exact policy properties not
subject to sampling noise; we have seen aggregate diagnostic counts
including this population. No general chess, Elo, or production claims.
