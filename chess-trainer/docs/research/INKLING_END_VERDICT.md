# Two output rows helped Inkling finish real endgames

**The strongest result is rook against king.** A value direction learned on
*queen* endings took a five-ply player from **2 to 138 checkmates in 256
rook games**. All 136 changes in outcome favored the edit. Going the other
way, learning on rooks took queen mates from **118 to 195 in 256**. That
comparison includes 98 gains and 21 regressions. These are two separate
weight edits, not one joint model.

This is a result on the isolated **Inkling 2 Mini Base + 100K reconstruction**.
It is not a result on the live Qwen engine, the hosted Inkling service, the
untuned base, natural-language prompting, or Elo. The edit without search
scored zero mates. Both the representation and the method of choosing moves
are specialized for these three-piece positions.

## What changed inside the network?

Imagine choosing between two legal moves. Encode each *resulting* board as
seven tokens, such as `Q a1 c3 f7`: the piece type, the defending king, the
attacking king and the major piece. Rotations and reflections share a single
canonical orientation. No move list or tablebase score is in that input.

The frozen transformer produces a 2,304-number vector `h`. Its ordinary
output layer has a row for each token. We use the log odds of ` win` against
` draw`. Because both logits are normalized by the same partition, that is
just the difference between their capped logits. We replace those **two
existing, untied rows**, 4,608 BF16 entries in all, with `w` and `−w`. This
makes the score `60 tanh((w · h)/30)` before numerical rounding. There is no
new network layer. We can undo the intervention by restoring the two rows.

How do we find `w`? Only on **nonterminal winning positions of the other
piece**, take the exact number of plies `d` until mate under best play. Solve
one regularized linear least-squares problem with target `−log(d + 2)`.
The score rewards progress, with steeper differences near mate. This is
supervised learning of a linear readout in weight space. It is **not**
manually discovering a pre-existing mate circuit, training the whole model,
or proof that the model already understood the endgame. Different pieces
can occupy exactly the same squares. We tested transfer across material,
not across all possible geometries.

For each legal move the player looks through Black's reply, White's next
move, another Black reply, and White's third move. The search maximizes on
White's turns and minimizes on Black's. It scores actual mate and drawn
terminal positions by rule. It uses the model to evaluate the leaves beyond
which it cannot see. The *attacker* has no tablebase access. Syzygy supplies
training labels and moves for the independent Black defender. The latter
takes a draw where possible and otherwise delays an optimal mate. This
opponent is not necessarily the best exploiter of a fallible player.

## Why the first two attempts failed

1. The original score gave a large penalty to draws. Without search, the
   number of games ending with bare kings fell from 324 to 30 in 512.
   The edit mostly traded lost pieces for repetitions. **Neither model
   delivered a single mate**, including in the subset needing five or more
   White moves (177 queen, 230 rook).
2. Keeping that edit but adding seven plies of lookahead won 179 queen
   games versus 224 native, and 96 rook games versus 33 native. A shuffled
   fit won 91 rook games. Neither passed the prespecified comparisons.

Both sets then became development data. Search already recognized many
immediate draws. The next edit spent its capacity distinguishing faster
wins from slower wins instead. We compared several target definitions,
regularization strengths and depths before freezing the confirmation recipe.
**The same edits and depths were not chosen blindly in all three tests.**
The final test changes both the recipe and depth relative to the failed
seven-ply test. All within-test comparisons use identical search.

## Fresh confirmation

256 starts per domain, none a rotation or reflection of any recorded White
decision in the first two experiments. Random orientation, minimum nine
plies to mate, 64-ply limit, no restarts, all games counted. The defender
now breaks ties in reverse UCI order. Matching starts by arm controls for
initial difficulty; games can still converge on shared positions. The
figures measure sensitivity to starting position with this opponent, not
independent model training runs or the odds of beating a human.

| Fixed five-ply search, leaf evaluation | Queen mates / 256 | Rook mates / 256 |
|---|---:|---:|
| Original output rows | 118 | 2 |
| Matched-size random changes, three seeds | 118, 93, 116 | 3, 8, 1 |
| Permuted targets, three seeds | 19, 72, 131 | 11, 1, 6 |
| Constant, search only | 3 | 0 |
| Geometry rule, no model | 196 | 12 |
| **Progress edit** | **195** | **138** |

The rook gain is **53.1 percentage points**, the queen gain **30.1**. Both
clear the +10 point minimum against all eight required controls per piece.
The largest paired exact p-value was 7.12×10⁻⁹ for queens and 3.84×10⁻³³
for rooks, below 0.05/16. These are conditional comparisons on this test,
not evidence of general strength. The geometric rule, reported separately,
pushes the king to an edge, brings our king closer and avoids hanging the
major piece. It beat the queen edit by one game. **Rooks are the case in
which this learned evaluation clearly beat the simple rule.**

All 61 remaining queen games and 118 remaining rook games for the five-ply
edit ended in repetition. Median win lengths were 13 and 23 plies,
respectively. With seven plies the queen gap shrank to 218 versus 211; the
rook gap persisted at 163 versus 18. With no lookahead both edits were 0/256.
This is a useful leaf evaluator, not standalone move generation.

### The very first rook start

White: king e3 and rook e1. Black: king d7. White to move. The exact mate
distance is **21 plies**, four times the search horizon. Both players begin
`1. Kd4 Kc6`. The original plays `2. Re8` and eventually repeats. The edit
plays `2. Re6+` and finishes in exactly 21 plies against this defense:

```
1. Kd4 Kc6 2. Re6+ Kd7 3. Kd5 Kc7 4. Rd6 Kb7 5. Kc5 Kc7
6. Rd2 Kb7 7. Rd7+ Kc8 8. Kc6 Kb8 9. Kb6 Kc8 10. Rd1 Kb8 11. Rd8#
```

### What if Black tries to exploit this particular player?

For each fixed policy we can prove a stronger statement, independent of
the single defender. Start from actual mates. Accept a White position if
**every move tied for best** reaches a certified position; accept a Black
position only if **every legal reply** does. Repeat for 32 White moves.
The bound decreases on every full move, ruling out repetitions. The policy
never gets these results as inputs.

| Certified against every reply, distance ≥9 | Original | Edit | Eligible classes |
|---|---:|---:|---:|
| Rook | 7 | **1,091** | 20,461 |
| Queen | 886 | **2,023** | 13,512 |

These are conservative counts over the whole symmetry-reduced domain, not
the sampled 256. They include development positions. The guarantee is much
weaker than the win rate against our deterministic defender. A failed
certificate is not a proof the model cannot win. It may depend on the tie
break or take longer. There is no general endgame solution here.

## Evidence and reproduction

The dated host receipt `inkend_host.json` records termination and verified
absence. This experiment used about $0.53 of GPU time, then local CPU only.
The estimated cumulative total is $41.11, not an invoice. The conservative
allocation, including doubled token reservations, full rental limits and
the storage reserve, is $99.82 of the $100 cap. No production changes.

The original GPU replay projected all 200,058 vocabulary rows. A narrow
two-column BF16 product had different rounding; the no-op check used the
same width as capture and required exact equality. Full-vocabulary log
probability differences agreed with the capped differences to within
0.000005. For the new edit we used the same archived hidden states with
CPU float32 products rounded to BF16 for **every** arm. On native rows the
first moves agreed with the original GPU projection in all 512 final starts.
This does **not** verify the new edited weights on a GPU or hosted service.

Protocols: `INKLING_ENDGAMES.md`, `INKLING_END_SEARCH.md` and
`INKLING_END_PROGRESS.md`. Frozen inputs, comparisons and all game lines
are in the accompanying `inkend_*.json` files. No external account is
needed to check move legality, actual terminal outcomes and paired results.
Run from the workspace root:

```sh
export PYTHONPATH=chess-trainer OPENBLAS_NUM_THREADS=2
python -m chess_trainer.inkling_end_audit --followups
python -m pytest -q chess-trainer/tests/test_inkling_endgames.py
```

For exact policy and refit checks, the four checksum-pinned Syzygy files
must be in `chess-trainer/artifacts/syzygy/`. `--pull` requires access to
the project's private archives if the files are not already cached. These
commands do not rent a GPU or call a model API:

```sh
python -m chess_trainer.inkling_end_audit --refit --pull
python -m chess_trainer.inkling_end_search
python -m chess_trainer.inkling_end_confirm --refit --pull
```
