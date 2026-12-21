# What the edited Qwen actually learned to finish

**16 December 2026 · Research replay only.** We can get more checkmates in
small chess endings by teaching two output rows to predict progress and
searching over the positions they score. This is not a general improvement
to the move-producing model. The ordinary move intervention failed its
test. No new default, hosted adapter, playing rule or live bot change.

## Start with a game

White: king g3, pawn b5. Black: king a8, pawn b6. White to move.
`k7/8/1p6/1P6/8/6K1/8/8 w - - 0 1`

Both the unedited evaluator and the king-distance rule chose **1.Kf2**
and went on to repeat. The progress edit chose **1.Kf4**:

```
1. Kf4 Kb8 2. Ke5 Kc7 3. Ke6 Kc8 4. Kd6 Kb7 5. Kd7 Kb8
6. Kc6 Ka7 7. Kc7 Ka8 8. Kxb6 Kb8 9. Ka6 Kc8 10. Ka7 Kd8
11. b6 Ke8 12. b7 Kf8 13. b8=Q+ Kg7 14. Qe5+ Kh7 15. Qg5 Kh8
16. Kb6 Kh7 17. Kc5 Kh8 18. Kd4 Kh7 19. Ke5 Kh8 20. Kf6 Kh7 21. Qg7#
```

This is start 43 in the frozen set (not bundled), not a puzzle
used to choose the method. The combined policy forces mate by White's
23rd turn even if Black deviates and White breaks ties differently.
Only the first stage differs across arms. All use a shared pawn finisher
and a shared queen finisher. The main comparison is **which one can get
to a finishable position?**

## The intervention

We reused the exact Qwen3-8B `commscale5_sft-3e25da17` export and pinned
base shards. We computed hidden states on a temporary H100. On the
previously frozen hosted comparison, its raw top move matched on 116/120
boards and all 74 with a ≥0.5 log-probability margin. The four reversals
were near ties (gap <0.08). This is a reconstruction, not an exact copy of
hosted numerics. See parity (not bundled).

Each specialist takes a compact board, **not** the standard chess prompt.
Its candidate is the board after White's move. Fit ridge regression on
frozen hidden states and replace the untied ` win` and ` draw` output rows
by opposing BF16 vectors. Their logit difference is the evaluation. The
game labels never enter the prompt. The pawn progress target rewards
winning **and** shorter distance to an irreversible move. A separate
outcome arm predicts only win/draw/loss. This is a supervised, closed-form
output edit, not gradient training of the transformer or an unsupervised
discovery of a general chess circuit. It changes how we query and decode
the model. Compute every possible afterstate once; reuse those scores in
fixed-depth minimax. No tablebase chooses a White move.

## Both sides have a pawn

256 distinct, symmetry-reduced White wins with blocked pawns and ≥7 plies
to a winning capture under optimal defense. First move, third ply and
fifth ply all have legal king moves, not necessarily captures. The opponent
uses Syzygy to maximize its outcome, then delays irreversible progress when
lost. The other defense reverses the last tie-break. Neither optimizes
specifically against the model. These are the same starts, not 512 samples.

| Blockade evaluation, five plies | Won after capture | Mates | Other defense | Guaranteed capture to win | Guaranteed mate |
|---|---:|---:|---:|---:|---:|
| Unedited Qwen rows |115|108|110|63|43|
| Constant |66|61|69|2|2|
| King-distance rule |164|157|147|102|70|
| Norm-matched random change |154|147|139|65|46|
| Shuffled progress labels |124|120|118|73|45|
| Outcome |216|209|176|128|94|
| **Progress** |**229**|**222**|**215**|**166**|**126**|
| Progress, entirely unseen files |155|150|138|84|61|

For actual mates, both outcome and progress passed the [frozen
comparison](QWEN_BEYOND_PLAN.md) against all five controls. Progress
versus geometry gained 67 games and lost 2 (net +25.4 percentage points,
exact paired p≈8.2×10⁻¹⁸). Progress versus outcome gained 22 and lost 9:
an interesting but secondary comparison, not a separately confirmed
winner. The progress arm still repeated 20 times and lost the pawn 14
times. No partial credit for a capture, promotion or time limit.

**The main limitation:** no immediate successor of the test positions
was in the fit. But 17,609/18,974 distinct five-ply blockade leaves were
(92.8%). Another 220 distinct transitions were scored by the shared
finisher. Withhold both b/g and d/e files from the blockade fit entirely
and the leaf overlap becomes zero. Then progress loses 38 games and
gains 31 versus geometry (p=.47). This is not a transferable absolute
coordinate solution. Finisher training was common and not held out.

Coverage (not bundled) · Games and paired tests (not bundled) ·
Whole-line bounds (not bundled). The capture proof stops on a
tablebase-won transition; the stronger mate proof propagates worst-case
turn counts from actual mate back through queen, pawn, and blockade
decisions. Any cycle, stalemate, capture of White's pawn, missing
response, or unresolved tie fails that proof. The cap is 50 White moves.

### Does translating the board solve the file problem?

We [specified a follow-up](QWEN_RELATIVE.md) and sampled **another 256
starts**, excluding every earlier starting class. Only the blockade
features change. Keep the same five-ply search and finishers. Describe
each king by signed horizontal and vertical offset from the White pawn,
plus White's pawn rank. Train on c/f only (unless stated), reflecting
left and right. Play on b/g and d/e. Each row below plays *these* 256
starts, so compare within this table.

| Evaluation | Mates | Other defense | Guaranteed mate |
|---|---:|---:|---:|
| Absolute-square file holdout |139|135|53|
| King-distance rule |152|145|59|
| Relative, chess-tuned Qwen |236|251|171|
| Relative, Qwen base with a fitted head |245|253|177|
| Relative, chess-tuned, a/h plus c/f fit |236|250|167|
| Relative, shuffled |121|113|49|
| Relative, fitted displacement tables |227|235|160|
| Strict exclusion, chess-tuned |152|162|74|
| Same number of random training boards |234|250|144|
| Strict exclusion, displacement tables |198|207|125|

Translated Qwen gained 98 and lost 1 versus the absolute arm, but gained
0 and lost 9 versus the general base (p=.0039; alternate defense 2 vs 4,
p=.69). The non-neural displacement tables are one-hot offsets for each
king relative to the pawn and to each other, plus the pawn rank. The
proposed Qwen-specific advantage **failed**.

**Why the score jumped:** different boards can become exactly the same
input. On c/f-only training, 1,001 of 1,372 immediate successors and
15,730 of 19,531 five-ply blockade leaves had a translated match. We
added a stress test excluding both orientations of *every* first-, third-
and fifth-ply input from these roots. That left 5,275 training boards:
152 mates, versus 234 from equally many randomly chosen examples. The
difference shows that **which** examples are missing matters. It does
not isolate memorization from a shift in the difficulty of the training
set. This check excludes the root search trees, not every later decision.
[Detailed comparisons and overlap](beyond_transfer.json).

### Exclude every alias at every decision

Finally, assign each relative input, all its translations and both mirror
images to the **same** one of five folds. Fit c/f heads on the other four
folds only. The head that scores a position, even late in play, has never
seen *that description or its mirror*. The five folds had zero input
overlap individually, not globally. This is a cross-fitted diagnostic.

Exhaust all 3,823 eligible b/g and d/e starting classes (winning for
White, ≥7 plies to a winning capture, White not in check). This includes
both earlier samples. Count **guaranteed mates within the episode
limit**, not games against one defender. Keep both finishers fixed.

| Blockade evaluation | 3 plies | 5 plies | 7 plies | 9 plies | 11 plies |
|---|---:|---:|---:|---:|---:|
| Base Qwen, fitted |1,916|2,346|2,370|2,603|2,514|
| Chess-tuned Qwen, fitted |1,809|2,007|2,339|2,571|2,513|
| Displacement tables |1,744|2,047|2,437|2,580|2,606|
| Shuffled labels |48|406|1,675|2,312|2,495|
| King-distance rule |187|816|1,827|2,353|2,483|
| Constant |0|7|1,379|2,118|2,380|

At five plies chess-tuned features enabled 1,239 guarantees the distance
rule missed and lost 48 that the rule could prove. Against the base the
counts were **96 gained and 435 lost**. A small fitted displacement model
also did slightly better in total. By 11 plies even the shuffled model was
close. The learned progress signal is real, but not unique to a chess
adapter. The clearest next question is why the base separates progress
better on these states, not how to spend more on the same edit.
All counts, including separate file totals (not bundled).

## Rook endgames: separating search from the network

Reused the earlier 256 long rook starts to diagnose the mechanism, **not**
as a fresh confirmation sample. We split canonical afterstates into five
folds. An afterstate always uses a head that never saw its label. All five
heads exclude all immediate successors of the starts. This is not a single
weight patch or a globally disjoint fit: another head can know the state.
Five-ply play gave **219/256 mates** with either defense, versus 0 native,
0 direct without search and 1 or 5 by geometry. Against *all* legal replies
and all tied top choices, only 7/256 were certified. The earlier single
head got 229 and 52 respectively.

At 19 plies both the cross-fitted and earlier single-head policies
provably finish **all 21,959 winning White-to-move rook-versus-king
placements**, modulo board symmetries, from a fresh history and clock.
That includes 5,044 wins at distance ≥25 plies. Maximum bound: **35
plies**. This is exhaustive only in this material class and refers to
the fixed numerical policies. It is not a claim that they find the
shortest mate or that Qwen alone solved rook endings.

We re-generated legal moves separately, checked the population with
Syzygy and verified that each tied best choice either mates or forces
strictly decreasing positive turn bounds after every reply. For the
cross-fitted policy that checked 37,326 choices and 141,233 replies.
See proof (not bundled), depth sweep (not bundled)
and cross-fitted games (not bundled). Search depth wasn't monotonic:
the protected count on the 256 starts went 7 → 103 → 18 at 5/7/9 plies.

### Did it need the fine-tuned network?

Matched single-head experiment: same labels, split, regularization rule
and search, same GPU for base and chess-tuned features. Counts below
are *certified wins across the population*, **not** held-out accuracy.

| Input features | 5 plies | 7 plies | 13 plies | 19 plies |
|---|---:|---:|---:|---:|
| Chess-tuned Qwen |14,680|17,830|19,498|21,959|
| Qwen without the chess adapter |8,006|15,534|20,469|21,959|
| Three one-hot piece-square tables |4,790|8,739|19,879|21,959|
| Piece-square plus offsets |4,738|9,118|18,079|21,959|
| Random ranking, no labels |1,915|2,696|10,505|18,794|

At 5 plies the comparable H100 chess arm certified 39/256 long starts,
base 4 and piece squares 0. At 19 plies the simplest learned representation
also reached the ceiling. Even random ranking helps resolve ties under
deep search. The useful Qwen signal is **how much search it saves in
this test**, not the ceiling itself. Different BF16 implementations can
change ties; don't merge the H100 arm with the earlier A100 head.
Matched controls and deterministic tie-break tests (not bundled).

## Ordinary games: no evidence of a fix

One prefix per Lichess rated standard game, history intact. June 2026 fit:
1,536 boards, 49,547 legal moves, 4,563 short-listed offers measured with
Stockfish 17 at 40k nodes. September: 256 different positions selected for
an advantage (+200 to +900 cp, no mate), not for failure. The 8,330 legal
sequences include the newline. Use the final hidden vector before that
newline for a separate two-row within-position preference score. Add it
to the unchanged policy log probability for the best three guard-eligible
moves. The edit does not modify the probabilities of earlier tokens.

| Method | Picks changed | Retained +200 cp | Lost ≥300 cp |
|---|---:|---:|---:|
| Original |0|210|28|
| Short material filter |4|214|24|
| Shuffled labels |53|208|23|
| Preference edit |51|207|25|
| Triple bonus |87|207|24|

Original vs edit: 8 retention gains and 11 losses (p=.65). The severe
error reduction didn't beat the sham. The material rule changed only four
choices, too little to establish safety. The ordinary arm **failed**.

Played 64 matched starts against cold 1,000-node Stockfish replies, 48
plies maximum. 62 pairs diverged. Original: 3 wins, 17 losses, 44 open
(6 still +200 or better). Edit: 1 win, 16 losses, 2 repetitions, 45 open
(7 still +200 or better). Zero added wins and two lost (p=.50). Open
games are **not** draws. This cannot establish a rating difference.
We replayed the moves from the archived scores with the same referee.
Static results (not bundled) · Full paired records (not bundled)
· [Decision rules](QWEN_BEYOND_RULES.md).

## Cost, evidence and offline replay

One H100 at $4.89/hour, verified gone. The interval from reservation
through confirmed absence was 1,071 seconds, an estimated $1.45 including
boot and termination time. Both Qwen rentals together: about $1.97, or
about $2.07 allowing the prior $0.10 export reserve. These are estimates,
not invoices; not a measure of workspace or storage billing. Cumulative
worst-case reservations $9.20 of $100. No new hosted training calls.
Cumulative ledger (not bundled).

All commands start at the workspace root. The original human game prefixes
are the first 4 MiB compressed from `https://database.lichess.org/standard/`
`lichess_db_standard_rated_2026-{06,09}.pgn.zst` (Lichess CC0). See
board manifest (not bundled). Larger files are mirrored by SHA-256
and verified on readback; `beyond_*_archive.json` contains pointers, not
provider credentials. Use the frozen checkout, original Qwen export and
prior archived inputs; restore the earlier `qwen_edit_archive` first on a
fresh machine. The audit requires the local Syzygy tables and pinned
Stockfish binary. No rental or training is needed for these commands:

```bash
export PYTHONPATH=chess-trainer OPENBLAS_NUM_THREADS=2
python -m chess_trainer.beyond_evidence 06 09 check fit test match single locked \
  policy primary alternate proof rook twin relative transfer orbits
python -m chess_trainer.beyond_audit
python -m chess_trainer.beyond_match  # no command argument = offline replay
python -m pytest -q chess-trainer/tests/test_beyond.py \
  chess-trainer/tests/test_qwen_edit.py chess-trainer/tests/test_inkling_endgames.py
```

The pawn audit verifies 4,096 first-study and 5,120 follow-up games:
legal transcripts, the actual defense, endpoints and counts. It does
not re-run GPU inference. The ordinary replay recalculates choices
from saved branches and replays cold Stockfish replies. Rook certificate
verification is independent of the search graph, using the saved action
values and bounds. The scripts that produced the results are `beyond_*`
under `chess_trainer/` and `gpu_box/`. SHA checks reject changed evidence.
