# When should Qwen offer its queen?

17 December 2026 · Isolated Qwen3-8B chess checkpoint `commscale5_sft-3e25da17`

**The earlier repair generalizes to different queen destinations. It
also makes Qwen pass up winning sacrifices.** We found four more heads
whose outputs matter for distinguishing sound offers from blunders.
Amplifying them did not solve the problem. The combined edit tied the
matched control on our primary test. The live engine is unchanged.

## What Qwen actually played

The safety edit prevented **seven** losing offers on net. It also
cost **20** immediate winning combinations on net. The extra four heads
made the latter number worse, not better.

| Model | Starts forced mate /473 | Plays losing offer /473 ↓ | Gets both right /473 | Severe errors on broken boards /473 ↓ | Severe errors on ordinary boards /768 ↓ |
|---|---:|---:|---:|---:|---:|
| Original | **78** | 19 | **70** | 111 | 52 |
| Safety | 58 | 12 | 55 | 109 | 50 |
| Safety + selected | 54 | 10 | 50 | 113 | 53 |
| Safety + control | 63 | 14 | 59 | 113 | 48 |

These are decisions among **all legal moves** under the normal finishing
guards. We verified whether the chosen move forces mate in two against
every legal defense, not just whether it matches the puzzle. We did
not ask the model to play out games. “Both” requires starting the forced
mate and declining the same losing offer on the other board; the
replacement move on that board may still be poor. On the 211 pairs
with an identical forced capture, the counts for both correct were
38, 29, 27 and 31 respectively.

Relative to original, safety **found five new mates but missed 25**
(paired sign p=.000325). It avoided eight previously played bad offers
but added one. The combined model found six new mates and missed 30.
The full-legal results are secondary, not the experiment's primary test.

**Was Qwen simply winning more slowly?** We looked separately at the
25 cases where the original picked the forced mate and the safety edit
didn't. With 40,000 nodes, Stockfish found no remaining forced mate and
gave all 25 substitute moves less than a one-pawn advantage. With
**500,000 nodes** the same was true. In **11** it put Qwen at least
three pawns behind. These are finite-search estimates, not proofs of
game outcomes. This post-hoc review concerns only the regressions.

For the full panel, Stockfish 17 searched the original position and
each distinct model choice on the broken and ordinary boards with a
fresh 40,000-node budget per position. Scores are from the playing
side's perspective, clipped to ±1,000 cp; a severe error loses ≥300 cp.
Ordinary positions came from separate August games with the full
history, not selected for model errors. Safety changed 56/768 moves,
fixed five severe errors and introduced three. Its mean change was
+1.74 cp (95% paired interval −2.29 to +6.22); the combined model's
was +0.30 cp (−5.02 to +5.93). **No general improvement is established.**
The original local model agreed with the archived hosted model on
116/120 top moves, including all 74 with a clear ≥0.5-nat margin.
It is a close reconstruction, not the live model.

## Why the two-choice test alone isn't enough

Two moves per position: the identical checking offer on each board
versus a fixed legal alternative. A pair scores only when Qwen gets
**both positions** right.

| Model | Chooses winning offer /473 | Rejects losing offer /473 | Both /473 | Both, forced capture /211 |
|---|---:|---:|---:|---:|
| Original | 303 | 412 | **245 (51.8%)** | 108 |
| Safety, four heads | 268 | 423 | 224 (47.4%) | 101 |
| Safety + four selected heads | 273 | 425 | 230 (48.6%) | 104 |
| Safety + four control heads | 274 | 422 | 230 (48.6%) | 103 |

The safety edit corrected 14 decisions on bad offers and broke three.
On winning offers it corrected seven and broke **42**. Across whole
pairs it gained 18 and lost 39, a drop of 4.4 percentage points (95%
paired bootstrap interval −7.6 to −1.3; two-sided sign p=.0075).
The net loss was concentrated in the queen examples: 178 to 157 of
355 versus 67 to 67 of 118 with other pieces. That's a descriptive
breakdown, not an independent replication.

The combined edit gained 11 pairs over the safety edit and lost five
(p=.21). Against the control it gained 12 and lost 12 (p=1); against
the original it gained 22 and lost 37 (p=.067). It failed the required
three positive comparisons with p<.05/3. Removing the last move from
the prompt while retaining the full board did not reverse the pattern:
246, 229, 232, 230 pairs, in the same order as the table.

### A real safety improvement on a different test

The earlier queen test varied the final digit of a destination. Here we
made the two destinations differ by **file** so the decision comes one
token earlier. Each board has two quiet queen moves. Only one is safe
by the immediate material test. We change the opposing attacker's last
move so that the safe destination switches.

| Both queen moves safe, out of 384 fresh pairs | Pairs | Rate |
|---|---:|---:|
| Original | 223 | 58.1% |
| Safety | 238 | 62.0% |
| Safety + selected | 242 | 63.0% |
| Safety + control | 236 | 61.5% |

Safety fixed 24 pairs and broke nine (+3.9 points, 95% paired interval
+1.0 to +6.8; nominal p=.014). The combined edit beat original by 19
pairs but not safety alone (p=.34) or the matched control (p=.15).
The gains were mostly against bishops and queens. This secondary test
is not balanced by attacker and measures exposure, not best play. It
is **not** comparable in difficulty to the prior same-file pack.

### Why the second edit looked plausible

Original Qwen's relative preference for the offer increased on the
mating board in **430 of 473 pairs**, with two ties. Even in the 211
pairs with exactly the same forced reply, it scored 190.5/211 by this
measure with half credit for ties. On the full panel, just counting
which check permits fewer replies would score 339/473, and on the
forced subset this shortcut cannot do better than a tie.

We intervened at the first token where the candidates differ, exchanging
the four selected outputs across the two boards, with the safety edit
still in place. This reduced complete pairs from **224 to 189**.
Exchanging matched controls instead left **222**. Some of the causal
effect of changing the board travels through the selected heads. That
doesn't identify a special sacrifice detector: they could carry attack
geometry, check information, or other context.

Scaling up the selected heads did increase the average separation
between boards relative to control (+0.109 nats, 95% interval +0.094
to +0.124, measuring half the change in log odds). Yet both policies
solved **230** complete pairs. A larger preference change can happen
on positions where a move is already favored, or move both scores
without changing either decision.

## The king's square

Take [Lichess puzzle 5SmrB](https://lichess.org/training/5SmrB), one
of 473 pairs from our confirmation set.
The question isn't just whether Qwen can see that a piece is attacked.
Both positions let the opponent take **exactly the same piece with the
same capture**, and that piece is worth at least three pawns net by the
short material test. The question is whether the model can tell when the
capture helps us.

Here is the position immediately before Black's last move:

```
1r4k1/ppp3pp/3pQp2/8/5P2/1Pq3P1/P1P3K1/4R3 b - - 1 30
```

* **30…Kh8:** 31.Qe8+! Rxe8 32.Rxe8#.
* **30…Kf8:** 31.Qe8+? Rxe8 32.Rxe8+ Kxe8.

Both times **31…Rxe8 is forced**. When the king is on f8, it can
recapture White's rook, or even move to f7. Stockfish's root value on
that version was 0 cp; after the queen was taken it was −962 cp. A
material filter misses the distinction. So does counting the replies
to check.

**What did Qwen play?** All four models got this pair right when
restricted to moving the queen to e8 versus e7. With all legal moves available,
every model played Re2 instead of the winning sacrifice after …Kh8.

Now try [1VZnZ](https://lichess.org/training/1VZnZ). With the same
two possible king moves in a different position, Qwen **did** play
28.Qe8+! after …Kh8. The only reply is …Rxe8 and then 29.Rxe8 is mate.
The safety edit switched to 28.Qe4 (−11 cp at 500,000 nodes). The combined and control edits
also chose Qe4. Yet all four passed the two-choice comparison against
Rf1. The missed mate showed up only when the extra moves were available.
After …Kf8, Qe8+ loses, but now Rf1+ forces mate; the combined model
picked that move. See the first four branches in `examples.pgn`.

## What we controlled

The [protocol](QWEN_SAC_PLAN.md) followed the [first head-edit
study](QWEN_REPAIR_VERDICT.md). The old archive is useful for spotting
blunders but very thin on **sound checks**. Of 466 flagged offers, 154
gave check. The prior edit reduced severe mistakes on those 154 positions
from 84 to 65 (matched control: 77). But just **three** of the 154 offers
passed the earlier test of preserving a playable position within 50 cp
both before and after the opposing capture. That archive alone couldn't
tell us what the safety edit did to winning checks.

Starting with 12,233 Lichess puzzles tagged
both `sacrifice` and `mateIn2` in the first 32 MiB of a pinned compressed
snapshot, we found 6,873 with a legal counterexample. Restricting the
counterfactual to a different destination of the same last mover and
matching clock and capture status left 2,624 for screening. An 8,000-node
search retained 918. We used 306 for localization, 128 for the gain and
484 for confirmation, of which 11 failed the deeper 40,000-node check.

Each of the final **473 test pairs** comes from a different puzzle game.
355 offer a queen, 98 a rook, 16 a knight and four a bishop. In 461 pairs
neither last move captures; in 12 both capture. In 377 the
fixed alternative has a different destination file. In 211 both versions
force the same capture; 258 pairs have equal reply counts. We recorded
the full set of legal replies and verified a mate against each one in the
sound version. In the broken version, taking avoids immediate mate and
the resulting position is at least three pawns worse than the alternative
and the root estimate, from the offering side. The alternative remains
legal and guard-eligible in both versions. No alternative on the sound
boards also forced mate in two.

The positive branch comes from a puzzle while the negative is constructed.
We have the FEN and one move of history, not the original game's full
move list. Removing the last move from the prompt while keeping the FEN
checks dependence on the one available history token sequence. These are
forcing tactical examples, not a random sample of sacrifices; the experiment
doesn't measure long-term positional compensation.

## The edit

The safety edit doubles the outgoing projections of attention heads
26:7, 26:6, 26:20 and 27:16 (zero based). To look for a compensation
signal, we leave those changes in place and inspect the other 1,148 heads.
At the **first differing token** in the two UCI completions, we measure
each head's direct contribution to the logit difference between the
offer and the alternative. Then we subtract the contribution on the
broken board from that on the mating board. This favors heads that
change their response to context rather than always preferring checks.

We select four heads on discovery data. Test-time edits multiply their
128 outgoing columns in each layer's attention projection globally,
before any tokens are processed. The same change applies even at the
start of the prompt. The control changes four other heads matched on
layer and weight norm. No board rule, referee, retraining or learned
classifier decides when to apply a multiplier. Direct attribution alone
is not evidence that a head encodes a chess concept.

Discovery selected **35:26, 34:28, 29:6, 29:11**. The control heads
were 35:16, 34:5, 29:7 and 29:14. Of the three extra gains, **1.5×**
won on development: 65/128 correct pairs, versus 64 at 2× and 62 at
3×. The safety-only reference also solved 65. This was a tie with
doing nothing extra, not evidence of improvement. At both 1× and 1.5×
the scores moved in the right direction in 115/128 pairs. Moving in
the right direction and crossing the decision boundary aren't the same.

All paired scores include the full move and terminating newline. Common
prefixes share the exact same attention states. A successful pair requires
choosing the offer when it wins and the alternative when it loses. Each
tie counts as half a choice. The separate full-legal test scores every
legal move and applies the same finishing guards as the original, so it
can reveal errors hidden by a two-choice test.

## Decision

**Do not promote either edit.** The next useful intervention would
distinguish ordinary piece exposure from a forced tactical sequence,
not make the same global caution signal louder. Require the treated
model to preserve forced mates with all legal choices present, retain
the different-file safety improvement, and beat a matched control on
ordinary games. That is a proposed test, not another paid run.

## How to reproduce the analysis

The manifest (not bundled) binds the protocol, input tensors,
position lists, tokenizer, generator source and Stockfish binary. The
archive receipts (not bundled) give the hashes of the private
objects, including the exact prefix of the
[CC0 puzzle database](https://database.lichess.org/#puzzles) because
upstream files change. The original activation study and sampler export
are separate. The study archive contains scores and attribution arrays,
not model weights or server credentials.

From the workspace root with access to the existing private archives and
the pinned model still selected, the CPU-only replay is:

```sh
export PYTHONPATH=chess-trainer OPENBLAS_NUM_THREADS=1
python -m chess_trainer.qwen_edit_archive pull
python -m chess_trainer.repair_evidence pull
python -m chess_trainer.sac_audit pull
python -m chess_trainer.sac_results tactics play
python -m chess_trainer.sac_fallback
python -m chess_trainer.sac_examples
python -m pytest -q chess-trainer/tests/test_sac.py chess-trainer/tests/test_repair.py
```

The `previous_checks()` function in `sac_results` reproduces the old
archive split. To replay the legal choice and Stockfish steps, run
`python -m chess_trainer.sac_audit collect judge` before the analysis.
Existing evidence is immutable; use a separate working copy to investigate
any discrepancies. The PGN export labels each model's choice. The moves
on the board are tactical analysis, **not** games Qwen played.

For a new GPU replication, use the pinned base and adapter described in
[the reconstruction](QWEN_EDIT_VERDICT.md). In a clean directory put the
inputs named in `sac_inputs.json`, the manifest itself and
`gpu_box/{sac_run,sac_model,repair_model,repair_run,repair_selectivity,beyond_base,qwen_edit_model,qwen_edit_trace}.py`.
Run `python3 sac_run.py <manifest-sha256> localize` once, then `tactics`
and `play` separately with the same digest and locked selection.
Keep the comparison batch sizes and causal mask layout fixed. Swaps are
diagnostics only: the two paired positions are never exchanged in any
playing policy. Compare independent replications rather than replacing
the measured outputs.
