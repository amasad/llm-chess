# A 16 KiB edit helped Qwen finish difficult rook endings

**Result:** With identical five-ply search, the unedited specialist delivered
0 checkmates on 256 difficult starts. Changing just two output rows produced
**229 checkmates**. It mattered which examples we used: training on queens
or only short rook mates did not work well. Without search the edited
player delivered no mates. [Jump to the evidence](#the-result-229-checkmates).

**Decision:** Keep the live player unchanged. The separate one-row edit
to the ordinary move scorer helped on selected material blunders but
did not help on a fresh set of 512 positions. Neither result is evidence
of higher general Elo.

**16 December 2026.** The pinned engine is `commscale5_sft-3e25da17`,
Qwen3-8B with a rank-128 all-linear adapter. It ranks `" {uci}\n"` over
legal moves, with opening variation for 12 plies and the mate/draw guards.
An isolated reconstruction lets us change an actual output row while leaving
the checkpoint, move picker, app and bot alone.

## Why not just repeat the Inkling experiment?

In 1,021 archived games matching the recorded policy, only nine reached
king and rook or queen against a bare king on our turn with the stronger
side. Qwen won eight. This is a historical sample, not a claim about future
traffic. The three-piece experiment is interesting as a controlled
replication, not a promising way to make the deployed player stronger.

Here is a more common problem, from one of our old games:

```
2b1k2r/5ppp/2p5/3pN3/1B1Nn3/4P2P/P1q3P1/R3K2R b KQk - 0 21
```

Qwen played **21…Qd2+?**. White answered **22.Bxd2**. Stockfish instead
suggested **21…Qf2+**. Both moves check the king. One drops the queen.
The estimate went from +609 to −617 centipawns for Black. This example
is number 3 in our advantageous-position subset, not a hand-written puzzle.

### How often does the opponent actually take the piece?

In the last 199 games, the existing diagnostic selected 98 severe
mistakes from advantageous positions. In **35/98**, the piece just moved
could be taken for at least three pawns net, allowing a legal recapture.
Only **1/98** of the teacher alternatives met that criterion. An earlier
attack-map approximation missed a pinned recapture and counted 34.

We froze [a screen](QWEN_EDIT_SCREEN.md) and went back to the earlier 822
matching games. Excluding aborts, the detector fired on 850 of 28,547
decisions, across 512 of 820 games. We kept at most one decision per game,
removed overlaps with the discovery window and replayed full histories
through the guards. The receipt (not bundled) includes the
466 resulting decisions, the actual replies, counterfactual captures and
three separate 40,000-node Stockfish 17 evaluations per decision.

| Earlier games, one flagged decision each | All | Initially +100…+900 cp |
|---|---:|---:|
| Decisions scored | 466 | 149 |
| Specific capture cost ≥300 cp | 241 | 112 |
| Opponent actually played that capture in those cases | 217 | 98 |
| Both unrestricted reply and specified capture cost ≥300 cp | 235 | 111 |
| Played move within 50 cp of best | 106 | 13 |

Of the 112, Qwen went on to win 28, draw 26 and lose 58. The mistake
wasn't necessarily decisive. The 149 are selected from flags, **not**
all positions where Qwen was ahead. The differing estimates after a move
and after the capture reflect finite search. We capped evaluations at
±1,000 cp to stop a mate sentinel dominating the comparison.

That last row matters. A blanket veto would suppress good play too.
Our [previous hang filter](FINISHING_GUARDS_VERDICT.md) lost on the Elo
ladder. The question now is whether Qwen's own internal state can tell a
good offer from a bad one once it has read the proposed move.

## What counts as an edit?

Every candidate ends with a newline. The transformer has read the entire
candidate by the time it predicts that newline. We can penalize a candidate
by making a competing token, ` unsafe`, more likely. This token is not
part of any legal completion. The move picker sees only the original
sequence of token probabilities. No rule tells the model a move is unsafe.

For an untied output matrix, replacing one row doesn't change the hidden
states. At every token boundary let the old row's logit be `a`, its
replacement be `b`, and the original full log partition be `z`. Subtract
`log(1 − exp(a − z) + exp(b − z))` from the original token log probability.
Summing over *all* boundaries gives the edited completion score. Updating
only the final boundary would simulate a different intervention. See the
[frozen protocol](QWEN_EDIT_READOUT.md) for the fit, controls and stop rule.

The original sampler was exported directly, hashed, stored privately and
download-verified. [Tinker lists](https://tinker-docs.thinkingmachines.ai/tinker/model-deprecations/)
Qwen3-8B for retirement on 14 December. The exact identifier was still in
the account's live catalog and the export succeeded on 16 December. An
export is not evidence of future serving availability. The [parent
receipt](qwen_edit_parent.json) points to the unmodified adapter.

## Does the copy reproduce the real player?

Yes for diagnosis, not bit for bit. We merged the adapter into the pinned
[Qwen release](https://huggingface.co/Qwen/Qwen3-8B/tree/b968826d9c46dd6066d109eabc6255188de91218)
including its output projection. Of 120 full legal move lists recorded from
the hosted model, the local top choice (not bundled) matched
118, including all 74 with a gap of 0.5 nats or more. The disagreements
had margins of 0.017 and 0.034 nats. Across 3,854 candidates the median
absolute score error was 0.037 nats, maximum 0.269. On the 149 historical
flags, the **guarded** local original reproduced 144 played moves, so
we compare edited and original versions of the **same copy**. This is
why 106 severe baseline errors below is not the historical count of 111.

For the first edit we also checked (not bundled) the efficient
formula by overwriting the row of the actual BF16 output matrix on an A100
and recomputing every token over the full vocabulary. Across 269 boards ×
four arms, every selected move agreed. Some individual candidate scores
differed by up to 0.25 nats due to numerical precision. The second edit and
independent check use the full matrix directly.

## The first edit looked great on mistakes and failed elsewhere

The row came from 2,048 May 2026 pairs of offers, not Qwen's games. On
512 separate pairs from May, the unedited player preferred the better
candidate 402 times vs 366 after the first edit. There were seven ties in
teacher evaluations. Always preferring the unflagged move scored 465 but
missed every one of the 40 cases where the flagged move was better. The
unedited model found 24 of the 40; the first edit found 16.

On the selected failures the first edit even found **21…Qf2+** in the
example above. So did a shuffled-label control. Changing a lot of moves
will appear to help when we start from mistakes. Here are the [actual
counts](qwen_edit_choices.json), not just the best anecdotes.

| Severe errors (≥300 cp) | 149 flagged | 120 ordinary | 512 new |
|---|---:|---:|---:|
| Unchanged reconstruction | 106 | 7 | 26 |
| First edit | 41 | 19 | 93 |
| First edit, shuffled labels | 48 | 13 | — |
| First edit, random direction | 52 | 28 | — |
| Localized edit | 91 | 6 | 30 |
| Localized, shuffled labels | 108 | 8 | 26 |
| Localized, random direction | 104 | 7 | 31 |
| Rule: skip only flagged candidates if possible | 11 | 6 | 21 |

The original 120 have fixed November multi-PV scores, not the deeper
per-move protocol. Compare arms **within** columns. The new 512 come from
[October 2026 CC0 games](https://database.lichess.org/), one per game,
independent of May, November and the flagged boards. The decision evidence
includes histories (not bundled) and [referee lines](qwen_edit_confirm.json).
The archived local tests use the same legal candidate prompts, guard set
and deterministic scoring across arms. This isn't a replay on a remote
provider and none of these scores is a change in Elo.

### What went wrong and what the second edit fixed

The first edit learned a **difference** between two moves but left the
absolute scale on other inputs unconstrained. The row also competes with
each letter and digit of a move, not just its terminating newline. Across
1,024 held-out May candidates, the median cumulative penalty **before**
the final boundary was 11.68 nats. The intended boundary's median was 0.97.
The first edit changed 71/120 ordinary choices and introduced 15 severe errors.

The [second approach](QWEN_EDIT_LOCAL.md) copied Qwen's own newline
projection into the competing row and learned a correction. It trained on
the same pairs with a zero-correction target at every earlier boundary.
The median earlier penalty fell to **0.000004 nats**, with a maximum of
0.0033, while the final penalty still had a median of 0.39. On the May
pairs it got 407 comparisons right, including 21 good flagged offers.

This repaired **where** the edit acted, not reliably **what** it preferred.
On the flagged set it changed 29 moves, 23 for the better. It rescued 18
severe mistakes while introducing three, including spoiling one near-best
offer. On the 120 it introduced none and rescued one. These are development
results. In the 30th flagged example, it changed `21.Qxg5+? Qxg5` to
Stockfish's first choice `21.Bd4`. It did **not** fix the `Qd2+` example.

On **512 new positions** the localized edit changed 55 moves: 28 better,
24 worse, three tied. It rescued four severe mistakes but created eight
(two-sided exact paired p=0.388). The rule rescued six and created one
(p=0.125). Neither showed a reliable net benefit. In one board the
localized edit switched from `7…Qxd4?` to `7…Nc6`, cutting estimated
loss from 790 to 11 cp. In another it changed `23…Ra5` to `23…Rc2?`,
raising estimated loss from 29 to 524 cp. **Do not ship either edit or
turn on the rule.** The test doesn't establish that every version of a
more localized intervention would fail.

## Repeating the Inkling experiment on Qwen

The [specialist](INKLING_END_VERDICT.md) uses a seven-token board
description, two replacement output rows for ` win` and ` draw`, and
five-ply legal lookahead. It is **not** the normal UCI player above.
We reused the same 256 starts per piece, the same search, controls, and
Syzygy opponent. Each edit fits progress on the *other* piece. Qwen has
4,096 hidden dimensions and no final logit cap. This is a CPU projection
of BF16 rows on actual Qwen activations, not a hosted model.

| Five-ply checkmates / 256 | Rook | Queen |
|---|---:|---:|
| Qwen, native output rows | 2 | 125 |
| Qwen, edited output rows | 24 | 100 |
| Best of three shuffled-label controls | 8 | 92 |
| Simple geometry | 12 | 196 |
| Inkling, edited output rows, for comparison | 138 | 195 |

The 6,656 recorded games (not bundled) include controls
and depth checks. Rooks gained 24 mates and lost two, +8.6 percentage
points, below the original +10 requirement. Queens regressed. No-search
edits mated zero times on either piece. At seven plies the rook score
went from 9 to 47, queen from 211 to 196. Against every possible defense
and tie break, the five-ply rook edit certified 98/20,461 symmetry classes,
above the native 41 but below a shuffled control's 245. On queens it fell
from 1,023 to 401 of 13,512. **The original transfer recipe didn't
replicate at the required strength.**

## Can the network finish long rook mates?

We kept the same fixed Qwen activations and changed the supervision.
The [first follow-up](QWEN_EDIT_ROOK.md) sampled 512 new rook starts
requiring at least 25 plies under optimal play. Replaying every game (not bundled)
gave zero mates for both native and queen-trained rows. The gain from the
first set did **not** persist at this difficulty. Fitting on 3,782 short
rook wins requiring at most 16 plies gave eight mates, vs one for geometry
and none for any other control. No arm certified any of the 5,044
long-distance classes against every defense. This also missed the target.

During development we explored five training caps (12, 16, 20, 24 and 32
plies) and four ridge multipliers (.001, .1, 1, 10). At the 16-ply cap,
the best fit certified 4,901/20,461 classes requiring ≥9 plies. Without
the cap, that reached 12,468. These counts include training positions and
were used to choose the recipes. They are **not** confirmation results.

The [last test](QWEN_EDIT_COVERAGE.md) asked if the model needed examples
of the difficult part of the ending. We selected 256 further starts
requiring 25–29 plies, excluding even rotations and reflections of *any*
earlier attacker decision. We withheld the union of the 3,538 positions
reachable by any legal first move. We fitted the two existing rows on
21,990 other nonterminal rook wins covering the full range of distances.
This uses only 8,192 BF16 values (16 KiB). It teaches a score, not an
opening book or list of moves.

With **no search**, the new rows chose an optimal first move on 96/256
starts, versus 51 native, 86 geometry, 41 short-only and 11 queen-transfer.
Every first-move candidate was excluded from fitting. With **five-ply**
search, the player also uses deeper positions, and 21,299 of 27,231
distinct non-bare-king depth-five positions were training inputs. This
is **interpolation in a small domain**, not a claim of unseen game trees.

### The result: 229 checkmates

With the same five-ply search, the edited player delivered mate 229 times
and repeated 27 times. Median win length: 27 plies. The best control won
nine games. The comparison passed all eleven paired tests in the
[protocol](QWEN_EDIT_COVERAGE.md): even against that control, 220 gains,
no losses, exact two-sided paired p ≈ 1.19 × 10⁻⁶⁶. Shared positions and
the choice of opponent limit what those numbers imply beyond this test.

| Same 256 difficult rook starts | Mates vs fixed defender | Forced vs all defenses |
|---|---:|---:|
| Native Qwen readout | 0 | 0 |
| Search only, constant leaf score | 0 | 0 |
| Simple geometry | 1 | 0 |
| Queen-trained rows | 0 | 0 |
| Short-rook-trained rows | 9 | 0 |
| Matched random changes (three seeds) | 0, 0, 0 | 0, 0, 0 |
| Shuffled labels (three seeds) | 0, 0, 0 | 0, 0, 0 |
| **Full-distance rook edit** | **229** | **52** |
| Same edit without search | 0 | 0 |

The distinction between the columns matters. The Syzygy defender accepts
a draw if available, otherwise delays mate against **perfect** play.
Qwen is not perfect, so a different reply may trick it into repeating.
For the second column of results we required **every** best-scoring
White choice against **every** legal Black response to end in checkmate
within 32 White moves. A missing certificate is not a proof of a draw.

An independent check (not bundled) replayed the 256 edited
games and traversed 25,440 ordinary chess positions for the 52 claimed
forced wins. It regenerated every legal reply and every top-scoring tie
from the two saved rows, without consulting Syzygy or using the first
proof algorithm. All 52 worst-case bounds matched: **15–20 White moves**
per certified start. It checked the same search policy, not a second
neural network or a fresh set of starting positions.

The attacker receives the legal options, not a tablebase score. Its two
modified rows estimate progress from a compact description of each board
at the search horizon. This is supervised learning of a linear evaluator
inside Qwen's output matrix, not evidence of finding an existing mate
circuit. We did not change any transformer block or train the entire
network. We also did not test whether a smaller feature map could work
as well. A tablebase would be the simplest way to solve this exact ending
if playing strength alone were the objective.

**Game 45:** White king e8, rook a6, Black king e5. White to move.
With native rows White repeats. With the new rows, White delivers mate
in exactly 25 plies against the fixed defender:

```
1. Ra4 Kf5 2. Kd7 Ke5 3. Kc6 Kf6 4. Ra5 Ke7 5. Kd5 Kf7
6. Ke5 Ke7 7. Ra7+ Kd8 8. Ke6 Kc8 9. Kd6 Kb8 10. Rc7 Ka8
11. Kc5 Kb8 12. Kb6 Ka8 13. Rc8#
```

See the starts (not bundled), replacement rows (not bundled)
and all 3,328 games and paired results (not bundled).

### Cost and reproducibility

The budget record (not bundled) covers one export and one
disposable A100. The provider confirmed the instance disappeared. Elapsed
time from reservation to that check, including boot and shutdown, was
928 seconds at $1.99/hour, or about **$0.51**. We allowed $0.10 for the
temporary export. These are estimates, not an invoice. We used no paid
token calls, no second GPU, and did not change the registry or play service.
Workspace and persistent storage costs are separate.

From the workspace root, using the pinned parent and the original project
storage, run:

```sh
export PYTHONPATH=chess-trainer OPENBLAS_NUM_THREADS=1
python -m chess_trainer.qwen_edit_audit
python -m chess_trainer.qwen_edit_archive pull
python -m chess_trainer.qwen_edit_readout --fit
python -m chess_trainer.qwen_edit_choices
python -m chess_trainer.qwen_edit_validate
python -m chess_trainer.qwen_edit_confirm
python -m chess_trainer.qwen_edit_proof
```

`qwen_edit_archive pull` retrieves about 1 GB if absent. The second
archive is fetched by `qwen_edit_confirm`. To regenerate the specialist
comparisons, run `qwen_edit_endgames`, `qwen_edit_rook` and
`qwen_edit_coverage` as modules in that order. They require the original
Syzygy files. Use the pinned tokenizer and `qwen_edit_local` to reproduce
the second fit after restoring the second archive. The validation scripts
reject changed inputs and inconsistent receipts. None of these commands
rents a GPU or calls a model service.
