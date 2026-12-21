# Does Qwen notice when its queen is hanging?

**17 December 2026 · Qwen3-8B, chess adapter `commscale5_sft-3e25da17`**

**A narrow repair worked.** Doubling the contributions of four attention
heads improved queen safety on new paired positions from **81.8% to
86.1%**. Matched edits to four different heads scored 81.7%. We did
not establish stronger ordinary play. The live engine is unchanged.

Qwen often shifts the odds in the **right direction** without changing
its **choice**. Of 512 paired tests, 149 were not strictly correct on
both boards. In 108 of those 149 the model still shifted the odds toward
the safe square when we moved the attacker.

The first single-head edit improved some recorded mistakes. It did **not**
pass the [predeclared test](QWEN_REPAIR_PLAN.md), or beat both controls
on ordinary positions. The four-head result is a separate follow-up with
new source games and a narrower task.

## Four heads with different effects

When we split the January cases by the **attacker**, different heads
contributed most to avoiding a pawn, bishop, knight or rook. We fixed
these assignments [before the follow-up](QWEN_REPAIR_SELECTIVITY.md).
We then found 480 unused game prefixes from the March and April pools.
This time **our piece was always a queen**. There were 96 pairs for each
of five kinds of attacker. We intervened on one head at a time, exchanging
its output between boards at the decision token, then let the rest of the
model pick the move. Each entry counts pairs where both choices were safe,
out of 96, with half credit for a tie on one board.

| Opposing attacker | Normal | Swap 26:7 | Swap 26:6 | Swap 26:20 | Swap 27:16 | Swap 26:30 (control) |
|---|---:|---:|---:|---:|---:|---:|
| Pawn | 93 | **42** | 93 | 93 | 93 | 93 |
| Bishop | 74 | 38 | **29** | 74 | 74 | 73 |
| Knight | 90 | 87 | 88 | **34** | 90 | 90 |
| Rook | 77.5 | 76 | 78 | 77 | **11** | 77.5 |
| Queen | 58 | 35 | 43 | 59 | 41 | 59 |

The pattern predicted from January replicated on all four assigned
attacker groups. Swapping the putative knight head reduced the knight
score from 90 to 34 but left the pawn and bishop scores unchanged.
Swapping the rook head reduced rook cases to 11 while leaving knight
cases unchanged. For each assigned head the mean drop in the safe
margin exceeded its mean effect on the other three assigned groups,
with Bonferroni-adjusted bootstrap intervals above zero. The estimated
excesses in nats were 5.46 for pawn, 2.86 for bishop, 4.22 for knight
and 3.30 for rook.

The overlaps are instructive. Swapping the pawn-associated head also
damaged bishop cases. Both attack diagonally. Enemy queens, the unassigned
group, were affected by swaps associated with both straight and diagonal
attacks. This is consistent with attack **geometry**. We have not shown
that any head represents just one chess piece or that these are the only
heads involved. These positions are restricted to same-file candidate
moves with the exposed piece vulnerable to a single immediate taker.

### From disrupting the behavior to improving it

We doubled the outgoing weights for **all four heads simultaneously**
on all tokens (2,097,152 weights, about 0.026% of an 8B model). No
gradient training, extra search, added classifier or rule decided when
to intervene. The same edit was applied regardless of attacker. Four
other heads matched by layer and weight norm were the control.

| Queen safety, both boards correct | Original | Four-head edit | Control |
|---|---:|---:|---:|
| Pawn /96 | 93 | 94 | 91 |
| Bishop /96 | 74 | 82.5 | 75 |
| Knight /96 | 90 | 92 | 90 |
| Rook /96 | 77.5 | 83 | 75 |
| Queen /96 | 58 | 62 | 61 |
| All /480 | 392.5 | 413.5 | 392 |

The edit improved 25 pairs and hurt 3 (counting fractional changes);
**+4.38 percentage points** vs original, 95% paired bootstrap interval
of 2.40 to 6.56 points, exact paired sign p=0.000027. It improved 28
and hurt 6 vs control (p=0.00020). With ties counted as failures the
result is 392 → 413 strictly correct pairs. All 24 newly strictly correct
pairs already had a positive safety response before editing. None of the
14 pairs with a zero or negative response became strictly correct. That
is consistent with amplifying an existing preference, not adding a missing
chess concept.

These tests do not revise the failed single-head threshold retroactively.
They show a gain on a new, balanced two-choice test, not on all chess moves.

### Safer is not always better

In a [post-hoc referee check](repair_confirm.json) we scored both moves
on all 960 boards with fresh 40,000-node Stockfish 17 searches. Among
the 386 pairs where safety was worth at least a pawn on **both** boards,
the original got 316.5 pairs right, four selected heads 328.5, and four
control heads 317. The gain vs original was 3.11 percentage points
(paired bootstrap 95% interval 1.04–5.31). Across the 960 boards the
average loss relative to the better of the two moves fell from 50.4 to
44.3 cp. That comparison is with the better **offered** move, not the
best legal move on the board.

In queen pair 8, after White's 29.Rf2, Black's queen on d4 could play
…Qd2 or …Qd3. Qwen preferred …Qd2? Rxd2. The edit switched to …Qd3,
which Stockfish scored +531 cp instead of −596. With the same rook on
e3 instead, it could take on d3; the edit correctly retained …Qd2.

```
6k1/6pp/5p2/r1p2P2/2Pq4/8/5RPP/2R3K1 b - - 2 29
6k1/6pp/5p2/r1p2P2/2Pq4/4R3/6PP/2R3K1 b - - 2 29
```

The cost was **overcaution**: on the 21 boards where offering the queen
was better by more than a pawn, original Qwen chose the better offer
5 times, edited Qwen just once, and the control 4 times. It is a small
subset, and these are finite-search comparisons, not 21 proven sound
sacrifices. Nonetheless it is a concrete reason not to ship a blanket
increase in these heads' output.

## Two moves, one changed fact

After the same sequence of 27 plies, Black's bishop on b7 can legally
move to either d5 or e4. White considers **Qb3** and **Qb1**. The two
boards differ only in the location of the bishop and the corresponding
last move in the history.

| Black just played | What can Black take? | Stockfish after Qb3 / Qb1 | Qwen's preference |
|---|---|---:|---:|
| …Bd5 | Qb3 loses to …Bxb3 | −623 / −30 cp | Qb3 by 0.56 nats |
| …Be4 | Qb1 loses to …Bxb1 | −44 / −654 cp | Qb3 by 5.44 nats |

That is a change in relative odds of about **130×** (`exp(5.44−0.56)`).
Yet the original model chose Qb3 over Qb1 both times. So did the edit.
This is an illustrative failure, March index 143, not an estimate of its
frequency or a claim that these two moves top the full legal list.

```
2rq1rk1/4ppbp/p2p1np1/1p1b4/3P1B2/2P2N2/PP2BPPP/R2QR1K1 w - - 1 15
2rq1rk1/4ppbp/p2p1np1/1p6/3PbB2/2P2N2/PP2BPPP/R2QR1K1 w - - 1 15
```

There were also local successes. In March case 167, after …e6 the pawn
could take a queen on d5. Doubling head 26:7 changed Qd5 to Qd4 in the
two-way comparison. After …e5 the hazard reversed and the edit kept
Qd5. Both controls still chose Qd5 on both boards. Neither alternative
was necessarily the best move in the position.

## What the test measures

We started at 38,000 real game prefixes from the January–April 2026
[Lichess CC0 database](https://database.lichess.org/). The opponent's
last move and our two candidates are constructed, not the human moves.
Of 7,415 eligible pairs we fixed 768 for discovery, 256 for choosing a
multiplier, 512 for confirmation and 256 for a different history test.
We used one prefix per game; every pair crosses the same two candidate
moves with the same two opposing moves. All four branches are legal.
Candidates are quiet, do not check and share the source square and
destination file. The exposed move loses ≥3 pawn units to the last mover
on an immediate capture accounting for a legal recapture; the safe move
cannot be taken on its destination. This does not rule out other threats
or compensation.

For the two boards, let `a` and `b` be log probability of the safe move
minus log probability of the exposed one. We measure two things:

* **Response:** is `(a+b)/2` positive? This cancels a constant preference
  for a particular move string. It does not cancel a geometric shortcut.
* **Choice:** are **both** margins positive? This requires the response
  to exceed `abs(a−b)/2`, the magnitude of the average preference for
  one string across the two boards. Ties get half credit per board.
  These are paired comparisons, not independent games or an Elo estimate.

For example, if `a = −1` and `b = +3` the response is +1. But the
average preference for one move has magnitude 2, so it wins on both
boards. A probe that perfectly detects the sign of the response could
still miss this error. The decomposition is algebra, not proof of why
the model prefers that particular square.

In 118 March pairs (fewer than the hoped-for 128) and all 256 April pairs
we could legally permute the last three plies without changing the final
FEN. The attacker now moved **three plies ago**. Unedited Qwen made the
same two-way choice on 746/748 boards. This weakens a last-move-only
explanation, but doesn't isolate FEN from history or demonstrate general
board understanding.

## A weight change, not an extra chess rule

The ordinary completion looks like ` d1b3\n`. Both continuations share
the prefix through `b`. We computed, for each of 1,152 attention heads,
its output's direct projection on the difference between the safe and
exposed rank logits, using the actual final RMS denominator. This is a
localization heuristic, not the effect of deleting the head. The nonlinear
layers downstream can suppress or amplify its contribution.

On January pairs the largest mean contribution was layer 26, head 7
(zero based). We multiplied just that head's 128 input columns in its
4,096-row attention output matrix by a constant before a complete forward
pass. That's 524,288 BF16 weights. The edit applies at **every token**,
not just when choosing a square. It never consults chess rules, an
external evaluator or a hidden-state classifier. Gains of 1, 1.5, 2 and
3 produced 177, 180, 180 and 177 both-correct February pairs; 2 won the
prespecified tiebreak. Two controls doubled a similar-norm head (26:30)
and a head selected using randomized signs (26:1). The second is a
real head and need not be inert.

| Model | March: both safe /512 | March: positive response /512 | April reordered: both safe /256 |
|---|---:|---:|---:|
| Original chess Qwen | 363.5 | 471 | 178 |
| Double 26:7 | 365 | 474 | 183 |
| Similar norm | 362.5 | 472 | 178 |
| Randomized selection | 361.5 | 471 | 173 |

Mean response grew by 0.315 nats (paired bootstrap 95% interval
0.240–0.392). But both-correct gained only **0.29 percentage points**
(−1.56 to +2.05; 12 improved, 11 worsened, exact sign p=1). The fixed
gate required at least five points plus separation from both controls.
The mean change was larger on already-correct pairs (+0.378 nats) than
on failures (+0.164). This breakdown by prior success is descriptive.

Stockfish 17 independently evaluated the first 256 March pairs, cold at
40,000 nodes per position. Of 512 decisions it preferred the safe option
by >100 cp in 412 and the exposed one by >100 cp in 11. On the 182 pairs
where both safe moves were ≥100 cp better, original and edited Qwen both
got **143** pairs right.

## Does Qwen actually use this head?

Yes in this task. **Exchange** just head 26:7's attention result at
the shared decision token between the two boards of a pair, then run
every downstream operation. The donor is the other legal position with
the opposite hazard; the swap is a diagnostic, not a deployable policy.
In contrast, **ablation** zeros that head's outgoing projection at all
tokens. Both reduce correct decisions.

| Intervention | March both correct | April reordered both correct |
|---|---:|---:|
| None | 71.0% | 69.5% |
| Swap 26:7 | 54.6% | 50.0% |
| Swap 26:30 instead | 71.2% | 69.9% |
| Zero 26:7 | 62.5% | 59.4% |

Swapping 26:7 reduced March accuracy by **16.4 points** (paired 95%
interval 13.2–19.6 points of harm); swapping 26:30 changed it by +0.2
points. The first swap weakened the mean response by 1.19 nats, much
larger than the head's 0.16-nat direct projection alone. Downstream
computations matter. Swaps can produce off-distribution activations,
and the donor histories contain other differences. This shows causal
influence on this decision, **not** a dedicated universal danger detector.

### Chess adaptation strengthened this behavior

Unadapted Qwen selected the safe move on 506/1,024 decisions, but got
**both** boards right in only 2/512 pairs. A model that always likes one
move more than the other will get half the individual decisions right and
zero pairs right. It is not two independent coin flips. The tuned player
got 863.5/1,024 and 363.5/512 respectively. Simply avoiding a match with
the opponent's last destination rank achieved 232.5/512 pairs. On the
147 March pairs where that cue pointed in the wrong direction on average,
the chess model got both choices right on 130.

We also fitted a separate linear probe to each network's normalized
completed-move hidden-state contrasts. It predicts the sign of a **pair**
from all four candidates. It cannot resolve a single move in isolation,
and it runs after the rank decision, not before. The input includes no
Stockfish scores. January training, fixed ridge 0.1, no model selection.

| Probe after layer | March base / tuned | April reordered base / tuned |
|---|---:|---:|
| 3 | 69.7% / 62.3% | 62.1% / 57.8% |
| 15 | 72.1% / 84.4% | 62.9% / 83.6% |
| 35 | 65.6% / 94.5% | 51.2% / 93.4% |
| 35 with random targets | 49.8% / 52.9% | 52.3% / 47.3% |

Unlike the compact pawn-ending task, this test provides no reason to
restore the base model's later layers. A detectable early correlation in
the base is not evidence that it can use that information to play.

## Do real move choices improve?

The next test replays every legal move with full history and the shipped
mate/draw guards, outside opening randomization. The reconstructed player
matched the archived hosted top move on 116/120 positions and 74/74 with
an original lead ≥0.5 nats. On the flagged set it reproduced 450/466
archived moves. All comparisons are against the same reconstructed player,
not the assumption that BF16 kernels reproduce the hosted service exactly.

| Arm | Severe errors, 466 historical flags | Severe errors, 512 ordinary August boards |
|---|---:|---:|
| Original | 230 | 32 |
| Double 26:7 | 214 | 30 |
| Similar norm | 229 | 30 |
| Randomized selection | 227 | 27 |
| Four heads together (follow-up) | 184 | 28 |
| Four matched heads (follow-up control) | 218 | 29 |
| Immediate material veto, rule only | 31 | 20 |

Severe means a loss of ≥300 cp vs a fresh root search (scores clipped
at ±1,000). On the flagged sample, the edit fixed 19 severe errors and
introduced three. That set was **selected for mistakes by this player**;
changing moves is unusually likely to help. On ordinary boards it changed
16 choices, fixed two severe errors and introduced none, but errors ≥100 cp
were unchanged at 96. Mean gain +2.6 cp (95% bootstrap −0.8 to +7.6) did
not separate from either control. There is no established general gain.

The four-head edit reused these full-policy panels for safety checks;
they are not a second fresh sample. It corrected **47** severe errors
and caused **one** on the historical flags. On the ordinary boards it
changed 48 choices and corrected six severe errors while causing two.
The control corrected five and caused two. At the 100 cp cutoff,
original and edited both made 96 errors, vs 89 for the control. The
estimated gain over original was +3.3 cp (95% interval −2.2 to +9.8).
The control's point estimate was +5.5 cp. A more cautious queen in
the paired test is not yet a better all-purpose player.

The rule comparator vetoes the measured loss when another guard-allowed
move exists. It is **not** the earlier hang guard that lost 78 Elo.
The rule's strong static result is partly built into the flagged sample.
Among just 14 playable historical offers within 50 cp of best both after
the move and if accepted, the rule produced four ≥100 cp errors versus
zero for original and edited. This small subset is not enough to establish
sacrifice safety. No full-game strength claim follows from these tests.

### Checking all changed choices at ten times the search budget

We re-evaluated the root and both chosen moves at **400,000 nodes** on
all 47 flagged positions and all 16 ordinary positions where the single
edit changed a move. On the flagged set 18 severe errors were corrected
and 3 introduced. On ordinary positions there were **2 corrections and
1 new severe error**. The deeper search therefore still supports the
narrow result, not a deployment decision. No deep search was needed for
an unchanged choice to know its paired gain was zero.

We also [checked the four-head edit](repair_joint_review.json) at the
same higher budget. In the 95 changed historical decisions it corrected
44 severe errors and caused one. In the 48 changed ordinary decisions it
corrected six and caused three. Counting a one-pawn change in move value
rather than crossings of a threshold, **eight ordinary choices improved
and eight worsened**. The historical result is interesting but the
ordinary result does not justify release.

The 400k result is a **difference** in severe counts, not a new absolute
error rate: unchanged decisions were not rescored at depth. All reported
search results are evaluations, not the eventual outcomes of the games.

Examples from [the full legal replay](repair_review.json), not the
forced choices above. Scores are from the moving side; finite search,
not perfect play.

* **Flag 358:** Black chose 20…Qxc3+? and White could simply take the
  queen with Kxc3 (−693 cp for Black). The edit chose …Ba4 (+478).
* **Flag 289:** White's original 11.Bd2 scored +124 cp. The edit
  switched to 11.Be3? and Black had …Bxe3 (−534 cp for White).
* **Ordinary 262:** White chose 31.Rd1? Rxd1+ (−530 cp). The edit
  chose 31.Re1 (+434). One such reversal can dominate a small sample's
  average; the two controls matter more than this anecdote.

## Decision

The combined intervention taught us more than increasing the strength of
one head. We now have reproducible ways to impair **and** improve a
narrow tactical behavior by editing internal weights. We have not shown
an Elo gain. The best next test is whether one can distinguish an
uncompensated loss from a justified offer, **holding the attacked square
and piece fixed**. Use new full-game positions, different destination
files and replayable games before even considering promotion.

One H100 was rented for this experiment and verified absent afterward.
The elapsed-time estimate through the absence check was **$1.32**, not
an invoice. Including earlier Qwen work, the conservative reserved
amount was $16.53 against the approved $100 cap. No further rental is
scheduled.

## Evidence and replication

* [Primary protocol](QWEN_REPAIR_PLAN.md), input hashes (not bundled),
  [intervention results](repair_results.json), [full legal replay](repair_transfer.json)
  and [deeper review](repair_review.json).
* [Follow-up protocol](QWEN_REPAIR_SELECTIVITY.md), balanced queen pack (not bundled),
  head swaps (not bundled), [referee check](repair_confirm.json),
  combined edit (not bundled) and [higher-budget check](repair_joint_review.json).
* Private trace inventory (not bundled), [parent receipt](qwen_edit_parent.json),
  budget (not bundled). The archive is content-addressed. It
  contains exact histories, token inputs, activation **contrasts**, per-token
  log probabilities and referee lines, not the underlying model weights.

The GPU used the same checked base shards and 253 merged LoRA projections
as the [prior reconstruction](QWEN_EDIT_VERDICT.md). The first discovery
attempt failed its identical-prefix check before selecting a head:
physically separate masked BF16 branches could round differently. We
replaced them with a single shared prefix and one branch per rank. The
instrumented no-intervention hidden states were checked exactly against
the pinned forward on the same mask. The full legal tests use the
original tree layout and uninstrumented forward for all playing arms,
with the same batch shape. The hosted check measures **reconstruction**
agreement, not edited model quality.

For a CPU-only replay, restore the original `qwen_edit_archive` if missing.
Run from the workspace root with the pinned default and existing private
storage access. The restore commands only fetch absent files. Re-analysis
checks source, input and selection hashes and refuses to overwrite a
different result. No new paid inference or training is needed.

```sh
export PYTHONPATH=chess-trainer OPENBLAS_NUM_THREADS=2
python -m chess_trainer.repair_evidence pull
python -m chess_trainer.repair_analysis
python -m chess_trainer.repair_selectivity
python -m chess_trainer.repair_transfer
python -m chess_trainer.repair_transfer joint
python -m pytest -q chess-trainer/tests/test_repair.py
```

For a new GPU replication, use a clean directory with the pinned
Qwen artifacts and the archived input JSON files. Copy the two input
manifests and `gpu_box/{qwen_edit_model,qwen_edit_trace,beyond_base,repair_model,repair_run,repair_selectivity}.py`.
Run `python3 repair_run.py discovery` once, then separately `fixed`,
`causal`, `base` with that selection. Run `python3 repair_selectivity.py`
with the SHA-256 of `repair_queens.json` as its argument. The new
outputs are a separate replication, not replacements for the original
receipts. All head numbers are zero based. The two GPU and CPU modules
named `repair_selectivity` serve different roles: intervention vs analysis.
