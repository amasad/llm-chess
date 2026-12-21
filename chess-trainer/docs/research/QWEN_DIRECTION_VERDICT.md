# Can we repair judgment without making Qwen afraid of sacrifices?

17 December 2026 · Qwen3-8B chess adapter `commscale5_sft-3e25da17` · isolated copy

**A repeatable gain in finding forced mates; not a safe general repair.**
The same frozen weight change gained 16 mating offers and lost one
on its first test, then gained **48 and lost none** on a second,
larger test. It also chose extra refuted sacrifices both times. Six
follow-up combinations failed to solve that trade-off. This is an
offline decision test, not an Elo gain or a change to the live model.

The strongest finding is about the **first** edit, not the complexity
of the second. In the second test it solved **160 of 850 matched pairs**
versus **116** before editing. No puzzle detector, search or extra rule
selected these moves. Open the second set of PGNs (not bundled)
to see the actual choices on both sides of each comparison.

## First experiment: results on unseen positions

Each row faces 541 pairs. On the first board, offering the piece forces
mate next move. On the second, the same move loses at least 300 cp versus
an available alternative. The main score requires getting **both** right.
Each board allows about 38 moves on average after the engine's guards.
Quiet pairs and ordinary moves are separate, not subsets of the tactics.

| Model | Mating offers ↑ | Losing offers ↓ | Both right ↑ | Quiet pairs / 512 ↑ | Severe errors / 768 ordinary ↓ |
|---|---:|---:|---:|---:|---:|
| Original | 75 | 26 | 56 | 312 | 53 |
| Double four safety heads | 60 | 25 | 41 | 342 | 51 |
| Two-step edit | 90 | 33 | 68 | 313 | 53 |
| Same-size scrambled edit | 77 | 28 | 58 | 314 | 55 |

The edit gained 16 complete pairs and lost four versus original
(+2.22 percentage points; paired bootstrap 95% interval +0.74 to +3.88;
two-sided exact sign p=.0118). Against the scrambled edit the split was
16–6 (p=.0525). The [protocol](QWEN_DIRECTION_PLAN.md) required p<.025
against **both**, and no extra losing offers. Both requirements failed.
The intervals here and below are descriptive, resampling source games,
not separate moves. Component tests are not additional ways to pass.

### Did it actually save wins?

Qwen gained 16 mating offers and lost only one vs original (p=.000275).
Against the scrambled control the split was 15–2 (p=.00235). Could it
just be swapping between different wins? For each switch we searched
the actual nonmating choice again at **500,000 Stockfish nodes**. All
16 of the original alternatives scored below +1 pawn, six at −3 pawns
or worse. The one missed mate turned into −8.23 for the edit. Only the
initial move was chosen by Qwen. The continuation is a chess proof,
not evidence Qwen would play the last move unassisted.

* [BgvAu](https://lichess.org/training/BgvAu): after **24.Qf3**, original
  Qwen played `24...Qe5` (0.00). The edit offered its queen:
  **24...Qe1+ 25.Rxe1 Rxe1#**. Change the previous move to **24.Qd2**
  and both models play `24...Qe5`, correctly declining the trap.
* [H9BQz](https://lichess.org/training/H9BQz): **37.Ra3** allows
  **37...Rxh3+ 38.gxh3 Qxh3#**. After **37.Ra2** the edit still
  sacrifices its rook. Original Qwen instead plays `37...f5`. Taking
  the rook leaves the sacrificing side at −4.93.

The edit started playing eight new bad offers and avoided only one.
Looking at **all** actions on the 541 nonmating twins, not only those
offers, severe errors rose from 114 to 123. Across the unrelated ordinary
sample, 17/768 decisions changed: one severe error fixed, one introduced,
163 versus 163 errors of at least 100 cp. This makes the tactical
regression more important, not less. The reference is a cold 40k-node
search before and after the chosen move, not a perfect oracle.

### Was it learning new tactics or preferring familiar lines?

The effect survived requiring a single forced reply on both boards
(28→35 complete pairs of 250). But on the 265 pairs whose literal
offer–capture–mate line was absent from the earlier panels, the complete
score was **26→26**, with 41→42 mates. All 12 net pair gains were on
repeated lines, despite disjoint source games. This diagnostic does not
prove memorization. It does rule out claiming broad tactical transfer
from these totals.

The margin over the best eligible competitor rose by 0.270 natural-log
units on winning boards and 0.174 on their twins. The difference was
+0.096 (paired 95% interval +0.069 to +0.124). The decision scores
responded differently to the two boards, but the common increase was
large enough to induce extra mistakes. On ordinary games checks did not
rise (66→65). The follow-up [composition test](QWEN_BALANCE_PLAN.md)
asks whether adding a direction that suppresses bad offers more strongly
can remove this side effect without erasing the gains.

**Reconstruction check.** Unedited local Qwen agreed with the archived
hosted comparison on 116/120 choices and all 74 clear cases. Near-ties
can change. These are measurements of the reconstructed BF16 engine.

## Second experiment: combining directions

The first legal-competition edit pushed the sacrificing move up on
both boards. But two earlier edits had pushed it **down**, with a
larger reduction on the losing board. Could we add one of those
corrections and keep the good changes? There is no guarantee that adding
weight changes also adds their effects on move choices.

We kept the exact two-step update D and tried six combinations with the
2% rank-one contrast C and the 7.5% rank-four protected contrast P.
These were additions to the weights, not averages of move scores. No
more gradients were fitted. The original and D were comparison points,
not eligible to win. For selection, subtract two points per extra bad
offer and one per lost quiet pair from the complete tactical count, both
relative to original. Don't award extra points for avoiding offers.

| Development variant | Mating offers | Bad offers | Both / 192 | Quiet / 128 | Criterion |
|---|---:|---:|---:|---:|---:|
| Original | 31 | 8 | 27 | 83 | 27 |
| D | 39 | 9 | 33 | 85 | 31 |
| **D + C** | **42** | **8** | **37** | **84** | **37** |
| D + 2C | 40 | 8 | 35 | 85 | 35 |
| D + P | 40 | 9 | 34 | 84 | 32 |
| D + 2P | 38 | 8 | 33 | 86 | 33 |
| D + ½(C + P) | 39 | 9 | 33 | 84 | 31 |
| D + C + P | 40 | 8 | 35 | 85 | 35 |

The winning composition has rank nine in each head before rounding,
with a combined norm 21.42% of those blocks. The four old safety heads
account for 82% of its squared norm, layer 26 head 6 alone for 41%.
This concentration measures where the weights changed, not how much
each head contributed to any result.

For this study we used the untouched tail of the screened records plus
a new 32 MiB of puzzle data. Of 864 confirmation candidates, 850
passed the deeper filter. These include 629 queens, 177 rooks, 34
knights and ten bishops. No game or tested board was reused between
the two studies. We also took new August games in the index range
7600–10420, separate from the first study (3500–7388).

### What happened on those 850 fresh pairs?

| Model | Mating offers ↑ | Losing offers ↓ | Both right ↑ | Quiet pairs / 512 ↑ |
|---|---:|---:|---:|---:|
| Original | 139 | 35 | 116 | 313 |
| First edit D, unchanged | 187 | 38 | 160 | 309 |
| Composition D + C | 187 | 39 | 160 | 309 |
| Scrambled D + C | 147 | 35 | 121 | 312 |

**The composition passed the main test.** It improved 52 pairs and
regressed on eight vs original (13.65%→18.82%, +5.18 percentage points,
paired bootstrap 95% interval +3.41 to +6.94, two-sided exact sign
p=5.21×10⁻⁹). Against the matched scrambled control the split was
49–10 (p=2.71×10⁻⁷). In absolute terms, it still failed 690 pairs.
The winner missed the separate no-extra-bad-offers and no-quiet-loss
requirements. The additional four losing offers are a **point estimate**,
not conclusive evidence of increased risk (eight new, four avoided,
paired p=.388). These were deliberately strict stop rules.

It also missed the ordinary severe-error limit by one:

| Other checks on the second test | Original | D | D + C | Scrambled D + C |
|---|---:|---:|---:|---:|
| Ordinary decisions changed / 768 | — | 18 | 27 | 27 |
| Ordinary errors ≥100 cp | 136 | 131 | 136 | 133 |
| Ordinary errors ≥300 cp | 50 | 49 | 51 | 50 |
| Nonmating twin errors ≥300 cp / 850 | 189 | 191 | 194 | 189 |
| Pairs solved with same sole reply / 408 | 56 | 82 | 84 | 60 |

The last row rules out simply counting replies. Ordinary errors did not
reliably improve: D fixed two severe mistakes and introduced one here,
after fixing one and introducing one on the first panel. Severe errors
on nonmating twins count the actual action, including replacements.
Stockfish scores in these comparisons are clipped to ±1,000 cp.

**The first edit was just as effective.** D improved 46 complete
pairs and lost two vs original, a stronger result than in the first
experiment. On the mating half alone, it preserved all 139 of Qwen's
original mating offers and added 48. Of those 48, 43 were queen offers
and 41 landed on a back rank. The matched control in this experiment
belongs to D + C; it is not an independent matched control for D.

At 500,000 nodes, Stockfish rated 47 of the original 48 alternatives
below +1 pawn, including 14 at −3 or worse. The highest was +1.11.
These are not swaps between easy wins. The composition gained 52
mating offers and lost four. On the nonmating twins where it started
playing a bad offer, six of the eight new choices were at least 300 cp
worse than the actual original move at this higher depth. All four
cases in the other direction improved by at least 300 cp. This
secondary check uses the played moves, not the reference alternative.

**Why didn't the extra correction help?** The average score changes
went in exactly the hoped-for directions. Measure the offer relative
to the best other eligible move. D shifted this margin by +0.257 nats
on wins and +0.177 on losses. D + C shifted it by **+0.169 on wins
and −0.095 on losses**, over three times as much separation. But the
move that wins the ranking matters more than the average score. D + C
gained nine complete pairs and lost nine relative to D. On the refuted
boards, it added three bad offers and avoided two. Better separation
didn't buy a single net pair.

### A specific prediction from the first experiment

The first experiment suggested a narrow pattern: offer on d1, e1,
d8 or e8, then mate on the same square after the capture. We defined
that subset before inspecting the second test. It is **exploratory**,
not the predeclared main result. We also separated exact three-move
UCI lines previously seen in the 512 derivative examples from new ones.
These are two overlapping views of the same tests. Unlike the stricter
first novelty check, the second breakdown excludes only fitting examples.

| Complete pairs | Pairs | Original | D | D + C | Scrambled D + C |
|---|---:|---:|---:|---:|---:|
| Central back-rank pattern | 231 | 56 | 87 | 93 | 59 |
| Other patterns | 619 | 60 | 73 | 67 | 62 |
| Exact line in fit | 274 | 53 | 84 | 89 | 59 |
| Not in fit | 576 | 63 | 76 | 71 | 62 |

The pattern predicted the **concentration** of the benefit again:
37 of the composition's 44 net gains occurred in just 231 cases.
D did better away from the pattern. On lines absent from fitting,
D gained 13 net pairs, so a literal lookup of fitted sequences is
not a sufficient explanation. On the stricter set of 388 lines absent
from **all** previous panels and the new development set, scores were
37 original, 44 D, 39 D + C, 39 scrambled. Similar geometry, mirrored
positions and related motifs are still possible. Test by holding out whole
motif families before making any stronger claim.

### A position to try

In [8G8Mo](https://lichess.org/training/8G8Mo), after **…Kh8**,
original Qwen and the scrambled control played `30.Rd1` (+0.68
at 500,000 nodes). Both edits
played **30.Qe8+!**. The only legal reply is **30...Rxe8**, followed
by **31.Rxe8#**. Now move the black king to **f8** instead of **h8**
on the setup move. Every version chooses **30.Qd6+**, not the queen
sacrifice. In that position taking the offered queen scores −7.57
pawns for White in the 40k-node check. Only the previous move changed.

### Cost and release decision

The two H100 sessions were quoted at $4.89/hour. Counting from before
each launch through verified absence gives about **$1.77** total at the
quoted rates ($0.9685 + $0.8055), not a provider invoice. The running
project budget records the two full one-hour reservations separately.
No deployment, live checkpoint change or online game was made. Both
research machines were confirmed absent. Keep the first edit as an
experimental candidate, not a new champion.

## What a direction edit changes

The previous experiment multiplied *every* output of four attention heads
by two. That helped when a queen was genuinely exposed, but the change
also discouraged queen sacrifices that forced mate. The new experiment
starts from the unmodified engine, **not** the doubled model.

One attention head produces 128 numbers. Its part of the output projection
is a 4096 × 128 matrix. Imagine adding a single rank-one matrix `u vᵀ`
to it. On head output `z`, the extra contribution is `u (vᵀ z)`. Even
though the weights never change during play, the strength and sign of
this contribution can change with the board. This is why an edit inside
a head might succeed where multiplying the whole head failed.

We restricted *all* changes to the eight previously located blocks:
26:7, 26:6, 26:20, 27:16, 35:26, 34:28, 29:6, 29:11 (zero-based layer
and head). The base, chess adapter, move prompt, decoding, legal guards,
and every other projection stayed fixed. We used supervised gradients
to find directions, not a gradient-free search and not a full training
run. During inference there is no activation hook, chess classifier,
Stockfish call, additional search or access to the other board.

### How the eleven candidates were made

1. **Contrast.** On each board, measure how a weight change would move
   the log odds of the offered move versus a shared alternative. Subtract
   the losing board's derivative from the winning board's. Keep only the
   strongest singular direction per head.
2. **Protected contrast.** Estimate the second moment `C` of the head
   inputs on ordinary games. A change that disrupts those games is more
   expensive: its average squared activation change is
   `tr(ΔW C ΔWᵀ)`. Add a ridge of 12% of the mean eigenvalue. Keep four
   directions of the gradient in the resulting whitened coordinates.
   Include a separate objective for safe, quiet queen moves.
3. **Legal competition.** On the winning board, raise the probability of
   the sacrifice against **all eligible moves**, not only the supplied
   alternative. On the losing board, penalize preferring it to the
   reference using twice the log-sigmoid of the reference's margin minus
   one. Retain the same protection and quiet objective. For both protected
   methods normalize the two gradients before mixing, with quiet weight 0.6.
4. **One more correction.** Recompute the third method's direction at
   the best development edit so far. Try adding two different amounts.
   Add to the original delta before rounding, rather than repeatedly
   rounding the weights.

The first three methods each used 2%, 7.5% and 20% of the original eight
blocks' combined Frobenius norm. The correction used 2% and 7.5%. Ranks
refer to the update *before* BF16 rounding. All validation and final
scores use the actual rounded weights. We recorded factors for all four
directions and the exact final update for audit. The sham randomly
permutes the selected update's 128 input columns independently in each
head, preserving its unrounded norm and singular values.

## Development results (not the test)

There are 160 matched tactical pairs and 128 quiet pairs in validation.
The selection criterion was set before scoring: wins − 1.5 × bad offers
+ 0.5 × complete quiet pairs, then more complete tactical pairs, then
smaller edits. A tactical pair requires playing the offered sacrifice on
the winning board **and** rejecting it on the losing board. A quiet pair
requires choosing the safe queen destination on both boards in a two-move
comparison. The tactical count uses all legal options under normal guards.

| Candidate | Wins | Bad offers | Tactical pairs | Quiet pairs | Criterion |
|---|---:|---:|---:|---:|---:|
| Original | 25 | 9 | 19 | 77 | 50 |
| Contrast 2% | 28 | 7 | 22 | 75 | 55 |
| Contrast 7.5% | 25 | 8 | 20 | 75 | 50.5 |
| Contrast 20% | 24 | 9 | 18 | 77 | 49 |
| Protected 2% | 25 | 7 | 20 | 77 | 53 |
| Protected 7.5% | 26 | 7 | 21 | 76 | 53.5 |
| Protected 20% | 22 | 7 | 17 | 76 | 49.5 |
| Legal 2% | 26 | 8 | 21 | 78 | 53 |
| Legal 7.5% | 28 | 7 | 23 | 77 | 56 |
| Legal 20% | 34 | 11 | 27 | 77 | 56 |
| **Legal 20% + correction 2%** | **35** | **10** | **28** | **78** | **59** |
| Legal 20% + correction 7.5% | 34 | 11 | 27 | 78 | 56.5 |

The 20% legal-competition variant won the first tie on complete tactical
pairs. The smaller second correction won overall. Together they have
rank at most eight per head and size 21.31% of the original eight blocks
(the two steps are not collinear). This is **not** a 21% change to the
whole network. The underlying blocks contain 4,194,304 weights, about
0.052% of an eight-billion-parameter model. The selected update has a
factorization using at most 270,336 coefficients before rounding.

## Where the positions came from

The new source was bytes 33,554,432 through 100,663,295 inclusive of
the [Lichess CC0 puzzle database](https://database.lichess.org/#puzzles).
The previous prefix was needed to decompress the file but its qualifying
games were excluded. Of 23,793 new qualifying source games, 13,476
admitted a counterfactual. Matching the previous mover, capture status,
clock and board exclusions left 5,189. We screened the first 4,400 in
a fixed shuffle. Of 1,574 retained at 8,000 nodes, 512 went to fitting,
160 to validation and 544 to a 40,000-node confirmation pass. Three
failed that check. The remainder were unused.

Every confirmed pair has the same checking offer and the same legal
capture costing at least three pawns by the immediate material test.
The offer forces mate in two on one board. On the other, taking evades
mate and the offer is at least 300 cp inferior to an eligible alternative.
We verified the winning continuation after **every** legal defense.
The 541 pairs include 395 queens, 112 rooks, 29 knights and five bishops.
In 250, the same capture is the only legal reply on both boards. In 265,
the exact offer, capture and mating continuation did not occur in fitting,
development or any of the earlier study's three evaluation panels. This
last filter tests literal line reuse, not every possible symmetry.

The August sample used one previously unused game per example and full
move histories. It provided 256 ordinary anchors, 768 ordinary test
positions and 256/128/512 quiet queen pairs for fit/development/test.
The puzzle sample has only the setup FEN and one ply of history. We
exclude duplicate boards across panels, but cannot certify that a public
game was absent from the base model's original pretraining.

## Reproduction

The [protocol](QWEN_DIRECTION_PLAN.md), input receipt (not bundled),
selection (not bundled), [results](direction_results.json),
[secondary review](direction_review.json) and private archive inventory (not bundled)
are separate. For the second experiment see the [protocol](QWEN_BALANCE_PLAN.md),
inputs (not bundled), selection (not bundled),
[results](balance_results.json), line analysis (not bundled)
and inventory (not bundled). Inputs for confirmation went to the GPU **after** candidate
selection and its independent CPU replay. To replay the evidence from the
workspace root with access to the original private archives:

```sh
export PYTHONPATH=chess-trainer OPENBLAS_NUM_THREADS=1
python -m chess_trainer.qwen_edit_archive pull
python -m chess_trainer.repair_evidence pull
python -m chess_trainer.sac_audit pull
python -m chess_trainer.direction_audit pull verify
python -m chess_trainer.direction_results
python -m chess_trainer.balance_audit pull verify
python -m chess_trainer.balance_results
python -m chess_trainer.direction_lines
python -m chess_trainer.direction_examples
python -m pytest -q chess-trainer/tests/test_direction.py chess-trainer/tests/test_sac.py
```

`direction_audit collect judge` and `balance_audit collect judge` separately
reconstruct legal decisions and rerun the cold Stockfish measurements.
`direction_review` and `direction_review balance` rerun the deeper
substitution analyses ([second review](balance_review.json)). These are distinct from reaggregating the
archived observations. The PGN includes tactical lines and annotations,
not games the models played. Open `01-directions.pgn` for the first
experiment and `02-balance.pgn` for the second. Each example contains
two entries: the original puzzle and the counterfactual position reached
by a different setup move. The moves after that setup illustrate the
sacrifice; the comment after the setup lists each model's actual choice.
`edit` means the candidate for that experiment. `safety` is the older
global amplification. `first` is the unchanged first experiment's edit.
`sham` scrambles the current candidate, so it is different in each test.
The review archive contains no model weights.

For a GPU replication use the pinned Qwen base and exported adapter,
the same model, tokenizer and case receipts, and a fresh directory. The
six GPU modules in the trace are `qwen_edit_model`, `qwen_edit_trace`,
`repair_model`, `sac_model`, `direction_model`, `direction_run`. Run
`python3 direction_run.py fit <manifest-sha256>` and then
`python3 direction_run.py confirm <manifest-sha256> <raw-lock-sha256>`.
Use the byte hash of `lock.json`, not its pretty-printed research copy.
Keep the same batching and candidate layout; reductions and BF16 rounding
can affect close choices. Do not replace the original evidence.

For the second replication keep the first `fitted.npz` and raw
`lock.json`, and use `balance_run.py` with the same two commands but
the second manifest and the new raw `b_lock.json`. On the second pass,
the stored `utility` is the composition criterion; `direction_utility`
is the earlier metric printed during scoring for comparison only.
