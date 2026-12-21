# Did editing Qwen's weights teach it tactics beyond mating sacrifices?

17 December 2026 · Offline Qwen3-8B chess model · No production change

**The earlier improvement on mating sacrifices did not translate into a
demonstrable gain in games.** The same frozen edit scored 50.8% against
original Qwen and solved one additional puzzle out of 768 across three
new tactical families. A new, targeted edit gained nine more puzzles,
but a slight preference for checking moves came close to matching it.
Keep the current live model.

## The match

Each challenger played original Qwen twice from each of 32 openings,
once as White and once as Black. The primary comparison is the frozen
edit D. Its control M had the same size and singular values before
rounding but scrambled directions. Neither player saw puzzle labels
or engine evaluations.

| Challenger vs original | Wins | Draws | Losses | Unfinished | Score | Opening-level 95% interval |
|---|---:|---:|---:|---:|---:|---:|
| Frozen edit D | 29 | 5 | 28 | 2 | 32.5/64 (50.8%) | 43.8–57.8% |
| Scrambled edit M | 26 | 9 | 27 | 2 | 31.5/64 (49.2%) | 40.6–57.8% |

D scored **one point more** than M. The paired 95% interval on the
difference runs from −7.0 to +10.9 percentage points. Even D's lead
over 50% is smaller than the uncertainty from its two capped games
alone: treating both as losses or both as wins gives 49.2% to 52.3%.
Neither predeclared lower bound cleared zero. The experiment cannot
distinguish modest benefits from modest harm; it does not assign Elo.

There were 110 checkmates, nine draws by insufficient material, five
current-position threefold draws and four caps. All games (not bundled)
include both sides' moves from the start. Games 1–4 are opening 1,
games 5–8 opening 2, etc.; within each group D takes White then Black,
followed by M as White then Black. Rounds 1–128 are in PGN header order.

### One real finish to replay

Open rounds **45–48**. All four games reached the same position after
`20...Rf4`. The frozen edit as White played **21.Qh7+ Kf8 22.Qh8#**.
Original Qwen and the scrambled model as White both chose **21.Rg3**
instead. The first move is the interesting decision: the existing mate
guard already constrains the last move. The alternative was still strong
(+4.58 from a fresh search), so this shows a quicker finish, not proof of
an extra win. The reverse-color game hit the cap.

On five of the 32 openings, the two D games followed identical move
histories all the way through. Across the 32 pairs D won five pairs, lost
four and split the rest. At the **first** different choice on each common
history, we compared both moves with a fresh 250,000-node Stockfish
search. D improved by at least one pawn seven times and worsened by at
least one pawn three times. But M also improved seven times and worsened
twice. This extra diagnostic does not establish a specific playing benefit.

## Three new families of tactics

The previous two-step weight edit helped Qwen choose sacrifices that
force mate, particularly on the central back rank. This experiment
tested it **unchanged** on positions without a mate label. It also
tested whether the same editing method could teach it the new tactics.
The model got no hint about which theme it faced. Each test position
had about 32 eligible moves on average.

| First move correct | Original | D | M | E | X |
|---|---:|---:|---:|---:|---:|
| Forks / 256 | 82 | 83 | 83 | 87 | 82 |
| Discovered attacks / 256 | 62 | 62 | 62 | 67 | 65 |
| Overloaded defenders / 256 | 74 | 74 | 75 | 74 | 74 |
| **Total / 768** | **218** | **219** | **220** | **228** | **221** |
| Correct move within top three | 450 | 454 | 451 | 469 | 453 |
| Played ≥300 cp below reference | 541 | 540 | 539 | 530 | 538 |

* **D** is the simpler two-step sacrifice edit, not the later composition.
  **M** scrambles the input columns of D independently within each head.
* **E** adds a new direction fitted to different puzzles. **X** keeps D
  intact but scrambles just this new increment. These two variants were
  never substituted into the preselected match.

The frozen edit D made 27 different choices from the original model but
corrected just five mistakes and introduced four new misses. It finished
one behind its scrambled control. **The previous gain didn't transfer.**

The new edit E added 12 correct moves and lost three versus D (two-sided
paired exact p=.0352). Against X it gained ten and lost three (p=.0923).
Neither comparison passed the predeclared p<.025 threshold. The counts
are compatible with a small benefit, not evidence of a general repair.
Top-three counts are diagnostic: second place does not change a move.
The last row compares separate cold Stockfish 17 searches of 40,000
nodes after the actual and reference choices, from the mover's perspective,
clipped to ±1,000 cp. This is an intentionally difficult puzzle set, not an
estimate of how often the engine blunders in ordinary games.

### What did the extension pick up?

A post-hoc split suggests a simpler explanation than learning three tactics.
Giving check featured in 294/384 fitting moves and 599/768 test solutions.

| Reference first move | Examples | Original hits | D hits | E hits |
|---|---:|---:|---:|---:|
| Gives check | 599 | 152 | 155 | 165 |
| Does not give check | 169 | 66 | 64 | 63 |

E played 245 checks, D played 233. To test how much extra skill this
requires, keep D's scores and add a constant **0.06372 natural-log units**
to every eligible checking move. Set the constant halfway between the
12th and 13th smallest margins to a checking alternative. This matches
E's check rate without using any answer labels. It's an explanatory
control on this sample, not a proposed policy.

That simple change reached **225/768** versus 228 for E. Six of E's 12
new hits were identical to the simple control's. Comparing E directly
against the control produced six gains and three losses (p=.508).
On two previously studied ordinary sets the bonus switched just eight
of 1,536 moves, including one large gain and one large loss. We cannot
conclude that E is only a check preference, but the evidence doesn't
require an explanation involving deeper tactical understanding.

Open puzzles.pgn (not bundled) to inspect the positions. In
[03ysq](https://lichess.org/training/03ysq), after **24.g4**, original
Qwen and D play `24...c6`. E finds **24...Nd4+**. After `25.Kd3`, the
knight takes the rook on f5. Each PGN lists actual model choices after
the setup move. The continuation is the public puzzle solution, not
model-generated play. We include the first gain and first loss when
available for each family and comparison, not a sample of typical play.

## How the new test works

We screened the same frozen 128 MiB prefix of the
[Lichess CC0 puzzle database](https://database.lichess.org/#puzzles).
The source is the same, **not the positions**. We excluded previous
sacrifice-puzzle source games, prior test boards, duplicate solutions
and mate tags. These are operational classes, not a claim that human
annotators would always agree on the theme. The detector checks the
legal line rather than trusting a tag that might refer to a later move:

1. **Overload:** a non-king defender covers two occupied targets. It
   recaptures on the first, leaves the second undefended by that piece,
   and the opponent captures the second with a previously attacking piece.
2. **Discovery:** a move opens a previously blocked line from a stationary
   bishop, rook or queen. That slider subsequently makes the capture.
3. **Fork:** a piece attacks at least two opposing non-pawns, potentially
   including the king, and takes one of them after the reply.

This priority assigns one class even if multiple motifs apply. We took
780 candidates per family; 775, 768 and 756 qualified for fork, discovery
and overload respectively. The solution had to remain guard-eligible,
with an alternative available, and be Stockfish's best move at 20,000 nodes
with two principal variations, at least +100 cp and 100 cp ahead of the
runner-up. Neither variation could score as mate. These are finite searches.
The resulting 384 fitting examples and 768 held-out examples have distinct
source game IDs, position fingerprints and literal three-ply sequences.
They do not rule out reflected patterns or exposure during base pretraining.
Puzzles supply just a FEN and one setup ply; matches have full history.

We computed one supervised gradient at D, maximizing each reference
move's log probability among eligible legal alternatives. We retained
only eight 4096 × 128 attention-output blocks from the prior experiment,
weighted directions by their ordinary-play activation covariance,
kept four directions per head and scaled the increment to 12% of the
combined parent-block norm. The increment was added to D before BF16
rounding. This is a local supervised weight edit, not a gradient-free
method or a change to the prompt. The single step and radius were set
before scoring; no test-set candidate search took place.

## Game protocol and reproduction

We used 32 distinct histories from the August game sample (accepted
game indices 10500–10552), truncated after six moves each. The opening
had to be nonterminal, not in check, and within 70 cp of equal in a
cold 20,000-node Stockfish check. After the fixed opening no Stockfish
call contributes to either player's decisions. Each player ranks every
legal completion, including the newline, using the same finishing guards
and the actual move history. The opening variability window has ended.
On the archived hosted parity set, the unedited reconstruction agreed on
116/120 choices and all 74 clear choices. Near-ties and batch effects
can still change moves; these are results for the local reconstruction.
The score receipts reproduced all 11,308 model decisions. All 128 PGNs
replayed to the recorded final boards. We verified that the GPU was
released. At $4.89/hour, the 736-second interval between reservation and
verified absence was approximately $1.00, not a final provider invoice.

Each opening hosts D against original Qwen and M against original Qwen
with both color assignments. The analysis resamples whole openings,
keeping all four games together (20,000 bootstrap samples, percentile
95% intervals). Threefold and 50-move draws are claimed when present
on the board. Each arm receives half a point for a game capped after 160
additional plies. Capped games are not declared draws in the PGN.

See the [frozen plan](QWEN_TRANSFER_PLAN.md), inputs (not bundled),
[tactic results](transfer_tactics.json), [checking split](transfer_review.json),
[simple control](transfer_checks.json), [game results](transfer_games.json),
[first disagreements](transfer_divergence.json) and
private evidence inventory (not bundled). The small shareable
bundle includes the reports and PGNs, not weights, private score vectors
or credentials.

With the original registry selection, pinned tokenizer and private
archives, the CPU replay from the workspace root is:

```sh
export PYTHONPATH=chess-trainer OPENBLAS_NUM_THREADS=1
python -m chess_trainer.qwen_edit_archive pull
python -m chess_trainer.repair_evidence pull
python -m chess_trainer.sac_audit pull
python -m chess_trainer.direction_audit pull verify
python -m chess_trainer.balance_audit pull verify
python -m chess_trainer.transfer_archive pull
python -m chess_trainer.transfer_tactics
python -m chess_trainer.transfer_review
python -m chess_trainer.transfer_checks
python -m chess_trainer.transfer_games
python -m chess_trainer.transfer_divergence
python -m chess_trainer.transfer_archive bundle
python -m pytest -q chess-trainer/tests/test_transfer.py
```

This checks the archived readings, not bit-identical remeasurement on
different hardware. Every match ply binds model identity and the token
lists to a score receipt. Replaying them rebuilds eligible moves and
checks the argmax; separate replay verifies legal histories, the final
FEN, the termination code and color accounting. To replicate on another
GPU, use the pinned Qwen base and adapter from the earlier directional
study, the seven sources listed in the manifest, fixed `fitted.npz`,
`lock.json`, parity and puzzle inputs. `transfer_run.py tactics` takes
the SHA-256 of `transfer_inputs.json`; `transfer_run.py games` with that
same hash serves the score protocol for `transfer_driver -- <command>`.
Use a new output directory for new measurements.
