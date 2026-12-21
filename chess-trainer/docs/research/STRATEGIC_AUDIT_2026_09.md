# Chess-engine strategic audit

**Date:** 2026-09-05  
**Scope:** research and archived-evidence analysis only. No new model inference,
training, GPU rental, deployment, or serving-policy change was performed.

## Executive decision

> **2026-09-07 update:** The priority order below is historical, not the current
> project mandate. Improving the general-purpose Qwen engine is primary;
> chess-native architectures are fallback/reference only. The correction-selector
> diagnostic has since returned [NO-GO](CROSS_MODEL_CORRECTION_VERDICT.md), and the
> supported newer-Qwen interface [stopped after its smoke](QWEN38_NATIVE_DIAGNOSTIC.md).
> Neither is an outstanding experiment to repeat. Consult the
> [remaining-Qwen evidence audit](QWEN_REMAINING_AUDIT.md) for current coverage,
> offline findings, and spending recommendations. This update does not modify
> any active native-reference ladder or production policy.

**Do not buy another continuation of the current training recipe. Do not infer
that the project's experiments establish a universal ceiling for LLM chess.**

The evidence establishes a plateau for several specific combinations of
checkpoint, data, objective, compute, and decoding. It does not isolate a single
fundamental cause. The remaining shipped problem is move quality, including
conversion, rather than legality.

Recommended order:

1. **For the goal of a stronger learned chess engine:** benchmark a released
   chess-native action-value model locally under our evaluation conditions,
   starting with a small compatibility smoke. This tests a materially different
   route before we fund training. It changes the scientific claim from a
   general-purpose LLM learning chess to a chess-specialized transformer.
2. **For progress within the existing LLM project:** test whether the full-weight
   model's different errors can be recognized and safely used to correct the
   incumbent. First establish complementarity on representative paired positions;
   only then consider a learned selector.
3. **Before ruling out the newer Qwen:** perform a bounded supported-interface
   diagnostic. The earlier raw-prompt failure does not answer that question.

These are information-gathering experiments, not promises of 2000 Elo. No new
paid work is authorized by this document. Freeze a measured all-in cost cap and
obtain approval before model calls, endpoint reactivation, or rented compute.
The cancelled affordable full-weight follow-up remains cancelled.

## 1. What actually works, and what plateaued

The reported incumbent is `commscale5_sft-3e25da17`, a Qwen3-8B rank-128
adapter lineage with a grounded reasoning blend. Its documented ladder estimate
is **1523 (1470–1576)**. This is an internal instrument, not an interchangeable
human or Lichess rating.

The current serving policy scores legal moves and selects an argmax, with
opening variation and finishing/draw guards. Stockfish supplies offline labels
and evaluation; it is not the live selector.

The credible successful interventions include the grounded-CoT blend,
always-score extraction, and mate/draw protection. Several other interventions
have failed in executed trials:

| Intervention | Supported conclusion | Unsupported extension |
|---|---|---|
| Larger continuations of the current recipe | Recent candidates lost to the incumbent; more of this recipe is a poor next bet | All larger datasets or training objectives must fail |
| Generic anti-blunder/on-policy position reweighting | Tested diets did not reliably reduce blunders or improve shipped strength | Every way of learning defended transitions is impossible |
| Several RL objectives | Tested rewards/updates failed to improve the served policy reliably | RL cannot learn chess under any representation, scale, or objective |
| Older same-base LoRA ensembles | Their disagreement did not become reliable playing gains | Every independently trained model has the same errors |
| Policy-based two-ply search | Static gates did not translate into Elo at its extra cost | Search with a genuinely learned value evaluator has been tested |
| Full-weight product bet | Evaluated checkpoint failed broad play decisively | Full parameters are inherently worse than LoRA |

The last distinction matters: the full-weight model started from fresh Qwen3-8B
and had different training exposure/composition from the accumulated incumbent.
This was a legitimate product bet, **not a matched experiment isolating adapter
rank versus full-parameter optimization**.

Primary project references: [current position](../11-where-we-are.md),
[scale result](SCALE5X_VERDICT.md), [fresh continuation](FRESHCONT_VERDICT.md),
[ensemble result](ENSEMBLE_VERDICT.md),
[two-ply result](SEARCH_TWO_PLY_VERDICT.md).

## 2. Full-weight result: real failure, narrower explanation

The authoritative source is the
[corrected full-weight verdict](FULLWEIGHT2M_VERDICT.md), not the superseded
legacy-policy Gate 2 report or the initial budget no-go.

| Item | Recorded result |
|---|---|
| Prepared corpus | 2M rows: 1.84M terse + 160k structured |
| Total tokenizer tokens in prepared corpus | 245,074,862; no truncation |
| Evaluated eligible checkpoint | Step 8,750 / 15,625; 1.12M rows consumed |
| Recorded spend | $1,271.28 against the subsequently approved $2,000 cap |
| Conversion challenge | Passed |
| Corrected shipped-policy 150-game match score | Candidate **0.3067**, incumbent **0.7200** |
| Completion | Both **100%** |
| Elo / promotion | Neither performed |

### The stopping signal was loss, not measured playing decline

The controller reads aggregate training-loss EMA when a newly relayed checkpoint
arrives, and stops after three successive observations above 1.20 times its best
EMA. That branch does not measure game strength.

Therefore:

- The final broad-play failure is strong evidence against shipping that
  checkpoint.
- We do **not** have a measured trajectory showing that play peaked and then
  deteriorated at the stopping point.
- Existing campaign metadata does not contain composition-specific loss or a
  sequence of earlier policy probes. Those cannot be reconstructed from aggregate
  token counts.
- A sudden terse/structured boundary is not an evidenced explanation: the
  builder interleaves structured examples throughout the corpus.
- This uncertainty is not an authorization to complete the remaining rows or
  restart the campaign.

Sources: operations record (not bundled),
`chess_trainer/fullweight2m_run.py` (loss-EMA stopping branch),
`gpu_box/train_fp.py` (aggregate loss logging).

### Conversion improvements are real on a deliberately selected challenge

The challenge selected positions where the incumbent had a substantial advantage
and then made a large error. It is a useful regression instrument, **not a random
sample of winning positions**. Holdout exclusions prevent leakage; they do not
remove this selection bias.

Archived paired records give the following absolute results:

| Metric, 98 positions | Incumbent | Full-weight | Difference |
|---|---:|---:|---:|
| Holds the advantage | 12/98 (12.2%) | 38/98 (38.8%) | +26.5 percentage points |
| Avoids a severe blunder | 1/98 (1.0%) | 42/98 (42.9%) | +41.8 percentage points |
| Selects Stockfish's best move | 0/98 | 11/98 (11.2%) | +11.2 percentage points |

New archived-only paired analysis:

- Full-weight chooses a move with lower measured CP loss on **52** positions,
  equal loss on **31**, and higher loss on **15**.
- It rescues **27** positions on the held-advantage criterion and harms **1**;
  both hold the advantage on 11 and neither does on 59.
- It rescues **41** severe-blunder failures, with no reverse failures on that
  criterion; the incumbent had only one success available to lose.

These are potential leads, not proof of a specialist. Selecting incumbent
failures makes another policy look better even when it is worse in general.
A random-legal *diagnostic control*, or an older alternative policy, is useful
for measuring how much of the gain is merely escaping the incumbent's selected
mistake. Neither is a proposed serving fallback.

Evidence availability is better than aggregate headlines, but incomplete:

- Paired chosen moves, CP losses, and scalar ranks are retained.
- FENs and full histories are available by joining IDs to the frozen
  conversion pack (not bundled).
- Full legal-action score vectors are **not** retained in those paired records.
- Game archives provide trajectories, not counterfactual model scores at every
  shared position.
- The full-weight endpoint was deleted. New paired scoring requires explicitly
  budgeted reactivation; it is not a free replay.

Analysis input: `artifacts/runs/live_conversion_gate.json`; SHA256
`984c316a3e5dc7b1298ea0b7ad758d4a1d898f857fe58663ef9ccec04015509a`.
Matched baseline/target identities are the incumbent above and
`fullweight2m_sft-fa3a02b5`. The analysis joins all 98 records by `id`.

## 3. Two earlier negative results need more precise language

### Defended conversion

The [defended SFT trial](DEFENDED_CONVERSION_SFT_VERDICT.md) tested 12,800 rows per
arm, replacing 256 treatment rows derived from 96 source seeds. It failed its
preregistered gate. There is no evidence supporting an automatic larger-dose retry.

However, it did not test all trajectory learning. Its defense-tree nodes were
independent next-move examples with distinct contexts. Those examples still
train shared representations of the position and history. Simply concatenating
the same examples does not create new long-horizon credit assignment.

A genuinely new hypothesis would need to change something consequential:
coverage of defended transitions, action-value/outcome targets, treatment of
teacher uncertainty, or demonstrably useful representation. “Try more” is not
such a hypothesis.

### Qwen 3.8-27B

The [exact-model audit](QWEN38_BASE_AUDIT.md) correctly reports failure under the
project's raw interfaces:

- Upstream model was **post-trained**, not a raw pretrained base.
- No chat template was applied.
- Every terse response was the fused `"\n\n"` token and hit the newline stop.
- CoT had a 1,024-token budget and often stopped before committing to a move.
- Legal-set teacher-forced scoring was only a two-position capability smoke.

This closes that raw interface as a useful starting point. It does not establish
weak supported-template chess performance, weak constrained move ranking, or poor
fine-tunability. A corrected inference diagnostic can answer the first two; it
cannot establish the third without training.

## 4. What the external evidence does—and does not—buy us

### ChessLLM: evidence for large-scale domain SFT, not a cheap recipe

[ChessLLM](https://arxiv.org/html/2501.17186v2) uses OpenLLaMA-3B and reports over
20B training tokens of FEN/best-move supervision. Its 1788 estimate uses restricted
Stockfish opponents and permits ten samples. The reported skill-2 match was
30 wins, 69 losses, and one draw.

The paper is not a full-game SAN policy experiment. Its reported late-game
benefit does not override this project's executed endgame-composition results.
No release link for the complete training corpus/checkpoint or reproducible
training-cost account was identified in the paper.

### Searchless chess: the strongest immediately testable alternative

DeepMind's [paper](https://arxiv.org/html/2402.04494v2) and
[official repository](https://github.com/google-deepmind/searchless_chess)
provide 9M, 136M, and 270M checkpoints, code, and data.

The strongest formulation predicts **binned Stockfish action-values**, scores
every legal action, and chooses the highest expected value. This is neither an
8B language-model adapter nor simply a W/D/L head. Its compact FEN/action
representation, objective, and data scale all differ.

The underlying corpus has about 530M positions and 15.3B action-values; the main
270M run used 10M optimizer steps at batch 4096. Reproducing that training is not
a modest pilot. Published tournament and Lichess ratings are explicitly different
instruments and cannot be pasted onto our ladder.

**Opportunity:** evaluate released weights first. A reference-model success
would establish that a different learned representation/objective can work under
our conditions. It would not demonstrate that we trained it or that its entire
training recipe is affordable.

### Chessformer: promising architecture, with substantial compute

[Chessformer](https://arxiv.org/html/2605.19091v1) uses square-token structure and
a source–destination policy head. Its human-move prediction results and its
strong-play results are different experiments.

The 191M Leela-CF strength model uses policy/value learning from Leela self-play;
the reported full-engine gain uses MCTS and a 2,000-game paired evaluation.
The 79M Maia model took approximately eight A100s for a week. Released Maia
checkpoints are available in the [repository](https://github.com/CSSLab/maia3);
that repository did not establish availability of the 191M strength checkpoint
or its complete training pipeline at review time.

This motivates task-specific representation, not a claim that a tiny model will
cheaply reach 2000.

### Strong legality does not imply strong strategy

The [OOD chess-transformer study](https://arxiv.org/html/2510.20783v1) trained a
270M behavioral-cloning model on 525,388,668 filtered positions, using four H100s.
It demonstrated impressive rule generalization but reported only 1550 in its
uncontrolled standard bullet Lichess sample and limited strategic adaptation.

This is particularly relevant here: smaller architecture and more board examples
are not independently sufficient. Objective, data, and evaluation still matter.

## 5. Ranked experiments and stop rules

### A. Benchmark a released chess-native reference before training one

**Question:** does a different learned action representation/value objective
already produce stronger play under our rules and instrument?

1. Pin released weights, license, tokenizer, and upstream inference code.
2. Start with the 9M compatibility smoke. Match source action indexing,
   perspective, legal masking, and expected-value decoding exactly.
3. Measure throughput and forecast the cost of static and game evaluation.
   A small-model smoke failure is not a strength verdict on the 270M model.
4. If feasible within an approved cap, evaluate the stronger reference using
   our position packs and paired, common-opening games.
5. Keep its scoreboard separate from the trained general-purpose LLM.

**Stop:** incompatible/unreproducible inference, unacceptable serving cost, or
no meaningful broad-game gain. Do not respond to an unfavorable result by
automatically training a new chess network.

**Upside:** strongest evidence-backed route to a more capable learned engine.
**Cost uncertainty:** weights can be reused; compute still must be measured.
**Claim boundary:** not a breakthrough in our Qwen fine-tuning, and not a model
trained by this project.

### B. Test recoverable complementarity, then a deployable selector

**Question:** can the full-weight model correct the incumbent *where we can
recognize that correction without Stockfish at runtime*?

1. Freeze a game-disjoint discovery and confirmation pack. Include representative
   positions from both policies' games and a separately reported challenge slice.
   Do not construct the entire test from known incumbent errors.
2. Start at roughly 500–1,000 positions, not another training corpus. Preserve
   whole histories and source-game clustering.
3. Score both models on exactly the same states with identical guards. Retain
   full legal-action vectors, not just the selected move.
4. Measure lower/equal/higher regret, phase dependence, tail harm, and the
   oracle's possible gain. Include a control for selection-on-failure.
5. Only if there is useful headroom, fit a small selector on discovery games
   using deployable features: board properties and calibrated model-score
   features. A selector never gets held-out Stockfish labels at inference.
6. Evaluate the frozen selector on untouched confirmation games and then paired
   game play, including latency and the cost of scoring both models.

**Stop:** a wide oracle gap alone is insufficient. Stop if the held-out selector
cannot beat the incumbent, if rescued positions are offset by severe harm, or
if the gain disappears outside the failure challenge. Do not train a large
router merely to chase an in-sample oracle.

**Upside:** harvest complementary skill from already-trained weights.
**Main risk:** the apparent specialization is mostly selection bias.
**Cost uncertainty:** full-weight endpoint reactivation is required; obtain a
cap before any new scoring. This is not the old same-LoRA ensemble replay.

### C. Correct the newer model's interface before deciding on its capability

**Question:** was the raw-format failure hiding a useful existing chess policy?

1. Use the exact pinned Qwen checkpoint and its documented tokenizer/template.
2. Verify stopping and token budgets on a few inspected completions before
   running a pack. A newline-only response is a formatting outcome.
3. Keep raw generation, supported-template generation, and legal-set scoring
   as separate labeled conditions. Never report constrained success as
   unassisted legality.
4. On roughly 100–300 fixed positions spanning both colors and phases, measure
   move quality, tokens, latency, and committed-move rate. Use a few complete
   games only if the position screen and costs are promising.

**Stop:** template-correct behavior that remains weak or too expensive. Better
format compliance by itself does not justify SFT, RL, or a larger run.

**Upside:** a small diagnostic can overturn an unjustified broad no-go.
**Limit:** this still does not answer whether fine-tuning will succeed.

## 6. Useful secondary hypotheses—not additional campaigns

### Symmetry as an extraction diagnostic

Color swap plus rank reflection can test orientation dependence. Plain file
reflection/rotation is not a general castling-preserving chess symmetry.

Transform colors, turn, squares, castling, en passant, clocks, and the full
history; prove move-set bijection and legal replay. A reflected standard game's
root is a **Black-to-move root**, so replaying transformed moves from the ordinary
White-to-move start is wrong. That unusual history is also a distribution shift,
which limits interpretation of a negative result.

Rule invariance does not guarantee equal finite-search Stockfish scores:
move ordering, transposition state, and search approximations can differ.
Use rule tests for transform validity and treat engine scores as measurements.
Only test averaged/mapped score policies after correctness is established.
Extra inference is not free; require paired game gains before serving it.

### Data-label and source-window audit

The public pipeline chooses the deepest evaluation's first PV. It does not
establish consensus or retain all teacher uncertainty. However:

- Deepest-versus-majority disagreement is **not** a label-error rate; deeper
  search can correct several shallow analyses.
- Low-margin alternative moves may be equally good.
- Production uses disjoint source intervals, not repeated training on the same
  initial prefix. Within-window selection is ordered rather than demonstrated
  random sampling.
- The incumbent lineage uses Lichess evaluations and Syzygy; the full-weight
  corpus used Lichess plus structured examples, without a Syzygy slice.

A bounded multi-window audit should measure distribution shifts and adjudicated
post-move loss before recommending consensus filtering or relabeling. There is
no evidence yet that label noise is the main ceiling.

### Full-game SAN/PGN supervision

A dense next-move policy over complete games is not established by the previous
raw-literature or state-tracking trials. It remains a legitimate research
question. It is still behavioral cloning unless its supervision/objective changes.

Do not sell sequence packing as a new reasoning algorithm. Human PGNs also
contain suboptimal moves, and longer histories increase cost. Any future pilot
needs a matched board-conditioned control, equivalent good-move supervision,
game-disjoint testing, and a reason to expect more than format/state improvement.

## 7. Minimal evaluation discipline

This does not require another large evaluation-infrastructure project:

- Reuse the existing ladder/bench and freeze policy settings.
- Pair openings and colors; compare candidate and incumbent in the same window.
- Deduplicate exact games and account for repeated opponents/source games.
- Use a representative/prospective position set alongside the failure challenge.
- Report effect sizes and uncertainty, not just PASS/CLOSE.
- A 20–50-game screen can reject a disastrous candidate; it cannot reliably
  settle modest gains. Existing power analysis estimates about 386 games/arm
  for a 0.10 score difference under its assumptions; pairing and clustering
  change that requirement.
- Avoid repeated peeking with an ordinary fixed-sample confidence threshold.
  Freeze the decision schedule or use an appropriate sequential method.
- Promote only after broad strength and latency are acceptable. Static regret,
  conversion, best-move rank, loss, and Elo measure different things.

See [bench versus Elo](BENCH_VS_ELO.md) and
[conversion challenge design](LIVE_CONVERSION_GATE.md).

## Bottom line

The best next investment is **a discriminating benchmark, not another training
campaign**. Test the released chess-native route if engine strength is the goal.
Test balanced cross-model correction and the supported Qwen interface if keeping
the general-purpose-LLM claim is essential.

The project's past negative results are valuable, but their scope must remain
the recipe and measurement actually tested. Neither a selected-pack victory nor
a failed pilot proves a universal claim about chess learning.