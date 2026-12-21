# Two-ply self-search — verdict

Task #439. Pre-registration:
[SEARCH_TWO_PLY_DESIGN.md](SEARCH_TWO_PLY_DESIGN.md) (written before any
measurement). Raw numbers: `search_probe_results.json`, `search_ab_results.json`.

Checkpoint under test: `commscale5_sft-3e25da17` — the pinned serving default.

---

## Verdict: **MATCH** — the lane closes

Two-ply self-search rated **1379** against the one-ply policy's **1406** on the
same checkpoint and the same rungs: **−27 Elo**, well inside noise
(pooled score 0.275 vs 0.300 over 160 games each, z = −0.57, p = 0.57), for
**5.9× the scoring calls, 6.6× the tokens and 3.1× the wall clock per move**.

Per the pre-registered rule this is MATCH, and MATCH here means something
specific and worth stating plainly:

> **The model's own positional judgement is real but too flat to search over.**
> It ranks the opponent's replies genuinely well — better than it ranks its own
> moves — and searching over exactly that signal still buys nothing in games.

So the failure is *not* the one the design doc was most worried about. Stage 0
did not fail; it passed every gate with room to spare. The opponent model is
real, the threat term correlates with true regret, and the offline simulation
cut centipawn regret by 23.6 cp. **None of it survived contact with games.**

That is the useful result. "We could not build an opponent model" would have
been a dead end; "we built a measurably good opponent model and one ply of
search over it is worth zero Elo" is a statement about *what this size of model
knows*, and it is exactly the question the bigger-base capacity pilot exists to
answer. See [what to re-measure on a bigger base](#what-this-tells-the-capacity-pilot).

The flag ships **off**, as pre-committed, and nothing is promoted.

---

## Stage 0 — can the model rank the opponent's replies?

200 held-out positions from the frozen pack `r1z2_evalpack_v1` (stratified:
defensive / endgame / midgame / tactics / on-policy holdout), 948 expanded
candidates, every reply position Stockfish-labelled at depth 12 — the same
construction as the pack's own root labels, so root and reply statistics are
the same quantity.

| | model | chance | ratio |
|---|---|---|---|
| **own moves** best-move rate | 38.0% | 8.6% | **4.4×** |
| **opponent replies** best-move rate | 41.6% | 9.6% | **4.3×** |
| **own moves** mean regret | 81.1 cp | 273.2 cp | 0.297 |
| **opponent replies** mean regret | 77.1 cp | 295.3 cp | 0.261 |

### Gates

| gate | floor (pre-registered) | measured | |
|---|---|---|---|
| 1a reply best-rate | ≥ 2× chance (19.2%) | **41.6%** | PASS |
| 1b reply regret ratio | ≤ 0.60 | **0.261** | PASS |
| 2 reply ÷ root regret ratio | ≤ 1.5 (reported only) | **0.88** | PASS |
| 3 threat-variant Kendall τ | ≥ 0.10, bootstrap CI > 0 | all 5 variants | PASS |

**Gate 1 passes with room to spare, and Gate 2 passes in the interesting
direction**: the model rates the *opponent's* replies slightly **better** than
its own moves (regret ratio 0.261 vs 0.297). That is not an accident of
sampling — it is what you would expect from a model trained on both colours
that has no special access to "its own" side. The opponent model the search
depends on is real.

### Threat variants (Kendall τ vs true candidate regret, 189 positions)

| variant | mean τ | 95% CI |
|---|---|---|
| `margin_top2_check_exempt` | +0.180 | [+0.116, +0.241] |
| `margin_topj` | +0.171 | [+0.103, +0.234] |
| `margin_top2` | +0.160 | [+0.096, +0.224] |
| `neg_entropy` | +0.151 | [+0.086, +0.211] |
| `peak` | +0.146 | [+0.083, +0.210] |

Every pre-listed variant clears the floor, including the check-exempt control —
so the signal is **not** an artifact of checking moves forcing sharp reply
distributions, which was the most obvious failure mode of the whole idea.

### Offline policy simulation

96 of 100 (variant, λ, K) configurations reduce mean centipawn regret against
the one-ply argmax on the same held-out positions. Selected config — the
grid's best, and one of the 15 whose paired-bootstrap CI excludes zero:

**`margin_topj`, λ = 1.0, K = 4** — and these are the knobs the ladder arm
played, so the config that was selected is the config that was rated.

One caveat on that selection: the pack is bare FENs, so the probe chose
(variant, λ, K) under history-less prompts, while the ladder played with the
real `Moves so far: …` history. The selection was made in a slightly different
prompt regime than the arm that was rated. Given how flat the grid is —
96 of 100 configs improve and only 15 have a CI strictly below zero — it is
unlikely a different pick was hiding a winner, but the probe cannot rule it
out on this pack.

| | one-ply | search | |
|---|---|---|---|
| mean regret | 81.1 cp | **57.6 cp** | −23.6 cp, 95% CI [−48.5, −0.3] |
| blunder rate (≥100 cp) | 17.0% | **12.0%** | |
| moves changed | — | 32.5% | |

Read the CI honestly: the offline improvement is real but its lower edge is
close to zero on 200 positions. That is the whole reason the lane does not stop
here — held-out positions are not games.

#### The shape of that offline win (why it did not transfer)

Restricting to the 65 of 191 positions where search actually overrides the
one-ply pick:

| | value |
|---|---|
| mean regret change | **−72.5 cp** |
| median regret change | **−7.0 cp** |
| made the move better | 38 |
| made the move **worse** | 26 |
| tied | 1 |

The mean is carried by a small number of large rescues; the typical override is
worth a handful of centipawns, and **40% of overrides are actively harmful**.

This is the whole result in one table. `−72.5 cp mean` is what the gate saw.
`−7.0 cp median, 38 better / 26 worse` is what the games got: a per-decision
coin flip with a fat good tail. Over ~55 moves a game the coin flips average
out and the fat tail is too rare to pay for itself, which is precisely a
**−27 Elo, p = 0.57** outcome.

The transferable lesson is about the *statistic*, not about search: **a mean
centipawn-regret improvement on a static pack is not evidence that a policy
change will win games.** Report the median and the better/worse split of the
changed decisions before believing a mean, because a change that is 32% frequent
and a coin flip per instance can post an excellent mean and be worth nothing.

This diagnosis is now automatic (task #449): `chess_trainer/decision_split.py`
computes the median + better/worse/tied split and flags a near-even split with
a sign-test warning, and every paired mean-regret reporting path carries it --
the probe's policy simulation (`changed_decisions` per config), the frozen-pack
ordered gate, the CoT continuation guard, the endgame-sweep paired-regret
table, and the frontier-generator probe. The 38/26 split above is exactly the
shape the warning fires on (z = 1.5 < 2).

#### What search actually does to the move mix

| | one-ply | search |
|---|---|---|
| plays a capture | 19.9% | **14.1%** |
| plays a check | 17.8% | 15.2% |

Search plays about 30% fewer captures. The threat term is the cause: a capture
usually forces a recapture, a forced recapture is a very sharp reply
distribution, and the threat term cannot tell "the opponent has a strong reply"
from "the opponent has an *obvious* reply". Captures carry +0.61 nats more
threat than non-captures, and recapturable captures +1.15 nats more than quiet
moves. The pre-listed `margin_top2_check_exempt` variant anticipated this
confound for checks; **the larger source turned out to be captures, and nothing
in the pre-registered family controls for it.**

On the pack this capture-aversion looks *correct* — the model's candidate
captures really are worse on average (true regret 216.6 cp vs 142.3 cp), and
the 14 overrides that abandoned a capture improved regret by 142.9 cp on
average. That is precisely why the offline probe passed every gate.

It is stated here as **the behavioural change search makes, not as the cause of
the MATCH**: a −27 Elo result with p = 0.57 has no effect to attribute. What
can be said is that the single largest thing two-ply search does to this engine
is decline about 30% of its captures, that the pack scores this as an
improvement, and that games score it as nothing.

---

## Stage 1 — what got built

* `chess_trainer/search.py` — the value rule, the threat variants, the budgeted
  root expansion, and the fallback. Depends only on `chess` + stdlib.
* `chess_trainer/move_cost.py` — the cost meter (calls / tokens / seconds per
  move, and how many moves actually got two plies).
* `chess_trainer/evaluate.py` — `score_legal_moves` extracted as the single
  provider-dispatched scoring primitive; `constrained_terse_argmax` scores,
  applies the guards, then ranks the kept set with search when the flag is on.
* `chess_trainer/search_probe.py` — Stage 0.
* `chess_trainer/search_ab.py` — the ladder A/B driver.

Serving flags are in the design doc's section 4. Default is **off**, and stays
off in this task regardless of the result.

### Guard ordering

`finishing_guard_keep` runs first; search ranks *within* the kept set. Mate-in-
one still short-circuits before any expansion. Covered by tests: a mate
available at the root is played with the flag on and costs exactly one scoring
pass, and a guard-rejected drawing move is never resurrected by search.

### Fallback

Any exception, budget overrun, or single-candidate position degrades to the
plain one-ply argmax for that move, with the reason recorded. The A/B reports
what fraction of the search arm's moves actually got two plies — an arm that
fell back most of the time would not have rated the policy we think it rated.

### A first ladder run was thrown away (prompt-history bug)

The first search arm rated **1285 vs 1406**, and it was invalidated before it
was believed. `render_prompt` rebuilds `Moves so far: …` from
`board.move_stack`, and the expansion copied the root board with
`copy(stack=False)`. Every reply in that run was therefore scored under a
`Moves so far: (none)` prompt — a shape the engine never uses in play.

It was caught by the cost meter, not by a test: the search arm reported 5.84×
the scoring calls but only 2.97× the tokens, and per-call tokens do not halve
unless the prompt got shorter.

The Stage-0 probe could not have caught it. The probe runs on bare pack FENs,
which have no move history on *either* side, so root and reply prompts were
consistently history-less there; only a board with real history exposes the
difference. `test_expanded_child_keeps_the_move_history_in_its_prompt` now
plays four moves first for exactly that reason.

Task #450 then audited every other place a board is copied or rebuilt before
a scoring call. One more site had the same shape: the probe's own expansion in
`search_probe.py` used `copy(stack=False)`, so probe reply prompts read
`Moves so far: (none)` instead of carrying the pushed candidate as production
`expand_candidate` does. Harmless to this document's numbers (pack roots have
empty stacks, so the child differed by only the candidate move) but fixed for
future probe runs. Every remaining `copy(stack=False)` feeds Stockfish or
rendering, never a prompt. `tests/test_prompt_history.py` now asserts the
scored prompt carries real history through `score_legal_moves`, the shipped
always-score picker, and the search expansion — always on a board that has
played real moves first, because a bare FEN cannot catch this class of bug.

The invalidated run is kept as
`artifacts/runs/elo_ab_search_prompt_history_bug.bench.jsonl` and
`search_ab_results.prompt-history-bug.json`. The one-ply arm never expands a
candidate, so it was unaffected and was reused for the corrected comparison.

The bug was worth **94 Elo** (1285 → 1379), which is more than three times the
effect the experiment was trying to measure. Had it not been caught, this
document would have reported a confident LOSE for two-ply search on the
strength of a prompt-formatting mistake.

---

## Stage 2 — ladder A/B

Same checkpoint (`commscale5_sft-3e25da17`), same rungs, same calibration,
40 games per rung per arm, 320 games total. The only difference between the
arms is `ENGINE_SEARCH`. Neither arm annotated the registry.

| rung | one-ply | search | delta | z |
|---|---|---|---|---|
| 1320 | 0.5625 | 0.4875 | −0.0750 | −0.74 |
| 1500 | 0.3625 | 0.2875 | −0.0750 | −0.74 |
| 1700 | 0.1250 | 0.1750 | **+0.0500** | +0.70 |
| 1900 | 0.1500 | 0.1500 | 0.0000 | 0.00 |
| **pooled** | **0.3000** | **0.2750** | **−0.0250** | **−0.57** |

**Fitted Elo: 1406 (95% CI 1339–1471) vs 1379 (95% CI 1310–1445).**
Delta −27 Elo; the CIs overlap across almost their whole width, the pooled
score difference is p = 0.57, and the per-rung signs are mixed (two down, one
up, one level). There is no effect here to find with this sample, and the
direction is not even consistent.

Could 40 games per rung be hiding a real gain? The pooled SE is ±0.044 in
score, roughly ±45 Elo, so this design would reliably detect ~±90 Elo and not a
20-Elo edge. That bound is the answer, not a limitation: **a search that needs
1000 games to prove +20 Elo at 6× the token cost is not a lane worth reopening
at this model size.** The result that matters is the ceiling, and the ceiling
is low.

95.7% of the search arm's moves actually ran two plies — this rated the search
policy, not a fallback impersonating it.

### The price

| per engine move | one-ply | search | multiple |
|---|---|---|---|
| scoring calls | 24.3 | 142.3 | **5.9×** |
| tokens | 6,977 | 45,744 | **6.6×** |
| seconds | 1.65 | 5.04 | **3.1×** |

The multiples are close to the structural expectation (one root position plus
K=4 expanded children, each scoring its own ~25-move legal set), so nothing
here is implementation slack that a faster search could reclaim — 6× is what
depth two *costs* with a policy-only leaf.

Two caveats on these exact numbers, neither of which changes the conclusion:
the meters cover different rung subsets (the one-ply arm's covers rung 1900
only and the search arm's covers 1500/1700/1900, because container restarts
reset the meter mid-run and completed rungs are served from cache on resume),
and wall clock is summed per move across concurrently-played boards. Calls and
tokens are the honest axis; both agree at ~6×.

**Read together with the rating: this is 6× the inference for zero Elo.** Even
a MATCH is a decisive practical no.

### Why the flag ships anyway

The task pre-committed to shipping the wrapper behind a flag regardless of
result, and it does: `ENGINE_SEARCH=0` by default, every knob overridable, a
budget guard, and a fallback that can never stall a game. The value of keeping
it is that the *next* base model can be re-measured in one command instead of
being rebuilt from this document.

---

## What this tells the capacity pilot

The clean statement to carry forward:

> At 8B, a Stockfish-validated opponent model plus one ply of lookahead over it
> is worth 0 ± 45 Elo.

Stage 0 isolates *why* this is interesting. The model is not a poor judge of
the opponent — reply best-rate 41.6% against 9.6% chance, and a reply regret
ratio (0.261) slightly **better** than its own-move ratio (0.297). The
ingredients search needs are present and measurable. What is missing is that
the model's preference margin, though correlated with true regret (τ ≈ 0.17),
is not *sharp* enough for a one-ply argmax over it to beat the zero-ply argmax.

So the specific thing to re-measure on a bigger base is **not** "does search
help" but the two Stage-0 numbers that gate it, both obtainable offline for the
price of one probe run and no games:

1. **Threat-variant τ against true regret.** τ ≈ 0.17 at 8B. If a bigger base
   does not move this materially, two-ply self-search will not help it either
   and needs no ladder to confirm that.
2. **The median and better/worse split of the offline overrides**, not the
   mean. At 8B: −7.0 cp median, 38/26. A base whose overrides are 60/10 has a
   value sense worth searching; a base at 38/26 does not, however good its mean
   looks.

Run `chess_trainer.search_probe` against the new checkpoint and read those two
numbers before spending a single game on a ladder.

---

## Three-outcome call

| outcome | pre-registered consequence | status |
|---|---|---|
| BEAT | ship the flag; spec a deeper variant and a search-distillation data lane | not taken |
| **MATCH** | **value sense too flat to search over; standalone result; tells the capacity pilot what to re-measure** | **this is the call** |
| LOSE | close and document | not taken |

Neither the deeper variant nor the search-distillation data lane is specced,
because both were conditional on BEAT. Depth three over a leaf value that is
worth zero at depth two is a more expensive way to buy the same nothing, and
distilling search-chosen moves into training rows only makes sense if those
moves are better — here they are indistinguishable, so the lane would be
training the model on its own noise at 6× the cost to generate it.

---


## Addendum (task #448): the recapture-exempt variant

The one identified, unexplored defect in the value rule was the capture
confound above: a forced recapture is sharp, sharpness reads as danger, and no
pre-registered variant controlled for it. `margin_top2_recapture_exempt` now
does — it measures the top-2 margin over the opponent's replies **excluding
recaptures on the square the candidate just captured on** (a reply landing on
that square necessarily takes the piece that moved there), so the sharpness a
routine exchange forces is discounted while a strong non-recapture reply still
counts. Probe re-run on the same 200 held-out positions of `r1z2_evalpack_v1`,
checkpoint `commscale5_sft-3e25da17`, records now carrying raw reply scores so
any future variant is recomputable offline.

**The exemption removes the bias.** Mean threat gap, captures − non-captures:
`margin_topj` +0.64 nats, `margin_top2` +0.37, recapture-exempt **+0.08**.
Recapturable captures − quiet moves: +1.19 / +0.73 / **+0.26**. In the policy
simulation at the ladder config (λ=1, K=4) the capture rate under search is
18.0% against the one-ply 21.0% — versus 15.5% for `margin_topj`. The
sharpness-equals-danger confusion on captures is essentially gone.

**And removing it buys nothing.** Kendall τ vs true regret: recapture-exempt
**+0.151** [+0.088, +0.213] — *below* plain `margin_top2` (+0.154) and the
existing best `margin_top2_check_exempt` (+0.175). Simulation at λ=1, K=4:
Δ −13.9 cp (CI spans zero), overrides **median +2.0 cp, 26 better / 27
worse** — a pure coin flip, worse than `margin_topj`'s −7.0 cp / 39–27. Its
best grid config (λ=2, K=4) reaches −20.2 cp but stays a 41/36 coin flip with
a −2.0 cp median.

The reading: the recapture sharpness the exemption removes was not pure noise —
on this pack the model's candidate captures really are worse on average, so
capture-aversion was doing (accidental, uncalibrated) work that the exemption
gives back. Fixing the identified bias produces a *cleaner* threat signal and a
*weaker* value rule, which is the strongest evidence yet that the τ ≈ 0.15–0.18
plateau is the model's value sense itself, not a correctable artifact of any
variant.

**Offline gate: NOT cleared** (the pre-registered bar was the override median
and better/worse split moving materially, e.g. toward 60/10 — they moved the
wrong way). **No ladder run.** The flag stays off; nothing is promoted. What
carries forward: any future threat/risk/danger signal built on this model's
policy should use the recapture exemption to avoid the capture bias — but
should not expect debiasing to add strength at 8B.
