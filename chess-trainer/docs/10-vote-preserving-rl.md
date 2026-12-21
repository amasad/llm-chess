# Chapter 10 — The vote-preserving RL campaign: optimizing the policy you ship

> Code: [`chess_trainer/vote_campaign.py`](../chess_trainer/vote_campaign.py) ·
> campaign log: `chess-trainer/VOTE_RL_CAMPAIGN.md`

Chapter 5 ended with a challenge: any RL on the 2M base "has to be judged
by — and must preserve — the sampled vote, or it is a downgrade dressed as
training." This chapter is that experiment, run to its honest conclusion —
**nine** mechanically different attempts. Four failed and the lane was
formally retired; a fifth, correctly-dosed attempt reopened it and put an
RL checkpoint into the live app; a sixth and seventh closed the per-move
lane again, this time for good; an eighth — the only one that changed
the *objective* instead of the mechanism — became the first RL lever ever
to move the strongest base, on **both** axes at once; and a ninth, run
long after the lane's retirement against a finding the audit made
impossible to ignore, failed on its own terms and closed the objective
question too. The failures are
kept in full, because they show how an experiment can *look* like
progress on the metric you watch while quietly destroying the product you
ship — and because the eventual successes only make sense as the last
steps of that elimination.

## The trap: you don't ship greedy

The live app at the time of this campaign did not play the model's single
most-likely move. It played a **best-of-N legal majority vote**: sample N
candidate moves at temperature, keep the legal ones, play the most common.
(The vote has since been retired — see the postscript — but this chapter
speaks from inside its era.) That vote was the whole reason
the engine finishes games — the 2M-position SFT base
(`scale2m_sft-addce69c`) completes **70%** of games with the sampled vote
but only **10%** greedily.

Every earlier RL campaign optimized (and reported) greedy numbers. Chapter
5 showed where that leads: a cp-loss RL run nudged greedy legality up
while GRPO sharpened the distribution onto one argmax move — and the
sampled vote, starved of legal variety, collapsed from 5% completion to
0%. The training loop was maximizing a policy nobody plays, at the direct
expense of the one everybody plays.

So this campaign flipped the question: **can RL raise greedy completion
without giving back sampled completion?** Goal: greedy > 10% while sampled
stays ≥ 70%.

## The recipe: every diversity lever engaged

[`vote_campaign.py`](../chess_trainer/vote_campaign.py) warm-starts from
the strongest SFT base and turns on every distribution-preserving knob
learned from earlier failures, all from step 0:

| lever | setting | why |
|---|---|---|
| entropy bonus | 0.03 | the knob that broke the wing-pawn collapse — pays the policy for keeping probability mass spread |
| exploration temperature | 1.0 | wider rollout sampling, so GRPO groups see genuine variety |
| learning rate | 2e-5 (half the usual) | the base is the asset; nudge, don't bulldoze |
| positions | on-policy, plies 0–60, fresh pool every step | train on the positions the model actually reaches |
| reward | centipawn-loss-vs-best | the discriminative signal — never resulting-position win probability |
| checkpoint prefix | isolated `vote_` | the pinned registry default is never touched |

## The gate: benchmark both policies, every chunk

The campaign's real innovation is procedural, not hyperparameter. Training
runs in **8-step chunks**, and after *every* chunk the harness plays the
full both-policies benchmark — 20 greedy + 20 sampled games vs Stockfish
skill 0 — and appends the pair side by side to a git-tracked campaign log.
If sampled completion falls below a floor (60% — one 20-game noise notch
under the 70% target), the campaign **stops itself** instead of continuing
blind.

That gate is the pattern to steal: *the metric that can veto a run must be
the metric of the policy you ship, and it must be measured often enough to
veto early.*

## What happened, chunk by chunk

From the campaign log (`VOTE_RL_CAMPAIGN.md`):

| chunk | steps total | greedy comp | sampled comp | verdict |
|---|---|---|---|---|
| base | 0 | 10% | **70%** | warm start |
| 1 | 8 | 10% | 60% | continue |
| 2 | 16 | 15% | **55%** | SAMPLED REGRESSION — stop |

Read the two columns against each other. By chunk 2, greedy completion had
*improved* — 10% → 15%, exactly the kind of number that, alone, reads as
"RL is working." Meanwhile the shipped policy had bled 70% → 60% → 55%,
a monotone decline that crossed the floor. The gate fired after 16 steps
and the campaign registered its own verdict: *"negative result, base
stays stronger."* The pinned default was never touched, so players kept
facing the stronger engine throughout.

Also worth noting what the greedy games' *shape* showed: chunk 1 pushed
the greedy median forfeit ply from 31 to 42.5 (dying later), then chunk 2
dropped it to 23 (dying earlier) even as its completion percentage rose.
Small-sample percentages wobble; the trend of the shipped policy did not.

## Attempt 1's takeaway

Three lessons, in increasing order of generality:

1. **Even a maximally gentle RL recipe erodes the vote.** Entropy bonus,
   half learning rate, on-policy fresh positions — every lever from every
   prior post-mortem, engaged simultaneously — and GRPO still traded
   sampled diversity for greedy sharpness. On this base, the trade is not
   a tuning artifact; it appears to be what move-level policy-gradient
   optimization *does* to a distribution whose value lives in its spread.
2. **"Greedy went up" can mean the product got worse.** If the campaign
   had only tracked greedy, chunk 2 (15%, a new high) would have justified
   chunks 3 and 4. The both-policies gate converted 30+ steps of silent
   damage into a 16-step, cleanly-documented negative result.
3. **Evaluate under the shipped policy, and give the evaluation a veto.**
   Cheap, frequent, ship-metric benchmarks with an explicit stop floor are
   worth more than any hyperparameter. The gate is a reusable pattern for
   any future training lane, not a one-off for this campaign.

Where does that leave RL? The move-level reward itself may be the problem:
grading individual moves rewards sharpening, while the product's value —
a diverse vote that finishes games — is a property of the *distribution*.
Making RL additive here likely means rewarding the vote itself, not the
argmax. So that is what attempt 2 tried.

## Attempt 2: reward the vote itself

If grading the argmax is the problem, grade the product: attempt 2 kept
the entire attempt-1 recipe and scored each GRPO candidate 50/50 between
cp-loss-vs-best and an 8-ply continuation played by the *shipped
best-of-8 legal majority vote at T=0.5* — the exact policy the gate
measures. A candidate could only score well if the vote could carry the
game on from it. Fresh `vote2_` prefix, never resuming attempt 1's
degraded frontier.

| chunk | steps total | greedy comp | sampled comp | verdict |
|---|---|---|---|---|
| base | 0 | 10% | **70%** | warm start |
| 1 | 8 | 15% | 65% | continue |
| 2 | 16 | 20% | **55%** | SAMPLED REGRESSION — stop |

Same shape, slightly steeper: greedy set a new high (20%) while the
shipped policy bled 70% → 65% → 55%. Even a reward that *directly pays
for the vote's survival* could not stop GRPO's gradient from sharpening
the distribution the vote lives on. Rollout-based proxies were out of
ideas.

## Attempt 3: the literature's answer — mass-covering rehearsal

A July 2026 literature scan said the standard fix, a reverse-KL anchor to
the initial policy, is the *wrong anchor* — reverse KL is mode-seeking
and happily blesses a sharpened distribution. The supported lever is
**mass-covering rehearsal** (generator-based forward KL): pre-sample
static (prompt, completion) pairs once from the frozen warm-start on
positions it handles well, and blend them into every RL step as a
0.2-weighted NLL term, so the policy keeps paying rent on the base's
whole distribution. Plus **boundary gating**: GRPO groups the policy
already solves in ≥ 90% of rollouts are dropped, keeping gradient on the
frontier. Isolated `vote3_` prefix.

| chunk | steps total | greedy comp | sampled comp | verdict |
|---|---|---|---|---|
| base | 0 | 10% | **70%** | warm start |
| 1 | 8 | 20% | **45%** | SAMPLED REGRESSION — stop |

The best-supported mechanism in the literature produced the *fastest*
erosion of the campaign: 70% → 45% in a single 8-step chunk, alongside
the best greedy number ever (20%) and zero collapsed groups. The anchor
was excellent collapse insurance and no defense at all for the vote.

## Attempt 4: embrace the trade — and lose both

One honest question remained: if the trade is intrinsic, is the *other
side* of it worth taking? Attempt 4 resumed from attempt 3's frontier and
optimized greedy completion as the primary signal, keeping the rehearsal
anchor and boundary gate as kill-switch insurance, with sampled recorded
but not gated.

| chunk | steps total | greedy comp | sampled comp | verdict |
|---|---|---|---|---|
| base | 0 | 20% | 45% | attempt-3 frontier |
| 1 | 8 | **5%** | **35%** | GREEDY REGRESSION — stop |

Eight steps of optimizing greedy directly cost greedy 20% → 5% *and*
sampled 45% → 35%. There was no other side of the trade to take. RL on
this base was now closed from both directions.

## Retiring the lane — almost

Four attempts, four mechanisms — diversity knobs, a vote-aware reward, a
literature-directed mass-covering anchor with boundary gating, and a
greedy-first lane built on that anchor — and every one of them traded one
completion axis away, with the last losing both. The lane was formally
retired: the workflow removed so nobody re-armed it by accident, the
verdict written down as "the greedy/sampled trade is intrinsic to GRPO on
this base."

But one loose thread survived the retirement. Attempt 3's rehearsal
anchor had been mechanically *sound* — blended into every step, zero
collapsed groups — just **under-dosed**: 16 rehearsal pairs at weight 0.2
against ~112 GRPO datums per step. The gradient sharpening the
distribution outweighed the term defending it by an order of magnitude.
The literature's forward-KL rehearsal results all used far heavier mix
ratios. That is not "the fifth lever will be different"; it is the *same*
lever, dosed as prescribed.

## Attempt 5: the heavy blend — dose the anchor properly

Attempt 5 raised the rehearsal mix to **~50/50** (`RL_REHEARSAL_WEIGHT=1.0`,
rehearsal batch ≈ the GRPO datum count): every step, the policy spends
half its gradient on RL and half re-learning the frozen base's own
completions. It also benched every **4** steps instead of 8, so a failure
would cost half as much. Warm start back on the clean scale2m base,
sampled completion as the gating signal, isolated `vote5_` prefix.

| chunk | steps total | greedy comp | sampled comp | verdict |
|---|---|---|---|---|
| base | 0 | 10% | **70%** | warm start |
| 1 | 4 | **20%** | **70%** | **goal met** |
| 2 | 8 | 25% | 55% | SAMPLED REGRESSION — stop |

Four steps in, the campaign's stated goal — greedy above 10% with sampled
held at 70% — was met for the first time: **greedy doubled (10% → 20%)
and the shipped vote gave back nothing**. Then chunk 2 showed the trade
reasserting itself (greedy 25%, sampled bleeding to 55%), the gate fired,
and the run kept chunk 1's checkpoint — exactly what the gate is for. The
window where RL is free is *narrow* — about four steps on this base — but
it is real, and the every-4-step bench cadence is the only reason it was
caught intact instead of overshot.

## The engine you're playing

That chunk-1 checkpoint — the **vote5 heavy blend** — was promoted to the
registry default: the first time in this book an RL checkpoint displaced
an SFT base as the shipped engine. It was exported to full weights and
served on a dedicated GPU (Fireworks) for ~2–5s moves instead of ~15s. A
later solo re-benchmark at 50+50 games confirmed the promotion held:
greedy 22% (gate said 20%), sampled 62% — a mild cost against the base's
70%, not a collapse. (It has since been superseded several times over: the
outcome-reward RL checkpoint on the 30M base took the default for a
stretch, and the shipped engine today is a **pure-SFT checkpoint served
from Tinker** — the Fireworks serving deployments were retired in July
2026, and the app no longer plays the vote at all. See attempt 8 below,
and [Chapter 11](11-where-we-are.md) for how the vote was retired in
favour of constrained scoring.)

So the verdict after five attempts read: **GRPO's sharpening pressure is
real and always wins eventually — but a correctly-dosed mass-covering
anchor buys a short window where RL improves the policy you don't ship
without taxing the one you do.** Take the free steps, gate on the shipped
metric, and stop. Three more attempts then tested how far that verdict
stretched — and the answers rewrote it.

## Attempt 6: the re-anchoring mirage — and the 20-game gate's blind spot

If attempt 5's regression at step 8 was the *anchor going stale* (built
once from the pre-RL policy, dragging the moved policy backward), then
rebuilding the rehearsal corpus from the current checkpoint between
4-step chunks — the ReST / iterative-RLHF pattern — should extend the
window. Attempt 6 chained 4-step chunks with attempt 5's recipe frozen,
re-anchoring between chunks, gated on *both* axes.

| chunk | steps total | greedy comp | sampled comp | verdict |
|---|---|---|---|---|
| base | 0 | 10% | **70%** | warm start |
| 1 | 4 | 10% | 70% | continue |
| 2 | 8 | **30%** | 65% | continue |
| 3 | 12 | 20% | **40%** | GATE FAILED (both axes) — stop |

Chunk 2 looked like the best result of the entire campaign: greedy 30%,
sampled held within one game. Then, before acting on it, the checkpoint
was re-benched **solo at 50+50 games** — and the story collapsed:

| policy | 20-game gate | 50-game wide bench |
|---|---|---|
| greedy completion | 30% | **16%** |
| sampled completion | 65% | **46%** |

The "best greedy ever" was a small-sample peak, and sampled had actually
been traded away just like every other lane — the ±10% noise of a
20-game gate had passed a real regression as "held within one game."
Two durable rules came out of this: **never act on a 20+20 gate — wide-
bench any checkpoint before promoting it, resuming from it, or building
a recipe claim on it**, and treat a gate that says "both axes held" with
*more* suspicion, not less. (The same wide bench applied to vote5's
checkpoint, above, is why the promotion survived this audit.)

## Attempt 7: the verified recipe does not stack — the cp-loss lane closes

Meanwhile the SFT lane had produced a much stronger base: the
**10M-position** run (chapter 5's arc continued), wide-benched at
greedy 30% / sampled 66% on 50+50 games. The one verified RL result was
attempt 5's single 4-step heavy-blend chunk. Does it *stack* — does the
same free chunk work again from a stronger base? Attempt 7 re-ran the
recipe byte-for-byte from the 10M base, one chunk, then stopped, with
the verdict taken from a 50+50 wide bench per the new rule.

| policy | 20-game gate | 50-game wide bench | 10M base (50-game) |
|---|---|---|---|
| greedy completion | 30% | **26%** | 30% |
| sampled completion | 45% | **74%** | 66% |

Note the gate misled in *both* directions at once — the alarming sampled
45% was really a fine 74%, and the "held" greedy was really a wash. The
honest reading: harmless, mildly later forfeits, **zero greedy gain** —
where the identical chunk had moved greedy 10% → 22% on the 2M base.

The interpretation matters more than the number. The heavy-blend window
works by *surfacing* ability the SFT data already encoded but the policy
under-expressed. A stronger, better-trained base has already cashed that
in — so per-move cp-loss RL has nothing cheap left to find (consistent
with the literature: RL cannot exceed what SFT encoded). After seven
attempts, the per-move-quality RL lane was closed for strong bases, this
time with a mechanism, not just a scoreboard.

## Attempt 8: change the objective, not the mechanism — the outcome reward

Every attempt so far had varied the *mechanism* — diversity knobs, a
vote-aware proxy, anchors, dosing, re-anchoring, a stronger base — while
the core objective stayed per-move quality (cp-loss-vs-best). But the
actual wall was never move quality; it was **forfeits**: the model plays
well and then fails to *finish*. Attempt 8 kept attempt 7's rig
byte-for-byte — one 4-step ~50/50 heavy-blend chunk from the 10M base,
rehearsal anchor from the 10M sampler, boundary gating — and swapped in
the one untested lever aimed squarely at the wall: the
**outcome/completion-aware reward**.

The mechanics: for each GRPO candidate move, play the position forward
**8 plies of greedy self-continuation** and score what happens under the
plain rules of chess — reaching a legal game end (even a *loss*) scores
highest, surviving all 8 plies legally scores next, and forfeiting on an
illegal move scores worst, the earlier the worse. That ordering is the
point: **a legal loss beats an early forfeit**, because finishing is the
product's failure mode, not losing. The term is blended **50/50 with
cp-loss** — completion pressure added to move quality, not replacing it —
and it is fully verifiable: no learned judge, just python-chess adjudicating
the continuation.

| policy | 20-game gate | 50-game wide bench | 10M base (50-game) |
|---|---|---|---|
| greedy completion | 40% | **40%** | 30% |
| sampled completion | 65% | **76%** | 66% |
| greedy median forfeit ply | 65 | **61** | 53 |
| sampled median forfeit ply | 66 | **93** | 73 |

**Both axes up, +10 points each, on the wide bench** — greedy 30% → 40%
(reproduced across gate and wide bench, well past one noise notch) and
sampled 66% → 76%, with forfeits arriving markedly later under both
policies. The 20-game gate, true to form, would have auto-labelled this
a negative result off its noisy sampled 65%; the wide bench corrected it.
This is the first RL lever ever to move the 10M base, and the first in
eight attempts to escape the greedy/sampled trade entirely.

## Why did this work when seven attempts failed?

Three reasons, in increasing order of generality:

1. **The reward targets the actual wall.** Per-move cp-loss grades what
   the model already does well; forfeits — the thing that actually caps
   both completion numbers — were invisible to it except by proxy. An
   8-ply greedy self-continuation makes "will you finish from here?" the
   thing being optimized.
2. **It adds information SFT structurally cannot encode.** SFT data is
   (position → best move) pairs; nothing in that format says *where this
   model's own games go wrong*. The outcome reward is computed on the
   model's own trajectories, so it carries exactly the signal attempt 7
   proved was missing — which is why it found a gain where cp-loss RL,
   on the same rig, found a wash.
3. **It escapes the trade instead of fighting it.** Sharpening toward
   moves the model can *sustain* helps the sampled vote too — every legal
   candidate in the vote benefits from a policy that survives longer.
   Seven attempts tried to *contain* the greedy/sampled trade; changing
   the objective dissolved it.

The honest caveats, stated as plainly as the win: this is **one chunk and
one measurement** — a single 4-step run, a single (if wide) 50+50 bench,
no re-run yet. Whether the gain *stacks* (a second outcome-reward chunk),
whether it transfers to future bases, and whether it survives promotion
into the live app are all untested as of this writing. Per this
campaign's own rules: wide-bench-only verdicts, one chunk then stop, and
no recipe claims beyond what was measured. The checkpoint
(`vote8_rl-c2055fdf`) is registered with its wide-bench metrics but not
promoted — the live app at that point still played the vote5 default while
serving and stacking questions got their own experiments.

## Where the lane actually ends

Eight attempts, one elimination: mechanisms one through seven established
that **per-move-quality RL cannot beat a strong SFT base at its own
game** — every containment strategy traded one completion axis for the
other, and on the 10M base there was nothing left to surface at all. The
eighth established the corollary the failures were pointing at all along:
**the objective, not the mechanism, was the problem.** A strong base
still under-expresses full-game *survival*, and a verifiable reward
aimed at exactly that — finish the game, legally, greedily — moved both
axes at once, no anchor gymnastics required.

So the walkthrough's running theme ends this chapter amended twice:
**data buys the shipped policy; per-move RL kept selling it back — and
the first RL that genuinely paid was the one that optimized the thing
the product was actually failing at.** SFT data composition remains the
bulk lever; the outcome-reward chunk is the one RL recipe that has
earned a place beside it.

## Postscript: the vote itself has since retired

An ironic coda for a chapter named after preserving the vote: the vote is
no longer the shipped policy. A later experiment showed the entire
greedy-vs-sampled completion gap this campaign fought over was a
*decoding artifact* — when the greedy move is illegal, constrained
scoring of every legal move recovers the model's own preferred legal
choice, taking greedy completion to 100% with unchanged blunder rates
and zero training. Head-to-head, greedy + rescue beat the vote on match
score (0.31 vs 0.26) at one deterministic sample per move instead of
eight stochastic ones, so the vote was retired — and the shipped policy
has since gone one step further, to **always-score argmax**: constrained
scoring of every legal move on *every* ply, not just when greedy misses.

**What we know now:** the outcome-reward result did not survive the policy
change. Re-evaluated under the always-score policy, the RL child lost to
its own SFT parent — the completion gains attempt 8 bought were gains for
*unconstrained decoding*, an axis the shipped policy no longer exposes —
so the one-chunk outcome finisher was removed from the release process
and the whole RL lane retired for good in July 2026. Checkpoints are now
promoted purely on SFT merit, by always-score bench and Elo. None of that
invalidates this campaign: the vote was the honest shipped policy for its
entire run, the gating discipline it established still governs promotion,
and *unassisted* greedy completion remains a model-strength number only
training can move. [Chapter 11](11-where-we-are.md) tells the story in
full.

## Attempt 9: one more objective — finishing won games

The lane was closed, and then the Lichess audit produced a finding sharp enough
to justify reopening it exactly once. Over 125 public games the engine won only
**56%** of the games it had already taken to +300, took **60%** of its
mate-in-one chances, and blundered *worst when crushing* (14% severe vs 3% in
balanced positions). That is not a move-quality problem — it is a finishing
problem, and nothing in this project had ever trained or measured it.

Why it looked different from the eight attempts above: the completion finisher
died because always-score saturates completion, so its gains had nowhere to
land. Conversion is the opposite — always-score plays the model's own argmax
every ply, so per-move quality *in won positions* is exactly what ships. And the
cp-loss lane was closed under the vote, which needed sampled breadth that GRPO
kept draining; always-score needs no breadth at all.

The reward had to change too, and for a mechanical reason: cp-loss is
`2 * winprob(-cp_loss)`, and the logistic **saturates**. From +2000, giving up
400cp and giving up 1800cp both score near zero — the difference between a slip
and a thrown win is invisible to the very reward we were asking to grade
finishing. So the chunk trained on a corpus of nothing but won positions (2354
of them, real Lichess and self-play, stratified so *crushing* and *mate-in-N* are
not buried) with two extra terms: a penalty for pushing the eval back below
winning, and credit for shortening a forced mate.

This time the reward was **decomposed before training**, because R1-Zero taught
us the expensive way that a term can register ~0% of the variance and only be
caught after a chunk has burned. It passed: the conversion terms carried 15.4%
of within-group reward variance and the drop penalty fired on 8.5% of legal
candidates. One caveat was written down before the run: the new terms never
changed *which* move ranked first in a group — they re-ordered the tail.

One 4-step chunk, then the verdict, measured the way promotion is decided —
always-score, 50 games, live guard configuration, against the SFT parent:

| | parent | conversion-RL child |
|---|---|---|
| wide-bench match / blunders | 0.75 / 15.8% | 0.74 / 16.9% |
| games converted from +300 | **79%** (27/34) | **76%** (28/37) |
| draws thrown from winning | 5 | 9 |
| severe blunders when crushing | 10.7% | **8.4%** |
| severe blunders at +300..+900 | 5.1% | **8.4%** |
| score at the 1500 Elo rung | **0.46** | **0.27** |

The bucket the lane targeted finally moved — severe blunders when crushing fell
2.3 points, the first time anything has touched that number. It just did not
help: the bucket immediately below it got worse by the same amount with twice
the traffic, conversion itself still drifted down, and the one whole-game
measurement against a graded opponent dropped 0.46 → 0.27. That last number is
the only one in the entire comparison that is statistically significant
(p = 0.025, roughly −145 Elo), and it is negative. The parent stays. Full
numbers: [research/CONVERSION_RL_VERDICT.md](research/CONVERSION_RL_VERDICT.md).

The likely mechanism is the caveat: a reward that re-orders the tail of each
group but never its head teaches little that cp-loss was not already teaching.
And training *only* on won positions turns out to be the trap in it — the model
spends every gradient step on about a tenth of the positions it actually faces,
and the Elo rung is where that bill arrives.

There is a cheap lesson to carry forward. Variance share was the right gate to
add after R1-Zero, but it was not sufficient: the decomposition already said the
new terms flipped the top-ranked candidate in **0%** of groups, and an
argmax policy can only be changed by flipping heads. Pre-register flip rate next
to variance share, and this chunk would not have been worth running.

So the count is now three RL objectives — cp-loss, outcome/completion,
conversion — that failed to beat their own SFT parent under the shipped policy.
The finding itself is still real; it just belongs to the other two levers. The
serving-side mate guard already took mate-in-one from 60% to **100%** in both
columns of that table, at zero training cost. Reward shaping on the shipped
policy's own distribution is the part that is spent.

Next: [Chapter 11 — Where we are](11-where-we-are.md).
