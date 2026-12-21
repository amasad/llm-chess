# Chapter 4 — Evaluation and play: did it work?

> Code: [`chess_trainer/evaluate.py`](../chess_trainer/evaluate.py),
> [`chess_trainer/play.py`](../chess_trainer/play.py)

Training is only meaningful if we can measure the result. `evaluate.py` answers
three questions, cheapest first.

## 1. Does it play legal, good moves?

We sample the model's move (greedily) on many positions and report two numbers:

- **Legality rate** — the fraction of moves that are legal. This is the headline
  fix versus chat models; we want it near 100%.
- **Average centipawn loss** — over legal moves, how much worse the model's move is
  than Stockfish's best (both measured from the mover's perspective). Lower is
  better; it tells us about *quality* beyond mere legality.

> **Why this number can lie.** Legality is measured *per move*, but a game is a
> chain of moves and one illegal move ends it. At 90% legal per move, a 40-move
> game survives with probability 0.9^40 ≈ 1.5% — "90% per move" and "≈0% per game"
> describe the *same* model. Note the "(greedily)" above, too: we grade the
> **greedy** move we actually play, not a temperature-sampled one, because a metric
> should measure the policy you ship. [Chapter 7](07-what-went-wrong.md) tells how
> this exact gap fooled us.

### Completion rate: the game-level truth

Because per-move legality compounds, we added a game-level check
(`completion_benchmark.py`): play full games with the greedy policy and report the
fraction that reach a legal conclusion. This is the honest, stable signal we tune
the RL run against — it catches an engine that looks fine per move but falls apart
over a whole game.

This is where the payoff shows up. After the latest RL campaign (30 steps on the
centipawn-loss reward, [Chapter 7](07-what-went-wrong.md)), the greedy completion
rate against Stockfish skill 0 rose from **0% to 12%**, average game length **doubled
from 10 to 21 plies**, and the median move at which a game breaks moved from **ply 10
to ply 22** — the engine now survives into the middlegame instead of collapsing in
the opening.

### Development: is it playing chess, or shoving pawns?

Legality and completion tell you the engine *stays in* the game; neither tells you
whether it plays like it understands chess. `development_benchmark.py` asks the
question a coach asks first: **in the opening, does it bring its pieces out?** It
plays the greedy policy for the first dozen moves and scores them against classic
opening principles — how many knights and bishops leave home, whether it castles,
and the ratio of central (d/e) pawn moves to wing (a/b/g/h) pawn pushes. It rolls
these into a single **development index** (`minors_developed + castled −
0.5 × wing_pawn_moves`) so you can watch one number climb across checkpoints.

This eval exists because of a specific failure ([Chapter 7](07-what-went-wrong.md)):
the engine learned to make legal moves while marching a rook pawn up and down —
technically fine, completely pointless. A structural, deterministic development
score catches that habit *early*: it can move before completion rate does, which
makes it the fastest read on whether a reward change is teaching chess and not just
legality.

One caveat when you use it to compare checkpoints: the *raw* move counts are
confounded by *survival*. A bot that forfeits at move 10 simply makes fewer moves of
every kind — central, wing, developing — than one that lasts to move 22, so a
stronger checkpoint can post a *higher* raw wing-pawn count purely because it stays
in the game longer. (This is exactly what happened in one run: the stronger
checkpoint looked slightly *worse* on the raw index while its completion rate and
forfeit ply clearly improved.)

So the report now leads with two survival-normalised views, and those — not the raw
counts — are what you compare across checkpoints. **Behaviour shape** expresses each
move-shape metric as a *rate per move observed* (`wing_pawn_rate`,
`central_pawn_rate`, `minor_dev_rate`) plus a survival-independent shape index
(`minor_dev_rate − 0.5 × wing_rate`); dividing by moves observed cancels the
truncation bias. The **end-of-window** counts (`minors developed`, `castled`) are
averaged only over the games that actually *reached* the full opening window, so a
game that forfeited early no longer drags them down. The raw counts are still
printed, but clearly flagged as reference-only.

Even so, development shape is an *early* read on behaviour, not a strength ranking.
When you need to say which of two engines is stronger, lean on completion rate and
forfeit ply — which don't have this bias.

## 2. Where is it on the Stockfish ladder?

We play full games against Stockfish at several `Skill Level` rungs (0–5). Because
the ladder is reproducible, "beats skill 3, loses to 5" is a stable strength
statement that doesn't drift with hardware. Colors alternate for fairness, and an
illegal model move ends the game as a loss — a strict but fair measure (a player
who can't produce a legal move has lost).

### Elo, the way the papers report it

> Code: [`chess_trainer/elo_ladder.py`](../chess_trainer/elo_ladder.py)

The skill-level ladder above is reproducible, but it is *our* scale — nobody
outside this project knows what "beats skill 3" means, and every chess-LLM paper
reports **Elo** (ChessLLM: 1788; ChessBench similar). `elo_ladder.py` adds that
literature-comparable number, with three honesty rules baked in:

- **Calibrated opponents.** Stockfish's `Skill Level` knob is not a calibrated
  scale, but its `UCI_LimitStrength` + `UCI_Elo` options are (1320–3190): the
  engine deliberately plays at the requested rating. We play ~50 games at each
  of several levels (1320/1500/1700/1900 by default), colors alternated.
- **Rungs below Stockfish's floor.** The `UCI_Elo` knob stops at 1320, and our
  checkpoints fit *below* that — early ratings were logistic extrapolations,
  flagged as such. The ladder now extends downward with two **measured**
  opponents: blunder-mixture engines that play a uniformly random legal move
  with probability *p* and the Skill-0 / 16-node Stockfish move otherwise
  (pure node starvation doesn't work — even at 2 nodes Stockfish still plays
  ~1310). Each rung's rating comes from a one-off 200-game calibration match
  fitted with the same logistic fit: `sfmix-10` (*p* = 0.10) measured **1087**
  against the known 1320 level, then `sfmix-20` (*p* = 0.20) measured **962**
  against the now-rated `sfmix-10`. The chain is recorded in
  `artifacts/elo_calibration.json`, and the ladder refuses to field an
  uncalibrated rung. A fit that lands between 962 and 1900 is now
  interpolation between opponents we actually fielded, not model
  extrapolation. Re-rating the 30M SFT checkpoints on the extended ladder
  also *validated* the old extrapolations: fits flagged at 1074 and 1039
  re-fit on-ladder at **1100** and **1105** — the logistic model had been
  telling the truth, slightly conservatively.
- **Score the policy we ship.** The games use the app's exact policy —
  today that is **always-score argmax**: on *every* ply the server scores
  each legal move with the model (teacher forcing) and plays the model's
  highest-scored legal move — deterministic, never random, never a
  forfeit — narrowed by the one-ply **finishing guards** (deliver mate,
  dodge mate in one, never draw a won position). (Greedy decoding +
  constrained argmax-legal rescue remains the
  per-move degradation path when scoring fails.) Earlier ladder runs
  scored the previous shipped policies (greedy + rescue, and before that
  a best-of-N legal majority vote with a random-legal fallback); when the
  policy changed, rungs rated under an old policy were **discarded, not
  merged** — the policies are not exchangeable. To stop the harness from hiding model
  regressions, every game records how often the rescue fired, and each
  level reports **honest completions**: games where it never fired. A
  rising Elo with a rising rescue-fire rate means the constrained scorer,
  not unassisted greedy decoding, is earning the credit — legitimate for
  the shipped policy, but worth watching.
- **An honest fit.** One logistic fit across levels (maximum likelihood, with a
  ~95% confidence interval from binomial noise) gives a single rating per
  checkpoint. If the engine scores ~0 even at the lowest rung, the report says
  **"< (weakest rung)"** instead of extrapolating below the ladder; a fit that
  lands below the weakest rung fielded is flagged as extrapolated.

**Why report two numbers?** Raw greedy/sampled completion rate is the *training
progress* signal — it moves when the model itself improves and cannot be helped
by the rescue. Shipped-policy Elo is the *long-run scoreboard* — comparable
to the literature, and under constrained scoring (greedy+rescue then, always-
score argmax now) it always reflects a finished game (the harness makes
forfeits structurally impossible). Reading either alone misleads: completion
alone says nothing a reader can place on a scale; Elo alone can hide a
raw-legality regression behind constrained scoring. So the bench record
always carries both, plus the rescue-fire rate that connects them —
forfeit-free completion and fire rate must always be read together.

One dated caveat on older readings: each rating was measured under the
shipped policy *of its day* (best-of-8 vote, then greedy+rescue, now
always-score argmax). They remain a fair strength record of those weights,
but only same-policy ratings are directly comparable.

The current shipped default — the **commscale5 SFT checkpoint**
(`commscale5_sft-3e25da17`: 2M rows with the ~8% grounded-CoT blend,
rank 128, served from Tinker) — rates at **1523** (95% CI 1470–1576) under
the always-score policy *plus the finishing guards*: *on the ladder*,
comfortably above the 1320 calibration floor, no extrapolation needed. The
same weights rated **1433** (CI 1381–1485) before the guards were added
(`FINISHING_GUARDS_VERDICT.md`) — a serving-side change, not a retrain, which
is exactly why the ladder replays every rung when the policy label changes. The historical lineage reads
lower under its older policies: the outcome-RL engine on the 30M SFT base
fit at **1061** (CI 1004–1116) under greedy+rescue (its retired
vote-policy reading was 1105, CI 1050–1159 — the CIs overlap, so that
policy switch cost little), and the same weights measured from Tinker
hosting under the vote (the vote-preserving v11 checkpoint) fit at
**1139** (CI 1084–1192). Earlier checkpoints read genuinely lower still:
the older 10M outcome-RL merge at **933** (CI 789–1050) and the
10M-position SFT base at **988** (CI 864–1092), both flagged *below the
1320 calibration floor*. The live number is still ~265 points below
ChessLLM's 1788 — a fair statement of how far there is to go — but the
shipped engine now sits on the calibrated ladder proper.

The scoreboard below is generated from the checkpoint registry at build time:
every checkpoint the ladder has rated appears here automatically, so this is
the number to watch climb as training continues. For the *complete* record —
every benchmarked checkpoint, every policy, every wide bench — see the
benchmark table (not bundled), which rebuilds from the same registry.

**Does the cheap bench predict this rating?** Partly, and not in the way you
would hope: match score tracks the ladder almost perfectly, but match score is
itself a game-outcome number, while the move-quality metrics below do not track
it at all. [Bench vs. Elo](research/BENCH_VS_ELO.md) is the regression, the
bench-to-Elo conversion, and the resulting rule for which number gates a
promotion.

<!-- elo:scoreboard -->

## 3. How bad are the mistakes it does make? (blunder rate)

Completion rate tells you the engine finishes games; centipawn loss averages over
every legal move. Neither singles out the *worst* mistakes — the ones a human
notices immediately. **Blunder rate** fills that gap.

`bench_ckpt.py` grades every *played* legal move (fallback-random excluded, so the
harness never inflates the score) against Stockfish's best at search depth 14:

| threshold | label | what it means |
|---|---|---|
| ≥ 100 cp worse than best | **blunder** | a move any club player would regret |
| ≥ 300 cp worse than best | **severe blunder** | hanging a piece or missing a forced mate |

The report shows both rates separately for the greedy and sampled policies, because
a model that blunders often under greedy decoding but rarely under the majority vote
has different strengths than one that blunders equally both ways.

> **Read this as a diagnostic, not a gate.** Regressed against ladder ratings
> under a matched serving policy, blunder rate carries no information about
> strength (r = −0.41, p = 0.44) and orders checkpoints *wrongly* in 40% of
> pairs — the checkpoint with the best blunder rate in that panel has the worst
> rating. It describes the shape of the mistakes; it does not predict who wins.
> See [Bench vs. Elo](research/BENCH_VS_ELO.md).

**Historical baseline** (outcome-RL on 10M base, 50+50 wide bench): greedy
18.7% / 5.9% severe; sampled 21.9% / 7.2% severe. The **current shipped
default** (commscale5 SFT, 50+50 wide bench) has pushed both down:

| policy | blunder rate | severe-blunder rate |
|---|---|---|
| greedy | 15.0% | 5.1% |
| sampled | 16.7% | 5.4% |

About one in six or seven legal moves is still a blunder, one in twenty severe. These are the
targets for future data-scale and RL work — as the training corpus grows and the
engine finishes more games, watching the blunder rate fall is the most direct
measure of whether the moves are getting better, not just more legal.

## 4. Wide bench vs narrow gate: how many games to trust a number?

This distinction shows up throughout later chapters and is worth naming once,
clearly.

A **narrow bench** (20 games per policy) runs fast — 5–10 minutes — and is the
right tool for a *stop/continue gate* during an active RL campaign: if sampled
completion drops from 70% to 45%, stop regardless of noise. But ±10% of noise on a
20-game bench means a result that *looks* like 30% could be anywhere from 20% to 40%
on the next run. Chapter 10 documents a case where the narrow gate passed a result
as "both axes held" that a wide bench immediately revealed as a real regression (30%
greedy fell to 16%; 65% sampled fell to 46%).

A **wide bench** (50 games per policy, sometimes written 50+50 for greedy+sampled)
cuts the noise roughly in half. Any checkpoint being considered for promotion,
resume, or a recipe claim gets a wide bench — not the gate. If a 20-game result
looks surprising (unusually good *or* unusually bad), re-bench before acting on it.

The rule of thumb used throughout this project:

> **Gate on the 20-game bench; promote only from the 50-game wide bench.**

Expect the wide bench to revise a dramatic narrow-bench result toward the mean about
half the time. That is normal statistics, not a broken experiment.

## 5. Does it beat a general chat LLM? (the headline goal)

The opponent is *pluggable*: any function `board → move`. An OpenAI-compatible chat
opponent is included but only runs if you set `OPENAI_API_KEY` — evaluation never
silently depends on an external service. The chat opponent falls back to a random
legal move when it produces an illegal one, so a weak LLM still finishes its games
(a fair benchmark, not a trivial forfeit win). A score ≥ 0.50 means we've met the
goal.

> Want this matchup without your own key? Replit offers first-party AI
> integrations that proxy OpenAI/Anthropic/Gemini — a natural follow-up is to wire
> one in as the opponent so the headline number needs no personal API key.

## Playing against it

`play.py` is the payoff: an interactive command-line game, you versus your model.
It is also the most honest test — play a few games and you'll *feel* whether it
worked. For play (unlike measurement) we retry then fall back to a random legal
move if the model stalls, so the game always continues.

```bash
python -m chess_trainer.play          # you are White
python -m chess_trainer.play --black  # you are Black
```

Next: [Chapter 5 — Scaling SFT with public data](05-scaling-sft.md).
