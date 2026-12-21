# Plateau mission: breaking the engine's Elo plateau

*Status: DRAFT. Final numbers are filled in from the result files when the
ladders land. Every figure below cites its source file in this directory.*

## 1. The question

The shipped engine (Qwen3-8B with a LoRA SFT adapter, `commscale5_sft`) had
plateaued near a historical rating of 1523 (CI 1470 to 1576). The mission
asks two things:

1. Can we find a policy at least **+200 ladder Elo** stronger, confirmed on
   held-out openings with a 95% interval for the gain above zero?
2. Can experiments run **unattended**, from launch through monitoring,
   evaluation, stopping and result capture?

The comparison rules were frozen in [`PROTOCOL.md`](PROTOCOL.md) before any
candidate rating was read. That ordering matters because a rule written
after the numbers arrive can always be bent to fit them.

## 2. Why a fresh baseline, not 1523

The historical 1523 was measured by an earlier ladder build, and a later
control re-rated the same checkpoint at 1492. The two figures disagree, so
neither one is a trustworthy reference. The mission re-measures the
incumbent on today's ladder, with the same Stockfish build, time control
and rungs that every candidate faces. The result lands in
`m1_baseline_elo.json`.

Partial development-ladder result (incumbent, 50 games per rung):

| Rung | W/D/L | Score |
|---|---|---|
| sfmix-20 (962) | 48/2/0 | 0.98 |
| sfmix-10 | 44/2/4 | 0.90 |
| UCI 1320 | 23/7/20 | 0.53 |
| 1500 | 14/6/30 | 0.34 |
| 1700 | 5/5/40 | 0.15 |
| 1900 | 3/4/43 | 0.10 |
| 2100 | 7/3/40 | 0.17 |
| 2300 | 4/5/41 | 0.13 |

**Fresh incumbent rating: 1464 (95% CI 1412–1515).** The historical 1523
lies just outside this interval, and the earlier 1492 control lies inside
it. Every gain below is measured against 1464, not 1523.

**What a ladder Elo means.** The rungs are Stockfish 17 using `UCI_Elo` at
0.05 s per move. That number is Stockfish's own calibration, not a FIDE or
Lichess rating, and the short time control moves it further. Both policies
face exactly the same rungs, so the *gain* is a fair measurement on this
ladder. The absolute numbers should not be compared with ratings from other
protocols, and the contract forbids substituting them.

## 3. What the literature suggested

The full review is [`LITERATURE_REVIEW.md`](LITERATURE_REVIEW.md). The idea
with the strongest support is **action-value prediction**. ChessBench
(Ruoss et al., "Amortized Planning with Large-Scale Transformers") trains a
transformer to predict Stockfish's win probability for every legal move,
then plays the argmax. At equal data it beats behaviour cloning, which is
roughly what our SFT does, by about 250 Elo. The project's earlier lanes
(more data, RL, ensembles, self-search, rank sweeps and full-weight
training) had all stalled. Those are listed as closed in the mission notes
and were not repeated.

DeepMind released the ChessBench action-value checkpoints, so the cheapest
test of the idea is to rate one under our protocol. The smallest model,
**9M parameters**, runs on this machine's CPU at a few hundred milliseconds
per move.

## 4. How the native model plays on our ladder

`chess_trainer/native_ladder_policy.py` runs the 9M model in its own JAX
virtual environment through pinned worker processes. Pinning matters:
an unpinned JAX process takes a thread per core and starves the
time-limited Stockfish opponent, which quietly weakens every rung and
inflates the candidate's rating. One unpinned run was discarded for exactly
this reason.

Partial development-ladder result (native 9M, 50 games per rung):

| Rung | W/D/L | Score |
|---|---|---|
| sfmix-20 | 50/0/0 | 1.00 |
| sfmix-10 | 49/1/0 | 0.99 |
| 1320 | 48/2/0 | 0.98 |
| 1500 | 48/2/0 | 0.98 |
| 1700 | 49/1/0 | 0.99 |
| 1900 | 49/0/1 | 0.98 |
| 2100 | 50/0/0 | 1.00 |
| 2300 | 43/7/0 | 0.93 |
| 2500 | 46/3/1 | 0.95 |
| 2700 | 34/10/6 | 0.78 |
| 2900 | 9/14/27 | 0.32 |
| 3190 | see `m3_native9m_elo.json` | |

**Development rating: 2843 (95% CI 2788–2900)**, from `m3_native9m_elo.json`.
The 2900 rung scored well under 0.5, so the rating is bracketed inside the
ladder, not capped at its top.

**This does not count toward the +200.** The 9M is DeepMind's model,
trained by DeepMind on DeepMind's data. Rating it measures their training,
not ours. Using it is no different in kind from calling Stockfish. It stays
here as a **reference upper bound**, and as evidence for a diagnosis:

> A 9M-parameter model reaches about 2800 on our ladder, and our 8B Qwen
> reaches 1464. Model size is not the bottleneck. The training target is.
> Our SFT is behaviour cloning ("play Stockfish's move"). ChessBench's
> recipe is action-value prediction ("predict the win probability of every
> legal move"), which their ablation puts about 250 Elo ahead at equal data.

The mission's candidate must therefore come from **our own training run**:
an action-value model trained here, and an action-value fine-tune of Qwen on
Tinker. Section 6 reports only models we trained.

### Reference gap (not a mission result)

`python -m chess_trainer.ladder_gain m3_native9m_elo.json m1_baseline_elo.json`
gives **+1379 Elo (bootstrap 95% CI +1307 to +1450, 2,000 draws, seed
20261124)**. The result is saved in `dev_gain.json`. The 9M also scored
2782 (CI 2734–2831) on the held-out openings. Both numbers describe how much
room is left above the incumbent. Neither is a gain from our training.

## 5. The automated experiment loop

`chess_trainer/experiment_loop.py` runs a queue of JSON experiment specs
(`chess-trainer/experiments/queue*/`). For each spec it:

1. **Launches** the module as a child process with the spec's environment.
2. **Monitors** the run-status file. Spend is metered live from the
   ladder's `scoring_tokens` counter as price × tokens × safety factor.
3. **Stops** the child at its dollar cap, at the mission ceiling ($900 of
   the $1,000, which keeps a shutdown margin), after a 30-minute stall, or
   at its wall-clock limit.
4. **Evaluates.** When a spec names a `compare_to` baseline, the loop runs
   `ladder_gain` and stores the gain with its bootstrap 95% interval.
5. **Records** the result in `experiments/results/`, appends the spend to
   `spend_ledger.jsonl` and moves the spec to `done/`.

The loop rides the `Lane Runner` workflow through an arm file. The machine
rebooted several times during the mission, and each time the ladders
resumed from their per-rung caches without lost work.

Pilots:

- `p1_native9m_smoke`: completed and captured its rating, at $0.
- `p2_incumbent_capstop`: a paid run with a $0.05 cap. The loop stopped it
  at `cap_reached` and booked $0.05.

The incumbent's held-out confirmation (`h1_incumbent_heldout`), the
training run (`h3_av_main_train`) and both ladders for our trained model
(`h4_av_main_dev`, then `h5_av_main_heldout` with `compare_to` set to h1) all
ran through this same queue. Each one started on its own when the step before
it finished, and wrote its own result, verdict and ledger row.

## 6. Result

### Candidate: our own action-value model (`av_main`)

- **Model:** a 6.9M-parameter transformer that predicts the win
  probability of every legal move, using an HL-Gauss value-bucket target.
  `chess_trainer.av_train` trained it from scratch in this project on 64
  ChessBench action-value label shards.
- **Training:** one A100 on Lambda for 603,345 steps, stopped at its
  deadline (`experiments/results/h3_av_main_train.json`). The controller
  pulled the weights and verified teardown through the Lambda API.
- **Held-out test set:** best-move agreement 0.5165, mean regret 0.0165,
  test loss 2.531. Agreement stopped improving at about 0.515 from step
  525k onward.
- **Serving policy:** expected-value argmax with the draw-repetition rule.
  No guards and no opening variance. 0 random-fallback games on either
  ladder.

### Development ladder (`h4_av_main_dev`, same rungs and games as m1)

| Opponent | Incumbent (m1) | `av_main` |
|---|---|---|
| 1320 | 0.53 | 0.87 |
| 1500 | 0.34 | 0.87 |
| 1700 | 0.15 | 0.79 |
| 1900 | 0.10 | 0.80 |
| 2100 | 0.17 | 0.76 |
| 2300 | 0.13 | 0.66 |
| 2500 | n/a | 0.36 |
| 2700 | n/a | 0.32 |
| 2900 | n/a | 0.03 |

`av_main` rated **2286 (95% CI 2234–2337)** against the incumbent's
**1464 (1412–1515)**. The gain is **+822 Elo (bootstrap 95% CI +747 to
+899)** with `meets_plus_200: true` (`experiments/results/h4_av_main_dev.json`).

### Held-out confirmation (`h5_av_main_heldout`)

Played on the 32 frozen held-out openings (`heldout_openings.json`), with 12
rungs × 64 games = 768 games and the same serving policy. Compared against
the incumbent's held-out result h1.

| Opponent | `av_main` held-out score (W/D/L) |
|---|---|
| 962 | 0.98 (62/2/0) |
| 1087 | 0.88 (48/16/0) |
| 1320 | 0.94 (56/8/0) |
| 1500 | 0.87 (50/11/3) |
| 1700 | 0.84 (48/12/4) |
| 1900 | 0.81 (47/10/7) |
| 2100 | 0.78 (44/12/8) |
| 2300 | 0.52 (24/19/21) |
| 2500 | 0.49 (24/15/25) |
| 2700 | 0.18 (8/7/49) |
| 2900 | 0.05 (1/4/59) |
| 3190 | see `h5_av_main_heldout_elo.json` |

`av_main` rated **2277 (95% CI 2231–2322)** on the held-out openings,
against the incumbent's held-out **1460 (1415–1505)**. The gain is
**+817 Elo (bootstrap 95% CI +749 to +884, 2,000 draws, seed 20261124)**
with `meets_plus_200: true` and `candidate_saturates_top_rung: false`.
All 768 games finished honestly (0 random-fallback games).
Source: `experiments/results/h5_av_main_heldout.json`.

The development (+822) and held-out (+817) gains agree to within 5 Elo.
**The +200 target is met and independently confirmed:** the lower bound
of the held-out 95% interval for the gain (+749) is far above both zero
and +200.

### What this does and does not claim

- This is a ladder result only. The live engine and bot are unchanged.
  Promoting `av_main` to serving is an ask-first decision for the owner.
- DeepMind's 9M model (section 4) is a reference only. It is excluded from
  every number in this section.
- The 2026-11-25 03:01 UTC machine reboot interrupted h5 at the 2300 rung.
  The loop resumed it from the per-rung cache, so no finished rung was
  replayed or discarded.

## 7. Spend

`spend_ledger.jsonl` totals **$114.61** of the $1,000 cap. Each row is
settled from metered usage; where a worst-case reservation was later
superseded, it is zeroed with a note.

| Item | Provider | Settled |
|---|---|---|
| m1 baseline ladder | Tinker | $32.33 |
| h1 incumbent held-out (plus the interrupted first attempt, $0.40) | Tinker | $53.47 |
| p2 cap-stop pilot | Tinker | $0.05 |
| GPU bootstrap smokes (3 A10 runs, teardown verified) | Lambda | $1.00 |
| h3 `av_main` training (A100, 6.65 h, teardown verified) | Lambda | $27.76 |
| p1, h2, h4, h5 (local native ladders) | none | $0.00 |
