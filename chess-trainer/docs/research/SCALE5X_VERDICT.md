# SCALE5X verdict -- 5x the winning recipe (10,000,000 rows)

**Status: COMPLETE -- scale lane CLOSED, nothing promoted.** Sections 1-4 were
written *before* any result existed; the decision rule in section 4 is
pre-registered and was not edited once numbers landed. Sections 5-7 are the
results, the rows-to-2000-Elo extrapolation, and the verdict.

**One-line result:** 5x the data (3.0M -> 13.0M cumulative rows, recipe otherwise
identical) rated **-63 Elo** at the best candidate and **-75 Elo** at the final
checkpoint against the champion's 1523. The scale curve has turned over; 2000 Elo
is not reachable by adding rows. The engine's default is unchanged.

---

## 1. What this run is

Every lane that tried to beat the reigning default with a new *idea* has closed
as MATCH or worse: RL under three objectives (cp-loss, outcome/completion,
conversion), perception features in the prompt, phase specialists + a serving
router, different-lineage ensembling, two-ply self-search, frontier-generated
CoT, and the anti-blunder curriculum. The one lever with a documented, monotone
payoff is **more data** -- 1M -> 2M -> 10M cumulative moved sampled play
50% -> 70% -> 80%, and training at rank 128 broke the greedy wall.

So this run takes the exact recipe that is winning today and gives it **5x the
fresh data**, changing nothing else:

| | champion (`commscale5_sft-3e25da17`) | scale5x |
|---|---|---|
| parent state | `commscale_sft` | **`commscale5_sft` (the champion itself)** |
| fresh rows | 2,000,000 | **10,000,000** |
| general-cache offset | 36,920,000 | 48,600,000 |
| endgame rows | 0 | 0 |
| CoT slice | `commentary_cot_cp15_v5` | `commentary_cot_cp15_v5` |
| CoT budget | 8% (160,000 rows, supply covered it) | 8% (160,000 rows/shard x 5 = 800,000) |
| adapter rank | 128 | 128 |
| batch / epochs / LR | 128 / 1 / 2e-4 | 128 / 1 / 2e-4 |
| steps | 15,625 | 78,125 |

The purpose is as much measurement as gain. The run has to answer *"does the
scale curve still pay, and if so, how many rows would 2000 Elo actually
cost?"* -- a null result that closes the scale lane is a valid outcome.

Out of scope by construction: any recipe change other than corpus size; new
data sources; reward/RL work; serving-policy changes; provider migration;
re-litigating the endgame fraction (EGMIX_VERDICT.md: endgame-heavy
composition *regressed* on this specific lineage, so mixing it in would make
the scale result unattributable); re-running the adapter-rank comparison.

## 2. Pre-flight: the corpus, before a single training hour

Recorded in `artifacts/scale5x_preflight.json` and re-recorded inside the
corpus build.

**Disjointness (machine-checked).** The general Lichess-evals cache is
append-only and deduplicated by FEN, so rows `[offset, offset+N)` are new to
the model iff no prior run consumed past `offset`. Every artifact/report JSON
is scanned for `general_offset + general_rows` and `scan_end_row`:

| prior consumer | last cache row touched |
|---|---:|
| `phase_router_results.json:pool_report` | 48,594,377 |
| `perception_ab` corpus report (2 entries) | 43,000,000 |
| `phase_router_results.json:corpus_report:arms:op` | 41,320,000 |

High-water mark **48,594,377**; this run takes rows **[48,600,000,
58,600,000)** -- a 5,623-row margin, and the cache holds 67,817,569 rows, so
the slice needed no download. (Scanning only the checkpoint registry would
have under-counted at 43,000,000: the phase-specialist pool scan recorded its
high-water mark in a results JSON, not in a corpus report. The check now scans
both.)

**Endgame rows: 0**, explicitly. `prodmix_run`'s zero-forcing only covers the
legacy lineage names, so this driver sets the endgame fraction to zero by
construction rather than inheriting the 30% default.

**The CoT blend at this scale -- blended per shard, which keeps the recipe
exactly constant.** Blended *globally*, 8% of 10M would be an 800,000-row
budget against **162,687 unique** `commentary_cot_cp15_v5` rows, and the
default token-accounted raw-prose overflow cannot cover a 4.9x shortfall:

* 637,313 shortfall rows x 322.8 mean tokens/row = a **205,701,374-token**
  target;
* the largest raw pool that exists (`rawtext_chunks_v2`, 37,168 chunks) holds
  **20.2M tokens = 9.8%** of it, and `select_raw_overflow` rightly hard-fails
  below its 90% floor;
* topping raw supply up is not reachable -- `rawtext_pipeline` already mines
  every configured source dry (pgn/books/video; v1 = 31,307 -> v2 = 37,168
  chunks *is* the ceiling), and ~185M more tokens would need genuinely new
  sources, which this run puts out of scope.

That measured verdict is recorded (`global_blend_raw_fill_verdict`) because it
is *why* the blend runs per shard instead. The run trains as five chained 2M-row
shards anyway -- `blend_cot_slice` holds in memory the whole corpus it rewrites,
and a 10M-row list plus its joined string does not fit in this box's 16GB -- so
the standard fixed-budget swap runs on each shard: **8% of 2,000,000 = 160,000
rows, against 162,687 unique.** Supply covers it, with 2,687 rows to spare.

So every shard gets the champion's blend *exactly*: 8%, unique rows, no repeat
cap, no overflow fill, no shrink -- and the campaign spends the full 800,000-row
budget, **8.00% of the corpus**, 5x the champion's absolute CoT exposure with
each unique row seen ~4.9x across the five shards. The shard size is
load-bearing: `SHARD_ROWS` above ~2,033,000 would push a shard's budget past
unique supply, so the pre-flight asserts it, and the build **hard-fails on any
reported shortfall** rather than letting a fill policy quietly change the recipe.

**Deviation recorded: none.** Corpus size 5x; composition, blend fraction,
rank, batch, LR and prompt format identical to the champion's run.

## 3. How the run is executed

* Warm start from the champion's **state** pointer (`commscale5_sft`), with the
  guard that hard-fails on a sampler path; the registry default is untouched.
* A **step-0 resume check** benches the resumed state before committing ~a day
  of training -- a state that failed to load benches like an untrained model
  and must not cost a day to discover.
* Arm-file-guarded, supervisor-wrapped workflow ("Scale 5x SFT Run"); the
  campaign doc makes a restart resume rather than re-arm, durable training
  state is saved every 250 steps, and progress reports through the standard
  run status so the run never looks dead.
* The corpus is built and trained as 5 chained 2M-row shards -- one process
  cannot hold a 10M-row corpus in this box's RAM, whether to blend it or to
  tokenize it -- every shard separately blended (section 2) and resuming full
  training state, all reporting into ONE campaign run doc.
* Reading the ~27GB general cache needs `POSIX_FADV_DONTNEED` as it goes: three
  launches were SIGKILLed by page-cache pressure alone, holding no memory of
  their own, before the streaming reader dropped consumed pages.
* The Bench Watcher screens the trajectory every 2,500 campaign steps
  (~31 points) by exporting a uniquely-named sampler from the rolling state.

**Interruptions during the run (recorded for honesty).** Two, both recovered
from the 250-step state checkpoints:

1. *Container reboot (~12:25Z).* Every workflow died; the campaign doc still
   read `in_progress`, so restarting the launcher resumed from the last
   checkpoint. Cost: ~17 steps.
2. *Duplicate workflow copy (~14:54Z).* The platform started a second copy of
   the workflow **without stopping the first**. Two trainers ran concurrently
   for ~8 minutes, each opening its own Tinker run from the same checkpoint
   and interleaving writes to the shared status doc -- visible as the step
   counter crawling (23,796 -> 23,951 in ten minutes) while `examples_per_hour`
   still read ~430,000. Both were stopped and the surviving lineage resumed
   from the last recorded state at step 23,875.

   The second incident forked the lineage for ~8 minutes: a few hundred rows of
   shard 2 were seen twice or skipped, out of 10,000,000. That is under 0.01%
   of the corpus and does not affect the scale claim, but it is why the step
   ledger has a small discontinuity around step 23,900.

   *Fix, so it cannot recur:* the launcher now claims a **lane pid** (stamped
   with the boot id, so a pre-reboot record can never read as live) and a
   second copy refuses to start rather than forking the run. A trainer whose
   step count advances far slower than `examples_per_hour` implies is the tell
   for this failure mode.

3. *Duplicate workflow copy again, this time on the Elo ladder (16:25Z).* The
   platform started a second copy of the "Elo Ladder" workflow 8.5 minutes after
   the first, and both rated `scale5x_sft-d523725c` concurrently for ~9 minutes
   before the duplicate was killed. **The rating is unaffected**, and the cache
   format is why: the rung cache stores one record per *completed 50-game rung*,
   written whole by a single process from its own in-memory games -- rungs are
   never assembled from interleaved per-game appends. The only completed rung
   (`sfmix-20`, written 16:30:06Z) can only have come from the original process,
   which started at 16:17:01Z; the duplicate started at 16:25:35Z and had played
   at most ~19 of the 50 games by then. Contention cost throughput, not
   correctness.

   Worth recording because the lane-pid guard from incident 2 was added to the
   *training* launcher only -- the ladder launcher still has no such claim, so
   this failure mode is live for every non-training workflow in the project.

## 4. Pre-registered decision rule

Declared before any result. The 50-game bench is the **screen**; the Elo
ladder is the **verdict** (BENCH_VS_ELO.md: only `match_score` predicts Elo,
the bench's noise floor is ~0.28 match points, and the ladder resolves
~106 Elo).

1. **Screen.** Trajectory points are selection signal only -- a live screen has
   read 62.5% where the confirmation read 46%. No claim is made from them.
2. **Confirm.** The top candidates *and* the final-epoch checkpoint go through
   full 50+50 game benchmarks, with a fresh measurement of the champion in the
   same window as a drift control.
3. **Rate.** The strongest candidate is rated on the Elo ladder under the
   shipped always-score policy, in extend mode, with the experimental rating
   kept out of the champion's registry entry.
4. **Decide.**
   * **Scale lane continues** if the candidate gains **>= ~50 Elo** over the
     champion's 1523.
   * **Scale lane closes as diminishing** if the 5x step lands **within
     +/-50 Elo** of the champion.
   * **Promote to engine default only** on a ladder win **with no benchmark
     regression**. Benchmark evidence alone never promotes; a ladder loss or a
     bench regression leaves the default untouched.
5. **Extrapolate** rows-to-2000-Elo from this lineage's cumulative scale points
   regardless of which branch fires -- including "more than is reachable" if
   that is the answer.

---

## 5. Results

The run trained to completion: 78,125 steps x 128 rows = **10,000,000 rows**, five
2M-row shards, ~25 hours wall (~400,000 examples/hour), surviving six container
reboots and the duplicate-workflow incident in section 3.

Throughout, "cumulative rows" means fresh continuation rows on this lineage past
`mix_sft`: `commscale_sft` = 1.0M, `commscale5_sft` = 3.0M (the champion), and a
scale5x checkpoint at campaign step *S* = 3.0M + 128*S*.

### 5.1 Trajectory screen -- selection signal only

36 screen points (8-16 games each) across the run. Per-shard means:

| shard | rows | cumulative | mean greedy match | mean sampled match |
|---|---|---|---:|---:|
| 0 | 0-2M | 3-5M | 0.312 | 0.482 |
| 1 | 2-4M | 5-7M | 0.453 | 0.516 |
| 2 | 4-6M | 7-9M | 0.473 | 0.625 |
| 3 | 6-8M | 9-11M | **0.527** | 0.554 |
| 4 | 8-10M | 11-13M | 0.438 | 0.554 |

The shape is the one this project keeps finding: fresh data first *perturbs* the
model (shard 0 sits below the step-0 reading), it recovers and peaks around
shard 3, and the final shard gives some of it back. **The last checkpoint is not
the best one** -- exactly the SCALE30M_VERDICT lesson, reproduced.

Top three by screening score: step 47,180 (0.906), 60,689 (0.844), 68,290 (0.812).

### 5.2 Confirmation -- full 50+50 game benchmarks

Every candidate, the final-epoch checkpoint, and a **fresh measurement of the
champion in the same window** (`scale5x_champion_control.json`).

| checkpoint | cumulative rows | greedy comp | greedy match | sampled comp | sampled match | greedy blunder |
|---|---:|---:|---:|---:|---:|---:|
| `commscale5_sft-3e25da17` champion, fresh control | 3.0M | 0.70 | 0.45 | 0.96 | 0.55 | 0.161 |
| `sft-bb12aa93` @47,180 | 9.04M | 0.74 | 0.49 | 1.00 | 0.56 | 0.132 |
| `sft-7ccf5882` @60,689 | 10.77M | 0.78 | **0.52** | 0.96 | **0.57** | 0.154 |
| `sft-b444a573` @68,290 | 11.74M | 0.84 | 0.48 | 0.90 | 0.55 | 0.155 |
| `scale5x_sft-d523725c` final, bench A | 13.0M | 0.78 | 0.39 | 0.88 | 0.59 | -- |
| `scale5x_sft-d523725c` final, bench B | 13.0M | 0.76 | **0.53** | 0.96 | 0.55 | 0.156 |

Read naively, every scale5x checkpoint beats the champion on greedy match
(+0.03 to +0.08) and ties it on sampled. **That reading is not supported**, and
this run happens to contain its own proof.

**The accidental noise control.** Two checkpoints were benched *twice on
identical weights*, 50 games each time:

| weights | first 50+50 | second 50+50 | delta (greedy match) |
|---|---:|---:|---:|
| `commscale5_sft-3e25da17` | 0.34 (registry, 6 days old) | 0.45 (fresh control) | **0.11** |
| `scale5x_sft-d523725c` | 0.39 (campaign bench) | 0.53 (confirm re-bench) | **0.14** |

The second repeat was luck: the campaign stored the final checkpoint's result
under its own metrics key, so the confirmation lane did not recognise it as
already benched and re-ran it. The result is worth more than the wasted hour --
**the same weights moved 0.11 and 0.14 greedy match points between two 50-game
benches**, which independently reproduces BENCH_VS_ELO.md's ~0.28 noise floor and
puts every candidate-over-champion gap in the table above *inside* the noise.
It also retires the champion's 6-day-old registry numbers as a comparator: buying
the fresh control was what made this visible.

So the bench says only this: **nothing regressed.** It cannot say anything gained.

### 5.3 Elo ladder -- the verdict instrument

Rated under the policy the app actually plays, `shipped argmax-legal on every
move (always-score) + finishing guards (mate, draw)` -- byte-identical to the
label on the champion's 1523, verified before launching. 50 games per rung.

| checkpoint | Elo (95% CI) | sfmix-20 | sfmix-10 | 1320 | 1500 | 1700 | 1900 |
|---|---|---:|---:|---:|---:|---:|---:|
| `commscale5_sft-3e25da17` champion, 3.0M | **1523** (1470-1576) | 0.98 | 0.94 | 0.66 | 0.46 | 0.29 | 0.22 |
| `sft-7ccf5882` @60,689, 10.77M | **1460** (1408-1512) | 0.97 | 0.90 | 0.53 | 0.34 | 0.25 | 0.26 |
| `scale5x_sft-d523725c` final, 13.0M | **1448** (1395-1500) | 1.00 | 0.92 | 0.55 | 0.34 | 0.14 | 0.24 |

**Both scale points land below the champion: -63 and -75 Elo.** The mid-trajectory
candidate is behind at five of six rungs and the final checkpoint at four of six,
so neither is one bad rung -- both are uniform small deficits. No fallback moves
fired in any of the 900 games (`fallback_fire_rate` 0 at every rung), so all three
ratings are honest completions of the shipped policy.

The final-epoch checkpoint was rated because the bench could not separate it from
`sft-7ccf5882` (0.53 vs 0.52 greedy match, when the same weights swing 0.14), and
a lane-closing call should not rest on a coin flip. It was worth the 1.8 hours:
two independently trained-to checkpoints, 600 games, both below the champion, is
a materially stronger result than either rating alone. The two agree with each
other (1460 vs 1448, well inside noise) and disagree with the champion in the
same direction.

The CIs overlap heavily and the ladder resolves ~106 Elo, so the disciplined
statement is not *"scaling hurt"* -- it is ***"5x the data bought nothing
measurable, and the point estimate is negative."***

## 6. Rows to 2000 Elo

The lineage now has four rated scale points. Cumulative rows = fresh continuation
rows past `mix_sft`; a scale5x checkpoint at step *S* is 3.0M + 128*S*.

| cumulative rows | checkpoint | policy | Elo |
|---:|---|---|---:|
| 1.0M | `commscale_sft` | always-score, no guards | 1375 |
| 3.0M | `commscale5_sft` | always-score, no guards | 1433 |
| 3.0M | `commscale5_sft` champion | always-score **+ guards** | 1523 |
| 10.77M | `sft-7ccf5882` | always-score + guards | 1460 |
| 13.0M | `scale5x_sft-d523725c` | always-score + guards | 1448 |

The two policies differ by a measured **+90 Elo** on the one checkpoint rated both
ways. Slopes below are differences *within* a policy, so that offset cancels and
the extrapolation does not depend on it.

| segment | Elo change | decades of rows | slope |
|---|---:|---:|---:|
| 1.0M -> 3.0M | +58 | 0.48 | **+122 Elo/decade** |
| 3.0M -> 10.77M | -63 | 0.56 | **-114 Elo/decade** |
| 3.0M -> 13.0M | -75 | 0.64 | **-118 Elo/decade** |

**The curve did not merely flatten; it turned over.** Every earlier scale point on
this lineage was measured on *sampled play* (50% -> 70% -> 80%), which is the axis
that kept improving. This is the first time the scale step was measured on the
axis that decides games, and on that axis it is negative.

**So: how many rows would 2000 Elo cost?** Answer it with the *optimistic* slope --
the +122/decade from the era when scaling still paid, which this run has now
falsified -- because that is the most generous number the data can support:

- 2000 Elo is **+477** from the champion's 1523 = 3.92 decades = **~8,400x** more
  data than the champion consumed = **~25 billion rows**.
- That is **371x the entire 67.8M-row general cache**, i.e. the supply problem is
  not "download more", it is that the data does not exist in this pipeline.
- At this run's ~400k rows/hour it is **~7.2 years of continuous training**.
- Consuming *every* row of the largest labelled public source available (Lichess
  evals, 388M FENs -- 129x the champion) buys **+257 Elo -> ~1780**, still **220
  short of 2000**.

At the slope this run actually measured, 2000 Elo is **not reachable at any row
count**, because more rows move the rating the wrong way.

An external cross-check agrees on the ceiling rather than on our slope: the
ChessLLM result reached **1788 Elo** with a 3B model on 20B tokens of pure SFT --
the same ~1780-1800 neighbourhood as "consume all of Lichess", and also short of
2000. Two independent routes put pure next-move SFT's ceiling below the goal.

**Conclusion: 2000 Elo is not reachable by scaling this recipe.** Not "expensive" --
unreachable, by roughly 65x more labelled data than exists in the pipeline, using
a slope this run falsified.

## 7. Verdict

Scored against the rule pre-registered in section 4, before any result existed:

| pre-registered condition | outcome |
|---|---|
| Gain >= ~50 Elo -> **continue the scale lane** | **Not met** (-63 best candidate, -75 final) |
| Within +/-50 Elo -> **close as diminishing** | Landed *below* the band -- closes it a fortiori |
| Ladder win **and** no bench regression -> **promote** | **Not met**; no ladder win |

Note honestly that the result fell outside all three bands' happy path: the rule
anticipated "gain", "flat", or "promote", and the observation was worse than the
flat band. Nothing about that reading is a judgement call -- every branch that
could have continued or promoted the lane required a gain, and there was none.

**The scale lane is CLOSED.**

- **Nothing is promoted.** The engine's default stays `commscale5_sft-3e25da17`.
  Verified after the run: registry `default` unchanged, and no Elo annotation was
  written onto the champion's entry, so the live site's published 1523 could not
  be overwritten by an experimental rating.
- **The bench agreed with the ladder**, which is the reassuring part: no candidate
  regressed and no candidate gained. The apparent +0.07 greedy-match candidate
  "wins" were noise, proven in-window by re-benching identical weights (section
  5.2) rather than argued from a noise model.
- **The trajectory lesson reproduced**: per-shard mean greedy match rose to a peak
  in shard 3 and then gave some back, and the final checkpoint was not the best.
  Screening the trajectory was the right call even though it changed no decision
  here -- had we benched only the endpoint we would have reported a worse number
  and drawn the same conclusion for the wrong reason.

**What this closes, and what it does not.** It closes *more rows of the same
general corpus on this lineage* -- the one lever that still had a documented
monotone payoff. It does not close changes to the data *distribution*: the
ChessLLM result credits +350 Elo to endgame "long-round" data, which is a
composition change, deliberately out of scope here (and one that already regressed
once on this specific lineage, so it would need its own careful run rather than
being bolted onto a scale test).

The honest summary for the 2000-Elo goal: **the data axis is exhausted.** Further
progress has to come from what is in the rows, not how many there are.

### Post-review caveat: the CoT slice was not fresh (recorded 2026-08-07; resolved 2026-08-13)

The freshness guarantee in section 2 covers only the terse general slice — 92%
of rows, ~80% of tokens (a structured CoT row is ~2.8× terse tokens). The 8%
CoT slice was re-drawn from the same fixed `commentary_cot_cp15_v5` pool the
champion's own run had already consumed 98.3% of (160,000 of 162,687 uniques),
and this run re-saw each unique row ~4.9× more. The earlier scale points did
not share that profile: the 1M point's slice was the lineage's *first exposure*
(`commentary_cot_cp15_all`), the 2M point's came from the then-new v5 build,
and only this 10M point carried zero new CoT content. Along the curve, then,
the CoT slice went first-exposure → new build → nothing new, which means the
measured turnover conflates two things: diminishing returns of fresh terse
rows, and a regularizer slice that stopped carrying new information entirely.

Two consequences, one in each direction:

- **The closure is robust to the caveat.** Crediting repeated CoT tokens at
  zero, the run was still a ~4× fresh-token step (~80% of 10M rows fresh), and
  recomputing the slope on fresh-token equivalents makes it *more* negative
  (~−133/decade instead of −118): the same non-gain gets attributed to a
  smaller fresh step. No accounting of the stale ~20% turns −63/−75 into the
  +50 the decision rule needed.
- **This exception has now been tested and failed.** The preregistered
  [FRESHCONT experiment](FRESHCONT_VERDICT.md) continued the production
  champion for 2M rows with 1.84M disjoint general rows and 160k unique,
  agreement-filtered CoT rows regenerated from the shipped checkpoint. Under
  the same-campaign shipped-policy ladder, the parent rated 1492 Elo, the final
  child 1474 (-18), and the best-mid child 1472 (-20); neither cleared the
  pre-registered +50 band. Thus stale CoT was not the reason continuation
  failed to pay: the all-fresh escape hatch is resolved CLOSED, and
  refresh-style continuation (including engine-refresh rebuilds) is dead.

**Project rule adopted from this (user directive, 2026-08-07): a scaled run
must train on unseen data in every slice.** When any slice cannot be fresh at
the target scale, that is a launch-blocking design decision to surface *before*
training — not a pre-flight footnote framed as recipe constancy.
