# R1-Zero v2 campaign: regret-based reward (design-reviewed)

Base `nvidia/GLM-5.2-NVFP4`, reward = clipped/flat-zone regret (no outcome blend in position lanes), two-stage variance allocation, lane schedule 5xcorpus/1xtactics/1xonpolicy/1xtrajectory per 8 steps, ordered checkpoint gate. Budget: 4x8 steps, 40,000,000 completion tokens.

| chunk | steps | pack greedy legal | mean regret | blunder | bench greedy | bench sampled | verdict |
|---|---|---|---|---|---|---|---|
| 1 | 8 | 63% | 916cp | 42% | 0% | 26% | not promoted by original gate; continuation safety passed |

**Pause:** task-172's original one-chunk scope completed; best not promoted;
tokens=890,047.

## Post-chunk-1 continuation review

**Decision: continue exactly one more 8-step chunk, then review at matched
16-step exposure.** The original 3pt legality threshold was a promotion gate,
not a statistically powered early-stop rule. It compared v2 at 8 steps against
the prior campaign best at 16 steps. The observed 63% vs 67% gap is eight
positions on the 200-position pack; the sampled completion gap is one game
(26% vs 28% on 50 games).

Direction versus the untouched base is positive: greedy pack legality
60.5%→63%, mean regret 1208→916cp, blunder 46.3%→42.1%, and sampled completion
16%→26%. Against the prior best, mean regret is better (983→916cp), blunder is
effectively tied (41.8% vs 42.1%), and sampled match score is 0.09 vs 0.08.
Median regret, best/top-3 rate, forfeit ply, and legality remain mixed. Mate
rates are not decision metrics here (only 10 mate-find and 23 mate-avoid
positions), and regret/blunder are conditional on each model's legal subset.

The amended rule separates promotion from safety. Before matched exposure,
only base-relative collapse criteria can stop the run. At 16 steps, promotion
targets legality within 3pt of the prior best plus a strength win; a 3–5pt gap
is inconclusive and triggers a powered tie-break, while >5pt is a hard
promotion failure. The continuation is capped at one additional chunk; the
all-inclusive token ceiling is recorded below.

**Budget correction before launch:** the historical 890,047-token meter covered
training and frozen-pack samples but the inline 50+50 game bench bypassed that
meter. The continuation cap is therefore 2.0M **all-inclusive observed
completion tokens**. Every River batch now reserves its configured maximum
before submission, records actual train/pack/bench usage afterward, persists
usage for reboot-safe resume, and leaves a durable review-required latch after
chunk 2.
<!-- r1zero-v2-chunk-2-r1z2_rl-02c52e9b -->
| 2 | 16 | 69% | 973cp | 46% | 0% | 16% | not improved (ordered gate) | gate1 ok (legal 69% vs 67%); gate2 NO (regret 973 vs 983cp, blunder 46% vs 42%); gate3 NO (bench score 0.04 vs 0.10); WARNING: sampled completion collapsed 28% -> 16% -- investigate || CONTINUE safety gate passed | legal 69% vs base 60%; sampled completion 16% vs base 16%; groundedness 89% |

**Stop:** stopped: mandatory matched-exposure review at 16 steps: not improved (ordered gate) | gate1 ok (legal 69% vs 67%); gate2 NO (regret 973 vs 983cp, blunder 46% vs 42%); gate3 NO (bench score 0.04 vs 0.10); WARNING: sampled completion collapsed 28% -> 16% -- investigate; best=none improved; tokens=2,458,769

## Matched-exposure review (final)

The continuation reached the planned 16 optimizer steps without replaying a
step after the interrupted evaluation. Its final sampler checkpoint is
`r1z2_rl-02c52e9b`. The prior-best reference remains
`r1z_rl-f2ccf372`; no checkpoint was promoted.

| checkpoint | steps | pack legal | sampled legal | mean / median regret | best / top-3 | blunder | reason chars | grounded | greedy bench | sampled bench | sampled MFP |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| untouched GLM-5.2 | 0 | 60.5% | 57.0% | 1208 / 148cp | 14.9% / 24.8% | 46.3% | 657 | 84.6% | 0%, score 0.00 | 16%, score 0.05 | 32 |
| prior best | 16 | 67.0% | 59.0% | 983 / 89cp | 16.4% / 28.4% | 41.8% | 916 | 82.8% | 2%, score 0.02 | 28%, score 0.08 | 37.5 |
| v2 chunk 2 | 16 | 69.0% | 61.8% | 973 / 139cp | 11.6% / 19.6% | 45.7% | 349 | 88.7% | 0%, score 0.00 | 16%, score 0.04 | 27 |

The result is mixed in exactly the way the ordered gate is meant to reject.
Legality cleared non-inferiority and conditional mean regret was nominally
10cp better, but median regret, best/top-3 accuracy, blunder rate, sampled game
score, completion, and forfeit-ply survival all trailed the prior best. The
12-point sampled-completion drop is larger than the pre-registered 10-point
investigation threshold. Reasoning remained well above the 40-character
collapse guard and groundedness improved, so this is not a malformed-trace
failure; it is a chess-strength failure at matched exposure.

The recovery reran the frozen pack, restored the exact-checkpoint greedy cache,
and completed only the missing sampled half. Status stayed at step 16
throughout. Full-URI cache identity plus idempotent registry, bench, and note
writes left exactly one durable chunk-2 record, then atomically cleared
`pending_chunk` and set `review_required=true`.

Continuation spend was 1,568,722 observed completion tokens
(2,458,769 final minus the 890,047 continuation baseline), within the 2.0M
all-inclusive allowance with 431,278 tokens unused. The workflow is disarmed.

**Decision:** stop this lane, do not promote chunk 2, and do not spend the
remaining allowance on another chunk. The matched-exposure result does not
support scaling regret-only RL on this base.
