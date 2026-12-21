# Vote-preserving RL campaign (scale2m base)

> **FINISHER RETIRED (July 29, 2026):** the one-chunk outcome-reward "standard finisher stage" is REMOVED from the release/promotion process. Its wide-bench gains never transfer to the shipped always-score policy — attempt 13 traded the strong axis away on the mix champion, and attempt 14 won both wide-bench axes yet came out *weaker than its own SFT parent* under always-score (match 0.51 vs 0.64, Elo 1346 vs 1375) and a wash vs the shipped default. Do not run the finisher on new SFT bases; promote SFT checkpoints directly via the always-score wide bench + Elo ladder. Any earlier "standard finisher stage" language below is historical.

> **Standing policy (July 22, 2026):** the 20+20 chunk gate is a *stop/continue* signal only — it misled materially three times (vote5 base numbers, vote6 chunk-2 peak, vote7 in both directions at once). The campaign driver now registers its result checkpoint as "wide bench pending", runs the 50+50 wide bench inline right after the final gate, and writes the registry label + win/loss verdict from the wide-bench numbers only (`VOTE_WIDE_BENCH_GAMES`, default 50; set 0 to defer to a manually armed Wide Bench run — the label then stays "pending" until it lands). Registry labels never carry gate-only numbers for final results. Attempts 1–10 below predate this and were re-benched by hand.

Goal: greedy completion > 10% WITHOUT giving back sampled completion (keep >= 70%). Base `scale2m_sft-addce69c`: greedy 10% / sampled 70% (20+20 games vs Stockfish skill 0).

Recipe: entropy 0.03 from step 0, explore T=1.0, LR 2e-5, on-policy positions from ply 0 (fresh pool every step), cp-loss-vs-best reward, isolated `vote_` prefix (pinned default untouched).

| chunk | steps total | greedy comp | greedy score | greedy med forfeit | sampled comp | sampled score | sampled med forfeit | verdict |
|---|---|---|---|---|---|---|---|---|
| base | 0 | 10% | 0.00 | 31 | 70% | 0.00 | 44.5 | warm start |
| 1 | 8 | 10% | 0.00 | 42.5 | 60% | 0.05 | 59.5 | continue |
| 2 | 16 | 15% | 0.00 | 23.0 | 55% | 0.00 | 56.0 | SAMPLED REGRESSION -- stop |

**Outcome:** NEGATIVE RESULT -- best chunk 1 (8 steps): greedy 10% (base 10%), sampled 60% (base 70%, keep >= 70%). Registered as `Vote-preserving RL (8 steps): greedy=10% sampled=60% -- negative result, base stays stronger`. Default untouched.

## Attempt 2: vote-aware reward (continuations under the shipped sampled policy)

Attempt 1 proved the diversity levers alone cannot protect the vote: cp-loss GRPO eroded sampled completion 70% -> 60% -> 55% while greedy only reached 15%. This attempt keeps the whole attempt-1 recipe and adds the **vote-aware reward** (`RL_VOTE_REWARD=1`): each GRPO candidate is graded 50/50 between cp-loss-vs-best and an 8-ply continuation played by the *shipped best-of-8 legal majority vote @ T=0.5* -- the exact policy the 20+20 gate measures. A candidate only scores well if the vote can carry the game on from it. Isolated `vote2_` prefix; never resumes attempt 1's degraded frontier; pinned default untouched.

| chunk | steps total | greedy comp | greedy score | greedy med forfeit | sampled comp | sampled score | sampled med forfeit | verdict |
|---|---|---|---|---|---|---|---|---|
| base | 0 | 10% | 0.00 | 31 | 70% | 0.00 | 44.5 | warm start |
| 1 | 8 | 15% | 0.00 | 40.0 | 65% | 0.05 | 54.0 | continue |
| 2 | 16 | 20% | 0.00 | 38.0 | 55% | 0.03 | 33.0 | SAMPLED REGRESSION -- stop |

**Outcome:** NEGATIVE RESULT -- best chunk 1 (8 steps): greedy 15% (base 10%), sampled 65% (base 70%, keep >= 70%). Registered as `Vote-preserving RL v2 (8 steps): greedy=15% sampled=65% -- negative result, base stays stronger`. Default untouched.

## Attempt 3: mass-covering anchor (rehearsal NLL + boundary gating)

Attempts 1-2 proved rollout-based proxies (diversity knobs, then the vote-aware reward) cannot stop GRPO sharpening the distribution: both eroded sampled completion 70% -> 55% by 16 steps. Per the July 2026 literature scan, a reverse-KL-to-init anchor is mode-seeking (wrong anchor); the supported lever is **mass-covering rehearsal** (generator-based forward-KL): static (prompt, completion) pairs pre-sampled once from the frozen scale2m warm-start on positions it handles well (legal, cp-loss <= 40), blended into every RL step as a 0.2-weighted NLL term (`RL_REHEARSAL_WEIGHT=0.2`). Plus **boundary gating** (`RL_BOUNDARY_GATE=1`): GRPO groups the policy already solves in >= 90% of rollouts are dropped, keeping gradient on the frontier. No vote/outcome reward. Stops on a degrading trend (2 consecutive sampled declines) as well as the floor. Isolated `vote3_` prefix; pinned default untouched.

| chunk | steps total | greedy comp | greedy score | greedy med forfeit | sampled comp | sampled score | sampled med forfeit | verdict |
|---|---|---|---|---|---|---|---|---|
| base | 0 | 10% | 0.00 | 31 | 70% | 0.00 | 44.5 | warm start |
| 1 | 8 | 20% | 0.00 | 32.0 | 45% | 0.00 | 38.0 | SAMPLED REGRESSION -- stop |

**Outcome:** NEGATIVE RESULT -- best chunk 1 (8 steps): greedy 20% (base 10%), sampled 45% (base 70%, keep >= 70%). Registered as `Vote-preserving RL v3 (8 steps): greedy=20% sampled=45% -- negative result, base stays stronger`. Default untouched.

## Attempt 4: the greedy lane (optimize greedy, guard against collapse)

Attempts 1-3 all traded sampled completion for greedy -- three mechanistically different levers, same trade -- but attempt 3 also delivered the best greedy ever (20%) with ZERO collapsed groups: the rehearsal anchor + boundary gate look like working collapse insurance. This attempt embraces the trade: resume from attempt 3's frontier and optimize **greedy completion** as the primary signal (the candidate playable policy), keeping the anchor (`RL_REHEARSAL_WEIGHT=0.2`) and gate (`RL_BOUNDARY_GATE=1`) as the kill-switch insurance. Sampled completion is recorded but not gated. Stops on a greedy degrading trend (2 consecutive declines), a greedy floor, or the mode-collapse kill switch (wing-pawn candidate fraction / collapsed-group rate from the RL step diagnostics). Isolated `vote4_` prefix; pinned default untouched.

| chunk | steps total | greedy comp | greedy score | greedy med forfeit | sampled comp | sampled score | sampled med forfeit | wing frac | verdict |
|---|---|---|---|---|---|---|---|---|---|
| base | 0 | 20% | 0.00 | - | 45% | 0.00 | - | - | attempt-3 frontier |
| 1 | 8 | 5% | 0.00 | 23.0 | 35% | 0.00 | 49.0 | 5% | GREEDY REGRESSION -- stop |

**Outcome:** NEGATIVE RESULT -- best chunk 1 (8 steps): greedy 5% (base 20%), sampled 35% (base 45%). Registered as `Greedy-lane RL v4 (8 steps): greedy=5% sampled=35% -- negative result, base stays stronger`. Default untouched.


## Attempt 5: the heavy blend (~50/50 SFT-RL rehearsal mix)

Attempt 3's rehearsal anchor was mechanically sound (blended every step, gating live, zero collapsed groups) but under-dosed: 16 rehearsal pairs at weight 0.2 per step cannot outweigh ~112 GRPO datums sharpening the distribution; the literature's forward-KL rehearsal results used far larger mix ratios. This attempt doses the anchor to a ~50/50 mix (`RL_REHEARSAL_WEIGHT=1.0`, `RL_REHEARSAL_BATCH=112` ~= the GRPO datum count) and benches every 4 steps instead of 8 so a failure costs half as much. Back on the vote-preserving lane: warm start = the clean scale2m SFT base (greedy 10% / sampled 70%), primary signal = sampled completion, stops on the 60% floor or a degrading trend. Isolated `vote5_` prefix; pinned default untouched. If this also erodes sampled completion, the RL lane is definitively closed.

| chunk | steps total | greedy comp | greedy score | greedy med forfeit | sampled comp | sampled score | sampled med forfeit | verdict |
|---|---|---|---|---|---|---|---|---|
| base | 0 | 10% | 0.00 | 31 | 70% | 0.00 | 44.5 | warm start |
| 1 | 4 | 20% | 0.03 | 28.5 | 70% | 0.00 | 54.5 | goal met |
| 2 | 8 | 25% | 0.00 | 25.0 | 55% | 0.00 | 73.0 | SAMPLED REGRESSION -- stop |

**Outcome:** SUCCESS -- best chunk 1 (4 steps): greedy 20% (base 10%), sampled 70% (base 70%, keep >= 70%). Registered as `Vote-preserving RL v5 (4 steps): greedy=20% sampled=70%`. Default untouched.
## Lane closed (July 15, 2026) — superseded by attempt 5; see the postscript below

**Verdict at the time (after attempts 1-4): the lane is retired.** Four mechanistically different attempts -- diversity knobs (1), vote-aware reward (2), literature-directed mass-covering rehearsal anchor + boundary gating (3), and the greedy lane built on that anchor (4) -- ALL traded one completion axis for the other, and attempt 4 lost both (greedy 20% -> 5%, sampled 45% -> 35%). Attempt 3 was the fastest sampled erosion yet (70% -> 45% in a single 8-step chunk). The evidence says the greedy/sampled trade is intrinsic to GRPO on this base, not a tuning artifact, and further attempts burn real Tinker money.

- The "Vote RL Campaign" workflow has been removed so nobody re-arms it by accident.
- The `vote_`/`vote2_`/`vote3_`/`vote4_` flat checkpoint pointers stay for resume/eval; the registry and pinned default are untouched.
- The completion lever is now **SFT data composition** -- see the endgame-heavy SFT lane (long-round/endgame data, per the ChessLLM result that endgame data bought +350 Elo). See also walkthrough chapter 14 and `.agents/memory/vote-preserving-rl.md`.

## Postscript: attempt 5 reopened the lane and won (July 15-16, 2026)

The retirement verdict above was written after attempts 1-4. Attempt 5 (the ~50/50 heavy rehearsal blend, recorded above) then met the campaign goal at chunk 1: **greedy 20% / sampled 70%** in 4 steps, with the every-4-step gate catching the regression at chunk 2 and keeping the good checkpoint. That chunk-1 checkpoint (`vote5_` frontier) was **promoted to the registry default on July 16, 2026** -- the first RL checkpoint to ship -- after being merged to full weights and deployed on Fireworks for fast serving (registry id `rl-79e3104f`, `fireworks://` pointer). Revised verdict: the greedy/sampled trade is real and reasserts within ~8 steps, but a correctly-dosed mass-covering anchor buys a short window (~4 steps here) of free greedy improvement. Take it, gate on the shipped metric, stop.

**Wide-bench verification of attempt 5 chunk 1 (July 16, 2026):** after the vote6 wide bench proved 20+20 gates can pass noise (see below), the promoted checkpoint's own gate numbers needed the same check. `vote5_rl-8f82dd6e` (the Tinker sampler the Fireworks default `rl-79e3104f` was merged from) was re-benched solo at 50+50 games (run `widebench_vote5_rl-8f82dd6e`, no other Tinker lanes active):

| policy | 20-game gate | 50-game wide bench |
|---|---|---|
| greedy comp / score / med forfeit | 20% / 0.03 / 28.5 | **22% / 0.01 / 32** |
| sampled comp / score / med forfeit | 70% / 0.00 / 54.5 | **62% / 0.00 / 48** |

**The promotion holds.** Greedy 22% on 50 games confirms the gate's 20% was real (base is ~10%), and sampled 62% is within one noise notch of the base's 70% — a mild cost, not the vote6-style collapse to 46%. Vote5 chunk 1 remains the strongest measured checkpoint overall (best greedy with sampled nearly held) and the pinned default stays. Registry `metrics.wide_bench` added to `vote5_rl-8f82dd6e`.

## Attempt 6: iterated re-anchoring (rebuild the anchor between chunks)

Attempt 5's heavy blend gave the first clean RL gain (4 steps: greedy 10% -> 20% with sampled held at 70%) but extending the same run to 8 steps regressed (sampled -> 55%). Hypothesis: staleness, not a ceiling -- the rehearsal anchor is built once from the *pre-RL* policy, so after ~4 steps it drags the moved policy backward while GRPO keeps sharpening. This attempt chains 4-step chunks with attempt 5's recipe FROZEN (`RL_REHEARSAL_WEIGHT=1.0`, `RL_REHEARSAL_BATCH=112`, boundary gating) and, between chunks, REBUILDS the rehearsal corpus by sampling the *current* chunk checkpoint (the ReST / iterative-RLHF pattern; on-policy positions already refresh every step). Per-chunk gate: 20+20 bench must improve or hold within one game (5%) on BOTH greedy AND sampled vs the previous checkpoint; first failed gate stops the campaign and the last passing checkpoint is the result. Isolated `vote6_` prefix; pinned default untouched.

| chunk | steps total | greedy comp | greedy score | greedy med forfeit | sampled comp | sampled score | sampled med forfeit | verdict |
|---|---|---|---|---|---|---|---|---|
| base | 0 | 10% | 0.00 | 31 | 70% | 0.00 | 44.5 | warm start |
| 1 | 4 | 10% | 0.00 | 40.0 | 70% | 0.00 | 69.5 | continue |
| 2 | 8 | 30% | 0.00 | 29.0 | 65% | 0.00 | 46.0 | continue |
| 3 | 12 | 20% | 0.00 | 32.0 | 40% | 0.03 | 38.5 | GATE FAILED (both axes) -- stop |

**Outcome:** NEGATIVE RESULT -- best chunk 2 (8 steps): greedy 30% (base 10%), sampled 65% (base 70%, keep >= 70%). Registered as `Vote-preserving RL v6 (8 steps): greedy=30% sampled=65% -- negative result, base stays stronger`. Default untouched.

**Interpretation (July 16, 2026):** re-anchoring *worked mechanically* and moved the wall, but did not remove it. The ratchet turned twice: chunk 1 held the base (10%/70% -- attempt 5's chunk-1 greedy jump did not reproduce, confirming single-gate peaks are noisy), and chunk 2 -- the first chunk trained against a *fresh* anchor -- delivered the best greedy ever (30%) while sampled held within one game (65%). That is the staleness hypothesis partially confirmed: rebuilding the anchor from the current policy bought a second productive 4-step chunk where attempt 5's static anchor regressed at step 8. But chunk 3, also freshly re-anchored, lost BOTH axes at once (greedy 30% -> 20%, sampled 65% -> 40%) -- the same "extension regresses" signature as every prior lane, now at 12 steps instead of 8. So anchor staleness was *one* real cause of the 8-step regression, and iterated re-anchoring is the right way to squeeze a second chunk -- but GRPO sharpening still compounds underneath and the ceiling arrives one chunk later. The usable recipe: heavy blend + at most TWO 4-step chunks with a re-anchor between them, gated on both axes; never take a third. The campaign result (chunk 2, `vote6_rl-44a568d0`, greedy 30%/sampled 65%) is registered but not promoted; sampled 65% is below the 70% base, so the SFT base still ships. The completion lever remains SFT data composition.

**Wide-bench verification (July 16, 2026):** before letting the chunk-2 "best greedy ever" inform anything, `vote6_rl-44a568d0` was re-benched solo at 50+50 games (`chess_trainer.wide_bench`, run `widebench_vote6_rl-44a568d0`, no other Tinker lanes active):

| policy | 20-game gate | 50-game wide bench |
|---|---|---|
| greedy comp / score / med forfeit | 30% / 0.00 / 29 | **16% / 0.00 / 38** |
| sampled comp / score / med forfeit | 65% / 0.00 / 46 | **46% / 0.01 / 47** |

**The gate numbers did not hold.** Greedy 30% was a small-sample peak (true value ~16%, still above the 10% base but far from a breakthrough), and sampled is ~46%, well below both the gate's 65% and the base's 70%. The wide bench confirms the standing verdict rather than softening it: chunk 2 traded sampled for greedy just like every other lane, the per-chunk 20+20 gate merely failed to see it (±10% noise passed a real regression as "held within one game"). Consequences: (a) the checkpoint stays unpromoted and should NOT be used as a warm start; (b) the "two-chunk boost recipe" is downgraded — with the second chunk's gains now known to be largely noise, only attempt 5's single verified 4-step chunk remains supported; (c) future campaign gates on 20+20 games should treat a "both axes held" pass with suspicion and wide-bench any checkpoint before acting on it. Registry metrics updated (`metrics.wide_bench`) and the label corrected. This is the same lesson as attempt 4's noisy-peak resume, now measured directly.

## Attempt 7: the vote5 recipe on the 10M base (one 4-step heavy-blend chunk)

The single verified vote-preserving RL result is attempt 5's ONE 4-step chunk at the ~50/50 rehearsal mix (wide-bench confirmed: greedy 10% -> 22% with sampled 70% -> 62% on 50+50 games); every extension lost the sampled axis. This attempt re-runs exactly that recipe from the stronger 10M SFT base (`scale10m_sft-2e7157aa`, the final training state -- the step-56,696 best-trajectory checkpoint has only sampler weights left, so it cannot seed RL) to test whether the one-chunk gain *stacks*. Baselines are the warm start's 50+50 wide bench, passed via VOTE_BASE_GREEDY / VOTE_BASE_SAMPLED; the rehearsal anchor is rebuilt from the 10M sampler. ONE chunk, then stop. Isolated `vote7_` prefix; pinned default untouched.

| chunk | steps total | greedy comp | greedy score | greedy med forfeit | sampled comp | sampled score | sampled med forfeit | verdict |
|---|---|---|---|---|---|---|---|---|
| base | 0 | 30% | - | - | 66% | - | - | warm start (50+50 wide bench) |
| 1 | 4 | 30% | 0.00 | 52.0 | 45% | 0.00 | 76.0 | SAMPLED REGRESSION -- stop |

**Outcome:** NEGATIVE RESULT -- best chunk 1 (4 steps): greedy 30% (base 30%), sampled 45% (base 66%, keep >= 70%). Registered as `Vote-preserving RL v7 (4 steps): greedy=30% sampled=45% -- negative result, base stays stronger`. Default untouched.

**Wide-bench verification (July 20, 2026):** per the standing rule (never act on a 20+20 gate), `vote7_rl-e2802b77` was re-benched solo at 50+50 games (run `widebench_vote7_rl-e2802b77`, no other Tinker lanes active), against the warm start's own 50+50 baseline (`widebench_scale10m_sft-2e7157aa`: greedy 30% mfp 53, sampled 66% mfp 73 — itself a correction of the 20-game trajectory numbers 20%/80%):

| policy | 20-game gate | 50-game wide bench | 10M base (50-game) |
|---|---|---|---|
| greedy comp / score / med forfeit | 30% / 0.00 / 52 | **26% / 0.02 / 62** | 30% / 0.06 / 53 |
| sampled comp / score / med forfeit | 45% / 0.00 / 76 | **74% / 0.02 / 117** | 66% / 0.04 / 73 |

**Verdict: the one-chunk recipe does NOT stack on the 10M base.** Both directions of the 20-game gate were noise: the alarming sampled 45% was really 74% (fine), but the vote5-style greedy gain simply never happened — greedy 26% vs base 30% is a wash within one noise notch, where the same recipe moved greedy 10% -> 22% on the 2M base. Sampled 74% vs 66% and the much later forfeits (median 117 vs 73 sampled, 62 vs 53 greedy) suggest a mild survival benefit at zero greedy cost, i.e. the chunk was harmless but not the greedy lever it was on the weaker base. Interpretation: the heavy-blend window bought "free" greedy on the 2M base because that base under-expressed what its SFT data already encoded; the 10M base has already cashed that in, so RL has nothing cheap left to surface (consistent with the literature note that RL can't exceed what SFT encoded). **The RL lane stays closed for stronger bases: the completion lever remains SFT data composition and scale.** `vote7_rl-e2802b77` stays unpromoted; registry `metrics.wide_bench` recorded and the label corrected to the wide-bench numbers.

## Attempt 8: the outcome/completion reward on the 10M base (one 4-step heavy-blend chunk)

Attempt 7 showed per-move cp-loss RL has nothing left to surface on the 10M base (wide bench: greedy 26% vs base 30%, sampled 74% vs 66% -- a wash). This attempt keeps attempt 7's rig byte-for-byte (one 4-step ~50/50 heavy-blend chunk from the 10M final training state `scale10m_sft-2e7157aa`, rehearsal anchor rebuilt from the 10M sampler, boundary gating) and swaps in the ONE untested lever aimed directly at the completion wall: the **outcome/completion-aware reward** (`RL_OUTCOME_REWARD=1`, weight 0.5, 8-ply greedy self-continuation) -- a move is credited for leading into a position the model can sustain legally to a game end (legal end > survive > early forfeit), blended with cp-loss. Baselines are the warm start's 50+50 wide bench (greedy 30% mfp 53, sampled 66% mfp 73); the 20+20 gate is a stop signal only -- the verdict comes from a 50+50 wide bench regardless. ONE chunk, then stop. Isolated `vote8_` prefix; pinned default untouched.

| chunk | steps total | greedy comp | greedy score | greedy med forfeit | sampled comp | sampled score | sampled med forfeit | verdict |
|---|---|---|---|---|---|---|---|---|
| base | 0 | 30% | - | - | 66% | - | - | warm start (50+50 wide bench) |
| 1 | 4 | 40% | 0.05 | 65.0 | 65% | 0.07 | 66.0 | continue |

**Outcome (20+20 gate):** greedy 40% (base 30%), sampled 65% (base 66%). The auto-label read this as a negative result off the noisy gate — corrected by the wide bench below.

**Wide-bench verification (July 20, 2026):** per the standing rule (never act on a 20+20 gate), `vote8_rl-c2055fdf` was re-benched solo at 50+50 games (run `widebench_vote8_rl-c2055fdf`, no other Tinker lanes active), against the warm start's own 50+50 baseline (`scale10m_sft-2e7157aa`: greedy 30% mfp 53, sampled 66% mfp 73):

| policy | 20-game gate | 50-game wide bench | 10M base (50-game) |
|---|---|---|---|
| greedy comp / score / med forfeit | 40% / 0.05 / 65 | **40% / 0.01 / 61** | 30% / 0.06 / 53 |
| sampled comp / score / med forfeit | 65% / 0.07 / 66 | **76% / 0.08 / 93** | 66% / 0.04 / 73 |

**Verdict: POSITIVE — the outcome/completion reward is the first RL lever to move the 10M base, and it moves BOTH axes at once.** Greedy 40% vs base 30% (+10 pts, well past one noise notch and reproduced across gate and wide bench), sampled 76% vs base 66% (+10 pts, no vote erosion), and later forfeits on both policies (median 61 vs 53 greedy, 93 vs 73 sampled) — the game-finishing signal shows up exactly where it was aimed. This is the sharp contrast with attempt 7: per-move cp-loss RL had nothing left to surface on the 10M base (greedy 26% vs 30%, a wash), but optimizing *completion itself* found a real gain. Interpretation: on a strong base, RL has no cheap per-move quality left to recover, but the base still under-expresses full-game survival — an objective aligned with the actual wall (finish the game legally, greedily) can still surface it. **The outcome-reward lever STAYS OPEN** (a rare positive against the otherwise-closed RL lane) and is the recommended RL recipe for future strong bases. `vote8_rl-c2055fdf` is registered with wide-bench metrics and the corrected label.

**Promotion (July 20, 2026):** the checkpoint was merged to full bf16 weights (lm_head LoRA included), uploaded to Fireworks as `sample-91a86f1f2bcb`, and deployed on a dedicated GPU. The Fireworks copy is registered as `rl-` stage entry with a `fireworks://` pointer and **promoted to the registry default** — the second RL checkpoint to ship, and the strongest measured engine overall (wide bench: greedy 40% / sampled 76% vs the 10M base's 30% / 66%). The Tinker sampler entry stays for resume/eval.

## Attempt 9: does the outcome reward stack? Chunk 2 from vote8 (re-anchored)

Attempt 8 was the first RL lever ever to move the 10M base, and it moved BOTH axes on the 50+50 wide bench (greedy 30% -> 40%, sampled 66% -> 76%, later forfeits on both). Every previous "extension regresses" wall was measured under cp-loss rewards, which add no new information; the outcome reward generates fresh rollouts of the *current* policy's failures each chunk, so it has a mechanistic reason to stack. This attempt runs ONE more 4-step heavy-blend outcome-reward chunk warm-started from the vote8 result state (`vote8_rl-c2055fdf`), with the rehearsal anchor REBUILT from the vote8 sampler (the re-anchoring pattern that bought vote6 its second chunk). Baselines are vote8's own 50+50 wide bench (greedy 40% mfp 61, sampled 76% mfp 93) -- the base is NOT re-measured. The 20+20 gate is a stop signal only; the verdict comes from a 50+50 wide bench regardless. ONE chunk, then stop. Isolated `vote9_` prefix; pinned default untouched.

| chunk | steps total | greedy comp | greedy score | greedy med forfeit | sampled comp | sampled score | sampled med forfeit | verdict |
|---|---|---|---|---|---|---|---|---|
| base | 0 | 40% | - | - | 76% | - | - | warm start (50+50 wide bench) |
| 1 | 4 | 40% | 0.15 | 62.0 | 75% | 0.30 | 97.0 | continue |

**Outcome (20+20 gate):** greedy 40% (base 40%), sampled 75% (base 76%) — the gate said "both axes held". The wide bench below shows the gate misled on greedy, again.

**Wide-bench verification (July 20, 2026):** per the standing rule (never act on a 20+20 gate), `vote9_rl-f39c7cdd` was re-benched solo at 50+50 games (run `widebench_vote9_rl-f39c7cdd`, no other Tinker lanes active), against vote8's own 50+50 wide bench as the baseline:

| policy | 20-game gate | 50-game wide bench | vote8 base (50-game) |
|---|---|---|---|
| greedy comp / score / med forfeit | 40% / 0.15 / 62 | **24% / 0.07 / 52.5** | 40% / 0.01 / 61 |
| sampled comp / score / med forfeit | 75% / 0.30 / 97 | **82% / 0.12 / 93** | 76% / 0.08 / 93 |

**Verdict: the outcome reward does NOT stack — chunk 2 regresses just like every cp-loss lane did.** Greedy gave back the entire attempt-8 gain and more (40% -> 24%, below even the 10M base's 30%; earlier forfeits too, mfp 61 -> 52.5), while sampled drifted up (76% -> 82%, within ~one noise notch). That is the classic GRPO greedy/sampled trade reasserting itself in one 4-step chunk, despite the fresh re-anchor from the vote8 sampler and despite the reward generating new rollouts of the current policy's failures each step — the mechanistic "fresh information" argument did not save it. The 20+20 gate misled once more (said greedy 40% held; the truth was 24%), re-confirming the wide-bench-before-acting rule. Consequences: (a) **the outcome-reward recipe is ONE chunk from a fresh strong SFT base, then stop** — it is a one-time correction, not a repeatable ladder; (b) this also answers the gated follow-ups: a longer-horizon second chunk is not worth trying from vote8, and a future 30M finisher should get exactly one chunk; (c) `vote9_rl-f39c7cdd` stays unpromoted and must NOT be used as a warm start; vote8 (`vote8_rl-c2055fdf`, greedy 40% / sampled 76%) remains the strongest measured checkpoint. Registry label corrected to the wide-bench numbers; `metrics.wide_bench` recorded. Default untouched.

## Attempt 10: horizon targeting -- aim the outcome reward at where forfeits actually happen

Vote8/9's outcome reward used an 8-ply rollout window, which only "sees" forfeits ~4 moves ahead -- but after vote8 the median forfeit is at ply 61 (greedy) / 93 (sampled): the reward was patching failures far short of where they now live. Vote9 (the same 8-ply recipe, chunk 2 from vote8) regressed greedy 40% -> 24%; the open question is whether the *horizon*, not the chunk count, is what ran out. This attempt re-runs vote9's exact rig (one 4-step heavy-blend outcome-reward chunk from the vote8 result state `vote8_rl-c2055fdf`, rehearsal anchor rebuilt from the vote8 sampler, outcome weight 0.5 UNCHANGED so the horizon is the only variable) with two knobs re-tuned at the failure zone: `RL_OUTCOME_ROLLOUT_PLIES=24` (3x continuation window; rollout cost scales linearly and is measured) and `RL_PREFIX_MAX_PLIES=100` (on-policy harvesting follows the forfeit frontier past ply 60). Baselines are vote8's own 50+50 wide bench (greedy 40% mfp 61, sampled 76% mfp 93). The 20+20 gate is a stop signal only; the verdict comes from a 50+50 wide bench vs vote9's same-step-count 8-ply result (greedy 24%, sampled 82%). ONE chunk, then stop. Isolated `vote10_` prefix; pinned default untouched.

| chunk | steps total | greedy comp | greedy score | greedy med forfeit | sampled comp | sampled score | sampled med forfeit | verdict |
|---|---|---|---|---|---|---|---|---|
| base | 0 | 40% | - | - | 76% | - | - | warm start (50+50 wide bench) |
| 1 | 4 | 40% | 0.03 | 56.0 | 70% | 0.00 | 98.5 | continue |

**Outcome:** NEGATIVE RESULT -- best chunk 1 (4 steps): greedy 40% (base 40%), sampled 70% (base 76%, keep >= 70%). Registered as `Vote-preserving RL v10 (4 steps): greedy=40% sampled=70% -- negative result, base stays stronger`. Default untouched.

**Rollout cost (the horizon knob's price):** the 3x continuation window (8 -> 24 plies) plus the deeper harvest (plies 0-100 vs 0-60) barely moved wall clock: the whole 4-step chunk ran in ~25 min of training (~6.3 min/step) and ~41 min end-to-end including the 20+20 gate, vs vote8's ~45 min with the 8-ply window. Continuations are stepped in lockstep and batched, so the extra plies ride existing round-trips -- the horizon knob is cheap; it just isn't effective.

**Wide-bench verification (July 20, 2026):** per the standing rule, `vote10_rl-f91f5d8d` was re-benched solo at 50+50 games (run `widebench_vote10_rl-f91f5d8d`, no other Tinker lanes active), against vote8's 50+50 wide bench as the baseline and vote9 (the same-step-count 8-ply recipe) as the comparison arm:

| policy | 20+20 gate | 50-game wide bench | vote9 (8-ply, 50-game) | vote8 base (50-game) |
|---|---|---|---|---|
| greedy comp / score / med forfeit | 40% / 0.03 / 56 | **30% / 0.02 / 72** | 24% / 0.07 / 52.5 | 40% / 0.01 / 61 |
| sampled comp / score / med forfeit | 70% / 0.00 / 98.5 | **70% / 0.11 / 81** | 82% / 0.12 / 93 | 76% / 0.08 / 93 |

**Verdict: horizon targeting does NOT rescue chunk 2 -- the regression is the chunk, not the window.** Greedy gave back a quarter of the vote8 gain (40% -> 30%; vote9's 8-ply version gave back even more, to 24%) and sampled slipped within noise (76% -> 70%). Reading the two arms together: pointing the reward at the actual failure zone (median forfeit ply 61/93) softened the greedy damage vs the 8-ply recipe (30% vs 24%, and clearly later greedy forfeits: mfp 72 vs 52.5 -- the deeper window IS visible in where the model dies) but it did not turn chunk 2 positive on either axis. The failure mode is the second chunk itself -- GRPO sharpening past the one free correction -- not the reward's sight distance. The 20+20 gate misled on greedy yet again (said 40% held; truth 30%). Consequences: (a) the standing recipe is unchanged -- **ONE outcome-reward chunk from a fresh strong SFT base, 8-ply window is fine, then stop**; (b) don't spend further chunks tuning outcome-reward knobs from vote8 -- the wall is chunk count, and the next real lever is SFT data (scale/composition); (c) `vote10_rl-f91f5d8d` stays unpromoted and must NOT be used as a warm start; vote8 (`vote8_rl-c2055fdf`, greedy 40% / sampled 76%) remains the strongest measured checkpoint and the pinned default. Registry label set from the wide-bench numbers; `metrics.wide_bench` recorded. Default untouched.

## Attempt 11: the 30M finisher -- does the outcome-reward one-chunk recipe generalize to a second strong base?

Vote8's outcome-reward chunk is the only RL lever that ever moved a strong base, and it moved BOTH axes (10M base: greedy 30% -> 40%, sampled 66% -> 76% on 50+50). If the same one-chunk recipe reproduces on the 30M endgame-weighted base, it graduates from a one-off result to a standard "finisher" stage for every future SFT checkpoint. This attempt runs vote8's rig byte-for-byte (one 4-step ~50/50 heavy-blend chunk, `RL_OUTCOME_REWARD=1` w=0.5 @ 8 plies -- vote10 showed the wider horizon is not the winner -- boundary gating) from the scale30m final-epoch training state (`scale30m_sft-1a6511f0`, the only trainable 30M state; the 147,712 trajectory winner has sampler weights only and cannot seed training), rehearsal anchor rebuilt from the 30M sampler. Baselines are the warm start's own 50+50 wide bench via VOTE_BASE_GREEDY / VOTE_BASE_SAMPLED (launch refuses without them). The 20+20 gate is a stop signal only; the verdict comes from the inline 50+50 wide bench -- and the result is only a strongest-engine candidate if it also beats the 30M trajectory winner `scale30m_sft-9af9e813` (50+50: greedy 46% / match 0.13, vote 68% / 0.16). ONE chunk, then stop. Isolated `vote11_` prefix; pinned default untouched.

| chunk | steps total | greedy comp | greedy score | greedy med forfeit | sampled comp | sampled score | sampled med forfeit | verdict |
|---|---|---|---|---|---|---|---|---|
| base | 0 | 26% | - | - | 56% | - | - | warm start (50+50 wide bench) |
| 1 | 4 | 45% | 0.05 | 79.0 | 65% | 0.12 | 95.0 | goal met |

**Outcome (20+20 gate, provisional):** best chunk 1 (4 steps): greedy 45%, sampled 65%. The gate is a stop/continue signal only -- the verdict below comes from the 50+50 wide bench. Registered as `vote11_rl-da33bc09` (wide bench pending). Default untouched.

**Final verdict (50+50 wide bench):** SUCCESS -- best chunk 1 (4 steps): greedy 48% (gate said 45%; base 26%), sampled 78% (gate said 65%; base 56%). Registry label set from the wide-bench numbers: `Vote-preserving RL v11 (4 steps): greedy=48% sampled=78% (50+50 wide bench)`. Default untouched.

**Generalization answer: YES -- the finisher reproduces on a second, stronger base, and the effect is LARGER (+22/+22 pts vs vote8's +10/+10).** Greedy 26% -> 48% (0.07 -> 0.11 match, median forfeit 61 -> 74.5) and sampled 56% -> 78% (0.05 -> 0.11, mfp 101 -> 93) -- both axes up far past noise, no vote erosion, later greedy forfeits. Two supporting observations: (a) the 30M base's own 50+50 baseline (26%/56%) came in far below its 20-game final-epoch numbers (35%/80%) -- the wide-bench-baseline rule saved this verdict from being unmeasurable; (b) the bigger delta is consistent with the mechanism: the endgame-weighted 30M base encodes MORE latent full-game ability that plain SFT under-expresses, so the completion objective has more to surface. The one-chunk outcome-reward recipe is hereby a **standard finisher stage** for every future strong SFT base: measure the base 50+50, run ONE 4-step heavy-blend chunk (rehearsal anchor rebuilt from the base's own sampler, outcome w=0.5 @ 8 plies, boundary gating), wide-bench, stop. `vote11_rl-da33bc09` (greedy 48% / sampled 78%) also beats the 30M trajectory winner `scale30m_sft-9af9e813` (46% / 68%) on both completion axes -- it is the **new strongest-engine candidate for serving** (promotion deliberately out of scope here; the default remains `rl-fc3dca2a`, the Fireworks vote8 merge at greedy 40% / sampled 76%).

**Promotion (July 24, 2026):** the vote11 sampler was merged to full bf16 weights (lm_head LoRA included), uploaded to Fireworks as `sample-e7c87e8a7f96`, and deployed on a dedicated H100 (scale-to-zero after READY). The Fireworks copy is registered as `rl-03569907` with a `fireworks://` pointer and **promoted to the registry default** — the third RL checkpoint to ship and the strongest measured engine overall (wide bench: greedy 48% / sampled 78%, vs the previous default vote8 merge at 40% / 76%). The Tinker sampler entry `vote11_rl-da33bc09` stays for resume/eval.
## Attempt 12: does chunk 2 regress from a STRONGER base too? One more chunk from vote11

Every prior stacking test (vote9's 8-ply chunk 2, vote10's 24-ply horizon variant) regressed greedy on the 50+50 wide bench -- but both stacked on the 10M-based vote8 (greedy 40%). Vote11's finisher on the 30M base is much stronger (greedy 48% / sampled 78%, +22/+22 over its base) and the "one chunk, stop" rule has never been tested from a base this strong. This attempt runs EXACTLY one more 4-step heavy-blend outcome-reward chunk (vote8's rig byte-for-byte, w=0.5 @ 8 plies, boundary gating) warm-started from the vote11 final training state (`vote11_rl-da33bc09`), rehearsal anchor REBUILT from the vote11 sampler (the re-anchoring pattern). Baselines are vote11's own 50+50 wide bench (greedy 48% mfp 74.5, sampled 78% mfp 93) via VOTE_BASE_GREEDY / VOTE_BASE_SAMPLED -- the base is NOT re-measured. The warm start is deliberately an RL result, so the launcher sets VOTE_ALLOW_STACKING=1 -- the guard's evidence is exactly what this attempt re-tests. The 20+20 gate is a stop signal only; the verdict (add / hold / regress, per axis) comes from the inline 50+50 wide bench. ONE chunk, then stop -- regardless of result. Isolated `vote12_` prefix; pinned default untouched.

| chunk | steps total | greedy comp | greedy score | greedy med forfeit | sampled comp | sampled score | sampled med forfeit | verdict |
|---|---|---|---|---|---|---|---|---|
| base | 0 | 48% | - | - | 78% | - | - | warm start (50+50 wide bench) |
| 1 | 4 | 35% | 0.05 | 57.0 | 75% | 0.17 | 91.0 | continue |

**Outcome (20+20 gate, provisional):** best chunk 1 (4 steps): greedy 35%, sampled 75%. The gate is a stop/continue signal only -- the verdict below comes from the 50+50 wide bench. Registered as `vote12_rl-aa1d5136` (wide bench pending). Default untouched.

**Final verdict (50+50 wide bench):** NEGATIVE RESULT -- best chunk 1 (4 steps): greedy 42% (gate said 35%; base 48%), sampled 76% (gate said 75%; base 78%). Registry label set from the wide-bench numbers: `Vote-preserving RL v12 (4 steps): greedy=42% sampled=76% (50+50 wide bench) -- negative result, base stays stronger`. Default untouched.

**Blunder-rate baseline (2026-07-25, vote11_rl-da33bc09, 50+50 wide bench):** the completion benches now grade every model-played legal move for cp-loss vs Stockfish best (blunder = >=100cp, severe = >=300cp; fallback-rescued moves excluded per the honest-completion rule). The current champion's baseline: greedy — completion 36%, blunder rate 18.7%, severe 5.9% (2097 moves scored); sampled — completion 68%, blunder rate 21.9%, severe 7.2% (2525 moves scored). Recorded in the registry entry's `metrics.wide_bench` block; the anti-blunder curriculum measures against these numbers.

## Attempt 13: the mix finisher -- take the mix lineage's champion through the standard one-chunk stage

The mix-family checkpoints score sampled match 0.43-0.47 on the 50-game wide bench vs the shipped engine's 0.11, but the lineage has never received the standard finisher. This attempt runs vote8's rig byte-for-byte (one 4-step ~50/50 heavy-blend chunk, `RL_OUTCOME_REWARD=1` w=0.5 @ 8 plies, boundary gating) from the mixf_sft final training state (`mixf_sft-b6b6e54f`, the mix champion), rehearsal anchor rebuilt from the mixf sampler. Baselines are the champion's own 50+50 wide bench via VOTE_BASE_GREEDY / VOTE_BASE_SAMPLED (greedy 42% / sampled 92%). DUAL-FORMAT HAZARD: this is a terse+CoT checkpoint and RL runs under the terse prompt only -- the CoT interface must be benched before and after (native_eval mix_cot arm; mixed-RL interference collapsed the untouched interface before). The 20+20 gate is a stop signal only; the verdict comes from the inline 50+50 wide bench. ONE chunk, then stop. Isolated `vote13_` prefix; pinned default untouched.

| chunk | steps total | greedy comp | greedy score | greedy med forfeit | sampled comp | sampled score | sampled med forfeit | verdict |
|---|---|---|---|---|---|---|---|---|
| base | 0 | 42% | - | - | 92% | - | - | warm start (50+50 wide bench) |
| 1 | 4 | 60% | 0.33 | 80.5 | 95% | 0.35 | 32.0 | goal met |

**Outcome (20+20 gate, provisional):** best chunk 1 (4 steps): greedy 60%, sampled 95%. The gate is a stop/continue signal only -- the verdict below comes from the 50+50 wide bench. Registered as `vote13_rl-70d59c16` (wide bench pending). Default untouched.

**Final verdict (50+50 wide bench):** NEGATIVE RESULT -- best chunk 1 (4 steps): greedy 46% (gate said 60%; base 42%), sampled 86% (gate said 95%; base 92%). Registry label set from the wide-bench numbers: `Vote-preserving RL v13 (4 steps): greedy=46% sampled=86% (50+50 wide bench) -- negative result, base stays stronger`. Default untouched.

## Attempt 14: the commscale finisher -- the standard one-chunk outcome-reward stage on the commentary-scale SFT winner (task #279)

The production continuation trained on ~1M fresh terse rows with the ~8% blend drawn from the ALL-SURVIVORS human-commentary CoT slice. This attempt applies vote8's rig byte-for-byte (one 4-step ~50/50 heavy-blend chunk, `RL_OUTCOME_REWARD=1` w=0.5 @ 8 plies, boundary gating) from that winner's final training state, rehearsal anchor rebuilt from its own sampler. Baselines are the winner's own 50+50 wide bench via VOTE_BASE_GREEDY / VOTE_BASE_SAMPLED. The 20+20 gate is a stop signal only; the verdict comes from the inline 50+50 wide bench. ONE chunk, then stop. Isolated `vote14_` prefix; pinned default untouched.

| chunk | steps total | greedy comp | greedy score | greedy med forfeit | sampled comp | sampled score | sampled med forfeit | verdict |
|---|---|---|---|---|---|---|---|---|
| base | 0 | 62% | - | - | 96% | - | - | warm start (50+50 wide bench) |
| 1 | 4 | 80% | 0.45 | 72.0 | 90% | 0.47 | 36.5 | continue |

**Outcome (20+20 gate, provisional):** best chunk 1 (4 steps): greedy 80%, sampled 90%. The gate is a stop/continue signal only -- the verdict below comes from the 50+50 wide bench. Registered as `vote14_rl-fbf46f59` (wide bench pending). Default untouched.

**Final verdict (50+50 wide bench):** SUCCESS -- best chunk 1 (4 steps): greedy 64% (gate said 80%; base 62%), sampled 98% (gate said 90%; base 96%). Registry label set from the wide-bench numbers: `Vote-preserving RL v14 (4 steps): greedy=64% sampled=98% (50+50 wide bench)`. Default untouched.

**Promotion decision (July 29, 2026): DON'T PROMOTE.** vote14 got its own shipped-policy measurements (always-score wide bench, 50 games + Elo ladder, 50 games/rung):

| checkpoint | always-score completion / match | blunder / severe | Elo (95% CI) |
|---|---|---|---|
| `vote14_rl-fbf46f59` (candidate) | 100% / 0.51 | 17.5% / 5.1% | 1346 (1293–1398) |
| `mixf_fw-381e94c3` (shipped default) | 100% / 0.50 | 17.0% / 4.8% | 1296 (1243–1348) |
| `commscale_sft-bf6c5d9c` (vote14's SFT parent) | 100% / 0.64 | 17.3% / 5.9% | 1375 (1323–1427) |

Against the shipped default, vote14 is a wash (match 0.51 vs 0.50; Elo CIs overlap heavily) — no case to swap deployments. More telling: vote14 is **weaker than its own SFT parent under the shipped policy** (match 0.51 vs 0.64, Elo 1346 vs 1375) even though it won both wide-bench axes (greedy 64%>62%, sampled 98%>96%). The outcome-reward finisher optimizes unassisted greedy/sampled completion, and those gains do NOT transfer to the always-score argmax-legal policy the app actually plays — under always-score, completion is already saturated at 100% and the finisher's distribution sharpening costs move quality. Lesson: **the one-chunk finisher's verdict bench (greedy/sampled wide bench) is not the promotion bench; always-score match + Elo is.** The pinned default stays `mixf_fw-381e94c3`; the strongest measured engine under the shipped policy is `commscale_sft-bf6c5d9c`, whose promotion (merge + Fireworks deploy) is a separate decision.
