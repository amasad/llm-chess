"""
vote_campaign -- gated RL chunks that must not erase sampled survival
---------------------------------------------------------------------

**WHERE THE LANE STANDS (July 2026, after eight attempts).** The per-move
cp-loss RL lane is CLOSED: attempts 1-4 (diversity knobs, vote-aware reward,
mass-covering rehearsal anchor + boundary gating, greedy-first lane) all
traded one completion axis for the other; attempt 5's correctly-dosed ~50/50
heavy blend bought ONE free 4-step chunk on the 2M base (wide-bench verified,
promoted -- the live engine); attempt 6's re-anchored second chunk was a
20-game-gate mirage (wide bench: both axes down); and attempt 7 proved the
heavy-blend chunk does NOT stack on the stronger 10M base (greedy 26% vs base
30% -- a wash; RL can't exceed what SFT encoded). But the **outcome-reward
lever is OPEN**: attempt 8 kept attempt 7's rig and swapped the objective to
the outcome/completion-aware reward (``RL_OUTCOME_REWARD=1``: 8-ply greedy
self-continuation scored by the rules of chess, legal end > survive > early
forfeit, blended 50/50 with cp-loss) and became the FIRST RL lever to move
the 10M base -- greedy 30% -> 40%, sampled 66% -> 76% on the 50+50 wide
bench, both axes up. One measurement, one chunk; stacking untested. See
``VOTE_RL_CAMPAIGN.md`` (the source of truth) and walkthrough chapter 14.
The bulk completion lever remains SFT data composition; verdicts come from
50+50 wide benches only, never a 20+20 gate.

The app ships a best-of-N sampled majority-vote policy, not greedy. A previous
cp-loss RL run nudged greedy up while collapsing the shipped policy (sampled
completion 5% -> 0%): GRPO sharpened the distribution onto one argmax move and
starved the vote of legal variety. The campaign originally ran RL from the
then-strongest SFT base (`scale2m_sft-addce69c`: greedy 10%, sampled 70%);
attempts 7-8 warm-start from the 10M base (`scale10m_sft-2e7157aa`: greedy
30%, sampled 66% on the 50+50 wide bench). The recipe is built to *preserve
the vote*:

* entropy/diversity bonus engaged from step 0 (rl_entropy_coef ~0.03 -- the
  knob that broke the wing-pawn collapse) plus a wider exploration temperature,
  so the policy is paid for keeping probability mass spread instead of
  collapsing onto the greedy-best move;
* conservative LR (2e-5, half the usual 4e-5) -- the base is the asset; we are
  trying to nudge greedy legality without bulldozing the distribution;
* on-policy position harvesting from the model's own games, from ply 0, with a
  wide per-step pool (fresh positions every step, never a recycled batch);
* rewards graded by centipawn-loss-vs-best (the discriminative signal), never
  resulting-position win probability.

After EVERY chunk it runs the both-policies benchmark (20 greedy + 20 sampled
games vs Stockfish skill 0) and appends the pair side by side to the campaign
log, so a sampled regression is caught mid-run. The campaign *stops itself*
when the shipped sampled policy regresses below a floor instead of continuing
blind. The 20+20 gate is a stop/continue signal ONLY: after the final gate the
driver registers the result as "wide bench pending", runs the 50+50 wide bench
inline (``VOTE_WIDE_BENCH_GAMES``, 0 = defer to a manual Wide Bench run), and
writes the registry label + verdict from those numbers -- never from the gate. All checkpoints live under the isolated ``vote_`` prefix; the pinned
registry default is never touched.

Runs are launched through arm-file-guarded workflows (e.g. "Vote8 Outcome
RL"); a manual re-run for the record (spends real money) looks like::

    VOTE_ATTEMPT=8 PYTHONPATH=chess-trainer python -u -m chess_trainer.vote_campaign
"""

from __future__ import annotations

import json
import os

# Which attempt of the vote-preserving campaign this run is:
#   1 -- the original recipe: diversity levers only (entropy, low LR, explore T,
#        on-policy from ply 0). Ran to a NEGATIVE result: sampled 70% -> 55%.
#   2 -- adds the vote-aware reward (RL_VOTE_REWARD=1): GRPO candidates are graded
#        by playing continuations under the *shipped sampled majority-vote policy*
#        itself, so the reward directly scores the thing attempt 1 eroded. Runs
#        under its own vote2_ prefix so it never resumes attempt 1's degraded
#        frontier.
#   3 -- the mass-covering anchor (literature-directed; see
#        .agents/memory/rl-diversity-literature.md). Attempts 1-2 proved rollout
#        proxies can't stop GRPO sharpening the distribution, so this attempt
#        anchors the *distribution itself*: a rehearsal NLL term on static
#        samples pre-drawn from the frozen scale2m warm-start (generator-based
#        forward-KL -- mass-covering, NOT the mode-seeking reverse-KL), applied
#        only on positions the reference handles well, plus boundary gating that
#        drops GRPO groups the policy already solves. The vote-aware reward is
#        dropped (it was the attempt-2 lever and still decayed). Also stops on a
#        *degrading trend* (2 consecutive sampled declines), not only the floor.
#   4 -- the GREEDY lane: attempts 1-3 all traded sampled for greedy, but
#        attempt 3 also produced the best greedy ever (20%) with ZERO collapsed
#        groups -- the anchor+gate pair looks like working collapse insurance.
#        This attempt flips the objective: resume from attempt 3's frontier and
#        optimize GREEDY completion as the primary signal. The sampled floor is
#        dropped (sampled is recorded, not gated); instead the campaign stops on
#        a greedy degrading trend OR a mode-collapse kill switch (wing-pawn
#        candidate fraction / collapsed-group rate from the RL step diagnostics).
#        Ran to a NEGATIVE result: greedy 20% -> 5% in 8 steps (lost BOTH axes).
#   5 -- the HEAVY BLEND: attempt 3's anchor was mechanically sound (blended
#        every step, gating live, zero collapse) but under-dosed -- 16 rehearsal
#        pairs at weight 0.2 cannot outweigh ~112 GRPO datums sharpening the
#        distribution. The literature's forward-KL rehearsal results used far
#        larger mix ratios. This last, cheap experiment doses the anchor to a
#        ~50/50 SFT-RL mix (RL_REHEARSAL_WEIGHT=1.0, RL_REHEARSAL_BATCH=112 ~=
#        the GRPO datum count) and benches every 4 steps instead of 8 so a
#        failure costs half as much. Back on the vote-preserving lane (primary
#        signal = sampled), warm-started from the clean scale2m SFT base. If
#        this also erodes sampled completion, the RL lane is definitively
#        closed: buy completion with SFT data instead.
#   6 -- ITERATED RE-ANCHORING: attempt 5's heavy blend produced the first
#        clean RL gain (4 steps: greedy 10%->20%, sampled held at 70%) but
#        extending the SAME run to 8 steps regressed (sampled ->55%).
#        Hypothesis: the regression is *staleness*, not a hard ceiling -- the
#        rehearsal anchor is built once from the pre-RL policy, so after ~4
#        steps it drags the moved policy backward while GRPO keeps sharpening.
#        This attempt chains short 4-step chunks and REBUILDS the rehearsal
#        anchor from the *current* chunk checkpoint between chunks (the ReST /
#        iterative-RLHF pattern). The on-policy position pool already refreshes
#        every step from the current weights (RL_ONPOLICY=1), so positions are
#        never stale by construction. Each chunk is gated on BOTH axes vs the
#        previous checkpoint (improve or hold within noise on greedy AND
#        sampled; sampled is the primary trend axis); the first failed gate
#        stops the campaign and the LAST PASSING checkpoint is the result. The
#        blend recipe itself is frozen at attempt 5's proven config -- only the
#        between-chunk refresh is new.
#   7 -- VOTE5 ON THE 10M BASE: the single verified recipe (attempt 5's one
#        4-step heavy-blend chunk, wide-bench confirmed: greedy 10%->22%,
#        sampled 70%->62% on 50+50) re-run from the stronger 10M SFT base to
#        test whether the one-chunk gain *stacks*. ONE chunk only -- every
#        extension (8 steps, second chunks, re-anchored chunks) eventually
#        lost the sampled axis. Warm start: the scale10m final training state
#        (the best-trajectory step-56,696 checkpoint has only sampler weights;
#        its rolling training state was overwritten, so it cannot seed RL).
#        Baselines come from a 50+50 wide bench of the warm start, passed in
#        via VOTE_BASE_GREEDY / VOTE_BASE_SAMPLED.
#   8 -- OUTCOME REWARD ON THE 10M BASE: attempt 7 proved per-move cp-loss RL
#        has nothing left to surface on the 10M base (greedy 26% vs 30%,
#        sampled 74% vs 66% on 50+50 -- a wash). The one untested lever aimed
#        at the actual wall (finishing games) is the outcome/completion-aware
#        reward (RL_OUTCOME_REWARD=1): a greedy self-continuation term that
#        credits a move for leading somewhere the model can sustain legally to
#        a game end (legal end > survive > early forfeit), blended 50/50 with
#        cp-loss. Same rig as attempt 7 otherwise: ONE 4-step heavy-blend
#        chunk from the 10M final training state, rehearsal anchor from the
#        10M sampler, boundary gating, wide-bench baselines via
#        VOTE_BASE_GREEDY / VOTE_BASE_SAMPLED.
#   9 -- DOES THE OUTCOME REWARD STACK? Attempt 8 was the first RL lever to
#        move the 10M base, and it moved BOTH axes on the 50+50 wide bench
#        (greedy 30% -> 40%, sampled 66% -> 76%, later forfeits on both).
#        Every previous "extension regresses" wall was measured under cp-loss
#        rewards, which add no new information; the outcome reward generates
#        fresh rollouts of the *current* policy's failures each chunk, so it
#        has a mechanistic reason to stack. This attempt runs ONE more 4-step
#        heavy-blend outcome-reward chunk, warm-started from the vote8 result
#        state, with the rehearsal anchor REBUILT from the vote8 sampler (the
#        re-anchoring pattern that bought vote6 its second chunk). Baselines
#        are vote8's own 50+50 wide bench (greedy 40%, sampled 76%) via
#        VOTE_BASE_GREEDY / VOTE_BASE_SAMPLED -- never re-measure the base.
#        The 20+20 gate is a stop signal only; the verdict comes from a 50+50
#        wide bench regardless. ONE chunk, then stop.
#  10 -- HORIZON TARGETING: aim the outcome reward at where forfeits actually
#        happen. Vote8/9 used an 8-ply rollout window, which only "sees"
#        forfeits ~4 moves ahead -- but after vote8 the median forfeit is at
#        ply 61 (greedy) / 93 (sampled), far beyond the window. Vote9 (same
#        8-ply recipe, chunk 2 from vote8) regressed greedy 40% -> 24%; the
#        open question is whether the *horizon*, not the chunk count, is what
#        ran out. This attempt re-runs vote9's exact rig (one 4-step heavy-
#        blend outcome-reward chunk from the vote8 result state, rehearsal
#        anchor rebuilt from the vote8 sampler, weight 0.5 UNCHANGED so the
#        horizon is the only variable) with two knobs re-tuned at the failure
#        zone: RL_OUTCOME_ROLLOUT_PLIES=24 (3x window; continuations scale
#        sampling linearly -- step cost is measured and reported) and
#        RL_PREFIX_MAX_PLIES=100 (on-policy harvesting follows the forfeit
#        frontier past ply 60, per the completion-campaign rule: train from
#        ply 0, extend the far edge to where the model currently dies).
#        Baselines are vote8's 50+50 wide bench (greedy 40% mfp 61, sampled
#        76% mfp 93). The 20+20 gate is a stop signal only; the verdict comes
#        from a 50+50 wide bench vs vote9's same-step-count 8-ply result.
#        ONE chunk, then stop.
#  11 -- THE 30M FINISHER (generalization test): does the outcome-reward
#        one-chunk recipe reproduce on a SECOND strong base? Vote8 moved both
#        axes on the 10M base (greedy 30%->40%, sampled 66%->76% on 50+50);
#        vote9/10 proved it never stacks (chunk 2 always regresses) and that
#        the 8-ply window is fine (vote10's 24-ply horizon did not win). This
#        attempt runs vote8's exact rig ONCE from the 30M endgame-weighted
#        base: warm start = the scale30m final-epoch TRAINING STATE
#        (`scale30m_sft-1a6511f0` -- the ONLY trainable 30M state; the
#        trajectory winner `scale30m_sft-9af9e813` @147,712 exists only as
#        sampler weights and CANNOT seed training), rehearsal anchor rebuilt
#        from the 30M sampler, outcome reward w=0.5 @ 8 plies, boundary
#        gating, one 4-step heavy-blend chunk. Baselines MUST be the warm
#        start's own 50+50 wide bench via VOTE_BASE_GREEDY /
#        VOTE_BASE_SAMPLED (launch refuses without them -- never use
#        trajectory-peak 20-game numbers). 20+20 gate is a stop signal only;
#        the verdict comes from the inline 50+50 wide bench.
#  12 -- DOES CHUNK 2 REGRESS FROM A *STRONGER* BASE TOO? Every prior
#        stacking test (vote9 8-ply, vote10 24-ply horizon) regressed greedy
#        on the 50+50 wide bench -- but both stacked on the 10M-based vote8
#        (greedy 40%). Vote11's finisher on the 30M base is much stronger
#        (greedy 48% / sampled 78%, +22/+22 over its base) and the "one
#        chunk, stop" rule has never been tested from a base this strong.
#        This attempt runs EXACTLY one more 4-step heavy-blend outcome-reward
#        chunk (vote8's rig byte-for-byte, 8-ply window) warm-started from
#        the vote11 final training state, rehearsal anchor REBUILT from the
#        vote11 sampler (the re-anchoring pattern -- the anchor must track
#        the moved policy, not drag it back to the 30M reference). Baselines
#        MUST be vote11's own 50+50 wide bench (greedy 0.48 / sampled 0.78)
#        via VOTE_BASE_GREEDY / VOTE_BASE_SAMPLED -- never 20-game numbers.
#        The warm start is deliberately an RL result, so the launcher must
#        set VOTE_ALLOW_STACKING=1 (the guard's evidence is exactly what
#        this attempt re-tests). 20+20 gate is a stop signal only; the
#        verdict (add / hold / regress, per axis) comes from the inline
#        50+50 wide bench. ONE chunk, then stop -- regardless of result.
ATTEMPT = int(os.environ.get("VOTE_ATTEMPT", "2"))

# Attempt 4 is the greedy-primary lane (see the ATTEMPT table above); attempt 5
# returns to the vote-preserving lane with the heavy rehearsal blend.
GREEDY_LANE = ATTEMPT == 4

# Attempt 6 is the iterated mode: re-anchor the rehearsal corpus from the
# current checkpoint between chunks, gate every chunk on both axes.
ITERATED = ATTEMPT == 6 and os.environ.get("VOTE_ITERATED", "1") not in ("0", "false", "False")


def _setdefaults() -> None:
    """The campaign recipe, applied before any chess_trainer import reads env.

    Everything is a *default*: the workflow command (or a manual invocation) can
    override any knob without editing this file.
    """
    d = os.environ.setdefault
    if ATTEMPT >= 14:
        d("CKPT_PREFIX", f"vote{ATTEMPT}_")
        # THE COMMSCALE FINISHER (task #279): the standard one-chunk
        # outcome-reward stage applied to the commentary-scale production
        # continuation's SFT winner. Vote8's rig byte-for-byte -- one 4-step
        # ~50/50 heavy-blend chunk, outcome reward w=0.5 @ 8 plies, boundary
        # gating -- rehearsal anchor rebuilt from the commscale sampler.
        # Warm-start state/id and the 50+50 wide-bench baselines MUST come
        # from env (VOTE_INIT_STATE / VOTE_WARM_START_ID / VOTE_BASE_GREEDY /
        # VOTE_BASE_SAMPLED); there are no safe baked-in values before the
        # SFT run lands. Set VOTE_SAMPLED_FLOOR to base sampled minus ~6pts.
        d("RL_REHEARSAL_WEIGHT", "1.0")
        d("RL_REHEARSAL_BATCH", "112")
        d("RL_BOUNDARY_GATE", "1")
        d("VOTE_CHUNK_STEPS", "4")
        d("VOTE_CHUNKS", "1")
        d("RL_OUTCOME_REWARD", "1")
        d("RL_OUTCOME_WEIGHT", "0.5")
        d("RL_OUTCOME_ROLLOUT_PLIES", "8")
        d("RL_REHEARSAL_SAMPLER", "commscale_sft_sampler")
        d("RL_REHEARSAL_SOURCE", "commscale")
    elif ATTEMPT >= 13:
        d("CKPT_PREFIX", f"vote{ATTEMPT}_")
        # THE MIX FINISHER (task #244): vote8's rig byte-for-byte -- one
        # 4-step heavy-blend outcome-reward chunk -- applied for the first
        # time to the mix lineage's champion (`mixf_sft-b6b6e54f`, 50+50 wide
        # bench: greedy 42% / match 0.12, sampled 92% / match 0.47). The
        # rehearsal anchor is rebuilt from the champion's own sampler, per
        # the standard-finisher recipe.
        d("RL_REHEARSAL_WEIGHT", "1.0")
        d("RL_REHEARSAL_BATCH", "112")
        d("RL_BOUNDARY_GATE", "1")
        d("VOTE_CHUNK_STEPS", "4")
        d("VOTE_CHUNKS", "1")
        d("RL_OUTCOME_REWARD", "1")
        d("RL_OUTCOME_WEIGHT", "0.5")
        d("RL_OUTCOME_ROLLOUT_PLIES", "8")
        d("RL_REHEARSAL_SAMPLER", "mixf_sft_sampler")
        d("RL_REHEARSAL_SOURCE", "mixf")
        # Stop-signal floor scaled to the measured base (mixf's 50+50
        # sampled 92% minus the standard ~6pt erosion margin).
        d("VOTE_SAMPLED_FLOOR", "0.86")
    elif ATTEMPT >= 12:
        d("CKPT_PREFIX", f"vote{ATTEMPT}_")
        # Vote8's rig byte-for-byte -- one 4-step heavy-blend outcome-reward
        # chunk, 8-ply window (vote10 showed wider horizons don't help).
        d("RL_REHEARSAL_WEIGHT", "1.0")
        d("RL_REHEARSAL_BATCH", "112")
        d("RL_BOUNDARY_GATE", "1")
        d("VOTE_CHUNK_STEPS", "4")
        d("VOTE_CHUNKS", "1")
        d("RL_OUTCOME_REWARD", "1")
        d("RL_OUTCOME_WEIGHT", "0.5")
        d("RL_OUTCOME_ROLLOUT_PLIES", "8")
        # Chunk 2 of the vote11 ladder: the rehearsal anchor is REBUILT from
        # the vote11 sampler (the new pre-RL policy), so the anchor tracks
        # the moved policy instead of dragging it back to the 30M reference.
        d("RL_REHEARSAL_SAMPLER", "vote11_rl_sampler")
        d("RL_REHEARSAL_SOURCE", "vote11")
        # Stop-signal floor scaled to the measured base (vote11's 50+50
        # sampled 78% minus the standard ~6pt erosion margin).
        d("VOTE_SAMPLED_FLOOR", "0.72")
    elif ATTEMPT >= 11:
        d("CKPT_PREFIX", f"vote{ATTEMPT}_")
        # Vote8's rig byte-for-byte -- the single proven recipe (ONE 4-step
        # heavy-blend outcome-reward chunk from a fresh strong SFT base;
        # vote10 showed the 8-ply window is fine, so no horizon knobs).
        d("RL_REHEARSAL_WEIGHT", "1.0")
        d("RL_REHEARSAL_BATCH", "112")
        d("RL_BOUNDARY_GATE", "1")
        d("VOTE_CHUNK_STEPS", "4")
        d("VOTE_CHUNKS", "1")
        d("RL_OUTCOME_REWARD", "1")
        d("RL_OUTCOME_WEIGHT", "0.5")
        d("RL_OUTCOME_ROLLOUT_PLIES", "8")
        # Anchor the rehearsal corpus to the 30M warm-start policy (the
        # pre-RL policy being anchored -- NOT the 147,712 bench sampler).
        d("RL_REHEARSAL_SAMPLER", "scale30m_sft_sampler")
        d("RL_REHEARSAL_SOURCE", "scale30m")
        # The 30M run trained across 57 resume sessions, so its final-epoch
        # TRAINING STATE (tinker run ad3276d5...) and the registry entry's
        # sampler export (tinker run 528be631...) legitimately live in
        # Stop-signal floor: the default 0.60 was tuned for the 10M base's
        # 66% sampled baseline (6pt erosion margin). The 30M base's 50+50
        # sampled baseline is 56%, so the same margin puts the floor at 0.50
        # -- a 0.60 floor would flag the untouched baseline itself.
        d("VOTE_SAMPLED_FLOOR", "0.50")
        # different tinker session runs. The run doc
        # artifacts/runs/scale30m_sft.json records BOTH under checkpoint_id
        # scale30m_sft-1a6511f0, verifying the lineage the run-id cross-check
        # cannot see. Default the override on (a loud warning still prints);
        # anyone re-pointing VOTE_INIT_STATE must clear it.
        d("VOTE_ALLOW_STATE_MISMATCH", "1")
    elif ATTEMPT >= 10:
        d("CKPT_PREFIX", f"vote{ATTEMPT}_")
        # Vote9's rig byte-for-byte (one 4-step heavy-blend outcome-reward
        # chunk from the vote8 result state, anchor rebuilt from the vote8
        # sampler, outcome weight 0.5 unchanged)...
        d("RL_REHEARSAL_WEIGHT", "1.0")
        d("RL_REHEARSAL_BATCH", "112")
        d("RL_BOUNDARY_GATE", "1")
        d("VOTE_CHUNK_STEPS", "4")
        d("VOTE_CHUNKS", "1")
        d("RL_OUTCOME_REWARD", "1")
        d("RL_OUTCOME_WEIGHT", "0.5")
        d("RL_REHEARSAL_SAMPLER", "vote8_rl_sampler")
        d("RL_REHEARSAL_SOURCE", "vote8")
        # ...with ONLY the horizon knobs re-tuned at the current failure zone
        # (median forfeit ply 61 greedy / 93 sampled on vote8's wide bench):
        # a 3x continuation window so the reward can see the difference
        # between "dies soon" and "sustains", and on-policy harvesting that
        # follows the forfeit frontier past ply 60.
        d("RL_OUTCOME_ROLLOUT_PLIES", "24")
        d("RL_PREFIX_MAX_PLIES", "100")
    elif ATTEMPT >= 9:
        d("CKPT_PREFIX", f"vote{ATTEMPT}_")
        # Attempt 8's rig byte-for-byte (one 4-step heavy-blend outcome-reward
        # chunk)...
        d("RL_REHEARSAL_WEIGHT", "1.0")
        d("RL_REHEARSAL_BATCH", "112")
        d("RL_BOUNDARY_GATE", "1")
        d("VOTE_CHUNK_STEPS", "4")
        d("VOTE_CHUNKS", "1")
        d("RL_OUTCOME_REWARD", "1")
        d("RL_OUTCOME_WEIGHT", "0.5")
        d("RL_OUTCOME_ROLLOUT_PLIES", "8")
        # ...but chunk 2 of the ladder: warm start = the vote8 result state,
        # and the rehearsal anchor is REBUILT from the vote8 sampler (the
        # re-anchoring pattern), so the anchor tracks the moved policy instead
        # of dragging it back to the 10M reference.
        d("RL_REHEARSAL_SAMPLER", "vote8_rl_sampler")
        d("RL_REHEARSAL_SOURCE", "vote8")
    elif ATTEMPT >= 8:
        d("CKPT_PREFIX", f"vote{ATTEMPT}_")
        # Attempt 7's rig (one 4-step heavy-blend chunk from the 10M base)...
        d("RL_REHEARSAL_WEIGHT", "1.0")
        d("RL_REHEARSAL_BATCH", "112")
        d("RL_BOUNDARY_GATE", "1")
        d("VOTE_CHUNK_STEPS", "4")
        d("VOTE_CHUNKS", "1")
        d("RL_REHEARSAL_SAMPLER", "scale10m_sft_sampler")
        d("RL_REHEARSAL_SOURCE", "scale10m")
        # ...plus the one new lever: the completion-aware outcome reward,
        # blended 50/50 with per-move cp-loss (greedy self-continuation, the
        # same 8-ply window the vote-aware variant used). RL_VOTE_REWARD stays
        # OFF -- this grades greedy sustainability, not vote continuations.
        d("RL_OUTCOME_REWARD", "1")
        d("RL_OUTCOME_WEIGHT", "0.5")
        d("RL_OUTCOME_ROLLOUT_PLIES", "8")
    elif ATTEMPT >= 7:
        d("CKPT_PREFIX", f"vote{ATTEMPT}_")
        # Attempt 5's proven heavy-blend recipe, FROZEN: ~50/50 SFT-RL
        # rehearsal mix, boundary gating, ONE 4-step chunk (the verified
        # window -- extensions always regressed).
        d("RL_REHEARSAL_WEIGHT", "1.0")
        d("RL_REHEARSAL_BATCH", "112")
        d("RL_BOUNDARY_GATE", "1")
        d("VOTE_CHUNK_STEPS", "4")
        d("VOTE_CHUNKS", "1")
        # Anchor the rehearsal corpus to the 10M warm-start policy.
        d("RL_REHEARSAL_SAMPLER", "scale10m_sft_sampler")
        d("RL_REHEARSAL_SOURCE", "scale10m")
    elif ATTEMPT >= 6:
        d("CKPT_PREFIX", f"vote{ATTEMPT}_")
        # Attempt 5's proven heavy-blend recipe, FROZEN (only the between-chunk
        # refresh is new): ~50/50 SFT-RL rehearsal mix, boundary gating,
        # 4-step chunks with a bench gate after every chunk.
        d("RL_REHEARSAL_WEIGHT", "1.0")
        d("RL_REHEARSAL_BATCH", "112")
        d("RL_BOUNDARY_GATE", "1")
        d("VOTE_CHUNK_STEPS", "4")
        # 3-5 chunk budget; the both-axes gate stops earlier on first failure.
        d("VOTE_CHUNKS", "4")
    elif ATTEMPT >= 5:
        d("CKPT_PREFIX", f"vote{ATTEMPT}_")
        # The heavy blend: rehearsal NLL dosed to roughly match the GRPO datum
        # count (16 groups x 8 rollouts ~= 112 surviving datums) at full weight
        # -- a ~50/50 SFT-RL mix per step, the literature's rehearsal regime.
        d("RL_REHEARSAL_WEIGHT", "1.0")
        d("RL_REHEARSAL_BATCH", "112")
        d("RL_BOUNDARY_GATE", "1")
        # Bench every 4 steps (half the classic chunk) so a failure costs half
        # as much; same 16-step campaign ceiling.
        d("VOTE_CHUNK_STEPS", "4")
        d("VOTE_CHUNKS", "4")
    elif ATTEMPT >= 4:
        d("CKPT_PREFIX", f"vote{ATTEMPT}_")
        # Keep the attempt-3 anchor + gate: they are the collapse insurance that
        # makes a greedy-optimizing run viable at all (zero collapsed groups in
        # attempt 3's 8 steps).
        d("RL_REHEARSAL_WEIGHT", "0.2")
        d("RL_REHEARSAL_BATCH", "16")
        d("RL_BOUNDARY_GATE", "1")
    elif ATTEMPT >= 3:
        d("CKPT_PREFIX", f"vote{ATTEMPT}_")
        # Attempt 3 levers: the mass-covering rehearsal anchor + boundary gating.
        # eta ~= 0.1-0.2 is the literature's forward-KL/rehearsal range; 0.2 sits
        # at its assertive end because the decay we are countering is strong.
        d("RL_REHEARSAL_WEIGHT", "0.2")
        d("RL_REHEARSAL_BATCH", "16")
        d("RL_BOUNDARY_GATE", "1")
        # No vote/outcome reward: attempt 2 showed the rollout proxy still decays.
    elif ATTEMPT >= 2:
        d("CKPT_PREFIX", f"vote{ATTEMPT}_")
        # The new lever: continuations under the shipped sampled policy.
        d("RL_VOTE_REWARD", "1")
        d("RL_OUTCOME_WEIGHT", "0.5")
        d("RL_OUTCOME_ROLLOUT_PLIES", "8")
    else:
        d("CKPT_PREFIX", "vote_")
    # Vote-preserving levers (design constraints from prior campaigns).
    d("RL_ENTROPY_COEF", "0.03")
    d("RL_EXPLORE_TEMPERATURE", "1.0")
    d("RL_LR", "2e-5")
    # On-policy, wide pool, opening positions included.
    d("RL_ONPOLICY", "1")
    d("RL_PREFIX_MIN_PLIES", "0")
    d("RL_PREFIX_MAX_PLIES", "60")
    d("RL_BATCH_SIZE", "16")
    d("RL_GROUP_SIZE", "8")
    d("RL_POSITIONS_PER_GAME", "4")
    # Crash safety inside a chunk.
    d("RL_CHECKPOINT_EVERY", "2")
    # Both-policies benchmark size (the 20+20 gate).
    d("COMPLETION_GAMES", "20")


_setdefaults()

from chess_trainer.config import Config  # noqa: E402
from chess_trainer import campaign_resume, checkpoints, rehearsal, rl_train, wide_bench  # noqa: E402
from chess_trainer import stockfish_engine as sf  # noqa: E402
from chess_trainer.completion_benchmark import run_completion_benchmark, print_report  # noqa: E402
from chess_trainer.evaluate import sampled_batch_policy  # noqa: E402
from chess_trainer.tinker_io import make_service_client  # noqa: E402
from chess_trainer.run_status import RunStatus, doc_path, env_int  # noqa: E402


# Warm start: the scale2m SFT *training state* (task 55 pointer; also mirrored
# by the registry entry scale2m_sft-addce69c in checkpoints.json).
WARM_START_STATE = os.environ.get(
    "VOTE_INIT_STATE",
    # Attempt 7 warm-starts from the scale10m final SFT training state (the
    # best-trajectory step-56,696 checkpoint has no training state left); the
    # greedy lane resumes from attempt 3's frontier (its final RL training
    # state -- the checkpoint that hit greedy 20% with zero collapsed groups);
    # earlier attempts warm-start from the scale2m SFT training state.
    # Attempt 9 warm-starts from the vote8 result's final RL training state
    # (chunk 2 of the outcome-reward ladder). Attempt 11 warm-starts from the
    # scale30m final-epoch SFT training state (the ONLY trainable 30M state;
    # the 147,712 trajectory winner has sampler weights only).
    # Attempt 12 warm-starts from the vote11 result's final RL training state
    # (chunk 2 of the vote11 ladder -- the deliberate stacking test).
    # Attempt 13 warm-starts from the mixf_sft final training state (the mix
    # lineage's wide-bench champion; state and sampler share tinker run
    # 571c2fe8, so the state-match guard verifies the lineage).
    # Attempt 14+ has NO baked-in warm start: the commscale SFT winner's
    # training state must be passed via VOTE_INIT_STATE (empty = refuse at
    # launch, see check_explicit_baselines/check_warm_start).
    ""
    if ATTEMPT >= 14
    else "tinker://sample-1f0d077b8f48:train:0/weights/chess-sft-final"
    if ATTEMPT >= 13
    else "tinker://sample-09b4e618b3fc:train:0/weights/chess-rl-final"
    if ATTEMPT >= 12
    else "tinker://sample-d716f89050d6:train:0/weights/chess-sft-final"
    if ATTEMPT >= 11
    else "tinker://sample-956ec8834ae8:train:0/weights/chess-rl-final"
    if ATTEMPT >= 9
    else "tinker://sample-ddd9faed32b9:train:0/weights/chess-sft-final"
    if ATTEMPT >= 7
    else "tinker://sample-095e6b1f1678:train:0/weights/chess-rl-final"
    if GREEDY_LANE
    else "tinker://sample-e1532aae0000:train:0/weights/chess-sft-final",
)

# The registry id of the warm start, recorded in the result's metrics.
WARM_START_ID = os.environ.get(
    "VOTE_WARM_START_ID",
    ""
    if ATTEMPT >= 14
    else "mixf_sft-b6b6e54f"
    if ATTEMPT >= 13
    else "vote11_rl-da33bc09"
    if ATTEMPT >= 12
    else "scale30m_sft-1a6511f0"
    if ATTEMPT >= 11
    else "vote8_rl-c2055fdf"
    if ATTEMPT >= 9
    else "scale10m_sft-2e7157aa"
    if ATTEMPT >= 7
    else ("vote3_rl-5ca93eba" if GREEDY_LANE else "scale2m_sft-addce69c"),
)

# Baseline (the numbers the gate protects). Attempt 7's baseline MUST come
# from the 50+50 wide bench of the warm start (VOTE_BASE_GREEDY /
# VOTE_BASE_SAMPLED); earlier attempts used the historical 20+20 numbers.
# The greedy lane's baseline is attempt 3's stopping point, not the SFT base.
# Attempt 11+ has NO baked-in fallback: the -1.0 sentinel makes
# check_explicit_baselines() (called in main(), status-visible) refuse to
# launch unless both envs carry the warm start's own 50+50 wide-bench numbers.
BASE_GREEDY = float(
    os.environ.get("VOTE_BASE_GREEDY", "")
    or (-1.0 if ATTEMPT >= 11 else (0.40 if ATTEMPT >= 9 else (0.30 if ATTEMPT >= 8 else (0.20 if (GREEDY_LANE or ATTEMPT >= 7) else 0.10))))
)
BASE_SAMPLED = float(
    os.environ.get("VOTE_BASE_SAMPLED", "")
    or (0.45 if GREEDY_LANE else (-1.0 if ATTEMPT >= 11 else (0.76 if ATTEMPT >= 9 else (0.66 if ATTEMPT >= 8 else (0.80 if ATTEMPT >= 7 else 0.70)))))
)
# Stop the campaign when sampled completion drops below this floor. 20 games is
# noisy (+/- ~10%), so the floor sits one "noise notch" under the 70% target;
# anything at or below it is a real regression signal, not noise.
#
# SAMPLED_FLOOR / CHUNKS / CHUNK_STEPS / TOTAL_STEPS are parsed from env in
# main(), inside its guarded region, so a malformed value lands on the run doc
# (status-visible) instead of crashing at import time with no trace.
SAMPLED_FLOOR: float
CHUNKS: int
CHUNK_STEPS: int
TOTAL_STEPS: int

LOG_PATH = os.environ.get(
    "VOTE_LOG", "chess-trainer/artifacts/vote_campaign_log.jsonl"
)
NOTES_PATH = os.environ.get("VOTE_NOTES", "chess-trainer/VOTE_RL_CAMPAIGN.md")
def _append_log(rec: dict) -> None:
    with open(LOG_PATH, "a") as f:
        f.write(json.dumps(rec) + "\n")


def _notes_header() -> str:
    """The section header for this attempt's rows in the campaign notes."""
    if GREEDY_LANE:
        return (
            f"\n## Attempt {ATTEMPT}: the greedy lane (optimize greedy, guard "
            "against collapse)\n\n"
            "Attempts 1-3 all traded sampled completion for greedy -- three "
            "mechanistically different levers, same trade -- but attempt 3 also "
            "delivered the best greedy ever (20%) with ZERO collapsed groups: "
            "the rehearsal anchor + boundary gate look like working collapse "
            "insurance. This attempt embraces the trade: resume from attempt 3's "
            "frontier and optimize **greedy completion** as the primary signal "
            "(the candidate playable policy), keeping the anchor "
            "(`RL_REHEARSAL_WEIGHT=0.2`) and gate (`RL_BOUNDARY_GATE=1`) as the "
            "kill-switch insurance. Sampled completion is recorded but not "
            "gated. Stops on a greedy degrading trend (2 consecutive declines), "
            "a greedy floor, or the mode-collapse kill switch (wing-pawn "
            "candidate fraction / collapsed-group rate from the RL step "
            f"diagnostics). Isolated `vote{ATTEMPT}_` prefix; pinned default "
            "untouched.\n\n"
            + _TABLE_HEAD_GREEDY
        )
    if ATTEMPT >= 14:
        return (
            f"\n## Attempt {ATTEMPT}: the commscale finisher -- the standard "
            "one-chunk outcome-reward stage on the commentary-scale SFT winner "
            "(task #279)\n\n"
            "The production continuation trained on ~1M fresh terse rows with "
            "the ~8% blend drawn from the ALL-SURVIVORS human-commentary CoT "
            "slice. This attempt applies vote8's rig byte-for-byte (one 4-step "
            "~50/50 heavy-blend chunk, `RL_OUTCOME_REWARD=1` w=0.5 @ 8 plies, "
            "boundary gating) from that winner's final training state, "
            "rehearsal anchor rebuilt from its own sampler. Baselines are the "
            "winner's own 50+50 wide bench via VOTE_BASE_GREEDY / "
            "VOTE_BASE_SAMPLED. The 20+20 gate is a stop signal only; the "
            "verdict comes from the inline 50+50 wide bench. ONE chunk, then "
            f"stop. Isolated `vote{ATTEMPT}_` prefix; pinned default untouched.\n\n"
            + _table_head_base(BASE_GREEDY, BASE_SAMPLED)
        )
    if ATTEMPT >= 13:
        return (
            f"\n## Attempt {ATTEMPT}: the mix finisher -- take the mix "
            "lineage's champion through the standard one-chunk stage\n\n"
            "The mix-family checkpoints score sampled match 0.43-0.47 on the "
            "50-game wide bench vs the shipped engine's 0.11, but the lineage "
            "has never received the standard finisher. This attempt runs "
            "vote8's rig byte-for-byte (one 4-step ~50/50 heavy-blend chunk, "
            "`RL_OUTCOME_REWARD=1` w=0.5 @ 8 plies, boundary gating) from the "
            "mixf_sft final training state (`mixf_sft-b6b6e54f`, the mix "
            "champion), rehearsal anchor rebuilt from the mixf sampler. "
            "Baselines are the champion's own 50+50 wide bench via "
            "VOTE_BASE_GREEDY / VOTE_BASE_SAMPLED (greedy 42% / sampled 92%). "
            "DUAL-FORMAT HAZARD: this is a terse+CoT checkpoint and RL runs "
            "under the terse prompt only -- the CoT interface must be benched "
            "before and after (native_eval mix_cot arm; mixed-RL interference "
            "collapsed the untouched interface before). The 20+20 gate is a "
            "stop signal only; the verdict comes from the inline 50+50 wide "
            f"bench. ONE chunk, then stop. Isolated `vote{ATTEMPT}_` prefix; "
            "pinned default untouched.\n\n"
            + _table_head_base(BASE_GREEDY, BASE_SAMPLED)
        )
    if ATTEMPT >= 12:
        return (
            f"\n## Attempt {ATTEMPT}: does chunk 2 regress from a STRONGER "
            "base too? One more chunk from vote11\n\n"
            "Every prior stacking test (vote9's 8-ply chunk 2, vote10's "
            "24-ply horizon variant) regressed greedy on the 50+50 wide "
            "bench -- but both stacked on the 10M-based vote8 (greedy 40%). "
            "Vote11's finisher on the 30M base is much stronger (greedy 48% "
            "/ sampled 78%, +22/+22 over its base) and the \"one chunk, "
            "stop\" rule has never been tested from a base this strong. This "
            "attempt runs EXACTLY one more 4-step heavy-blend outcome-reward "
            "chunk (vote8's rig byte-for-byte, w=0.5 @ 8 plies, boundary "
            "gating) warm-started from the vote11 final training state "
            "(`vote11_rl-da33bc09`), rehearsal anchor REBUILT from the "
            "vote11 sampler (the re-anchoring pattern). Baselines are "
            "vote11's own 50+50 wide bench (greedy 48% mfp 74.5, sampled "
            "78% mfp 93) via VOTE_BASE_GREEDY / VOTE_BASE_SAMPLED -- the "
            "base is NOT re-measured. The warm start is deliberately an RL "
            "result, so the launcher sets VOTE_ALLOW_STACKING=1 -- the "
            "guard's evidence is exactly what this attempt re-tests. The "
            "20+20 gate is a stop signal only; the verdict (add / hold / "
            "regress, per axis) comes from the inline 50+50 wide bench. ONE "
            f"chunk, then stop -- regardless of result. Isolated "
            f"`vote{ATTEMPT}_` prefix; pinned default untouched.\n\n"
            + _table_head_base(BASE_GREEDY, BASE_SAMPLED)
        )
    if ATTEMPT >= 11:
        return (
            f"\n## Attempt {ATTEMPT}: the 30M finisher -- does the outcome-"
            "reward one-chunk recipe generalize to a second strong base?\n\n"
            "Vote8's outcome-reward chunk is the only RL lever that ever moved "
            "a strong base, and it moved BOTH axes (10M base: greedy 30% -> "
            "40%, sampled 66% -> 76% on 50+50). If the same one-chunk recipe "
            "reproduces on the 30M endgame-weighted base, it graduates from a "
            "one-off result to a standard \"finisher\" stage for every future "
            "SFT checkpoint. This attempt runs vote8's rig byte-for-byte (one "
            "4-step ~50/50 heavy-blend chunk, `RL_OUTCOME_REWARD=1` w=0.5 @ "
            "8 plies -- vote10 showed the wider horizon is not the winner -- "
            "boundary gating) from the scale30m final-epoch training state "
            "(`scale30m_sft-1a6511f0`, the only trainable 30M state; the "
            "147,712 trajectory winner has sampler weights only and cannot "
            "seed training), rehearsal anchor rebuilt from the 30M sampler. "
            "Baselines are the warm start's own 50+50 wide bench via "
            "VOTE_BASE_GREEDY / VOTE_BASE_SAMPLED (launch refuses without "
            "them). The 20+20 gate is a stop signal only; the verdict comes "
            "from the inline 50+50 wide bench -- and the result is only a "
            "strongest-engine candidate if it also beats the 30M trajectory "
            "winner `scale30m_sft-9af9e813` (50+50: greedy 46% / match 0.13, "
            f"vote 68% / 0.16). ONE chunk, then stop. Isolated `vote{ATTEMPT}_` "
            "prefix; pinned default untouched.\n\n"
            + _table_head_base(BASE_GREEDY, BASE_SAMPLED)
        )
    if ATTEMPT >= 10:
        return (
            f"\n## Attempt {ATTEMPT}: horizon targeting -- aim the outcome "
            "reward at where forfeits actually happen\n\n"
            "Vote8/9's outcome reward used an 8-ply rollout window, which only "
            "\"sees\" forfeits ~4 moves ahead -- but after vote8 the median "
            "forfeit is at ply 61 (greedy) / 93 (sampled): the reward was "
            "patching failures far short of where they now live. Vote9 (the "
            "same 8-ply recipe, chunk 2 from vote8) regressed greedy 40% -> "
            "24%; the open question is whether the *horizon*, not the chunk "
            "count, is what ran out. This attempt re-runs vote9's exact rig "
            "(one 4-step heavy-blend outcome-reward chunk from the vote8 "
            "result state `vote8_rl-c2055fdf`, rehearsal anchor rebuilt from "
            "the vote8 sampler, outcome weight 0.5 UNCHANGED so the horizon "
            "is the only variable) with two knobs re-tuned at the failure "
            "zone: `RL_OUTCOME_ROLLOUT_PLIES=24` (3x continuation window; "
            "rollout cost scales linearly and is measured) and "
            "`RL_PREFIX_MAX_PLIES=100` (on-policy harvesting follows the "
            "forfeit frontier past ply 60). Baselines are vote8's own 50+50 "
            "wide bench (greedy 40% mfp 61, sampled 76% mfp 93). The 20+20 "
            "gate is a stop signal only; the verdict comes from a 50+50 wide "
            "bench vs vote9's same-step-count 8-ply result (greedy 24%, "
            f"sampled 82%). ONE chunk, then stop. Isolated `vote{ATTEMPT}_` "
            "prefix; pinned default untouched.\n\n"
            + _table_head_base(BASE_GREEDY, BASE_SAMPLED)
        )
    if ATTEMPT >= 9:
        return (
            f"\n## Attempt {ATTEMPT}: does the outcome reward stack? Chunk 2 "
            "from vote8 (re-anchored)\n\n"
            "Attempt 8 was the first RL lever ever to move the 10M base, and "
            "it moved BOTH axes on the 50+50 wide bench (greedy 30% -> 40%, "
            "sampled 66% -> 76%, later forfeits on both). Every previous "
            "\"extension regresses\" wall was measured under cp-loss rewards, "
            "which add no new information; the outcome reward generates fresh "
            "rollouts of the *current* policy's failures each chunk, so it has "
            "a mechanistic reason to stack. This attempt runs ONE more 4-step "
            "heavy-blend outcome-reward chunk warm-started from the vote8 "
            "result state (`vote8_rl-c2055fdf`), with the rehearsal anchor "
            "REBUILT from the vote8 sampler (the re-anchoring pattern that "
            "bought vote6 its second chunk). Baselines are vote8's own 50+50 "
            "wide bench (greedy 40% mfp 61, sampled 76% mfp 93) -- the base is "
            "NOT re-measured. The 20+20 gate is a stop signal only; the "
            "verdict comes from a 50+50 wide bench regardless. ONE chunk, then "
            f"stop. Isolated `vote{ATTEMPT}_` prefix; pinned default "
            "untouched.\n\n"
            + _table_head_base(BASE_GREEDY, BASE_SAMPLED)
        )
    if ATTEMPT >= 8:
        return (
            f"\n## Attempt {ATTEMPT}: the outcome/completion reward on the 10M "
            "base (one 4-step heavy-blend chunk)\n\n"
            "Attempt 7 showed per-move cp-loss RL has nothing left to surface "
            "on the 10M base (wide bench: greedy 26% vs base 30%, sampled 74% "
            "vs 66% -- a wash). This attempt keeps attempt 7's rig byte-for-"
            "byte (one 4-step ~50/50 heavy-blend chunk from the 10M final "
            "training state `scale10m_sft-2e7157aa`, rehearsal anchor rebuilt "
            "from the 10M sampler, boundary gating) and swaps in the ONE "
            "untested lever aimed directly at the completion wall: the "
            "**outcome/completion-aware reward** (`RL_OUTCOME_REWARD=1`, "
            "weight 0.5, 8-ply greedy self-continuation) -- a move is credited "
            "for leading into a position the model can sustain legally to a "
            "game end (legal end > survive > early forfeit), blended with "
            "cp-loss. Baselines are the warm start's 50+50 wide bench (greedy "
            "30% mfp 53, sampled 66% mfp 73); the 20+20 gate is a stop signal "
            "only -- the verdict comes from a 50+50 wide bench regardless. "
            f"ONE chunk, then stop. Isolated `vote{ATTEMPT}_` prefix; pinned "
            "default untouched.\n\n"
            + _table_head_base(BASE_GREEDY, BASE_SAMPLED)
        )
    if ATTEMPT >= 7:
        return (
            f"\n## Attempt {ATTEMPT}: the vote5 recipe on the 10M base (one "
            "4-step heavy-blend chunk)\n\n"
            "The single verified vote-preserving RL result is attempt 5's ONE "
            "4-step chunk at the ~50/50 rehearsal mix (wide-bench confirmed: "
            "greedy 10% -> 22% with sampled 70% -> 62% on 50+50 games); every "
            "extension lost the sampled axis. This attempt re-runs exactly that "
            "recipe from the stronger 10M SFT base (`scale10m_sft-2e7157aa`, "
            "the final training state -- the step-56,696 best-trajectory "
            "checkpoint has only sampler weights left, so it cannot seed RL) "
            "to test whether the one-chunk gain *stacks*. Baselines are the "
            "warm start's 50+50 wide bench, passed via VOTE_BASE_GREEDY / "
            "VOTE_BASE_SAMPLED; the rehearsal anchor is rebuilt from the 10M "
            f"sampler. ONE chunk, then stop. Isolated `vote{ATTEMPT}_` prefix; "
            "pinned default untouched.\n\n"
            + _table_head_base(BASE_GREEDY, BASE_SAMPLED)
        )
    if ATTEMPT >= 6:
        return (
            f"\n## Attempt {ATTEMPT}: iterated re-anchoring (rebuild the anchor "
            "between chunks)\n\n"
            "Attempt 5's heavy blend gave the first clean RL gain (4 steps: "
            "greedy 10% -> 20% with sampled held at 70%) but extending the same "
            "run to 8 steps regressed (sampled -> 55%). Hypothesis: staleness, "
            "not a ceiling -- the rehearsal anchor is built once from the "
            "*pre-RL* policy, so after ~4 steps it drags the moved policy "
            "backward while GRPO keeps sharpening. This attempt chains 4-step "
            "chunks with attempt 5's recipe FROZEN (`RL_REHEARSAL_WEIGHT=1.0`, "
            "`RL_REHEARSAL_BATCH=112`, boundary gating) and, between chunks, "
            "REBUILDS the rehearsal corpus by sampling the *current* chunk "
            "checkpoint (the ReST / iterative-RLHF pattern; on-policy positions "
            "already refresh every step). Per-chunk gate: 20+20 bench must "
            "improve or hold within one game (5%) on BOTH greedy AND sampled vs "
            "the previous checkpoint; first failed gate stops the campaign and "
            "the last passing checkpoint is the result. Isolated "
            f"`vote{ATTEMPT}_` prefix; pinned default untouched.\n\n"
            + _TABLE_HEAD
        )
    if ATTEMPT >= 5:
        return (
            f"\n## Attempt {ATTEMPT}: the heavy blend (~50/50 SFT-RL rehearsal mix)\n\n"
            "Attempt 3's rehearsal anchor was mechanically sound (blended every "
            "step, gating live, zero collapsed groups) but under-dosed: 16 "
            "rehearsal pairs at weight 0.2 per step cannot outweigh ~112 GRPO "
            "datums sharpening the distribution; the literature's forward-KL "
            "rehearsal results used far larger mix ratios. This attempt doses "
            "the anchor to a ~50/50 mix (`RL_REHEARSAL_WEIGHT=1.0`, "
            "`RL_REHEARSAL_BATCH=112` ~= the GRPO datum count) and benches "
            "every 4 steps instead of 8 so a failure costs half as much. Back "
            "on the vote-preserving lane: warm start = the clean scale2m SFT "
            "base (greedy 10% / sampled 70%), primary signal = sampled "
            "completion, stops on the 60% floor or a degrading trend. Isolated "
            f"`vote{ATTEMPT}_` prefix; pinned default untouched. If this also "
            "erodes sampled completion, the RL lane is definitively closed.\n\n"
            + _TABLE_HEAD
        )
    if ATTEMPT >= 3:
        return (
            f"\n## Attempt {ATTEMPT}: mass-covering anchor (rehearsal NLL + "
            "boundary gating)\n\n"
            "Attempts 1-2 proved rollout-based proxies (diversity knobs, then the "
            "vote-aware reward) cannot stop GRPO sharpening the distribution: both "
            "eroded sampled completion 70% -> 55% by 16 steps. Per the July 2026 "
            "literature scan, a reverse-KL-to-init anchor is mode-seeking (wrong "
            "anchor); the supported lever is **mass-covering rehearsal** "
            "(generator-based forward-KL): static (prompt, completion) pairs "
            "pre-sampled once from the frozen scale2m warm-start on positions it "
            "handles well (legal, cp-loss <= 40), blended into every RL step as a "
            "0.2-weighted NLL term (`RL_REHEARSAL_WEIGHT=0.2`). Plus **boundary "
            "gating** (`RL_BOUNDARY_GATE=1`): GRPO groups the policy already "
            "solves in >= 90% of rollouts are dropped, keeping gradient on the "
            "frontier. No vote/outcome reward. Stops on a degrading trend (2 "
            "consecutive sampled declines) as well as the floor. Isolated "
            f"`vote{ATTEMPT}_` prefix; pinned default untouched.\n\n"
            + _TABLE_HEAD
        )
    if ATTEMPT < 2:
        return (
            "# Vote-preserving RL campaign (scale2m base)\n\n"
            "Goal: greedy completion > 10% WITHOUT giving back sampled completion "
            "(keep >= 70%). Base `scale2m_sft-addce69c`: greedy 10% / sampled 70% "
            "(20+20 games vs Stockfish skill 0).\n\n"
            "Recipe: entropy 0.03 from step 0, explore T=1.0, LR 2e-5, on-policy "
            "positions from ply 0 (fresh pool every step), cp-loss-vs-best reward, "
            "isolated `vote_` prefix (pinned default untouched).\n\n"
            + _TABLE_HEAD
        )
    return (
        f"\n## Attempt {ATTEMPT}: vote-aware reward (continuations under the "
        "shipped sampled policy)\n\n"
        "Attempt 1 proved the diversity levers alone cannot protect the vote: "
        "cp-loss GRPO eroded sampled completion 70% -> 60% -> 55% while greedy "
        "only reached 15%. This attempt keeps the whole attempt-1 recipe and adds "
        "the **vote-aware reward** (`RL_VOTE_REWARD=1`): each GRPO candidate is "
        "graded 50/50 between cp-loss-vs-best and an 8-ply continuation played by "
        "the *shipped best-of-8 legal majority vote @ T=0.5* -- the exact policy "
        "the 20+20 gate measures. A candidate only scores well if the vote can "
        f"carry the game on from it. Isolated `vote{ATTEMPT}_` prefix; never "
        "resumes attempt 1's degraded frontier; pinned default untouched.\n\n"
        + _TABLE_HEAD
    )


_TABLE_HEAD = (
    "| chunk | steps total | greedy comp | greedy score | greedy med forfeit "
    "| sampled comp | sampled score | sampled med forfeit | verdict |\n"
    "|---|---|---|---|---|---|---|---|---|\n"
    "| base | 0 | 10% | 0.00 | 31 | 70% | 0.00 | 44.5 | warm start |\n"
)


def _table_head_base(base_greedy: float, base_sampled: float) -> str:
    """The standard table head with an env-driven base row (attempt 7+)."""
    return (
        "| chunk | steps total | greedy comp | greedy score | greedy med forfeit "
        "| sampled comp | sampled score | sampled med forfeit | verdict |\n"
        "|---|---|---|---|---|---|---|---|---|\n"
        f"| base | 0 | {base_greedy:.0%} | - | - | {base_sampled:.0%} | - | - "
        "| warm start (50+50 wide bench) |\n"
    )

_TABLE_HEAD_GREEDY = (
    "| chunk | steps total | greedy comp | greedy score | greedy med forfeit "
    "| sampled comp | sampled score | sampled med forfeit | wing frac | verdict |\n"
    "|---|---|---|---|---|---|---|---|---|---|\n"
    "| base | 0 | 20% | 0.00 | - | 45% | 0.00 | - | - | attempt-3 frontier |\n"
)


def _append_notes(line: str) -> None:
    """Append one markdown table row to the git-tracked campaign notes,
    creating the file and/or this attempt's section header on first write."""
    header = _notes_header()
    existing = ""
    if os.path.exists(NOTES_PATH):
        with open(NOTES_PATH) as f:
            existing = f.read()
    # Each attempt gets its own section (keyed by the header's first line).
    key = header.strip().splitlines()[0]
    with open(NOTES_PATH, "a") as f:
        if key not in existing:
            f.write(header)
        f.write(line + "\n")


def _append_notes_once(marker: str, line: str) -> None:
    """Append ``line`` unless ``marker`` already appears in the notes file.

    Campaign finalization can be re-entered after a reboot (e.g. killed
    mid-wide-bench). Registry writes are idempotent via
    ``register_checkpoint_once``; this is the notes-side twin, so the gate /
    verdict paragraphs are written exactly once per chunk across sessions.
    The marker must be stable across sessions -- checkpoint ids are, because
    the registry returns the existing id on replay.
    """
    if os.path.exists(NOTES_PATH):
        with open(NOTES_PATH) as f:
            if marker in f.read():
                print(f"notes paragraph already present (marker: {marker!r}) -- skipping")
                return
    _append_notes(line)


def _bench(sampler_path: str, config: Config, greedy_cache: str | None = None,
           owner_run: str | None = None):
    """20+20 both-policies benchmark on a freshly exported sampler.

    ``greedy_cache`` makes the gate reboot-proof: the finished greedy half is
    cached to disk keyed by checkpoint name (see campaign_resume), so a
    workflow restart mid-gate only redoes the missing half. Both halves also
    persist per-game records (``<greedy_cache>.games.jsonl`` /
    ``<greedy_cache>.sampled.games.jsonl``), so a restart *mid-half* resumes
    at the first unplayed game instead of redoing the half.
    """
    sc = make_service_client()
    sampling_client = sc.create_sampling_client(model_path=sampler_path)
    tokenizer = sampling_client.get_tokenizer()
    greedy_games_cache = f"{greedy_cache}.games.jsonl" if greedy_cache else None
    sampled_games_cache = f"{greedy_cache}.sampled.games.jsonl" if greedy_cache else None
    with sf.open_engine() as engine:
        greedy = None
        if greedy_cache:
            cached = campaign_resume.load_bench_half(greedy_cache, sampler_path)
            if cached:
                greedy = campaign_resume.report_from_cache(cached)
                print(f"  greedy half restored from cache ({greedy_cache})")
        if greedy is None:
            greedy = run_completion_benchmark(
                sampling_client, tokenizer, engine, config,
                config.completion_games, skill_level=0,
                game_cache=greedy_games_cache, ckpt=sampler_path,
                owner_run=owner_run,
            )
            if greedy_cache:
                campaign_resume.save_bench_half(
                    greedy_cache, sampler_path, campaign_resume.report_to_cache(greedy))
        sampled = run_completion_benchmark(
            sampling_client, tokenizer, engine, config,
            config.completion_games, skill_level=0,
            batch_policy=sampled_batch_policy(sampling_client, tokenizer, config),
            max_plies=config.completion_max_plies,
            game_cache=sampled_games_cache, ckpt=sampler_path,
            owner_run=owner_run,
        )
    if greedy_cache:
        campaign_resume.clear_bench_half(greedy_cache)  # pair landed; consumed
        campaign_resume.clear_bench_games(greedy_games_cache)
        campaign_resume.clear_bench_games(sampled_games_cache)
    print_report(greedy, 0, policy_label="greedy")
    print_report(
        sampled, 0,
        policy_label=f"sampled: best-of-{config.eval_sampled_samples} legal "
        f"@ T={config.eval_sampled_temperature}",
    )
    return greedy, sampled


def _fmt_pct(x: float) -> str:
    return f"{x:.0%}"


def _last_step_diagnostics(run_id: str) -> dict:
    """The RL trainer's latest per-step diagnostics from the shared run doc.

    The chunk trainer writes `wing_frac` / `collapse_rate` into the campaign's
    run doc metrics every step (single-writer: the trainer writes, we only
    read). Returns {} when the doc or the keys are missing -- the kill switch
    then simply cannot fire, it never crashes the campaign.
    """
    try:
        with open(doc_path(run_id)) as f:
            return json.load(f).get("metrics", {}) or {}
    except (OSError, ValueError):
        return {}


def gate_pass(
    prev_greedy: float,
    prev_sampled: float,
    greedy: float,
    sampled: float,
    tol: float,
) -> bool:
    """The iterated mode's both-axes chunk gate.

    A chunk passes only if it improves -- or holds within the noise tolerance
    (one game on a 20-game bench = 5%) -- on BOTH greedy and sampled completion
    vs the *previous* checkpoint. Sampled is the primary trend axis (the
    degrading-trend rule still applies on top); this gate is the ratchet that
    stops the campaign on the first chunk that gives either axis back.
    """
    return greedy >= prev_greedy - tol and sampled >= prev_sampled - tol


def _degrading(history: list[float]) -> bool:
    """The standard trend rule: 2+ consecutive declines of the primary signal."""
    return (
        len(history) >= 3
        and history[-1] < history[-2]
        and history[-2] < history[-3]
    )


# --------------------------------------------------------------------------- #
# The anti-stacking guard: RL-on-RL warm starts are a known money-loser.
# --------------------------------------------------------------------------- #
# The recorded evidence (see VOTE_RL_CAMPAIGN.md, attempts 9-10): the
# outcome-reward recipe works exactly ONCE from a fresh strong SFT base;
# every second chunk warm-started from an RL result regressed greedy
# completion on the 50+50 wide bench.
STACKING_EVIDENCE = (
    "Second RL chunks from an RL result are a known money-loser "
    "(VOTE_RL_CAMPAIGN.md, attempts 9-10):\n"
    "  * vote9 (8-ply outcome reward, chunk 2 from vote8_rl-c2055fdf, "
    "re-anchored): greedy 40% -> 24% on the 50+50 wide bench (below even "
    "the 10M base's 30%), sampled 76% -> 82% (noise). Verdict: the outcome "
    "reward does NOT stack.\n"
    "  * vote10 (horizon-targeted: 24-ply rollout, harvest to ply 100, "
    "same warm start): greedy 40% -> 30%, sampled 76% -> 70%. Verdict: "
    "horizon targeting does NOT rescue chunk 2 -- the regression is the "
    "chunk, not the window.\n"
    "The standing recipe is ONE outcome-reward chunk from a fresh strong "
    "SFT base, then stop."
)


def _warm_start_stage(warm_start_id: str) -> str:
    """The registry stage of the configured warm start.

    Prefers the registry entry (the authoritative record); falls back to the
    id's own ``stage-hash`` naming convention so the guard still works when
    the id is not (or not yet) in this machine's registry copy.
    """
    entry = checkpoints.get_checkpoint(warm_start_id)
    if entry and entry.get("stage"):
        return str(entry["stage"])
    return warm_start_id.rsplit("-", 1)[0] if "-" in warm_start_id else warm_start_id


def _is_rl_stage(stage: str) -> bool:
    """True for RL-stage entries: ``rl``, ``vote8_rl``, ``vote9_rl``, ..."""
    return stage == "rl" or stage.endswith("_rl")


def _tinker_run_id(uri: str) -> str | None:
    """The tinker run id of a ``tinker://<run-id>:...`` URI, or ``None``.

    Both saved-weights kinds of one training run share the run id: the
    training state (``.../weights/...``) and the sampler weights
    (``.../sampler_weights/...``). That shared id is the lineage link the
    warm-start cross-check keys on.
    """
    if not uri or not uri.startswith("tinker://"):
        return None
    rest = uri[len("tinker://"):]
    run_id = rest.split(":", 1)[0].split("/", 1)[0]
    return run_id or None


def check_warm_start_state_match(
    warm_start_id: str = None,  # type: ignore[assignment]
    init_state: str = None,  # type: ignore[assignment]
    allow: bool | None = None,
) -> None:
    """Refuse to launch when VOTE_INIT_STATE doesn't belong to VOTE_WARM_START_ID.

    The anti-stacking guard validates the *registry id* -- but the weights the
    RL chunk actually loads come from the raw ``tinker://`` training-state URI.
    Someone overriding only one of the two envs can pass the stacking guard
    with an SFT-looking id while training from a completely different run's
    state, and the recorded provenance would be a lie. The cross-check: the
    id's registry entry records a sampler_path whose tinker run id must match
    the training state's run id (one training run produces both). Fires only
    when the registry entry carries a parseable lineage; overridable via
    VOTE_ALLOW_STATE_MISMATCH=1 (loud warning instead of refusal).
    """
    if warm_start_id is None:
        warm_start_id = WARM_START_ID
    if init_state is None:
        init_state = WARM_START_STATE
    if allow is None:
        allow = os.environ.get("VOTE_ALLOW_STATE_MISMATCH", "") in ("1", "true", "True")
    entry = checkpoints.get_checkpoint(warm_start_id)
    entry_run = _tinker_run_id((entry or {}).get("sampler_path", ""))
    state_run = _tinker_run_id(init_state)
    if not entry_run or not state_run:
        # No verifiable lineage (id not in this registry copy, or a
        # non-tinker URI): nothing to cross-check.
        return
    if entry_run == state_run:
        return
    msg = (
        f"warm-start pointer mismatch: VOTE_WARM_START_ID={warm_start_id!r} "
        f"resolves to tinker run {entry_run!r} (via its registry "
        f"sampler_path), but VOTE_INIT_STATE={init_state!r} belongs to run "
        f"{state_run!r}. The run would train from one set of weights while "
        "recording another as its provenance -- override BOTH envs together "
        "or neither."
    )
    if allow:
        print(f"WARNING: {msg}\nVOTE_ALLOW_STATE_MISMATCH=1 is set -- launching anyway.")
        return
    raise SystemExit(
        "REFUSING TO LAUNCH: " + msg
        + "\nSet VOTE_ALLOW_STATE_MISMATCH=1 to override deliberately."
    )


def check_explicit_baselines(
    base_greedy: float = None,  # type: ignore[assignment]
    base_sampled: float = None,  # type: ignore[assignment]
) -> None:
    """Attempt 11+: refuse to launch without explicit wide-bench baselines.

    Trajectory-peak 20-game numbers are never a baseline (the vote7 lesson:
    the 10M base's 20-game 20%/80% was noise on both axes; the truth was
    30%/66%). The finisher's verdict is a delta against the warm start, so
    the warm start's OWN 50+50 wide-bench numbers must be passed explicitly
    via VOTE_BASE_GREEDY / VOTE_BASE_SAMPLED -- there is no safe default to
    fall back on, and launching without them would spend real money on an
    uninterpretable run.
    """
    if ATTEMPT < 11:
        return
    if ATTEMPT >= 14 and not (WARM_START_STATE and WARM_START_ID):
        raise SystemExit(
            "REFUSING TO LAUNCH: attempt 14+ has no baked-in warm start -- "
            "pass the SFT winner's training state and registry id via "
            "VOTE_INIT_STATE / VOTE_WARM_START_ID."
        )
    if base_greedy is None:
        base_greedy = BASE_GREEDY
    if base_sampled is None:
        base_sampled = BASE_SAMPLED
    if not (0.0 <= base_greedy <= 1.0) or not (0.0 <= base_sampled <= 1.0):
        raise SystemExit(
            "REFUSING TO LAUNCH: attempt "
            f"{ATTEMPT} requires explicit baselines from the warm start's own "
            "50+50 wide bench (VOTE_BASE_GREEDY and VOTE_BASE_SAMPLED in "
            f"[0,1]; got {base_greedy!r} / {base_sampled!r}). Run the Wide "
            "Bench workflow on the warm start first -- trajectory-peak "
            "20-game numbers are never a baseline."
        )


def check_warm_start_stacking(
    warm_start_id: str = None,  # type: ignore[assignment]
    allow: bool | None = None,
) -> None:
    """Refuse to launch when the warm start is itself an RL result.

    Three separate experiments (vote9, vote10 -- and vote6's wide bench before
    them) prove any second RL chunk from an RL result regresses greedy
    completion, so a campaign configured this way would silently burn real
    Tinker money on a known-losing configuration. Fail fast with the recorded
    evidence unless VOTE_ALLOW_STACKING=1 explicitly overrides.
    """
    if warm_start_id is None:
        warm_start_id = WARM_START_ID
    if allow is None:
        allow = os.environ.get("VOTE_ALLOW_STACKING", "") in ("1", "true", "True")
    stage = _warm_start_stage(warm_start_id)
    if not _is_rl_stage(stage):
        return
    if allow:
        print(
            f"WARNING: warm start {warm_start_id!r} is an RL-stage checkpoint "
            f"(stage {stage!r}) and VOTE_ALLOW_STACKING=1 is set -- launching "
            "anyway against the recorded evidence.\n" + STACKING_EVIDENCE
        )
        return
    raise SystemExit(
        f"REFUSING TO LAUNCH: warm start {warm_start_id!r} resolves to an "
        f"RL-stage checkpoint (stage {stage!r}), i.e. this campaign would "
        "stack a second RL chunk on an RL result.\n"
        + STACKING_EVIDENCE
        + "\nSet VOTE_ALLOW_STACKING=1 to override deliberately (spends real "
        "money on a configuration known to lose)."
    )


def main() -> None:
    """Entry point: the campaign with standard run reporting (see run_status).

    One doc for the whole campaign (kind="vote"); each RL chunk attaches to
    the same doc via the RUN_ID / RUN_STEP_OFFSET / RUN_FINISH=0 contract,
    and every 20+20 chunk gate lands in the bench history -- so
    ``python -m chess_trainer.status`` shows campaign-absolute progress,
    the latest gate result, and the trend.
    """
    global SAMPLED_FLOOR, CHUNKS, CHUNK_STEPS, TOTAL_STEPS
    run_id = os.environ.get("RUN_ID") or f"vote{ATTEMPT}_rl"
    try:
        CHUNKS = env_int("VOTE_CHUNKS", 4)
        CHUNK_STEPS = env_int("VOTE_CHUNK_STEPS", 8)
        TOTAL_STEPS = CHUNKS * CHUNK_STEPS
        # Greedy lane: the floor guards greedy (one noise notch under the
        # attempt-3 baseline of 20%); the classic lanes guard sampled.
        SAMPLED_FLOOR = float(
            os.environ.get("VOTE_GREEDY_FLOOR", "0.10")
            if GREEDY_LANE
            else os.environ.get("VOTE_SAMPLED_FLOOR", "0.60")
        )
    except ValueError as e:
        # A malformed knob must fail *visibly*: record it on the run doc for
        # the status CLI, then re-raise untouched.
        RunStatus(run_id, kind="vote").fail(
            error=f"bad campaign env (VOTE_CHUNKS / VOTE_CHUNK_STEPS / VOTE_SAMPLED_FLOOR): {e}"
        )
        raise
    rs = RunStatus(
        run=run_id,
        kind="vote",
        total_steps=TOTAL_STEPS,
        bench_every=CHUNK_STEPS,
        phase="init",
    )
    try:
        # Fail fast (status-visible) before any money is spent: a warm start
        # that is itself an RL result is a known-losing configuration.
        check_warm_start_stacking()
        check_warm_start_state_match()
        check_explicit_baselines()
        _campaign(rs)
    except BaseException as e:  # record the crash for the status CLI, re-raise untouched
        rs.fail(error=f"{type(e).__name__}: {e}")
        raise


def _campaign(rs: RunStatus) -> None:
    # Reboot-proof resume (the R1-Zero lesson, see campaign_resume): a state
    # sidecar carries steps_done + per-chunk results across workflow reboots,
    # so a restart resumes at the first un-checkpointed step / un-benched
    # chunk instead of redoing hours of work.
    state_path = os.environ.get(
        "VOTE_STATE_FILE",
        os.path.normpath(os.path.join(
            os.path.dirname(__file__), "..", "artifacts", "runs",
            f"{rs.run}.campaign.state.json")),
    )
    state = campaign_resume.load_state(state_path)
    if state.get("attempt") != ATTEMPT or state.get("finished"):
        state = {"attempt": ATTEMPT}  # stale sidecar: a fresh campaign
    # The trainer bumps steps_done in this sidecar at every checkpoint save.
    os.environ[campaign_resume.STATE_FILE_ENV] = state_path

    steps_done = int(state.get("steps_done", 0))
    results: list[dict] = list(state.get("results", []))  # one per benched chunk
    # Primary-signal history (base first) for the degrading-trend stop rule:
    # greedy completion in the greedy lane, sampled completion otherwise.
    primary_history: list[float] = list(
        state.get("primary_history")
        or [BASE_GREEDY if GREEDY_LANE else BASE_SAMPLED])
    # Greedy lane's mode-collapse kill switch thresholds (per-step diagnostics).
    wing_limit = float(os.environ.get("VOTE_WING_LIMIT", "0.5"))
    collapse_limit = float(os.environ.get("VOTE_COLLAPSE_LIMIT", "0.5"))
    # Iterated mode: both-axes gate tolerance (one game on a 20-game bench),
    # the previous checkpoint's bench pair, and the last PASSING chunk record.
    gate_tol = float(os.environ.get("VOTE_GATE_TOL", "0.05"))
    prev_greedy = float(state.get("prev_greedy", BASE_GREEDY))
    prev_sampled = float(state.get("prev_sampled", BASE_SAMPLED))
    last_pass: dict | None = state.get("last_pass")
    stopped_early = bool(state.get("stopped"))

    def _persist() -> None:
        state.update(
            steps_done=steps_done, results=results,
            primary_history=primary_history,
            prev_greedy=prev_greedy, prev_sampled=prev_sampled,
            last_pass=last_pass,
        )
        campaign_resume.save_state(state_path, state)

    if steps_done or results:
        print(f"Resuming campaign from sidecar {state_path}: "
              f"{len(results)} chunk(s) benched, {steps_done} step(s) trained"
              + (f" -- stopped early ({state['stopped']})" if stopped_early else ""))
    _persist()

    # The rehearsal anchor needs its static corpus *before* the first chunk --
    # built once from the frozen warm-start sampler (or pulled from object
    # storage), never resampled mid-campaign.
    if Config().rl_rehearsal_weight > 0:
        rs.update(phase="rehearsal corpus", force=True)
        path = rehearsal.ensure_corpus(Config())
        print(f"Rehearsal corpus ready: {path}")

    for chunk in range(len(results) + 1, CHUNKS + 1):
        if stopped_early:
            # A previous session already hit a stop rule; a rebooted workflow
            # must not train past it -- fall through to the final verdict.
            break
        # Step-level resume: skip the steps of this chunk that already have a
        # training checkpoint (the trainer bumps steps_done in the sidecar at
        # every checkpoint save; a reboot otherwise redoes the whole chunk).
        done_in_chunk = campaign_resume.first_step(steps_done, chunk - 1, CHUNK_STEPS)
        remaining_steps = CHUNK_STEPS - done_in_chunk
        if done_in_chunk and remaining_steps > 0:
            print(f"resume: chunk {chunk} already has {done_in_chunk} "
                  f"checkpointed step(s); training the remaining {remaining_steps}")
        # Resume from our own frontier if it exists, else warm-start from scale2m.
        if checkpoints.load_pointer(checkpoints.RL):
            os.environ["RL_RESUME"] = "1"
            os.environ.pop("RL_INIT_FROM", None)
        else:
            os.environ.pop("RL_RESUME", None)
            os.environ["RL_INIT_FROM"] = WARM_START_STATE
        os.environ["RL_STEPS"] = str(remaining_steps)
        # Standard campaign contract (see run_status): the chunk's rl_train
        # reports campaign-absolute steps into OUR doc and never finishes it.
        os.environ["RUN_ID"] = rs.run
        os.environ["RUN_TOTAL_STEPS"] = str(TOTAL_STEPS)
        os.environ["RUN_STEP_OFFSET"] = str(steps_done)
        os.environ["RUN_FINISH"] = "0"
        # Iterated re-anchoring: between chunks, rebuild the rehearsal corpus
        # by sampling the *current* frontier (the previous chunk's sampler) so
        # the anchor tracks the moving policy instead of dragging it back to
        # the run-start reference. Chunk 1 keeps the pre-built warm-start
        # corpus (the current checkpoint IS the warm start there). On-policy
        # positions already regenerate every step from the current weights.
        if ITERATED and chunk > 1:
            corpus_path = os.path.join(
                Config().data_dir, f"rehearsal_{rs.run}_chunk{chunk}.jsonl"
            )
            if os.path.exists(corpus_path):
                # Mid-chunk reboot resume: the corpus for this chunk was
                # already rebuilt -- never resample it (the anchor must stay
                # static within a chunk).
                print(f"re-anchor: reusing existing corpus {corpus_path}")
                os.environ["RL_REHEARSAL_PATH"] = corpus_path
            else:
                prev_sampler = checkpoints.load_pointer(checkpoints.RL_SAMPLER)
                if not prev_sampler:
                    raise SystemExit(
                        "iterated mode: no previous chunk sampler to re-anchor from"
                    )
                rs.update(step=steps_done, phase=f"re-anchor {chunk}/{CHUNKS}", force=True)
                print(f"\n########## re-anchoring rehearsal corpus for chunk {chunk} ##########")
                new_corpus = rehearsal.rebuild_corpus_from_sampler(
                    prev_sampler, corpus_path, Config(), seed=chunk,
                )
                os.environ["RL_REHEARSAL_PATH"] = new_corpus
        config = Config()  # re-read env for this chunk

        if remaining_steps > 0:
            rs.update(step=steps_done, phase=f"rl chunk {chunk}/{CHUNKS}", force=True)
            print(f"\n########## chunk {chunk}/{CHUNKS}: {remaining_steps} RL steps ##########")
            rl_train.main(config)
        else:
            print(f"resume: chunk {chunk} training already complete -- benching")
        steps_done = chunk * CHUNK_STEPS

        sampler_path = checkpoints.load_pointer(checkpoints.RL_SAMPLER)
        if not sampler_path:
            raise SystemExit("chunk finished but no vote_rl_sampler pointer -- aborting")

        rs.update(step=steps_done, phase=f"bench chunk {chunk}/{CHUNKS}", force=True)
        print(f"\n########## chunk {chunk} both-policies benchmark (20+20) ##########")
        greedy, sampled = _bench(
            sampler_path, config, owner_run=rs.run,
            greedy_cache=os.path.join(
                os.path.dirname(state_path), f"{rs.run}_gate_chunk{chunk}.greedy.json"),
        )

        rec = {
            "chunk": chunk,
            "steps_total": steps_done,
            "sampler_path": sampler_path,
            "greedy": greedy.as_metrics(),
            "sampled": sampled.as_metrics(),
        }
        results.append(rec)
        _append_log(rec)

        primary = greedy.completion_rate if GREEDY_LANE else sampled.completion_rate
        primary_name = "greedy" if GREEDY_LANE else "sampled"
        primary_history.append(primary)
        regressed = primary < SAMPLED_FLOOR
        # The standard trend rule: 2+ consecutive declines of the primary signal
        # = degrading = stop, even above the floor. Decay past the plateau is
        # overtraining, not a tuning problem.
        degrading = _degrading(primary_history)
        # Greedy lane's mode-collapse kill switch: the trainer's latest per-step
        # diagnostics (wing-pawn candidate fraction, collapsed-group rate).
        diag = _last_step_diagnostics(rs.run) if GREEDY_LANE else {}
        wing_frac = diag.get("wing_frac")
        collapsed = GREEDY_LANE and (
            (wing_frac is not None and wing_frac > wing_limit)
            or (diag.get("collapse_rate") is not None
                and diag["collapse_rate"] > collapse_limit)
        )
        if GREEDY_LANE:
            goal = greedy.completion_rate > BASE_GREEDY and not collapsed
        else:
            goal = greedy.completion_rate > BASE_GREEDY and sampled.completion_rate >= BASE_SAMPLED
        # Iterated mode's both-axes ratchet vs the *previous* checkpoint.
        gate_ok = True
        if ITERATED:
            gate_ok = gate_pass(
                prev_greedy, prev_sampled,
                greedy.completion_rate, sampled.completion_rate, gate_tol,
            )
        verdict = (
            "MODE COLLAPSE -- stop" if collapsed
            else ("GATE FAILED (both axes) -- stop" if (ITERATED and not gate_ok)
                  else (f"{primary_name.upper()} REGRESSION -- stop" if regressed
                        else (f"{primary_name.upper()} DEGRADING -- stop" if degrading
                              else ("goal met" if goal else "continue"))))
        )
        if ITERATED and gate_ok:
            # This chunk is the new ratchet position: the next gate compares
            # against it, and it becomes the campaign result if a later chunk fails.
            last_pass = rec
            prev_greedy, prev_sampled = greedy.completion_rate, sampled.completion_rate
        _persist()  # chunk fully benched -- a reboot resumes at the next chunk
        wing_col = (
            f" {_fmt_pct(wing_frac)} |" if GREEDY_LANE and wing_frac is not None
            else (" - |" if GREEDY_LANE else "")
        )
        _append_notes(
            f"| {chunk} | {steps_done} | {_fmt_pct(greedy.completion_rate)} | "
            f"{greedy.score:.2f} | "
            f"{greedy.as_metrics().get('median_forfeit_ply', '-')} | "
            f"{_fmt_pct(sampled.completion_rate)} | {sampled.score:.2f} | "
            f"{sampled.as_metrics().get('median_forfeit_ply', '-')} |{wing_col} {verdict} |"
        )
        print(f"chunk {chunk} verdict: {verdict}")
        rs.record_bench(
            step=steps_done,
            greedy=rec["greedy"],
            sampled=rec["sampled"],
            sampler_path=sampler_path,
            source="inline",
            verdict=verdict,
        )
        if regressed or degrading or collapsed or (ITERATED and not gate_ok):
            reason = (
                f"mode-collapse kill switch (wing_frac={wing_frac}, "
                f"collapse_rate={diag.get('collapse_rate')})" if collapsed
                else ("failed the both-axes gate vs the previous checkpoint "
                      f"(prev greedy {prev_greedy:.0%} / sampled {prev_sampled:.0%}, "
                      f"tol {gate_tol:.0%})" if (ITERATED and not gate_ok)
                      else (f"fell below the {SAMPLED_FLOOR:.0%} floor" if regressed
                            else "declined two chunks in a row (degrading trend)"))
            )
            print(
                f"{primary_name} completion {primary:.0%}: {reason} -- "
                "stopping instead of continuing blind."
            )
            rs.update(
                note=f"stopped early: {primary_name} completion {reason}",
                force=True,
            )
            # Remember the stop across reboots: a restarted workflow must go
            # straight to the final verdict, never train past a stop rule.
            state["stopped"] = reason
            _persist()
            break

    # ---- final verdict: register the best chunk with full metrics ----------
    def _key(r: dict):
        s, g = r["sampled"]["completion_rate"], r["greedy"]["completion_rate"]
        if GREEDY_LANE:
            return (g, s)
        return (s >= BASE_SAMPLED, s, g)

    if ITERATED:
        # The iterated campaign's result is the LAST PASSING checkpoint (the
        # ratchet position), never a bench-peak that later failed its gate.
        best = last_pass
    else:
        best = max(results, key=_key) if results else None
    if best is None:
        note = (
            "chunk 1 failed its gate -- the base stays the result; nothing registered"
            if ITERATED and results
            else "no chunks completed -- nothing registered"
        )
        state["finished"] = True
        _persist()
        rs.finish(note=note)
        print(note)
        return

    g, s = best["greedy"], best["sampled"]
    # The 20+20 gate is a stop/continue signal ONLY -- its numbers are +/-10%
    # noisy and have misled in both directions (vote5 base, vote6 chunk-2,
    # vote7). The registry label and the win/loss verdict are therefore
    # DEFERRED: the entry is registered as "wide bench pending", the 50+50
    # wide bench runs inline right after, and only its numbers name the
    # result. Labels never carry gate-only numbers for final results.
    lane = (
        f"{'Greedy-lane' if GREEDY_LANE else 'Vote-preserving'} RL"
        f"{f' v{ATTEMPT}' if ATTEMPT >= 2 else ''} "
        f"({best['steps_total']} steps)"
    )
    pending_label = f"{lane}: wide bench pending -- verdict deferred (gate is stop/continue only)"
    metrics = {
        "warm_start": WARM_START_ID,
        "rl_steps_total": best["steps_total"],
        "rl_lr": float(os.environ["RL_LR"]),
        "rl_entropy_coef": float(os.environ["RL_ENTROPY_COEF"]),
        "rl_explore_temperature": float(os.environ["RL_EXPLORE_TEMPERATURE"]),
        "reward": (
            "0.5*cp-loss-vs-best + 0.5*vote-continuation (best-of-8 legal vote "
            "@ T=0.5, 8-ply window; on-policy, plies 0-60)"
            if os.environ.get("RL_VOTE_REWARD", "0") not in ("0", "false", "False", "")
            else (
                f"{1 - float(os.environ.get('RL_OUTCOME_WEIGHT', '0.5')):g}*cp-loss-vs-best + "
                f"{float(os.environ.get('RL_OUTCOME_WEIGHT', '0.5')):g}*outcome/completion "
                f"(greedy self-continuation, "
                f"{os.environ.get('RL_OUTCOME_ROLLOUT_PLIES', '8')}-ply window; "
                "legal end > survive > early forfeit; on-policy, plies "
                f"0-{os.environ.get('RL_PREFIX_MAX_PLIES', '60')})"
                if os.environ.get("RL_OUTCOME_REWARD", "0") not in ("0", "false", "False", "")
                else "cp-loss-vs-best (on-policy, plies 0-60)"
            )
        ),
        **(
            {
                "anchor": (
                    f"mass-covering rehearsal NLL w={os.environ.get('RL_REHEARSAL_WEIGHT')} "
                    f"(static {os.environ.get('RL_REHEARSAL_SOURCE', 'scale2m')} samples, "
                    f"cp-loss<=40) + boundary gating (drop groups >=90% solved)"
                )
            }
            if float(os.environ.get("RL_REHEARSAL_WEIGHT", "0") or "0") > 0
            else {}
        ),
        **({"iterated_reanchoring": True} if ITERATED else {}),
        "vs_stockfish_skill": 0,
        "games": 20,
        "greedy": g,
        "sampled": s,
        "baseline": {"greedy_completion": BASE_GREEDY, "sampled_completion": BASE_SAMPLED},
    }
    # Idempotent across reboots: a resumed campaign (e.g. killed mid-wide-bench)
    # must not append a second "wide bench pending" entry for the same chunk --
    # register_checkpoint_once matches on the sampler URI and returns the
    # existing id instead (vote12 double-registered exactly this way).
    ckpt_id = checkpoints.register_checkpoint_once(
        f"vote{ATTEMPT}_rl" if ATTEMPT >= 2 else "vote_rl",
        best["sampler_path"], label=pending_label, metrics=metrics,
        modes=["terse"],  # vote-lane RL trains/serves the terse play format
    )
    _append_notes_once(
        f"Registered as `{ckpt_id}`",
        f"\n**Outcome (20+20 gate, provisional):** best chunk {best['chunk']} "
        f"({best['steps_total']} steps): greedy {_fmt_pct(g['completion_rate'])}, "
        f"sampled {_fmt_pct(s['completion_rate'])}. The gate is a stop/continue "
        f"signal only -- the verdict below comes from the 50+50 wide bench. "
        f"Registered as `{ckpt_id}` (wide bench pending). Default untouched."
    )
    print(f"Registered best chunk as {ckpt_id} -- wide bench pending.")

    # ---- final verdict: the 50+50 wide bench names the result ---------------
    wb_games = env_int("VOTE_WIDE_BENCH_GAMES", 50)
    if wb_games <= 0:
        note = (
            f"{pending_label} -- VOTE_WIDE_BENCH_GAMES=0: arm the Wide Bench "
            f"workflow for {ckpt_id} before quoting any numbers"
        )
        _append_notes_once(
            f"**Final verdict:** DEFERRED -- wide bench skipped "
            f"(VOTE_WIDE_BENCH_GAMES=0). Run the Wide Bench workflow for "
            f"`{ckpt_id}`",
            f"\n**Final verdict:** DEFERRED -- wide bench skipped "
            f"(VOTE_WIDE_BENCH_GAMES=0). Run the Wide Bench workflow for "
            f"`{ckpt_id}`; the registry label stays \"wide bench pending\" "
            f"until it lands."
        )
        print(note)
        state["finished"] = True
        _persist()
        rs.finish(
            note=note, best_chunk=best["chunk"],
            sampler_path=best["sampler_path"], checkpoint_id=ckpt_id,
        )
        return

    rs.update(step=steps_done, phase=f"wide bench {wb_games}+{wb_games} (final verdict)", force=True)
    print(f"\n########## final wide bench ({wb_games}+{wb_games}) of {ckpt_id} ##########")
    wb_greedy, wb_sampled = wide_bench.bench_pair(
        best["sampler_path"], wb_games, 0, rs, step_offset=steps_done, label_prefix="wide_",
        greedy_cache=os.path.join(
            os.path.dirname(state_path), f"{rs.run}_final_widebench.greedy.json"),
    )
    wg, ws = wb_greedy.completion_rate, wb_sampled.completion_rate
    if GREEDY_LANE:
        success = wg > BASE_GREEDY
    else:
        success = wg > BASE_GREEDY and ws >= BASE_SAMPLED
    label = (
        f"{lane}: greedy={_fmt_pct(wg)} sampled={_fmt_pct(ws)} "
        f"({wb_games}+{wb_games} wide bench)"
        + ("" if success else " -- negative result, base stays stronger")
    )
    wide_bench.annotate_wide_bench(ckpt_id, wb_greedy, wb_sampled, wb_games, 0, label=label)
    rs.record_bench(
        step=steps_done,
        greedy=wb_greedy.as_metrics(),
        sampled=wb_sampled.as_metrics(),
        sampler_path=best["sampler_path"],
        source="wide_bench",
        verdict="SUCCESS" if success else "NEGATIVE RESULT",
    )
    _append_notes_once(
        f"Registry label set from the wide-bench numbers: `{label}`",
        f"\n**Final verdict ({wb_games}+{wb_games} wide bench):** "
        f"{'SUCCESS' if success else 'NEGATIVE RESULT'} -- best chunk "
        f"{best['chunk']} ({best['steps_total']} steps): greedy {_fmt_pct(wg)} "
        f"(gate said {_fmt_pct(g['completion_rate'])}; base {_fmt_pct(BASE_GREEDY)}), "
        f"sampled {_fmt_pct(ws)} (gate said {_fmt_pct(s['completion_rate'])}; "
        f"base {_fmt_pct(BASE_SAMPLED)}). Registry label set from the wide-bench "
        f"numbers: `{label}`. Default untouched."
    )
    print(f"Campaign complete. Wide-bench verdict: {label}")
    state["finished"] = True
    _persist()
    rs.finish(
        note=label,
        best_chunk=best["chunk"],
        sampler_path=best["sampler_path"],
        checkpoint_id=ckpt_id,
    )


if __name__ == "__main__":
    main()
