"""
rl_train -- stage 2: reinforcement learning (GRPO)
==================================================

Supervised training got the model to imitate good moves. RL now lets it *improve
past its teacher's demonstrations* by trying moves and being rewarded for the
outcomes. We use **GRPO** (Group Relative Policy Optimization), which is popular
because it is simple and needs no separate "value network".

The one idea in GRPO
--------------------
For each position, sample a *group* of candidate moves (say 8). Score each with
the reward from ``rl_env``. Then judge every move **relative to its group's
average**:

    advantage = (reward - group_mean) / (group_std + eps)

A move that beat its group's average gets a positive advantage (make it more
likely); a below-average move gets a negative advantage (make it less likely).
Comparing moves *for the same position* against each other cancels out how
intrinsically easy or hard that position is -- that is the "group relative" trick,
and it is why we don't need a value network to tell us what "good" means here.

If every move in a group earns the same reward, the advantages are all zero and
there is nothing to learn from that position, so we skip it.

The loop mirrors ``sft_train`` -- sample, score, build datums, forward_backward /
optim_step -- but the datums now carry per-token ``logprobs`` (from sampling) and
``advantages`` instead of a supervised mask, and the loss is
``importance_sampling`` instead of ``cross_entropy``.

Run it after SFT::

    python -m chess_trainer.rl_train
"""

from __future__ import annotations

import math
import os
import statistics
import time
import uuid

import chess
from tinker import types

from chess_trainer.config import Config, CONFIG
from chess_trainer import checkpoints, chess_core, consumption_ledger, rehearsal, rl_env
from chess_trainer.tinker_io import (
    await_future,
    make_service_client,
    make_training_client,
    get_tokenizer,
    encode,
    make_sampling_params,
    batch_sample_moves,
    require_action_logprobs,
    build_rl_datum,
    save_sampler_and_get_resilient_client,
)
from chess_trainer import campaign_resume
from chess_trainer import stockfish_engine as sf
from chess_trainer.run_status import RunStatus, env_int


def _make_training_client(config: Config):
    """Pick the weights RL starts from, in priority order:

    1. If ``RL_RESUME=1`` and a previous RL checkpoint exists, continue from it.
       This lets a long RL run be split across several shorter invocations
       (handy when a single process would run longer than a time limit allows).
    2. Otherwise resume from the SFT adapter -- RL on a supervised warm-start is
       far more sample efficient than RL from scratch (the model already plays
       mostly-legal moves, so the reward signal is informative from step one).
    3. Otherwise start from the base model.
    """
    if os.environ.get("RL_RESUME") == "1":
        rl_path = checkpoints.load_pointer(checkpoints.RL)
        if rl_path:
            # The flat RL pointer is convention, not authority: refuse a
            # sampler path *before* touching the provider.
            checkpoints.require_state_checkpoint(rl_path, checkpoints.RL)
            print(f"Resuming RL from previous RL checkpoint: {rl_path}")
            return make_service_client().create_training_client_from_state(
                checkpoints.require_state_checkpoint(rl_path, checkpoints.RL))
        print("RL_RESUME=1 but no RL checkpoint found -- falling back to SFT.")

    # RL_INIT_FROM lets an *isolated* campaign (e.g. CKPT_PREFIX=cot_) warm-start
    # from an existing, unprefixed state checkpoint -- either a raw tinker:// path
    # or a pointer key like "v2_rl" / "v2_sft". Without this, a fresh prefix would
    # find no SFT under its prefix and fall all the way back to the base model. The
    # value must be a *state* checkpoint (save_state), not a sampler checkpoint --
    # enforced fail-closed by checkpoints.require_state_checkpoint below.
    init_from = os.environ.get("RL_INIT_FROM")
    if init_from:
        path = init_from if init_from.startswith("tinker://") else checkpoints.load_pointer(init_from)
        if not path:
            raise SystemExit(
                f"RL_INIT_FROM={init_from!r} did not resolve to a checkpoint path "
                "(expected a tinker:// state path or a known pointer key)."
            )
        checkpoints.require_state_checkpoint(path, f"RL_INIT_FROM={init_from}")
        print(f"Starting RL from RL_INIT_FROM ({init_from}): {path}")
        return make_service_client().create_training_client_from_state(
            checkpoints.require_state_checkpoint(path, f"RL_INIT_FROM={init_from}"))

    sft_path = checkpoints.load_pointer(checkpoints.SFT)
    if sft_path:
        checkpoints.require_state_checkpoint(sft_path, checkpoints.SFT)
        print(f"Resuming RL from SFT checkpoint: {sft_path}")
        return make_service_client().create_training_client_from_state(
            checkpoints.require_state_checkpoint(sft_path, checkpoints.SFT))
    print("No SFT checkpoint found -- starting RL from the base model (slower).")
    return make_training_client(config)


def main(config: Config = CONFIG) -> str:
    """Entry point: RL with standard run reporting (see run_status).

    Standalone runs own their doc. A campaign orchestrator that trains in
    chunks shares its doc via env (the standard campaign contract):
    RUN_ID (shared run), RUN_TOTAL_STEPS (campaign total), RUN_STEP_OFFSET
    (steps done before this chunk), RUN_FINISH=0 (orchestrator finishes).
    The same envs work for manual RL_RESUME=1 chunking.
    """
    run_id = os.environ.get("RUN_ID") or f"rl-{time.strftime('%Y%m%d')}"
    owns_run = os.environ.get("RUN_FINISH", "1") != "0"
    try:
        step_offset = env_int("RUN_STEP_OFFSET", 0)
        total_steps = env_int("RUN_TOTAL_STEPS", 0) or (step_offset + config.rl_steps)
    except ValueError as e:
        # A malformed campaign env must fail *visibly*: record it on the run
        # doc (attaching to the orchestrator's, if one exists), then re-raise.
        RunStatus(run_id, kind="rl").fail(error=str(e))
        raise
    rs = RunStatus(
        run=run_id,
        kind="rl",
        total_steps=total_steps,
        phase="init",
    )
    try:
        result = _train(config, rs, step_offset)
    except BaseException as e:  # record the crash for the status CLI, re-raise untouched
        rs.fail(error=f"{type(e).__name__}: {e}")
        raise
    if owns_run:
        rs.finish()
    else:
        rs.update(phase="chunk-done", force=True)
    return result


def _train(config: Config, rs: RunStatus, step_offset: int) -> str:
    print(config.summary())

    training_client = _make_training_client(config)
    tokenizer = get_tokenizer(training_client)
    # Candidate groups are sampled at the *exploration* temperature (falls back to
    # rl_temperature). Widening this keeps GRPO groups diverse -- one of the
    # anti-collapse levers (see config.rl_explore_temperature).
    explore_temperature = config.rl_explore_temperature or config.rl_temperature
    group_sampling_params = make_sampling_params(config, temperature=explore_temperature)
    if config.rl_entropy_coef or config.rl_explore_temperature:
        print(
            f"Anti-collapse: entropy_coef={config.rl_entropy_coef} "
            f"explore_temperature={explore_temperature}"
        )
    if config.rl_vote_reward:
        print(
            "Vote-aware reward ON: "
            f"weight={config.rl_outcome_weight} "
            f"rollout_plies={config.rl_outcome_rollout_plies} "
            f"vote=best-of-{config.rl_vote_samples} legal @ T={config.rl_vote_temperature} "
            f"(continuations play the *shipped sampled policy* vs skill "
            f"{config.rl_opponent_skill})"
        )
    elif config.rl_outcome_reward:
        print(
            "Completion-aware reward ON: "
            f"weight={config.rl_outcome_weight} "
            f"rollout_plies={config.rl_outcome_rollout_plies} "
            f"(blended with per-move cp-loss; greedy self-continuation vs skill "
            f"{config.rl_opponent_skill})"
        )
    # Mass-covering rehearsal anchor (see chess_trainer.rehearsal): a static
    # corpus pre-sampled from the frozen warm-start, blended into every step as
    # a down-weighted NLL term. Loaded up front so a missing corpus fails the
    # run *before* any Tinker spend, never silently mid-run.
    rehearsal_pairs: list[dict] = []
    if config.rl_rehearsal_weight > 0:
        rehearsal_pairs = rehearsal.load_corpus(rehearsal.corpus_path(config))
        print(
            f"Rehearsal anchor ON: weight={config.rl_rehearsal_weight} "
            f"batch={config.rl_rehearsal_batch} corpus={len(rehearsal_pairs)} pairs "
            f"({rehearsal.corpus_path(config)})"
        )
    if config.rl_boundary_gate:
        print(
            "Boundary gating ON: dropping groups with >= "
            f"{config.rl_gate_solved_frac:.0%} of candidates at reward >= "
            f"{config.rl_gate_solved_reward} (train on the frontier only)"
        )
    adam = types.AdamParams(learning_rate=config.rl_learning_rate, beta1=0.9, beta2=0.95, eps=1e-8)

    # How we build each step's positions:
    #   * on-policy: regenerate the batch from the *current* weights every step by
    #     playing the model against a weak Stockfish (closes the train/eval
    #     distribution gap -- see rl_env.generate_onpolicy_positions).
    #   * static:    build one pool up front from the dataset/random games and
    #     slice through it (the older behaviour, kept as a fallback).
    onpolicy = config.rl_onpolicy
    positions: list = []
    if onpolicy:
        print("Position pool: on-policy (regenerated each step from the current weights)")
    else:
        positions = rl_env.sample_positions(config, n=config.rl_batch_size * config.rl_steps)
        print(f"Position pool: {len(positions)} static positions")

    # Track the most recent step's stats so we can attach them to the registry
    # entry as lightweight "metrics already on hand" (no extra eval pass).
    last_mean_reward = float("nan")
    last_legality = float("nan")
    last_collapse_rate = float("nan")
    last_wing_frac = float("nan")

    # One Stockfish process for the rollout opponent (its Skill Level is
    # reconfigured per move, so it can't be shared across threads), plus a pool of
    # engines that grade each step's candidate moves in parallel.
    with sf.open_engine() as engine, sf.EnginePool(size=config.rl_score_workers) as pool:
        for step in range(config.rl_steps):
            rs.update(step=step_offset + step, phase="rollout")
            # Fresh sampling weights that reflect the latest training update.
            # Resilient wrapper (not save_weights_and_get_sampling_client): a
            # hung Tinker session mid-rollout gets a wall-clock watchdog +
            # session rebuild instead of silently freezing a multi-day run
            # (see tinker_io.run_resilient; TINKER_SAMPLE_TIMEOUT/RETRIES).
            sampling_client = save_sampler_and_get_resilient_client(
                training_client, f"chess-rl-rollout-{uuid.uuid4().hex[:8]}"
            )

            if onpolicy:
                # Positions the current policy actually reaches in real games.
                batch = rl_env.sample_positions(
                    config,
                    n=config.rl_batch_size,
                    seed=step,
                    sampling_client=sampling_client,
                    tokenizer=tokenizer,
                    engine=engine,
                )
            else:
                # Take the next slice of the static pool (wrapping around).
                start = (step * config.rl_batch_size) % max(1, len(positions))
                batch = positions[start : start + config.rl_batch_size]

            # Sample a GROUP of candidate moves for every position at once. This
            # fans all requests out to Tinker concurrently instead of paying one
            # blocking round-trip per position.
            group_samples = batch_sample_moves(
                sampling_client,
                tokenizer,
                [pos.prompt for pos in batch],
                config.rl_group_size,
                group_sampling_params,
            )
            # Grade every candidate of every group in one parallel pass across the
            # engine pool (baselines and after-move evals are deduped internally).
            graded_batch = [
                (pos.board, [s.text for s in samples]) for pos, samples in zip(batch, group_samples)
            ]
            if config.rl_vote_reward or config.rl_outcome_reward:
                # Blend in a continuation-aware term. Two flavours share the same
                # machinery, differing only in *which policy* plays the candidate's
                # game forward (sampler rebuilt each step for the latest weights):
                #   * vote-aware (rl_vote_reward): the shipped best-of-N legal
                #     majority vote -- a candidate scores well only if the *vote*
                #     can finish from it, protecting the sampled policy.
                #   * completion-aware (rl_outcome_reward): greedy argmax, matching
                #     how greedy completion is measured.
                if config.rl_vote_reward:
                    outcome_sampler = rl_env.make_vote_move_sampler(
                        sampling_client, tokenizer, config
                    )
                else:
                    outcome_sampler = rl_env._make_default_move_sampler(
                        sampling_client, tokenizer, config, temperature=0.0
                    )
                scored = rl_env.score_batch_outcome(
                    pool, graded_batch, config, engine, outcome_sampler
                )
            else:
                scored = rl_env.score_batch(pool, graded_batch, config)

            datums: list[types.Datum] = []
            all_rewards: list[float] = []
            legal_flags: list[bool] = []
            # Reward variance *among legal moves* within each group -- the quality
            # gradient GRPO actually learns from once illegal moves are rare.
            legal_spreads: list[float] = []
            # Collapse diagnostics: how many groups carry no gradient (skipped), and
            # how many of those are dominated by passive wing-pawn pushes -- the
            # signal that distinguishes exploration failure from reward failure.
            groups_total = 0
            groups_collapsed = 0
            groups_collapsed_passive = 0
            groups_gated = 0
            move_type_counts = {c: 0 for c in ("illegal", *chess_core.MOVE_TYPES)}

            for pos, samples, group_rewards in zip(batch, group_samples, scored):
                rewards = [mr.reward for mr in group_rewards]
                group_legal = [mr.legal for mr in group_rewards]
                legal_flags.extend(group_legal)
                all_rewards.extend(rewards)

                # Classify every candidate (illegal, or its opening-intent bucket)
                # so we can see whether wing-pawn moves dominate the sampled groups.
                cats = _classify_candidates(pos.board, group_rewards)
                for c in cats:
                    move_type_counts[c] += 1

                # Diagnostic: spread of reward among the *legal* moves in this
                # group. With the old win-prob reward this was ~0 (every legal move
                # scored ~0.5, so "lazy but legal" == "good and legal"); the
                # cp-loss reward should keep it clearly positive so GRPO has a real
                # quality signal to learn from.
                legal_rewards = [r for r, ok in zip(rewards, group_legal) if ok]
                if len(legal_rewards) > 1:
                    legal_spreads.append(statistics.pstdev(legal_rewards))

                # GRPO advantage with optional anti-collapse entropy bonus. A group
                # whose (shaped) reward has no spread carries no gradient and is
                # skipped -- we tally that, and whether it collapsed onto wing pawns.
                # Boundary gating: a group the policy already *solves* in nearly
                # all rollouts carries no frontier signal -- training on it only
                # sharpens the distribution (the overtraining-collapse mechanism).
                # Drop it before the advantage machinery ever sees it.
                if config.rl_boundary_gate and is_solved_group(
                    rewards, config.rl_gate_solved_reward, config.rl_gate_solved_frac
                ):
                    groups_total += 1
                    groups_gated += 1
                    continue

                surprisals = [_surprisal(s) for s in samples]
                advantages, _std = group_advantages(
                    rewards, surprisals, config.rl_entropy_coef,
                    config.rl_collapse_std_threshold, config.rl_raw_std_floor,
                )
                groups_total += 1
                if advantages is None:
                    groups_collapsed += 1
                    if _is_passive_dominated(cats):
                        groups_collapsed_passive += 1
                    continue

                prompt_ids = encode(tokenizer, pos.prompt)
                for s, advantage in zip(samples, advantages):
                    # Fail fast if the sampler didn't give us aligned per-token
                    # logprobs -- importance_sampling would otherwise train on a
                    # wrong policy ratio and silently corrupt the update.
                    action_logprobs = require_action_logprobs(s)
                    datums.append(build_rl_datum(prompt_ids, s.token_ids, action_logprobs, advantage))

            # The rehearsal anchor: alongside the GRPO loss, a down-weighted NLL
            # term on this step's deterministic slice of the frozen warm-start's
            # own samples (generator-based forward-KL -- mass-covering, unlike a
            # reverse-KL penalty). Both forward_backward calls accumulate their
            # gradients before the single optim_step applies the blend.
            rehearsal_datums: list[types.Datum] = []
            if rehearsal_pairs:
                rehearsal_datums = rehearsal.build_rehearsal_datums(
                    tokenizer,
                    rehearsal.rehearsal_slice(
                        rehearsal_pairs, step_offset + step, config.rl_rehearsal_batch
                    ),
                    config.rl_rehearsal_weight,
                )

            # A training step, only if some group (or the anchor) had a usable signal.
            if datums or rehearsal_datums:
                fb_futures = []
                if datums:
                    fb_futures.append(
                        training_client.forward_backward(datums, loss_fn="importance_sampling")
                    )
                if rehearsal_datums:
                    fb_futures.append(
                        training_client.forward_backward(rehearsal_datums, loss_fn="cross_entropy")
                    )
                optim_future = training_client.optim_step(adam)
                for f in fb_futures:
                    await_future(f, "forward_backward")
                await_future(optim_future, "optim_step")

            mean_reward = statistics.fmean(all_rewards) if all_rewards else float("nan")
            legality = (sum(legal_flags) / len(legal_flags)) if legal_flags else float("nan")
            last_mean_reward, last_legality = mean_reward, legality
            legal_spread = statistics.fmean(legal_spreads) if legal_spreads else float("nan")
            collapse_rate = groups_collapsed / groups_total if groups_total else float("nan")
            total_cands = sum(move_type_counts.values()) or 1
            wing_frac = move_type_counts["wing_pawn"] / total_cands
            last_collapse_rate, last_wing_frac = collapse_rate, wing_frac
            print(
                f"step {step:03d} | mean_reward={mean_reward:+.3f} | "
                f"legal_rate={legality:.2%} | legal_spread={legal_spread:.3f} | "
                f"datums={len(datums)} | "
                f"collapsed={groups_collapsed}/{groups_total} "
                f"(passive {groups_collapsed_passive}) | "
                f"gated={groups_gated}/{groups_total} | "
                f"rehearsal={len(rehearsal_datums)} | "
                f"moves: wing={wing_frac:.0%} "
                f"central={move_type_counts['central_pawn'] / total_cands:.0%} "
                f"minor={move_type_counts['minor_dev'] / total_cands:.0%} "
                f"castle={move_type_counts['castle'] / total_cands:.0%} "
                f"other={move_type_counts['other'] / total_cands:.0%} "
                f"illegal={move_type_counts['illegal'] / total_cands:.0%}"
            )
            rs.update(
                step=step_offset + step + 1,
                phase="train",
                metrics={
                    "mean_reward": mean_reward,
                    "legal_rate": legality,
                    "legal_spread": legal_spread,
                    "collapse_rate": collapse_rate,
                    "wing_frac": wing_frac,
                    "datums": len(datums),
                    "gated_rate": groups_gated / groups_total if groups_total else float("nan"),
                    "rehearsal_datums": len(rehearsal_datums),
                },
            )

            # Periodic crash-safe checkpoint: save state and advance the flat RL
            # pointer so RL_RESUME=1 can pick up here if a long run is interrupted.
            if (
                config.rl_checkpoint_every
                and (step + 1) % config.rl_checkpoint_every == 0
                and (step + 1) < config.rl_steps
            ):
                ckpt = await_future(
                    training_client.save_state(f"chess-rl-step{step + 1}", overwrite=True),
                    "save_state(step checkpoint)",
                )
                checkpoints.save_pointer(checkpoints.RL, ckpt.path)
                # Campaign contract: the step is resumable only now that its
                # state checkpoint exists -- advance the shared sidecar so a
                # rebooted orchestrator skips completed steps (no-op standalone).
                campaign_resume.record_steps_done(step_offset + step + 1)
                print(f"  checkpoint saved at step {step + 1}: {ckpt.path}")
                rs.update(state_path=ckpt.path, force=True)

    save_result = await_future(
        training_client.save_state("chess-rl-final", overwrite=True),
        "save_state(final)",
    )
    checkpoints.save_pointer(checkpoints.RL, save_result.path)
    campaign_resume.record_steps_done(step_offset + config.rl_steps)
    rs.update(
        step=step_offset + config.rl_steps,
        state_path=save_result.path,
        phase="export",
        force=True,
    )
    # Export a sampler checkpoint too, so evaluate/play can generate from the
    # RL-refined weights (see the note in sft_train / checkpoints).
    suffix = uuid.uuid4().hex[:8]
    sampler_result = await_future(
        training_client.save_weights_for_sampler(f"chess-rl-sampler-{suffix}"),
        "save_weights_for_sampler(final)",
    )
    checkpoints.save_pointer(checkpoints.RL_SAMPLER, sampler_result.path)
    rs.update(sampler_path=sampler_result.path, force=True)
    # Optionally register this sampler as a *named* registry milestone (visible in
    # the player's dropdown), without changing the default -- promotion stays a
    # manual step. This is OFF by default: a long campaign runs many short chunks,
    # and auto-registering every one floods the dropdown with noisy intermediates.
    # Flat pointers above are always updated, so resume/eval still see this chunk;
    # record a milestone deliberately via MILESTONE_LABEL (or RL_REGISTER_MILESTONE=1),
    # or after the fact with register_milestone.py.
    milestone_label = os.environ.get("MILESTONE_LABEL")
    ckpt_id: str | None = None
    if milestone_label or os.environ.get("RL_REGISTER_MILESTONE") == "1":
        metrics: dict = {}
        if not math.isnan(last_mean_reward):
            metrics["mean_reward"] = round(last_mean_reward, 4)
        if not math.isnan(last_legality):
            metrics["legal_rate"] = round(last_legality, 4)
        if not math.isnan(last_collapse_rate):
            metrics["collapse_rate"] = round(last_collapse_rate, 4)
        if not math.isnan(last_wing_frac):
            metrics["wing_move_frac"] = round(last_wing_frac, 4)
        ckpt_id = checkpoints.register_checkpoint(
            checkpoints.RL,
            sampler_result.path,
            label=milestone_label or f"RL ({suffix})",
            metrics=metrics,
            # RL keeps whatever prompt format it trained under; the launcher
            # declares it via RL_MODES (default: the terse play format).
            modes=checkpoints.modes_from_env("RL_MODES"),
        )
        rs.update(checkpoint_id=ckpt_id, force=True)
    # RL is a separate path from the SFT entry point, so it records its own
    # consumption. Its *positions* are generated on-policy (or synthesised) --
    # no keyed dataset supply is burned by them -- but the rehearsal anchor is a
    # real built corpus, so that is what goes in the ledger.
    consumption_ledger.record_training_run(
        rs.run, kind=consumption_ledger.KIND_RL,
        dataset_path=(rehearsal.corpus_path(config) if rehearsal_pairs else None),
        rows=(len(rehearsal_pairs) or None),
        checkpoint_id=ckpt_id,
        note=("GRPO positions are generated per step (on-policy/synthetic), not "
              "drawn from a keyed dataset; only the rehearsal anchor consumes "
              "built supply"),
        extra={"rl_steps": config.rl_steps,
               "rehearsal_pairs": len(rehearsal_pairs)},
    )
    print("RL complete.")

    # Optional: judge this chunk against the real game-level signal -- greedy
    # full-game completion vs Stockfish skill 0 -- instead of the noisy per-move
    # sampled legal_rate above. Off by default (it plays a handful of full games,
    # which costs a bit of time); enable with RL_COMPLETION_CHECK=1.
    _maybe_run_completion_check(
        config, sampler_result.path, rs=rs, step=step_offset + config.rl_steps
    )

    return save_result.path


# NOTE: the module's ``if __name__ == "__main__": main()`` guard lives at the very
# bottom of the file, *after* every helper ``main`` relies on (``_classify_candidates``
# and friends) is defined. Placing it here (before those defs) would call ``main``
# while those names are still undefined -> NameError when run as ``python -m``.
def _maybe_run_completion_check(
    config: Config,
    sampler_path: str,
    rs: RunStatus | None = None,
    step: int | None = None,
) -> None:
    """Run the greedy completion benchmark on the just-saved sampler, if enabled.

    We evaluate the *freshly exported* sampler directly (rather than re-resolving
    the registry) so the number reflects exactly the weights this chunk produced.
    """
    if os.environ.get("RL_COMPLETION_CHECK") != "1":
        return

    from chess_trainer import completion_benchmark as cb

    if rs is not None:
        rs.update(phase="bench", force=True)
    print("\nRunning post-chunk completion check (RL_COMPLETION_CHECK=1)...")
    service_client = make_service_client()
    sampling_client = service_client.create_sampling_client(model_path=sampler_path)
    tokenizer = sampling_client.get_tokenizer()
    with sf.open_engine() as engine:
        report = cb.run_completion_benchmark(
            sampling_client, tokenizer, engine, config, config.completion_games, skill_level=0
        )
    cb.print_report(report, skill_level=0)
    if rs is not None:
        rs.record_bench(
            step=step if step is not None else config.rl_steps,
            greedy=report.as_metrics(),
            sampler_path=sampler_path,
            source="inline",
        )


def _surprisal(sample) -> float:
    """Sequence-level surprisal ``-sum log p(tokens)`` of a sampled move.

    This is the per-sample entropy estimate the anti-collapse bonus rewards:
    ``E[-log p(x)] = H(p)``, so paying the policy for high-surprisal samples pushes
    it to keep its probability mass spread instead of collapsing onto one move.
    Requires aligned logprobs (RL already needs them for importance sampling).
    """
    return -sum(require_action_logprobs(sample))

def group_advantages(
    rewards: list[float],
    surprisals: list[float],
    entropy_coef: float,
    collapse_threshold: float,
    raw_std_floor: float = 0.0,
) -> tuple[list[float] | None, float]:
    """Turn a GRPO group's per-candidate rewards into centered advantages.

    Returns ``(advantages, std)``. ``advantages`` is ``None`` when the group is
    *collapsed* -- its (shaped) reward std is below ``collapse_threshold``, meaning
    every candidate looks the same and there is no gradient to learn from.

    The **anti-collapse** part: when ``entropy_coef > 0`` we add
    ``entropy_coef * surprisal`` to each candidate's reward *before* centering. A
    group that was zero-variance on task reward alone (e.g. eight near-identical
    wing-pawn pushes) regains variance from how surprising each candidate was, so
    the policy still gets a gradient -- and one that rewards the rarer moves. With
    ``entropy_coef == 0`` this is exactly the original GRPO centering.

    ``raw_std_floor`` (opt-in) gates on the *raw task-reward* std BEFORE entropy
    shaping: groups whose task reward carries no signal are skipped entirely.
    The shaped-std rescue above exists for pathological passive collapse (eight
    identical wing pushes -- the SFT'd-8B lesson); on a naturally-diverse base
    the same rescue turns benign reward-flat groups ("all these moves are fine")
    into pure trace-rarity training, and the 1/std normalization amplifies that
    noise into full-scale updates (the r1zero chunk-2 regression). 0 preserves
    the legacy behavior exactly.
    """
    if raw_std_floor > 0.0:
        raw_std = statistics.pstdev(rewards) if len(rewards) > 1 else 0.0
        if raw_std < raw_std_floor:
            return None, raw_std
    if entropy_coef:
        shaped = [r + entropy_coef * s for r, s in zip(rewards, surprisals)]
    else:
        shaped = list(rewards)

    n = len(shaped)
    mean = statistics.fmean(shaped)
    std = statistics.pstdev(shaped) if n > 1 else 0.0
    if std < collapse_threshold:
        return None, std
    return [(r - mean) / (std + 1e-6) for r in shaped], std

def regret_group_advantages(
    rewards: list[float],
    legal_flags: list[bool],
    surprisals: list[float],
    config,
) -> tuple[list[float] | None, str]:
    """R1-Zero v2 two-stage variance allocation (see
    ``docs/research/R1ZERO_V2_DESIGN.md`` section 2).

    GRPO's plain ``(r - mean)/std`` lets the illegal<->legal reward gap eat the
    legal-quality spread in mixed groups (~63% of advantage variance in the v1
    campaign) -- the model then learns legality, not chess. This allocator keeps
    the lexicographic ordering invariant but assigns variance explicitly:

    1. **Quality** is normalized within the LEGAL subset only, gets the
       per-token entropy tie-break capped at ``rl_adv_entropy_cap`` (so entropy
       can never reorder across the legality gap), and is clipped to
       ``+/- rl_adv_clip``.
    2. **Illegal candidates** are pinned ``rl_illegal_adv_gap`` below the
       post-clip legal minimum (never variance-scaled -- constant legality
       pressure); unparsable candidates may arrive with a lower reward and keep
       their extra notch (scaled relative to the -1.0 band).
    3. The whole group is **mean-centered last** (translation-only, so the
       ordering from 1-2 cannot invert). No clipping after step 2.

    Group skip gates on the **legal-subset** spread, not the raw spread: a
    group of illegals plus engine-equivalent legals has a large raw std but
    zero useful quality signal. Returns ``(advantages, kind)`` where ``kind``
    is ``"quality"``, ``"legality_only"`` (spread-flat but usefully mixed), or
    a skip reason (``"all_illegal"``, ``"flat_legal"``) with ``advantages`` =
    ``None``.
    """
    n = len(rewards)
    if n == 0 or len(legal_flags) != n or len(surprisals) != n:
        raise ValueError("rewards, legal_flags and surprisals must be same nonzero length")

    legal_idx = [i for i in range(n) if legal_flags[i]]
    if not legal_idx:
        return None, "all_illegal"

    legal_rewards = [rewards[i] for i in legal_idx]
    legal_std = statistics.pstdev(legal_rewards) if len(legal_idx) > 1 else 0.0
    legal_frac = len(legal_idx) / n

    flat = legal_std < config.rl_legal_spread_floor
    if flat and legal_frac >= config.rl_legal_frac_skip:
        # Mostly-legal and engine-equivalent: nothing to learn, even if a stray
        # illegal makes the raw spread look large.
        return None, "flat_legal"

    adv = [0.0] * n
    kind = "quality"
    cap = max(0.0, config.rl_adv_entropy_cap)

    # Entropy tie-break, centered within the legal subset and hard-capped so it
    # can never bridge the legality gap.
    def _entropy_term(i: int, mean_s: float, std_s: float) -> float:
        if config.rl_entropy_coef <= 0.0 or std_s <= 0.0:
            return 0.0
        t = config.rl_entropy_coef * (surprisals[i] - mean_s) / (std_s + 1e-6)
        return max(-cap, min(cap, t))

    mean_s = statistics.fmean(surprisals[i] for i in legal_idx)
    std_s = statistics.pstdev([surprisals[i] for i in legal_idx]) if len(legal_idx) > 1 else 0.0

    if flat:
        # Usefully mixed but quality-flat: train legality only (quality term 0,
        # entropy tie-break within cap). Tallied separately by the caller.
        kind = "legality_only"
        for i in legal_idx:
            adv[i] = _entropy_term(i, mean_s, std_s)
    else:
        mean_q = statistics.fmean(legal_rewards)
        clip = max(0.0, config.rl_adv_clip)
        for i in legal_idx:
            a = (rewards[i] - mean_q) / (legal_std + 1e-6) + _entropy_term(i, mean_s, std_s)
            adv[i] = max(-clip, min(clip, a))

    # Illegal floor from the POST-CLIP legal minimum. Unparsable candidates
    # arrive with reward < -1.0; keep their extra notch below parsable-illegal.
    floor = min([adv[i] for i in legal_idx] + [0.0]) - max(1e-6, config.rl_illegal_adv_gap)
    for i in range(n):
        if not legal_flags[i]:
            adv[i] = floor + min(0.0, rewards[i] + 1.0)  # -1.0 -> floor; -1.1 -> floor-0.1

    # Mean-center last (translation-only; ordering preserved). No further clip.
    mean_a = statistics.fmean(adv)
    return [a - mean_a for a in adv], kind
def is_solved_group(rewards: list[float], solved_reward: float, solved_frac: float) -> bool:
    """Boundary gate predicate: is this GRPO group already *solved*?

    "Solved" = at least ``solved_frac`` of the group's candidates scored at or
    above ``solved_reward`` (on the cp-loss reward scale that means legal and
    near-best; illegal moves sit at -1.0 and can never count). Training on such
    groups is what the overtraining-collapse literature identifies as the
    diversity killer: the only gradient left is "sharpen onto the winner". The
    gate drops them so updates come from the frontier only.
    """
    if not rewards:
        return False
    solved = sum(1 for r in rewards if r >= solved_reward)
    return solved / len(rewards) >= solved_frac


def _classify_candidates(board: "chess.Board", group_rewards: list) -> list[str]:
    """Label each candidate move in a group: ``"illegal"`` or its opening-intent
    bucket (see :func:`chess_core.classify_move_type`). Illegal/malformed moves
    can't be classified positionally, so they get their own bucket."""
    cats: list[str] = []
    for mr in group_rewards:
        if not mr.legal:
            cats.append("illegal")
        else:
            cats.append(chess_core.classify_move_type(board, chess.Move.from_uci(mr.move_uci)))
    return cats

def _is_passive_dominated(cats: list[str]) -> bool:
    """True when at least half of a group's *legal* candidates are wing-pawn
    pushes -- the fingerprint of a group collapsed onto the passive mode."""
    legal = [c for c in cats if c != "illegal"]
    if not legal:
        return False
    return sum(1 for c in legal if c == "wing_pawn") / len(legal) >= 0.5


if __name__ == "__main__":
    main()
