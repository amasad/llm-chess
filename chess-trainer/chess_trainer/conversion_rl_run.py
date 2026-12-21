"""
conversion_rl_run -- ONE conversion-reward RL chunk on the SFT champion (task #411)
====================================================================================

The Lichess conversion audit found the engine's decisive weakness is *finishing*:
it converted only ~56% of the games it reached +300 in, took ~60% of its
mate-in-ones, and blunders worst when it is already crushing. This campaign is
the single experiment aimed at that bucket, and the design (why it is not a
repeat of the two closed RL lanes, the reward algebra, the corpus, the
pre-registered decomposition gate) lives in
``docs/research/CONVERSION_RL_DESIGN.md``.

Recipe -- the standard one-chunk finisher rig, with only the reward and the
position pool changed:

* **Positions:** the static won-position corpus (``conversion_corpus``),
  stratified across winning / crushing / mate-in-N. Deliberately NOT on-policy:
  the whole hypothesis is about the won-position distribution, and an on-policy
  harvest would drown it in balanced middlegames.
* **Reward:** cp-loss (unchanged) + the conversion shaping
  (``RL_CONVERSION_REWARD=1``): a threshold-crossing penalty for giving the win
  back, and mate-progress credit. No continuation rollouts -- the retired
  completion/vote terms stay retired.
* **Blend:** the proven heavy rehearsal blend (weight 1.0, batch 112) with the
  anchor rebuilt from the champion's *own* sampler, plus boundary gating.
* **Size:** ONE 4-step chunk. Unconditional -- this is an experiment with the
  SFT parent as the bar, not a campaign. Every RL extension this project has
  run has regressed; there is no "it was still improving" branch.

The 20+20 completion gate after the chunk is a **stop signal only**. The verdict
is decided separately, under the shipped always-score policy (wide bench +
conversion metrics + an Elo rung vs the parent) -- see the design doc.

Launch (arm-file guarded, shares the "Wide Bench" workflow)::

    echo 'chunk' > chess-trainer/artifacts/.arm-conversion   # then restart it

A ``shakedown`` arm runs 1 step in a throwaway ``convshk_`` namespace with tiny
evals: no registry entry, no notes, no results doc.
"""

from __future__ import annotations

import json
import os
import time

SHAKEDOWN = os.environ.get("CONVRL_SHAKEDOWN", "") not in ("", "0")


def _setdefaults() -> None:
    """The campaign recipe, applied before any chess_trainer import reads env."""
    d = os.environ.setdefault
    d("CKPT_PREFIX", "convshk_" if SHAKEDOWN else "convrl_")
    d("LORA_RANK", "128")  # must match the commscale5 lineage
    # --- the lane's reward -------------------------------------------------
    d("RL_CONVERSION_REWARD", "1")
    d("RL_CONVERSION_WINNING_CP", "300")
    d("RL_CONVERSION_DROP_PENALTY", "0.5")
    d("RL_CONVERSION_MATE_BONUS", "0.5")
    d("RL_CONVERSION_MATE_STALL", "0.4")
    # --- the lane's *distribution* -----------------------------------------
    # The reward alone is not the experiment: it only fires from >= +300, so a
    # chunk trained on the usual opening/on-policy pool would barely see it.
    # Point the RL loop at the won-position corpus explicitly and turn the
    # on-policy harvest off.  Kept in sync with conversion_corpus.default_path()
    # by a test -- this module must not import chess_trainer before env is set.
    d("RL_CONVERSION_POSITIONS", os.environ.get(
        "CONVERSION_CORPUS",
        os.path.normpath(os.path.join(
            os.path.dirname(os.path.abspath(__file__)),
            "..", "artifacts", "conversion_positions.jsonl")),
    ))
    d("RL_ONPOLICY", "0")
    # --- the proven one-chunk finisher rig ---------------------------------
    d("RL_REHEARSAL_WEIGHT", "1.0")
    d("RL_REHEARSAL_BATCH", "112")
    d("RL_REHEARSAL_SAMPLER", "commscale5_sft_sampler")
    d("RL_REHEARSAL_SOURCE", "commscale5")
    d("RL_BOUNDARY_GATE", "1")
    d("RL_BATCH_SIZE", "32")
    d("RL_GROUP_SIZE", "8")
    d("RL_LR", "2e-5")
    d("RL_CHECKPOINT_EVERY", "2")  # crash safety inside a chunk
    d("RL_SCORE_WORKERS", str(max(4, (os.cpu_count() or 4) - 1)))


_setdefaults()

from chess_trainer.config import Config  # noqa: E402
from chess_trainer import (  # noqa: E402
    campaign_resume,
    checkpoints,
    conversion_corpus,
    rehearsal,
    rl_train,
)
from chess_trainer.completion_benchmark import run_completion_benchmark  # noqa: E402
from chess_trainer.evaluate import sampled_batch_policy  # noqa: E402
from chess_trainer.run_status import RunStatus, env_int  # noqa: E402
from chess_trainer.tinker_io import make_service_client  # noqa: E402
from chess_trainer import stockfish_engine as sf  # noqa: E402

# The parent: the strongest SFT checkpoint, and the bar this child must clear.
WARM_START_STATE = os.environ.get("CONVRL_INIT_FROM", "commscale5_sft")
WARM_START_ID = os.environ.get("CONVRL_WARM_START_ID", "commscale5_sft-3e25da17")

_ART = os.path.normpath(os.path.join(os.path.dirname(__file__), "..", "artifacts"))
RUNS_DIR = os.path.join(_ART, "runs")
LOG_PATH = os.path.join(_ART, "conversion_rl_log.jsonl")
RESULTS_DOC = os.path.normpath(os.path.join(
    os.path.dirname(__file__), "..", "docs", "research", "conversion_rl_results.json"))
DECOMP_REPORT = os.path.join(RUNS_DIR, "conversion_reward_decomp.json")

RUN_ID = os.environ.get("RUN_ID") or ("conversion_rl_shakedown" if SHAKEDOWN else "conversion_rl")
# ONE chunk. The "one chunk, stop" rule is unconditional (see the design doc);
# CHUNKS is not an env knob on purpose.
CHUNKS = 1
CHUNK_STEPS = env_int("CONVRL_CHUNK_STEPS", 1 if SHAKEDOWN else 4)
GATE_GAMES = env_int("CONVRL_GATE_GAMES", 2 if SHAKEDOWN else 20)
TOTAL_STEPS = CHUNKS * CHUNK_STEPS


def _append_log(rec: dict) -> None:
    with open(LOG_PATH, "a") as f:
        f.write(json.dumps(rec) + "\n")


def _require_decomp_gate() -> dict:
    """Refuse to train until the reward decomposition says the term registers.

    R1-Zero's completion term measured ~0% of the reward variance and was only
    caught after a chunk had burned. The gate is pre-registered in the design
    doc and enforced here, at launch, before any money is spent.
    """
    if not os.path.exists(DECOMP_REPORT):
        raise SystemExit(
            "REFUSING TO LAUNCH: no reward decomposition at "
            f"{DECOMP_REPORT}. Run scripts/conversion_reward_decomp.py first "
            "(see docs/research/CONVERSION_RL_DESIGN.md)."
        )
    with open(DECOMP_REPORT) as f:
        report = json.load(f)
    if not report.get("pass"):
        raise SystemExit(
            "REFUSING TO LAUNCH: the reward decomposition did not pass its "
            "pre-registered gate (conversion within-group variance share "
            f"{report.get('conversion_var_share_within_group')}, drop fire rate "
            f"{report.get('drop_fire_rate_legal')}). The lane closes here."
        )
    print(f"Reward decomposition gate PASSED: conversion carries "
          f"{report['conversion_var_share_within_group']:.1%} of within-group "
          f"reward variance, drop fires on {report['drop_fire_rate_legal']:.1%} "
          f"of legal candidates ({report['candidates']} candidates).")
    return report


def _gate_bench(sampler_path: str, config: Config, greedy_cache: str | None = None):
    """The 20+20 both-policies completion gate -- a stop signal, not the verdict.

    Reboot-proof exactly like the vote campaign's: the finished greedy half is
    cached keyed by checkpoint, and both halves persist per-game records so a
    restart mid-half resumes at the first unplayed game.
    """
    sampling_client = make_service_client().create_sampling_client(model_path=sampler_path)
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
                sampling_client, tokenizer, engine, config, GATE_GAMES, skill_level=0,
                game_cache=greedy_games_cache, ckpt=sampler_path,
                owner_run=RUN_ID,
            )
            if greedy_cache:
                campaign_resume.save_bench_half(
                    greedy_cache, sampler_path, campaign_resume.report_to_cache(greedy))
        sampled = run_completion_benchmark(
            sampling_client, tokenizer, engine, config, GATE_GAMES, skill_level=0,
            batch_policy=sampled_batch_policy(sampling_client, tokenizer, config),
            max_plies=config.completion_max_plies,
            game_cache=sampled_games_cache, ckpt=sampler_path,
            owner_run=RUN_ID,
        )
    if greedy_cache:
        campaign_resume.clear_bench_half(greedy_cache)
        campaign_resume.clear_bench_games(greedy_games_cache)
        campaign_resume.clear_bench_games(sampled_games_cache)
    return greedy, sampled


def main() -> None:
    rs = RunStatus(
        run=RUN_ID,
        kind="rl",
        total_steps=TOTAL_STEPS,
        phase="init",
        note=("shakedown" if SHAKEDOWN else
              f"one conversion-reward RL chunk from {WARM_START_ID}"),
    )
    try:
        _campaign(rs)
    except BaseException as e:
        rs.fail(error=f"{type(e).__name__}: {e}")
        raise


def _campaign(rs: RunStatus) -> None:
    # Fail fast, before any money is spent.
    if not checkpoints.load_pointer(WARM_START_STATE):
        raise SystemExit(
            f"REFUSING TO LAUNCH: warm-start pointer {WARM_START_STATE!r} not "
            "found in checkpoints.json (need the SFT champion's TRAINING STATE)."
        )
    decomp = _require_decomp_gate()

    config = Config()
    # The distribution IS the experiment: refuse to train if the RL loop would
    # fall back to on-policy/random positions (rl_env.sample_positions only
    # takes the corpus branch when this is set).
    if not config.rl_conversion_positions:
        raise SystemExit(
            "REFUSING TO LAUNCH: RL_CONVERSION_POSITIONS is empty, so the RL "
            "loop would train the conversion reward on the ordinary position "
            "pool instead of the won-position corpus -- that is not this "
            "experiment (docs/research/CONVERSION_RL_DESIGN.md)."
        )
    corpus = conversion_corpus.load_rows(config.rl_conversion_positions)
    strata = conversion_corpus._counts(corpus, "stratum")
    print(f"Won-position corpus: {len(corpus)} positions {strata} "
          f"<- {config.rl_conversion_positions}")

    state_path = os.environ.get(
        "CONVRL_STATE_FILE", os.path.join(RUNS_DIR, f"{RUN_ID}.campaign.state.json"))
    state = campaign_resume.load_state(state_path)
    if state.get("finished") and not SHAKEDOWN:
        # "One chunk, stop" is unconditional, so a re-armed launcher must not
        # quietly train a second chunk off the child. Other campaigns reset a
        # finished sidecar and start over; this one refuses.
        raise SystemExit(
            f"REFUSING TO LAUNCH: {state_path} says this campaign already ran "
            "its one chunk. The one-chunk rule is unconditional -- a second "
            "chunk is out of scope (docs/research/CONVERSION_RL_DESIGN.md). "
            "Move the sidecar aside deliberately if you really mean to."
        )
    os.environ[campaign_resume.STATE_FILE_ENV] = state_path

    steps_done = int(state.get("steps_done", 0))
    results: list[dict] = list(state.get("results", []))

    def _persist() -> None:
        state.update(steps_done=steps_done, results=results)
        campaign_resume.save_state(state_path, state)

    if steps_done or results:
        print(f"Resuming from sidecar {state_path}: {len(results)} chunk(s) "
              f"benched, {steps_done} step(s) trained")
    _persist()

    # The rehearsal anchor: built once from the parent's own sampler (or pulled
    # from object storage) before the chunk, never resampled mid-chunk.
    if config.rl_rehearsal_weight > 0 and not results:
        rs.update(phase="rehearsal corpus", force=True)
        print(f"Rehearsal corpus ready: {rehearsal.ensure_corpus(config)}")

    for chunk in range(len(results) + 1, CHUNKS + 1):
        done_in_chunk = campaign_resume.first_step(steps_done, chunk - 1, CHUNK_STEPS)
        remaining_steps = CHUNK_STEPS - done_in_chunk
        if done_in_chunk and remaining_steps > 0:
            print(f"resume: chunk {chunk} has {done_in_chunk} checkpointed "
                  f"step(s); training the remaining {remaining_steps}")
        # Resume from our own frontier if a reboot left one, else warm-start.
        if checkpoints.load_pointer(checkpoints.RL):
            os.environ["RL_RESUME"] = "1"
            os.environ.pop("RL_INIT_FROM", None)
        else:
            os.environ.pop("RL_RESUME", None)
            os.environ["RL_INIT_FROM"] = WARM_START_STATE
        os.environ["RL_STEPS"] = str(remaining_steps)
        # Standard campaign contract: the chunk reports into OUR doc.
        os.environ["RUN_ID"] = rs.run
        os.environ["RUN_TOTAL_STEPS"] = str(TOTAL_STEPS)
        os.environ["RUN_STEP_OFFSET"] = str(steps_done)
        os.environ["RUN_FINISH"] = "0"
        config = Config()  # re-read env for this chunk

        if remaining_steps > 0:
            rs.update(step=steps_done, phase=f"rl chunk {chunk}/{CHUNKS}", force=True)
            print(f"\n########## chunk {chunk}/{CHUNKS}: {remaining_steps} RL steps "
                  f"(conversion reward, won positions) ##########")
            rl_train.main(config)
        else:
            print(f"resume: chunk {chunk} training already complete -- benching")
        steps_done = chunk * CHUNK_STEPS

        sampler_path = checkpoints.load_pointer(checkpoints.RL_SAMPLER)
        if not sampler_path:
            raise SystemExit("chunk finished but no convrl_rl_sampler pointer -- aborting")

        rs.update(step=steps_done, phase=f"gate bench ({GATE_GAMES}+{GATE_GAMES})", force=True)
        print(f"\n########## chunk {chunk} completion gate "
              f"({GATE_GAMES}+{GATE_GAMES}, stop-signal only) ##########")
        greedy, sampled = _gate_bench(
            sampler_path, config,
            greedy_cache=os.path.join(RUNS_DIR, f"{rs.run}_gate_chunk{chunk}.greedy.json"),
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
        _persist()
        rs.record_bench(
            step=steps_done, greedy=rec["greedy"], sampled=rec["sampled"],
            sampler_path=sampler_path,
            source=f"completion gate ({GATE_GAMES}+{GATE_GAMES}) -- stop signal only",
            verdict="gate recorded; verdict is the always-score wide bench",
        )
        print(f"chunk {chunk} gate: greedy completion "
              f"{greedy.completion_rate:.0%} match {greedy.score:.2f} | "
              f"sampled completion {sampled.completion_rate:.0%} match {sampled.score:.2f}")

    if not results:
        note = "no chunks completed -- nothing registered"
        state["finished"] = True
        _persist()
        rs.finish(note=note)
        print(note)
        return

    best = results[-1]
    label = (
        f"Conversion RL (task #411, {best['steps_total']} steps from "
        f"{WARM_START_ID}): one 4-step heavy-blend chunk on won positions "
        f"(cp-loss + conversion shaping). Gate {GATE_GAMES}+{GATE_GAMES}: greedy "
        f"completion {best['greedy']['completion_rate']:.0%} / match "
        f"{best['greedy']['match_score']:.2f}, sampled "
        f"{best['sampled']['completion_rate']:.0%} / "
        f"{best['sampled']['match_score']:.2f}. VERDICT PENDING: decided by the "
        "always-score wide bench + conversion metrics + Elo rung vs the parent."
    )

    doc = {
        "task": 411,
        "run_id": rs.run,
        "shakedown": SHAKEDOWN,
        "parent": WARM_START_ID,
        "recipe": {
            "provider": "tinker",
            "lora_rank": int(os.environ["LORA_RANK"]),
            "positions": (
                f"static won-position corpus ({len(corpus)} rows {strata}), "
                "stratified round-robin; on-policy harvest OFF"
            ),
            "reward": (
                "cp-loss vs best + conversion shaping (threshold-crossing "
                f"penalty {os.environ['RL_CONVERSION_DROP_PENALTY']} below "
                f"+{os.environ['RL_CONVERSION_WINNING_CP']}cp, full on a "
                f"non-checkmate game end; mate credit "
                f"{os.environ['RL_CONVERSION_MATE_BONUS']}, stall x"
                f"{os.environ['RL_CONVERSION_MATE_STALL']})"
            ),
            "rehearsal": (
                f"weight {os.environ['RL_REHEARSAL_WEIGHT']} batch "
                f"{os.environ['RL_REHEARSAL_BATCH']}, anchor rebuilt from "
                f"{os.environ['RL_REHEARSAL_SAMPLER']}"
            ),
            "boundary_gate": os.environ["RL_BOUNDARY_GATE"] == "1",
            "lr": os.environ["RL_LR"],
            "chunks": CHUNKS,
            "chunk_steps": CHUNK_STEPS,
            "gate_games": GATE_GAMES,
        },
        "reward_decomposition": {
            k: decomp.get(k) for k in (
                "candidates", "legal_rate", "var_share_within_group",
                "conversion_var_share_within_group", "drop_fire_rate_legal",
                "mate_fire_rate_legal", "argmax_changed_rate", "gate", "pass")
        },
        "chunks_benched": results,
        "gate_note": (
            "The 20+20 completion gate is a stop signal only. Promotion-shaped "
            "verdict (always-score wide bench + conversion metrics + Elo rung "
            "vs the parent) is run separately and written to the verdict doc."
        ),
        "finished": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }

    if SHAKEDOWN:
        report = os.path.join(RUNS_DIR, "conversion_rl_shakedown_report.json")
        with open(report, "w") as f:
            json.dump(doc, f, indent=2)
        state["finished"] = True
        _persist()
        rs.finish(note=f"shakedown complete -- report at {report}")
        print(f"SHAKEDOWN complete. Report: {report}")
        return

    os.makedirs(os.path.dirname(RESULTS_DOC), exist_ok=True)
    with open(RESULTS_DOC, "w") as f:
        json.dump(doc, f, indent=2)

    ckpt_id = checkpoints.register_checkpoint_once(
        "convrl_rl", best["sampler_path"], label=label,
        modes=["terse", "cot"],  # the parent is dual-format; RL touched terse only
        metrics={
            "parent": WARM_START_ID,
            "rl_steps_total": best["steps_total"],
            "gate_greedy": best["greedy"],
            "gate_sampled": best["sampled"],
            "reward": doc["recipe"]["reward"],
        },
    )
    state["finished"] = True
    _persist()
    rs.finish(note=label, sampler_path=best["sampler_path"], checkpoint_id=ckpt_id)
    print(f"Chunk complete: {label}\nRegistered as {ckpt_id}; default untouched.")
    print("Next: always-score wide bench + conversion metrics + Elo rung vs "
          f"{WARM_START_ID} (see docs/research/CONVERSION_RL_DESIGN.md).")


if __name__ == "__main__":
    main()
