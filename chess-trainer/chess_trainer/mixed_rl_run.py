"""
mixed_rl_run -- R1-Zero-style RL on the mixed reasoning checkpoint (task #215)
==============================================================================

Earlier R1-Zero campaigns ran pure reasoning-RL on raw bases with almost no
chess knowledge: greedy legality never left 0% and the verdict was that RL
cannot create knowledge SFT never encoded. The mixed-format checkpoint
(`mix_sft-35d76d5f`) changes the starting conditions: 90% greedy legal under
the CoT prompt, native reason-then-``<move>`` format, best per-move cp loss
ever measured (45.5) -- but 0% completion in full reasoning-mode games
(forfeits at plies 6-41). This campaign re-runs R1-Zero-style GRPO from that
strong start, aimed squarely at **reasoning-mode game completion**.

Recipe (all defaults, workflow/env can override any knob):

* Tinker-native chunked GRPO (this lineage's RL loop is Tinker), warm-started
  from the ``mix_sft`` *training state*, isolated ``mixrl_`` pointer
  namespace -- the pinned registry default is never touched.
* Reward = the v2 regret-gated machinery (``RL_REGRET_REWARD=1``: flat zone,
  clip, two-tier illegal band, legal-subset variance gating in
  ``regret_group_advantages``) + the legality-gated reason bonus
  (``COT_REASON_BONUS=0.1`` -- the lever that previously stopped RL eroding
  reasoning) + the explicit game-completion/survival term
  (``RL_OUTCOME_REWARD=1``, w=0.5, 8-ply greedy self-continuation under the
  CoT prompt: legal end > survive > early forfeit).
* Per chunk: the ``native_eval`` mix arms (mix_cot -- CoT completion rate,
  forfeit plies, reason chars, grounded-claim rate -- and mix_terse, the
  no-damage check on the terse interface), results stored in the campaign's
  own doc (never the shared native_eval_results.json baseline file).
* Stop rules: the standard trend rule (2 consecutive declines of CoT
  completion), a terse-damage floor, and the pre-registered reason-collapse
  kill switch (avg reason chars < 40 -- the r1zero guard).

Judging note (task #213 not landed): CoT legal rate includes the parser's
last-legal-UCI fallback, so the campaign judges by completion rate, forfeit
plies, reason chars and grounded-claim rate -- never legal rate alone.

Launch (arm-file guarded workflow "Mixed RL Run")::

    echo run > chess-trainer/artifacts/.arm-mixed-rl        # or: echo shakedown
    # then restart the workflow

A shakedown runs 1 tiny chunk (1 step, 2-game evals) in a throwaway
``mixrlshk_`` namespace and writes a report -- no registry entry, no notes.
"""

from __future__ import annotations

import json
import os
import time

SHAKEDOWN = os.environ.get("MIXRL_SHAKEDOWN", "") not in ("", "0")


def _setdefaults() -> None:
    """The campaign recipe, applied before any chess_trainer import reads env."""
    d = os.environ.setdefault
    # Shakedowns train into a throwaway namespace so a later real run never
    # resumes from a 1-step shakedown frontier.
    d("CKPT_PREFIX", "mixrlshk_" if SHAKEDOWN else "mixrl_")
    d("LORA_RANK", "128")  # must match the mix_sft lineage
    d("RL_COT", "1")
    # --- v2 regret-gated reward machinery ---
    d("RL_REGRET_REWARD", "1")
    # --- legality-gated reason bonus (the anti-erosion lever) ---
    d("COT_REASON_BONUS", "0.1")
    # --- explicit completion/survival term (the target axis) ---
    d("RL_OUTCOME_REWARD", "1")
    d("RL_OUTCOME_WEIGHT", "0.5")
    d("RL_OUTCOME_ROLLOUT_PLIES", "8")
    # Anti-collapse + conservative optimization (the base is the asset).
    d("RL_ENTROPY_COEF", "0.03")
    d("RL_EXPLORE_TEMPERATURE", "1.0")
    d("RL_LR", "2e-5")
    # On-policy positions from the model's own CoT-mode games, from ply 0
    # (forfeits live at plies 6-41 -- the opening IS the failure zone).
    d("RL_ONPOLICY", "1")
    d("RL_PREFIX_MIN_PLIES", "0")
    d("RL_PREFIX_MAX_PLIES", "60")
    d("RL_BATCH_SIZE", "16")
    d("RL_GROUP_SIZE", "8")
    d("RL_POSITIONS_PER_GAME", "4")
    # Crash safety inside a chunk.
    d("RL_CHECKPOINT_EVERY", "2")
    d("RL_SCORE_WORKERS", str(max(4, (os.cpu_count() or 4) - 1)))


_setdefaults()

from chess_trainer.config import Config  # noqa: E402
from chess_trainer import campaign_resume, checkpoints, native_eval, rl_train  # noqa: E402
from chess_trainer.run_status import RunStatus, env_int  # noqa: E402

# Warm start: the mix_sft TRAINING STATE (pointer key resolvable via the
# unprefixed flat pointer; sampler weights cannot seed training).
WARM_START = os.environ.get("MIXRL_INIT_FROM", "mix_sft")
WARM_START_ID = os.environ.get("MIXRL_WARM_START_ID", "mix_sft-35d76d5f")

# Baselines: the SFT-only mixed checkpoint's native_eval numbers
# (docs/research/mixed_sft_results.json; 6-game arms).
BASE_COT_COMPLETION = float(os.environ.get("MIXRL_BASE_COT", "0.0"))
BASE_TERSE_COMPLETION = float(os.environ.get("MIXRL_BASE_TERSE", "0.833"))
BASE_REASON_CHARS = 276.0
BASE_GROUNDED = 0.917

_ART = os.path.normpath(os.path.join(os.path.dirname(__file__), "..", "artifacts"))
RUNS_DIR = os.path.join(_ART, "runs")
LOG_PATH = os.path.join(_ART, "mixed_rl_log.jsonl")
RESULTS_DOC = os.path.normpath(os.path.join(
    os.path.dirname(__file__), "..", "docs", "research", "mixed_rl_results.json"))
NOTES_PATH = os.path.normpath(os.path.join(
    os.path.dirname(__file__), "..", "NATIVE_THINKING_EXPERIMENT.md"))

RUN_ID = os.environ.get("RUN_ID") or ("mixed_rl_shakedown" if SHAKEDOWN else "mixed_rl")
CHUNKS = env_int("MIXRL_CHUNKS", 1 if SHAKEDOWN else 4)
CHUNK_STEPS = env_int("MIXRL_CHUNK_STEPS", 1 if SHAKEDOWN else 4)
EVAL_GAMES = env_int("MIXRL_EVAL_GAMES", 2 if SHAKEDOWN else 6)
EVAL_POSITIONS = env_int("MIXRL_EVAL_POSITIONS", 4 if SHAKEDOWN else 20)
TERSE_FLOOR = float(os.environ.get("MIXRL_TERSE_FLOOR", "0.5"))
REASON_KILL_CHARS = float(os.environ.get("MIXRL_REASON_KILL_CHARS", "40"))
TOTAL_STEPS = CHUNKS * CHUNK_STEPS


def _append_log(rec: dict) -> None:
    with open(LOG_PATH, "a") as f:
        f.write(json.dumps(rec) + "\n")


def _degrading(history: list[float]) -> bool:
    """The standard trend rule: 2+ consecutive declines of the primary signal."""
    return (
        len(history) >= 3
        and history[-1] < history[-2]
        and history[-2] < history[-3]
    )


def _eval_mix_arms(sampler_pointer: str, config: Config) -> dict:
    """Run the native_eval mix arms against a fresh campaign sampler.

    The ARMS table reads its pointer env at import time, so we override the
    pointer entries directly -- and we do NOT call native_eval's _save_result:
    the shared native_eval_results.json holds the SFT-only baseline and must
    not be clobbered by campaign benches. Results land in the campaign log,
    sidecar and run doc instead.
    """
    native_eval.ARMS["mix_cot"]["pointer"] = sampler_pointer
    native_eval.ARMS["mix_terse"]["pointer"] = sampler_pointer
    cot = native_eval.evaluate_arm("mix_cot", config, EVAL_GAMES, EVAL_POSITIONS)
    terse = native_eval.evaluate_arm("mix_terse", config, EVAL_GAMES, EVAL_POSITIONS)
    return {"mix_cot": cot, "mix_terse": terse}


def _summ(arm_payload: dict) -> dict:
    """The per-chunk summary line the stop rules and tables key on."""
    comp = arm_payload["completion"]
    fp = comp.get("forfeit_plies") or []
    return {
        "completion_rate": comp["completion_rate"],
        "match_score": comp["match_score"],
        "games": comp["games"],
        "forfeit_plies": fp,
        "median_forfeit_ply": (sorted(fp)[len(fp) // 2] if fp else None),
        "legal_rate": arm_payload["move_quality"]["legal_rate"],
        "fallback_legal_rate": arm_payload["move_quality"].get("fallback_legal_rate"),
        "avg_cp_loss": arm_payload["move_quality"]["avg_cp_loss"],
        "avg_reason_chars": arm_payload["cost"].get("avg_reason_chars", 0.0),
        "grounded_claim_rate": arm_payload["cost"].get("grounded_claim_rate"),
        "avg_completion_tokens": arm_payload["cost"].get("avg_completion_tokens"),
    }


_TABLE_MARKER = "## Follow-up: R1-Zero-style RL on the mixed checkpoint (task #215)"
_TABLE_HEAD = (
    f"\n{_TABLE_MARKER}\n\n"
    "GRPO from `mix_sft-35d76d5f` under the CoT prompt: v2 regret reward + "
    "legality-gated reason bonus (0.1) + outcome/completion term (w=0.5, "
    "8-ply). Isolated `mixrl_` pointers; default untouched. Arms are the "
    f"native_eval mix arms ({EVAL_GAMES} games / {EVAL_POSITIONS} positions "
    "-- small and noisy; trends, not verdicts). CoT legal rate includes the "
    "parser fallback (task #213 pending) -- judge by completion, forfeit "
    "plies, reason chars, groundedness.\n\n"
    "| chunk | steps | CoT comp | CoT med forfeit | CoT cp loss | reason chars "
    "| grounded | terse comp | verdict |\n"
    "|---|---|---|---|---|---|---|---|---|\n"
    "| base | 0 | 0% | 17 | 46 | 276 | 92% | 83% | mix_sft warm start |\n"
)


def _append_notes_once(marker: str, line: str) -> None:
    existing = ""
    if os.path.exists(NOTES_PATH):
        with open(NOTES_PATH) as f:
            existing = f.read()
    if marker in existing:
        print(f"notes already contain {marker!r} -- skipping")
        return
    with open(NOTES_PATH, "a") as f:
        if _TABLE_MARKER not in existing:
            f.write(_TABLE_HEAD)
        f.write(line + "\n")


def _pct(x) -> str:
    try:
        return f"{x:.0%}"
    except (TypeError, ValueError):
        return "-"


def main() -> None:
    rs = RunStatus(
        run=RUN_ID,
        kind="mixrl",
        total_steps=TOTAL_STEPS,
        bench_every=CHUNK_STEPS,
        phase="init",
    )
    try:
        _campaign(rs)
    except BaseException as e:
        rs.fail(error=f"{type(e).__name__}: {e}")
        raise


def _campaign(rs: RunStatus) -> None:
    # Fail fast before any money is spent: the warm start must resolve.
    if not checkpoints.load_pointer(WARM_START):
        raise SystemExit(
            f"REFUSING TO LAUNCH: warm-start pointer {WARM_START!r} not found "
            "in checkpoints.json (need the mix_sft TRAINING STATE)."
        )

    state_path = os.environ.get(
        "MIXRL_STATE_FILE", os.path.join(RUNS_DIR, f"{RUN_ID}.campaign.state.json"))
    state = campaign_resume.load_state(state_path)
    if state.get("finished"):
        state = {}
    os.environ[campaign_resume.STATE_FILE_ENV] = state_path

    steps_done = int(state.get("steps_done", 0))
    results: list[dict] = list(state.get("results", []))
    primary_history: list[float] = list(
        state.get("primary_history") or [BASE_COT_COMPLETION])
    stopped = state.get("stopped")

    def _persist() -> None:
        state.update(steps_done=steps_done, results=results,
                     primary_history=primary_history)
        campaign_resume.save_state(state_path, state)

    if steps_done or results:
        print(f"Resuming from sidecar {state_path}: {len(results)} chunk(s) "
              f"benched, {steps_done} step(s) trained"
              + (f" -- stopped early ({stopped})" if stopped else ""))
    _persist()

    for chunk in range(len(results) + 1, CHUNKS + 1):
        if stopped:
            break
        done_in_chunk = campaign_resume.first_step(steps_done, chunk - 1, CHUNK_STEPS)
        remaining_steps = CHUNK_STEPS - done_in_chunk
        if done_in_chunk and remaining_steps > 0:
            print(f"resume: chunk {chunk} has {done_in_chunk} checkpointed "
                  f"step(s); training the remaining {remaining_steps}")
        # Resume from our own frontier if it exists, else warm-start from mix_sft.
        if checkpoints.load_pointer(checkpoints.RL):
            os.environ["RL_RESUME"] = "1"
            os.environ.pop("RL_INIT_FROM", None)
        else:
            os.environ.pop("RL_RESUME", None)
            os.environ["RL_INIT_FROM"] = WARM_START
        os.environ["RL_STEPS"] = str(remaining_steps)
        # Standard campaign contract: the chunk reports into OUR doc.
        os.environ["RUN_ID"] = rs.run
        os.environ["RUN_TOTAL_STEPS"] = str(TOTAL_STEPS)
        os.environ["RUN_STEP_OFFSET"] = str(steps_done)
        os.environ["RUN_FINISH"] = "0"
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
            raise SystemExit("chunk finished but no mixrl_rl_sampler pointer -- aborting")

        rs.update(step=steps_done, phase=f"bench chunk {chunk}/{CHUNKS} (native_eval mix arms)", force=True)
        print(f"\n########## chunk {chunk} native_eval mix arms ##########")
        arms = _eval_mix_arms(checkpoints.RL_SAMPLER, config)
        cot, terse = _summ(arms["mix_cot"]), _summ(arms["mix_terse"])

        rec = {
            "chunk": chunk,
            "steps_total": steps_done,
            "sampler_path": sampler_path,
            "cot": cot,
            "terse": terse,
            "cot_samples": arms["mix_cot"].get("samples", []),
        }
        results.append(rec)
        _append_log(rec)

        primary = cot["completion_rate"]
        primary_history.append(primary)
        degrading = _degrading(primary_history)
        reason_collapsed = cot["avg_reason_chars"] < REASON_KILL_CHARS
        terse_damaged = terse["completion_rate"] < TERSE_FLOOR
        verdict = (
            "REASON COLLAPSE -- stop" if reason_collapsed
            else ("TERSE DAMAGE -- stop" if terse_damaged
                  else ("COT DEGRADING -- stop" if degrading
                        else ("moved off 0%" if primary > BASE_COT_COMPLETION else "continue")))
        )
        _persist()
        if not SHAKEDOWN:
            _append_notes_once(
                f"| {chunk} | {steps_done} |",
                f"| {chunk} | {steps_done} | {_pct(cot['completion_rate'])} | "
                f"{cot['median_forfeit_ply'] or '-'} | {cot['avg_cp_loss']:.0f} | "
                f"{cot['avg_reason_chars']:.0f} | {_pct(cot['grounded_claim_rate'])} | "
                f"{_pct(terse['completion_rate'])} | {verdict} |"
            )
        print(f"chunk {chunk} verdict: {verdict}")
        rs.record_bench(
            step=steps_done,
            greedy=cot,   # CoT-prompt arm: the campaign's primary axis
            sampled=terse,  # terse-prompt arm: the no-damage check
            sampler_path=sampler_path,
            source="native_eval mix arms (greedy=mix_cot, sampled=mix_terse)",
            verdict=verdict,
        )
        if reason_collapsed or terse_damaged or degrading:
            reason = (
                f"reason chars {cot['avg_reason_chars']:.0f} < {REASON_KILL_CHARS:.0f} "
                "(reasoning collapsed)" if reason_collapsed
                else (f"terse completion {_pct(terse['completion_rate'])} fell below "
                      f"the {_pct(TERSE_FLOOR)} floor" if terse_damaged
                      else "CoT completion declined two chunks in a row")
            )
            print(f"stop rule fired: {reason} -- stopping instead of continuing blind.")
            rs.update(note=f"stopped early: {reason}", force=True)
            state["stopped"] = stopped = reason
            _persist()
            break

    # ---- final verdict ------------------------------------------------------
    if not results:
        note = "no chunks completed -- nothing registered"
        state["finished"] = True
        _persist()
        rs.finish(note=note)
        print(note)
        return

    best = max(results, key=lambda r: (
        r["cot"]["completion_rate"],
        r["cot"]["avg_reason_chars"] >= REASON_KILL_CHARS,
        r["terse"]["completion_rate"],
    ))
    b_cot, b_terse = best["cot"], best["terse"]
    moved = b_cot["completion_rate"] > BASE_COT_COMPLETION
    preserved = (
        b_cot["avg_reason_chars"] >= REASON_KILL_CHARS
        and b_terse["completion_rate"] >= TERSE_FLOOR
    )
    label = (
        f"Mixed-RL (task #215, {best['steps_total']} steps from {WARM_START_ID}): "
        f"CoT completion {_pct(b_cot['completion_rate'])} "
        f"(base {_pct(BASE_COT_COMPLETION)}), reason chars "
        f"{b_cot['avg_reason_chars']:.0f}, grounded {_pct(b_cot['grounded_claim_rate'])}, "
        f"terse completion {_pct(b_terse['completion_rate'])}"
        + ("" if moved else " -- negative result: completion never left 0%")
    )

    doc = {
        "task": 215,
        "run_id": rs.run,
        "shakedown": SHAKEDOWN,
        "warm_start": WARM_START_ID,
        "recipe": {
            "provider": "tinker",
            "lora_rank": int(os.environ["LORA_RANK"]),
            "reward": (
                "v2 regret-gated cp-regret (flat 20cp, clip 800cp, two-tier "
                "illegal band, legal-subset variance gating) + legality-gated "
                f"reason bonus {os.environ['COT_REASON_BONUS']} + outcome/"
                f"completion term w={os.environ['RL_OUTCOME_WEIGHT']} "
                f"({os.environ['RL_OUTCOME_ROLLOUT_PLIES']}-ply greedy "
                "self-continuation under the CoT prompt)"
            ),
            "lr": os.environ["RL_LR"],
            "entropy_coef": os.environ["RL_ENTROPY_COEF"],
            "onpolicy_plies": f"{os.environ['RL_PREFIX_MIN_PLIES']}-{os.environ['RL_PREFIX_MAX_PLIES']}",
            "chunks": CHUNKS,
            "chunk_steps": CHUNK_STEPS,
            "eval_games": EVAL_GAMES,
            "eval_positions": EVAL_POSITIONS,
        },
        "baseline": {
            "cot_completion": BASE_COT_COMPLETION,
            "terse_completion": BASE_TERSE_COMPLETION,
            "reason_chars": BASE_REASON_CHARS,
            "grounded_claim_rate": BASE_GROUNDED,
            "source": "docs/research/mixed_sft_results.json (native_eval mix arms)",
        },
        "chunks_benched": results,
        "stopped_early": stopped,
        "best_chunk": best["chunk"],
        "verdict": {
            "moved_completion_off_zero": moved,
            "reasoning_preserved": b_cot["avg_reason_chars"] >= REASON_KILL_CHARS,
            "terse_preserved": b_terse["completion_rate"] >= TERSE_FLOOR,
            "label": label,
        },
        "finished": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }

    if SHAKEDOWN:
        report = os.path.join(RUNS_DIR, "mixed_rl_shakedown_report.json")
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
        "mixrl_rl", best["sampler_path"], label=label,
        # RL on a dual-format (mixed) warm start, benched on BOTH interfaces.
        modes=["terse", "cot"],
        metrics={
            "warm_start": WARM_START_ID,
            "rl_steps_total": best["steps_total"],
            "cot": b_cot,
            "terse": b_terse,
            "baseline": doc["baseline"],
        },
    )
    _append_notes_once(
        f"Registered as `{ckpt_id}`",
        f"\n**Verdict:** {'RL moved reasoning-mode completion off 0%' if moved else 'NEGATIVE RESULT -- reasoning-mode completion never left 0%'}"
        f"{' with reasoning and the terse interface preserved' if preserved else ' (preservation checks: see table)'}."
        f" Best chunk {best['chunk']} ({best['steps_total']} steps): {label}."
        f" Registered as `{ckpt_id}`; default untouched."
        f" Full numbers: `docs/research/mixed_rl_results.json`."
    )
    state["finished"] = True
    _persist()
    rs.finish(note=label, best_chunk=best["chunk"],
              sampler_path=best["sampler_path"], checkpoint_id=ckpt_id)
    print(f"Campaign complete: {label}\nRegistered as {ckpt_id}")


if __name__ == "__main__":
    main()
