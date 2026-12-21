"""
r1zero_campaign -- pure RL (no SFT) from a big River base, CoT + verifiable rewards
===================================================================================

The R1-Zero experiment: take the strongest *untrained* base from the River
big-base audit (GLM-5.2: 10% sampled completion, 75% legal, ~109 tok/move --
the best reward-variance-per-dollar; see
``docs/research/RIVER_BASE_AUDIT.md``) and train it with GRPO on **verifiable
rewards only** -- no SFT, no distillation. Rollouts are CoT (reason briefly,
then one UCI move in ``<move>`` tags, the exact prompt the audit measured);
rewards are the proven completion lever (vote8's outcome term: rule-verified
legal finish > survive > early forfeit, ordering loss-beats-forfeit) blended
50/50 with per-move cp-loss-vs-best.

Hygiene carried over from the Tinker campaigns:

* entropy bonus from step 0 (the anti-collapse knob) plus a wide exploration
  temperature -- attempt 3 runs it at 0.01: GLM never collapsed once, and on a
  naturally-diverse base a big coefficient mostly buys trace-rarity noise;
* NO reverse-KL-to-init anchoring (mode-seeking, wrong anchor) and NO
  rehearsal anchor -- there is no SFT reference policy to rehearse; the whole
  point is that the base's own distribution is the starting point;
* legality-gated reason bonus (``COT_REASON_BONUS``) so a move-only reward
  cannot train the reasoning back out (the cotf lesson);
* on-policy positions harvested from the model's own games each step;
* boundary gating OFF -- a fresh base solves nothing; every group is frontier.

Attempt 3 (salvage) reward fixes, from the attempt-2 autopsy (chunk 1 gained,
chunk 2 gave it back): the 8-ply outcome window saturated once per-move
legality cleared ~85% (survive prob 0.87^4 = 0.57 and rising), turning the
completion half of the reward nearly constant; the 1e-6 collapse floor then
let reward-flat groups train anyway, with GRPO's 1/std normalization
amplifying entropy-bonus trace-rarity into full-scale noise updates; and the
forfeit ramp could exceed the legal-loss value (0.6*7/8 > 0.5), inverting the
documented ordering exactly where a maturing policy lives. Fixes: outcome
window 24 plies then *adaptive* (x2 when most continuations survive it, cap
48); raw-reward collapse floor (``RL_RAW_STD_FLOOR``); forfeit capped below
every legal end (rl_env); entropy 0.01; LR 2e-5 (resuming from the best
chunk's weights); confirmation re-bench before any trend stop.

Campaign shape (hard gates):

* chunked: ``R1Z_CHUNK_STEPS`` GRPO steps per chunk, then a **50+50 wide
  bench** (raw greedy AND sampled) of that chunk's checkpoint before the next
  chunk is approved. 20-game numbers are never verdicts here -- every chunk is
  wide-benched.
* trend rule: stop when a chunk fails to improve either axis over the best
  chunk so far (flat/degrading => stop, keep the best earlier checkpoint).
* budget-boxed: every model completion sampled by this module is token-metered
  (River has no billing endpoint -- tokens + wall-clock are the burn record).
  The campaign refuses to start a new chunk past ``R1Z_TOKEN_BUDGET`` sampled
  tokens or ``R1Z_MAX_CHUNKS`` chunks.
* transcripts: a handful of full rollout texts are written per step to
  ``artifacts/runs/r1zero_transcripts/`` -- read them every chunk.

Everything registers under the isolated ``r1z_`` prefix; the pinned registry
default is never touched. Crash-safe: training state is checkpointed every
step and a campaign sidecar (``artifacts/runs/r1zero_campaign.state.json``)
lets a rebooted workflow resume mid-campaign.

Launch (disarmed arm-file workflow, per the standard pattern)::

    touch chess-trainer/artifacts/.arm-r1zero
    # restart the "R1-Zero River RL" workflow

Shakedown (small, before committing to the campaign)::

    R1Z_SHAKEDOWN=1 CHESS_PROVIDER=river PYTHONPATH=chess-trainer \
        python -m chess_trainer.r1zero_campaign
"""

from __future__ import annotations

import json
import os
import re
import statistics
import sys
import time


# ---------------------------------------------------------------------------
# Campaign recipe -- applied BEFORE any chess_trainer import reads env.
# Everything is a default: the workflow command can override any knob.
# ---------------------------------------------------------------------------
SHAKEDOWN = os.environ.get("R1Z_SHAKEDOWN", "") not in ("", "0")


def _setdefaults() -> None:
    d = os.environ.setdefault
    d("CHESS_PROVIDER", "river")
    # The audit's pure-RL pick. Catalog names drift -- override via env if
    # get_capabilities() disagrees at launch.
    d("RIVER_BASE_MODEL", "nvidia/GLM-5.2-NVFP4")
    # GLM's SGLang stack rejects prompt_token_ids; seed the fallback set so the
    # first request doesn't have to discover it.
    d("RIVER_TEXT_PROMPT_MODELS", "nvidia/GLM-5.2-NVFP4")
    # Attempt-3 transport fix: the SDK's 86400s default timeout plus its
    # 30-minute dead-transport tolerance let one dead gRPC channel stall the
    # sampled wide bench for hours (twice).  river_io's watchdog + session
    # reset recovers in minutes, but only if the per-call budget is tight;
    # bench/rollout calls normally return well under a minute.
    d("RIVER_SAMPLE_TIMEOUT", "300")
    d("CKPT_PREFIX", "r1z_")
    # CoT rollouts: the exact prompt/budget the audit measured the base under.
    d("RL_COT", "1")
    d("COT_MAX_TOKENS", "1024")
    d("RIVER_KEEP_UNCLOSED_THINK", "1")
    # Reasoning protection: legality-gated reason bonus (the cotf lesson), and
    # a length-free window sized for GLM's ~110-token traces so the length
    # penalty doesn't fight the bonus.
    d("COT_REASON_BONUS", "0.1")
    d("COT_LENGTH_FREE_CHARS", "1200")
    # The outcome/completion-aware reward -- the one lever proven to move
    # completion (vote8), blended 50/50 with cp-loss.
    d("RL_OUTCOME_REWARD", "1")
    d("RL_OUTCOME_WEIGHT", "0.5")
    # Attempt-3 fix: 8 plies saturated once per-move legality cleared ~85%
    # (survive prob 0.87^4 = 0.57 and rising => the completion half of the
    # reward went nearly constant mid-campaign). Start at 24; main() adapts it
    # per chunk from the measured survive fraction (_adapt_window).
    d("RL_OUTCOME_ROLLOUT_PLIES", "24")
    # Anti-collapse hygiene. Entropy 0.01 (0.03 in attempts 1-2): GLM never
    # collapsed once, and on a naturally-diverse base a big coefficient mostly
    # buys trace-rarity noise in reward-flat groups. The raw-std floor skips
    # those groups outright instead of letting 1/std amplify them.
    d("RL_ENTROPY_COEF", "0.01")
    d("RL_RAW_STD_FLOOR", "0.05")
    d("RL_EXPLORE_TEMPERATURE", "1.0")
    d("RL_TEMPERATURE", "0.8")
    # Attempt 3 resumes from the best chunk's weights -- protect the asset with
    # the conservative LR (attempts 1-2 explored from scratch at 4e-5).
    d("RL_LR", "2e-5")
    # On-policy positions from the model's own games, opening included.
    d("RL_ONPOLICY", "1")
    d("RL_PREFIX_MIN_PLIES", "0")
    d("RL_PREFIX_MAX_PLIES", "40")
    d("RL_POSITIONS_PER_GAME", "4")
    d("RL_BATCH_SIZE", "16")
    d("RL_GROUP_SIZE", "8")
    # NO rehearsal anchor / boundary gate for R1-Zero (see module docstring).
    d("RL_REHEARSAL_WEIGHT", "0")
    d("RL_BOUNDARY_GATE", "0")
    d("LORA_RANK", "32")  # River platform cap
    if SHAKEDOWN:
        # Small enough to finish inside a shell call: one step, tiny batch,
        # short games, short continuations.
        os.environ["RL_BATCH_SIZE"] = os.environ.get("R1Z_SHAKE_BATCH", "4")
        os.environ["RL_GROUP_SIZE"] = os.environ.get("R1Z_SHAKE_GROUP", "6")
        os.environ["RL_PREFIX_MAX_PLIES"] = "8"
        os.environ["RL_OUTCOME_ROLLOUT_PLIES"] = "4"


_setdefaults()

from chess_trainer.config import Config, CONFIG  # noqa: E402
from chess_trainer import campaign_resume, checkpoints, rl_env  # noqa: E402
from chess_trainer import completion_benchmark as cb  # noqa: E402
from chess_trainer import river_io  # noqa: E402
from chess_trainer import stockfish_engine as sf  # noqa: E402
from chess_trainer.run_status import RunStatus, env_int  # noqa: E402
from chess_trainer.rl_train import (  # noqa: E402
    group_advantages,
    _classify_candidates,
    _is_passive_dominated,
)


def _per_token_surprisal(sample) -> float:
    """Per-token surprisal ``-mean log p(tokens)`` of a sampled completion.

    rl_train's ``_surprisal`` is the *sequence-level* sum -- correct for terse
    ~5-token moves, catastrophic for ~1000-token CoT traces: the summed bonus
    (coef * ~2000 nats) swamps the +-2 task reward and GRPO learns "write a
    longer, rarer trace" (observed in attempt 1: reason_chars 578 -> 1866 in 4
    steps while legality fell 63% -> 55% and greedy forfeits moved *earlier*).
    Normalizing per token keeps the anti-collapse tie-break at reward scale
    regardless of trace length.
    """
    lp = river_io.require_action_logprobs(sample)
    return -sum(lp) / max(1, len(lp))

RUN_ID = os.environ.get("RUN_ID", "r1zero_rl")

CHUNK_STEPS = env_int("R1Z_CHUNK_STEPS", 4)
MAX_CHUNKS = env_int("R1Z_MAX_CHUNKS", 4)
WIDE_GAMES = env_int("R1Z_WIDE_GAMES", 50)
BENCH_MAX_PLIES = env_int("R1Z_BENCH_MAX_PLIES", 60)  # audit's cap, comparable
# Token budget (completion tokens sampled through this module). River has no
# billing endpoint; this is the burn cap. ~110 tok/move => 100M tokens is
# roughly a million model moves -- far more than the planned 16 steps + benches
# need, so the practical box is MAX_CHUNKS; the token cap is the backstop.
TOKEN_BUDGET = env_int("R1Z_TOKEN_BUDGET", 100_000_000)

# The comparison anchors written into every report (see task/campaign doc):
# untrained GLM base 20+20 audit numbers, and vote8 (Tinker SFT-then-RL best).
BASE_GREEDY = float(os.environ.get("R1Z_BASE_GREEDY", "0.0"))
BASE_SAMPLED = float(os.environ.get("R1Z_BASE_SAMPLED", "0.10"))

_ART = os.path.normpath(os.path.join(os.path.dirname(__file__), "..", "artifacts"))
ARM_FILE = os.path.join(_ART, ".arm-r1zero")
STATE_FILE = os.path.join(_ART, "runs", "r1zero_campaign.state.json")
RUNS_DIR = os.path.join(_ART, "runs")
TRANSCRIPT_DIR = os.path.join(RUNS_DIR, "r1zero_transcripts")
NOTES_PATH = os.environ.get(
    "R1Z_NOTES",
    os.path.normpath(os.path.join(os.path.dirname(__file__), "..", "R1ZERO_CAMPAIGN.md")),
)


# ---------------------------------------------------------------------------
# Token metering (the burn record -- River has no billing endpoint)
# ---------------------------------------------------------------------------
class TokenMeter:
    def __init__(self, state: dict):
        self.completion = int(state.get("completion_tokens", 0))
        self.prompt = int(state.get("prompt_tokens", 0))
        self.requests = int(state.get("requests", 0))

    def add(self, prompt_tokens: int, completion_tokens: int, requests: int = 1) -> None:
        self.prompt += prompt_tokens
        self.completion += completion_tokens
        self.requests += requests

    def as_dict(self) -> dict:
        return {
            "completion_tokens": self.completion,
            "prompt_tokens": self.prompt,
            "requests": self.requests,
        }


def _load_state() -> dict:
    return campaign_resume.load_state(STATE_FILE)


def _save_state(state: dict) -> None:
    campaign_resume.save_state(STATE_FILE, state)


def _append_notes(text: str) -> None:
    with open(NOTES_PATH, "a") as f:
        f.write(text)


def _median(xs) -> float:
    if not xs:
        return float("nan")
    s = sorted(xs)
    mid = len(s) // 2
    return float(s[mid]) if len(s) % 2 else (s[mid - 1] + s[mid]) / 2.0


# ---------------------------------------------------------------------------
# Attempt-3 salvage helpers (reward autopsy fixes)
# ---------------------------------------------------------------------------
ATTEMPT = env_int("R1Z_ATTEMPT", 3)


def _adapt_window(window: int, survive_frac: float) -> int:
    """Keep the outcome term discriminating: when most continuations survive
    the window, survival stops separating candidates -- double it (cap 48,
    near bench scale). When almost none survive, halve it (floor 8) so the
    forfeit ramp regains resolution."""
    if survive_frac != survive_frac:  # NaN -- no diagnostics this chunk
        return window
    if survive_frac > 0.6:
        return min(window * 2, 48)
    if survive_frac < 0.15:
        return max(window // 2, 8)
    return window


def _best_train_ckpt(state: dict) -> str | None:
    """Training-weights twin of the best chunk's sampler checkpoint.

    Chunk N saves ``.../sampler_weights/r1z-chunk{N}`` right after training
    step ``N*CHUNK_STEPS - 1`` saved ``.../weights/r1z-train-s{...}`` in the
    same session, so the twin's path is derivable. Falls back to the sidecar's
    last train checkpoint when the best chunk cannot be resolved."""
    best_id = state.get("best_ckpt_id")
    for c in state.get("chunks", []):
        if best_id and c.get("ckpt_id") == best_id:
            m = re.match(r"(river://[^/]+)/sampler_weights/r1z-chunk(\d+)$", c.get("ckpt", ""))
            if m:
                return f"{m.group(1)}/weights/r1z-train-s{int(m.group(2)) * CHUNK_STEPS - 1}"
    return state.get("train_ckpt")


def _avg_bench(a: dict, b: dict) -> dict:
    """Pool two wide benches of the same checkpoint (confirmation re-bench):
    rates and scores averaged, game counts summed, so trend verdicts are judged
    on 100+100 evidence instead of one noisy 50-game read."""
    def half(x: dict, y: dict) -> dict:
        out: dict = {}
        for k in x:
            if k == "games":
                out[k] = x[k] + y.get(k, 0)
            else:
                try:
                    out[k] = round((float(x[k]) + float(y[k])) / 2.0, 4)
                except (TypeError, ValueError, KeyError):
                    out[k] = x[k]
        return out

    merged: dict = {"greedy": half(a["greedy"], b["greedy"]),
                    "sampled": half(a["sampled"], b["sampled"])}
    for k in a:
        if k in merged:
            continue
        try:
            merged[k] = (float(a[k]) + float(b[k])) / 2.0
        except (TypeError, ValueError, KeyError):
            merged[k] = a[k]
    return merged


# ---------------------------------------------------------------------------
# Sampling helpers (metered; all rollouts go through these)
# ---------------------------------------------------------------------------
def _make_batch_sampler(sc, tokenizer, params, meter: TokenMeter):
    """Return f(prompts, n) -> list[list[Sample]] with token metering."""

    def sample(prompts: list[str], n: int):
        # River ops occasionally wedge server-side (observed: one 900s
        # timeout killed a whole campaign session). Retry transient
        # timeouts a couple of times before failing loudly.
        last_exc = None
        for attempt in range(3):
            try:
                groups = river_io.batch_sample_moves(sc, tokenizer, prompts, n, params)
                break
            except Exception as exc:  # noqa: BLE001
                if "timeout" not in type(exc).__name__.lower() and "timed out" not in str(exc).lower():
                    raise
                last_exc = exc
                print(f"[r1zero] sample timeout (attempt {attempt + 1}/3): {exc}; retrying")
        else:
            raise last_exc
        p_tok = sum(len(river_io.encode(tokenizer, p)) for p in prompts) * n
        c_tok = sum(len(s.token_ids) for g in groups for s in g)
        # Boxed campaigns can attach a shared accounting hook to the sampling
        # client.  That seam meters every provider call, including game benches;
        # don't double-count the rollouts handled here.
        if getattr(sc, "sampling_accounting", None) is None:
            meter.add(p_tok, c_tok, requests=len(prompts))
        return groups

    return sample


def _make_move_sampler(sc, tokenizer, config: Config, meter: TokenMeter, temperature: float):
    """prompts -> one move text per prompt (the rl_env move_sampler seam)."""
    params = river_io.make_sampling_params(config, temperature=temperature)
    batched = _make_batch_sampler(sc, tokenizer, params, meter)

    def sampler(prompts: list[str]) -> list[str]:
        return [g[0].text for g in batched(prompts, 1)]

    return sampler


def _save_transcripts(chunk: int, step: int, batch, group_samples, scored) -> None:
    os.makedirs(TRANSCRIPT_DIR, exist_ok=True)
    path = os.path.join(TRANSCRIPT_DIR, f"chunk{chunk:02d}.txt")
    with open(path, "a") as f:
        for pos, samples, rewards in list(zip(batch, group_samples, scored))[:2]:
            f.write(f"\n===== step {step} | FEN {pos.board.fen()} =====\n")
            for s, mr in zip(samples[:3], rewards[:3]):
                f.write(
                    f"--- reward={mr.reward:+.3f} legal={mr.legal} move={mr.move_uci}\n"
                )
                f.write(s.text.strip()[:2000] + "\n")


# ---------------------------------------------------------------------------
# One GRPO step on River
# ---------------------------------------------------------------------------
def _rl_step(
    model,
    tokenizer,
    config: Config,
    engine,
    pool,
    meter: TokenMeter,
    gstep: int,
    chunk: int,
    rs: RunStatus,
) -> dict:
    explore_t = config.rl_explore_temperature or config.rl_temperature
    group_params = river_io.make_sampling_params(config, temperature=explore_t)

    rs.update(step=gstep, phase="save-sampler", force=True)
    # Fresh sampling weights reflecting the latest update (session.sample is
    # the call that accepts checkpoint=, so we save inference weights per step
    # -- the same rhythm as Tinker's save_weights_and_get_sampling_client).
    ck = river_io.save_inference_checkpoint(model, f"r1z-sampler-s{gstep}")
    sc = river_io.RiverSamplingClient(checkpoint=ck)

    harvest_sampler = _make_move_sampler(sc, tokenizer, config, meter, config.rl_temperature)
    greedy_sampler = _make_move_sampler(sc, tokenizer, config, meter, 0.0)
    group_sampler = _make_batch_sampler(sc, tokenizer, group_params, meter)

    rs.update(step=gstep, phase="harvest", force=True)
    batch = rl_env.generate_onpolicy_positions(
        sc, tokenizer, engine, config, config.rl_batch_size,
        seed=gstep, move_sampler=harvest_sampler,
    )
    if not batch:
        raise RuntimeError("on-policy harvest returned no positions")

    rs.update(step=gstep, phase="rollout", force=True)
    group_samples = group_sampler([pos.prompt for pos in batch], config.rl_group_size)

    rs.update(step=gstep, phase="score", force=True)
    graded = [(pos.board, [s.text for s in samples]) for pos, samples in zip(batch, group_samples)]
    outcome_diag: list[dict] = []
    scored = rl_env.score_batch_outcome(pool, graded, config, engine, greedy_sampler,
                                        diagnostics=outcome_diag)

    _save_transcripts(chunk, gstep, batch, group_samples, scored)

    datums: list[dict] = []
    all_rewards: list[float] = []
    legal_flags: list[bool] = []
    reward_spreads: list[float] = []
    groups_total = groups_collapsed = groups_collapsed_passive = 0
    move_type_counts = {c: 0 for c in ("illegal", "wing_pawn", "central_pawn", "minor_dev", "castle", "other")}
    reason_chars: list[int] = []

    for pos, samples, group_rewards in zip(batch, group_samples, scored):
        rewards = [mr.reward for mr in group_rewards]
        legal_flags.extend(mr.legal for mr in group_rewards)
        all_rewards.extend(rewards)
        for c in _classify_candidates(pos.board, group_rewards):
            move_type_counts[c] = move_type_counts.get(c, 0) + 1
        for s in samples:
            reason_chars.append(len(rl_env._reasoning_span(s.text)))
        if len(rewards) > 1:
            reward_spreads.append(statistics.pstdev(rewards))

        surprisals = [_per_token_surprisal(s) for s in samples]
        advantages, _std = group_advantages(
            rewards, surprisals, config.rl_entropy_coef,
            config.rl_collapse_std_threshold, config.rl_raw_std_floor,
        )
        groups_total += 1
        if advantages is None:
            groups_collapsed += 1
            if _is_passive_dominated(_classify_candidates(pos.board, group_rewards)):
                groups_collapsed_passive += 1
            continue
        prompt_ids = river_io.encode(tokenizer, pos.prompt)
        for s, advantage in zip(samples, advantages):
            lp = river_io.require_action_logprobs(s)
            datums.append(river_io.build_rl_datum(prompt_ids, s.token_ids, lp, advantage))

    loss = float("nan")
    if datums:
        rs.update(step=gstep, phase="train", force=True)
        # Guarded wrappers: wall clock + resolve-or-assert, so a dead channel
        # or failed server-side op stops the run instead of advancing status.
        result = river_io.forward_backward(model, datums, loss_fn="importance_sampling")
        metrics = result.metrics
        loss_key = next((k for k in metrics if "loss" in k.lower()), None)
        tok_key = next((k for k in metrics if "token" in k.lower()), None)
        if loss_key is not None:
            loss = float(metrics[loss_key])
            if tok_key and metrics.get(tok_key):
                loss /= max(1.0, float(metrics[tok_key]))
        if metrics:
            print(f"  fb metrics: { {k: round(float(v), 4) for k, v in metrics.items()} }")
        river_io.optim_step(model, config.rl_learning_rate)

    mean_reward = statistics.fmean(all_rewards) if all_rewards else float("nan")
    legality = (sum(legal_flags) / len(legal_flags)) if legal_flags else float("nan")
    spread = statistics.fmean(reward_spreads) if reward_spreads else float("nan")
    total_cands = sum(move_type_counts.values()) or 1
    wing_frac = move_type_counts.get("wing_pawn", 0) / total_cands
    n_out = len(outcome_diag)
    survive_frac = (sum(1 for d in outcome_diag if d["survived"]) / n_out) if n_out else float("nan")
    terminal_frac = (sum(1 for d in outcome_diag if d["terminal"]) / n_out) if n_out else float("nan")
    stats = {
        "mean_reward": mean_reward,
        "legal_rate": legality,
        "reward_spread": spread,
        "collapse_rate": groups_collapsed / groups_total if groups_total else float("nan"),
        "outcome_survive_frac": survive_frac,
        "outcome_terminal_frac": terminal_frac,
        "outcome_window": config.rl_outcome_rollout_plies,
        "wing_frac": wing_frac,
        "datums": len(datums),
        "loss_per_token": loss,
        "avg_reason_chars": statistics.fmean(reason_chars) if reason_chars else 0.0,
        "completion_tokens_total": meter.completion,
    }
    print(
        f"step {gstep:03d} | mean_reward={mean_reward:+.3f} | legal={legality:.0%} | "
        f"spread={spread:.3f} | datums={len(datums)} | "
        f"collapsed={groups_collapsed}/{groups_total} (passive {groups_collapsed_passive}) | "
        f"surv={survive_frac:.0%}@{config.rl_outcome_rollout_plies}p | "
        f"wing={wing_frac:.0%} | reason_chars={stats['avg_reason_chars']:.0f} | "
        f"loss/tok={loss:.4f} | tokens={meter.completion:,}"
    )
    rs.update(step=gstep + 1, phase="train", metrics=stats, force=True)
    return stats


# ---------------------------------------------------------------------------
# Wide bench (50+50, raw greedy AND sampled) of a river:// checkpoint
# ---------------------------------------------------------------------------
def _wide_bench(ckpt: str | None, tokenizer, config: Config, rs: RunStatus,
                games: int, label: str, bench_step: int) -> dict:
    from chess_trainer.evaluate import sampled_batch_policy

    sc = river_io.RiverSamplingClient(checkpoint=ckpt)
    print(f"\nWide bench ({label}): {games}+{games} games vs SF skill 0, "
          f"max_plies={BENCH_MAX_PLIES}, ckpt={ckpt or 'BASE'}")
    # Workflow reboots (any package install restarts ALL workflows) keep
    # killing 1-2h benches mid-flight; cache the finished greedy half keyed
    # by checkpoint so a resumed session only redoes what's missing.
    # Keyed by trailing checkpoint name (session UUIDs change on every
    # resume; the name, e.g. "r1z-chunk1", is stable within an attempt).
    cache_path = os.path.join(RUNS_DIR, f"r1zero_bench_{label}.greedy.json")
    cached = campaign_resume.load_bench_half(cache_path, ckpt)
    with sf.open_engine() as engine:
        if cached:
            print(f"  greedy half restored from cache ({cache_path})")
            greedy_metrics = cached["metrics"]
            greedy_mfp = cached["mfp"]
            greedy = None
        else:
            rs.update(phase=f"widebench:{label}:greedy", force=True)
            greedy = cb.run_completion_benchmark(
                sc, tokenizer, engine, config, games,
                skill_level=0, max_plies=BENCH_MAX_PLIES,
                game_cache=f"{cache_path}.games.jsonl", ckpt=ckpt,
                owner_run=RUN_ID,
            )
            cb.print_report(greedy, 0, policy_label=f"{label} greedy")
            greedy_metrics = greedy.as_metrics()
            greedy_mfp = _median(greedy.forfeit_plies)
            campaign_resume.save_bench_half(
                cache_path, ckpt, {"metrics": greedy_metrics, "mfp": greedy_mfp})
        rs.update(phase=f"widebench:{label}:sampled", force=True)
        sampled = cb.run_completion_benchmark(
            sc, tokenizer, engine, config, games,
            skill_level=0, max_plies=BENCH_MAX_PLIES,
            batch_policy=sampled_batch_policy(sc, tokenizer, config),
            game_cache=f"{cache_path}.sampled.games.jsonl", ckpt=ckpt,
            owner_run=RUN_ID,
        )
        n, t = config.eval_sampled_samples, config.eval_sampled_temperature
        cb.print_report(sampled, 0, policy_label=f"{label} sampled best-of-{n} @ T={t}")
    rs.record_bench(
        bench_step,
        greedy=greedy_metrics,
        sampled=sampled.as_metrics(),
        sampler_path=ckpt or "(untrained base)",
        source="r1zero_wide_bench",
    )
    campaign_resume.clear_bench_half(cache_path)  # consumed; next bench fresh
    return {
        "greedy": greedy_metrics,
        "sampled": sampled.as_metrics(),
        "greedy_mfp": greedy_mfp,
        "sampled_mfp": _median(sampled.forfeit_plies),
    }


def _row(chunk_label: str, steps: int, b: dict, verdict: str) -> str:
    g, s = b["greedy"], b["sampled"]
    return (
        f"| {chunk_label} | {steps} | {g['completion_rate']:.0%} | "
        f"{g['match_score']:.2f} | {b['greedy_mfp']:.0f} | "
        f"{s['completion_rate']:.0%} | {s['match_score']:.2f} | "
        f"{b['sampled_mfp']:.0f} | {verdict} |\n"
    )


def _improved(new: dict, best: dict) -> tuple[bool, str]:
    """Fresh-base trend rule: a chunk must improve at least one axis (beyond
    one 50-game noise notch, 2%) without giving the other back more than a
    notch (4% = 2 games). Flat-or-worse on both => stop."""
    ng, ns = new["greedy"]["completion_rate"], new["sampled"]["completion_rate"]
    bg, bs = best["greedy"]["completion_rate"], best["sampled"]["completion_rate"]
    gain = (ng - bg >= 0.02) or (ns - bs >= 0.02)
    giveback = (ng - bg <= -0.04) or (ns - bs <= -0.04)
    if gain and not giveback:
        return True, "improved -- continue"
    if gain and giveback:
        return False, "traded one axis for the other -- stop"
    return False, "flat/degrading -- stop"


# ---------------------------------------------------------------------------
# Campaign orchestration
# ---------------------------------------------------------------------------
def _check_arm_file() -> bool:
    if not os.path.exists(ARM_FILE):
        print(
            "Disarmed launcher: refusing to start.\n"
            f"To launch intentionally: touch {ARM_FILE} and restart this workflow."
        )
        return False
    os.remove(ARM_FILE)
    print(f"Arm file consumed: {ARM_FILE}")
    return True


def _notes_header(config: Config) -> str:
    return (
        "# R1-Zero campaign: pure RL from the untrained GLM-5.2 base (River)\n\n"
        f"Base: `{river_io.get_base_model()}` (untrained; audit 20+20: greedy "
        f"{BASE_GREEDY:.0%} / sampled {BASE_SAMPLED:.0%}, 75% legal, ~109 tok/move). "
        "No SFT, no distillation. CoT rollouts (reason + one UCI move), reward = "
        f"0.5*cp-loss + 0.5*outcome (legal end > survive > early forfeit), "
        f"legality-gated reason bonus {config.cot_reason_bonus}, entropy "
        f"{config.rl_entropy_coef}, explore T={config.rl_explore_temperature}, "
        f"LR {config.rl_learning_rate}, LoRA rank {min(config.lora_rank, 32)}, "
        "on-policy positions, NO rehearsal anchor / boundary gate (nothing to "
        "anchor to; nothing solved). Chunks of "
        f"{CHUNK_STEPS} steps, **50+50 wide bench after every chunk** (20-game "
        "numbers are never verdicts), stop on flat/degrading. Budget boxed: "
        f"max {MAX_CHUNKS} chunks / {TOKEN_BUDGET:,} sampled completion tokens. "
        "Comparison anchors: vote8 (Tinker 8B SFT-then-RL: greedy 40% / sampled "
        "76%) and the untrained base itself.\n\n"
        "| chunk | steps total | greedy comp | greedy score | greedy med forfeit "
        "| sampled comp | sampled score | sampled med forfeit | verdict |\n"
        "|---|---|---|---|---|---|---|---|---|\n"
    )


def run_shakedown(config: Config) -> None:
    """One tiny GRPO step: verify reward variance, transcripts, datum shapes,
    and measure token burn / wall-clock per step before committing."""
    print("=== R1-Zero SHAKEDOWN (1 small step, no registry writes) ===")
    print(config.summary())
    rs = RunStatus(RUN_ID + "_shakedown", kind="rl", total_steps=1, phase="init")
    meter = TokenMeter({})
    t0 = time.time()
    try:
        tokenizer = river_io.get_tokenizer()
        model = river_io.make_training_client(config)
        with sf.open_engine() as engine, sf.EnginePool(size=config.rl_score_workers) as pool:
            stats = _rl_step(model, tokenizer, config, engine, pool, meter, 0, 0, rs)
    except BaseException as e:
        rs.fail(f"{type(e).__name__}: {e}")
        raise
    secs = time.time() - t0
    print("\n--- shakedown verdict ---")
    print(f"wall-clock: {secs:.0f}s for 1 step (batch {config.rl_batch_size} x group {config.rl_group_size})")
    print(f"tokens: completion={meter.completion:,} prompt={meter.prompt:,} requests={meter.requests}")
    print(f"reward spread (nonzero => GRPO has gradient): {stats['reward_spread']:.3f}")
    print(f"datums built: {stats['datums']} | legal={stats['legal_rate']:.0%} | "
          f"avg reason chars={stats['avg_reason_chars']:.0f}")
    print(f"transcripts: {TRANSCRIPT_DIR}/chunk00.txt -- READ THEM before arming the campaign")
    full_scale = (int(os.environ.get('R1Z_FULL_BATCH', '16')) * 8) / max(
        1, config.rl_batch_size * config.rl_group_size)
    print(f"projected full-scale step: ~{secs * full_scale:.0f}s, "
          f"~{int(meter.completion * full_scale):,} completion tokens")
    rs.finish(note="shakedown done")


def main(config: Config = CONFIG) -> None:
    if SHAKEDOWN:
        run_shakedown(config)
        return
    if not _check_arm_file():
        sys.exit(0)

    state = _load_state()
    if state.get("chunks") and int(state.get("attempt", 2)) < ATTEMPT:
        # Salvage migration: resume from the best chunk's *training* weights
        # under the attempt-3 reward fixes (module docstring). The previous
        # attempt's chunk history and best-bench gate carry over -- new chunks
        # must still beat the old best to keep the campaign alive.
        resume = _best_train_ckpt(state)
        state.update(
            attempt=ATTEMPT,
            train_ckpt_fallback=state.get("train_ckpt"),
            train_ckpt=resume,
            steps_done=len(state["chunks"]) * CHUNK_STEPS,
            outcome_window=env_int("R1Z_OUTCOME_WINDOW", config.rl_outcome_rollout_plies),
        )
        _save_state(state)
        print(f"attempt {ATTEMPT} migration: resuming from best-chunk weights {resume}")
    meter = TokenMeter(state.get("tokens", {}))
    chunks_done: list[dict] = state.get("chunks", [])
    resume_ckpt = state.get("train_ckpt")

    total_steps = MAX_CHUNKS * CHUNK_STEPS
    rs = RunStatus(RUN_ID, kind="rl", total_steps=total_steps, phase="init")
    print(config.summary())
    print(f"R1-Zero campaign: base={river_io.get_base_model()} chunks<={MAX_CHUNKS} "
          f"x {CHUNK_STEPS} steps, wide bench {WIDE_GAMES}+{WIDE_GAMES} per chunk, "
          f"token budget {TOKEN_BUDGET:,} (spent so far {meter.completion:,})")

    try:
        tokenizer = river_io.get_tokenizer()
        if resume_ckpt:
            print(f"Resuming training from {resume_ckpt}")
            try:
                model = river_io.make_training_client_from_checkpoint(resume_ckpt)
            except Exception as e:
                fb = state.get("train_ckpt_fallback")
                if not fb or fb == resume_ckpt:
                    raise
                # The derived best-chunk twin may be unreachable (e.g. session
                # expired); fall back to the last known-good train checkpoint.
                print(f"resume open failed ({type(e).__name__}: {e}); falling back to {fb}")
                model = river_io.make_training_client_from_checkpoint(fb)
                state["train_ckpt"] = fb
                _save_state(state)
        else:
            model = river_io.make_training_client(config)

        if not os.path.exists(NOTES_PATH) or "R1-Zero campaign" not in open(NOTES_PATH).read():
            _append_notes(_notes_header(config))
        if state.get("attempt") == 3 and "## Attempt 3" not in open(NOTES_PATH).read():
            _append_notes(
                "\n## Attempt 3 (salvage -- reward autopsy fixes)\n\n"
                "Resumed from the best chunk's training weights. Diagnosis of the "
                "chunk-2 giveback: (1) the 8-ply outcome window saturated once "
                "per-move legality cleared ~85% (survive prob 0.87^4 = 0.57 and "
                "rising) -- the completion half of the reward went nearly constant, "
                "leaving groups reward-flat; (2) the 1e-6 collapse floor let those "
                "flat groups train anyway, GRPO's 1/std normalization amplifying "
                "entropy-bonus trace-rarity into full-scale noise updates; (3) the "
                "forfeit ramp could exceed the legal-loss value (0.6*7/8 = 0.525 > "
                "0.5), inverting the documented ordering exactly where a maturing "
                "policy's continuations live. Fixes: window 24 plies + adaptive (x2 "
                "when >60% of continuations survive, cap 48; floor 8); raw-reward "
                "collapse floor 0.05; forfeit capped below every legal end; entropy "
                "0.03 -> 0.01; LR 4e-5 -> 2e-5; flat verdicts now trigger a "
                "confirmation re-bench (verdict on the pooled 100+100 average).\n\n"
                "| chunk | steps total | greedy comp | greedy score | greedy med forfeit "
                "| sampled comp | sampled score | sampled med forfeit | verdict |\n"
                "|---|---|---|---|---|---|---|---|---|\n"
            )

        # Chunk 0: the untrained base's own 50+50 wide bench (the comparable
        # baseline every chunk verdict is judged against). Done once.
        if "base_bench" not in state:
            base_bench = _wide_bench(None, tokenizer, config, rs, WIDE_GAMES, "base", 0)
            state["base_bench"] = base_bench
            _save_state(state)
            _append_notes(_row("base", 0, base_bench, "untrained base (50+50 wide bench)"))
        best = state.get("best_bench") or state["base_bench"]
        # Adaptive outcome window: persisted so a rebooted workflow resumes at
        # the horizon it left off at.
        config.rl_outcome_rollout_plies = int(
            state.get("outcome_window", config.rl_outcome_rollout_plies))

        chunk_idx = len(chunks_done)
        stop_reason = None
        while chunk_idx < MAX_CHUNKS:
            if meter.completion >= TOKEN_BUDGET:
                stop_reason = f"token budget reached ({meter.completion:,} >= {TOKEN_BUDGET:,})"
                break
            print(f"\n===== chunk {chunk_idx + 1}/{MAX_CHUNKS} =====")
            # Resume-aware: skip steps this chunk already trained before a
            # reboot (workflow restarts otherwise redo the whole chunk).
            first_step = campaign_resume.first_step(
                int(state.get("steps_done", 0)), chunk_idx, CHUNK_STEPS)
            if first_step:
                print(f"resume: chunk {chunk_idx + 1} already has {first_step} step(s); "
                      f"continuing at step {first_step}")
            chunk_survive: list[float] = []
            with sf.open_engine() as engine, sf.EnginePool(size=config.rl_score_workers) as pool:
                for step in range(first_step, CHUNK_STEPS):
                    gstep = chunk_idx * CHUNK_STEPS + step
                    stats = _rl_step(model, tokenizer, config, engine, pool, meter, gstep, chunk_idx + 1, rs)
                    sfrac = stats.get("outcome_survive_frac", float("nan"))
                    if sfrac == sfrac:
                        chunk_survive.append(sfrac)
                    # Crash safety: training state + sidecar every step.
                    tck = river_io.save_training_checkpoint(model, f"r1z-train-s{gstep}")
                    checkpoints.save_pointer(checkpoints.RL, tck)
                    state.update(train_ckpt=tck, tokens=meter.as_dict(), steps_done=gstep + 1)
                    _save_state(state)

            # Grow the outcome window as soon as most continuations survive it
            # (the attempt-2 saturation lesson) -- applies from the next chunk.
            if chunk_survive:
                mean_surv = statistics.fmean(chunk_survive)
                new_window = _adapt_window(config.rl_outcome_rollout_plies, mean_surv)
                if new_window != config.rl_outcome_rollout_plies:
                    print(f"outcome window: {config.rl_outcome_rollout_plies} -> {new_window} "
                          f"(chunk survive frac {mean_surv:.0%})")
                config.rl_outcome_rollout_plies = new_window
                state["outcome_window"] = new_window

            steps_total = (chunk_idx + 1) * CHUNK_STEPS
            ick = river_io.save_inference_checkpoint(model, f"r1z-chunk{chunk_idx + 1}")
            checkpoints.save_pointer(checkpoints.RL_SAMPLER, ick)
            bench = _wide_bench(ick, tokenizer, config, rs, WIDE_GAMES,
                                f"chunk{chunk_idx + 1}", steps_total)
            ok, verdict = _improved(bench, best)
            bench_games = WIDE_GAMES
            if not ok:
                # Never stop the campaign on one noisy read: 50-game halves are
                # +-6pt at these rates. Confirm on a fresh 50+50 and judge the
                # pooled 100+100 average.
                print(f"chunk {chunk_idx + 1} read '{verdict}' -- confirmation re-bench")
                confirm = _wide_bench(ick, tokenizer, config, rs, WIDE_GAMES,
                                      f"chunk{chunk_idx + 1}confirm", steps_total)
                bench = _avg_bench(bench, confirm)
                bench_games *= 2
                ok, verdict = _improved(bench, best)
                verdict += f" (avg of 2x {WIDE_GAMES}+{WIDE_GAMES})"
            g, s = bench["greedy"], bench["sampled"]
            ckpt_id = checkpoints.register_checkpoint(
                checkpoints.RL, ick,
                label=(f"R1-Zero RL chunk {chunk_idx + 1} ({steps_total} steps): "
                       f"greedy={g['completion_rate']:.0%} sampled={s['completion_rate']:.0%} "
                       f"({bench_games}+{bench_games} wide bench)"),
                modes=["cot"],
                metrics={"wide_bench": {"games": bench_games, "greedy": g, "sampled": s},
                         "completion_tokens_spent": meter.completion},
            )
            _append_notes(_row(str(chunk_idx + 1), steps_total, bench, verdict))
            chunks_done.append({"chunk": chunk_idx + 1, "ckpt": ick, "ckpt_id": ckpt_id,
                                "bench": bench, "verdict": verdict,
                                "completion_tokens": meter.completion})
            if ok:
                best = bench
                state["best_bench"] = best
                state["best_ckpt_id"] = ckpt_id
            state.update(chunks=chunks_done, tokens=meter.as_dict())
            _save_state(state)
            rs.update(phase=f"chunk{chunk_idx + 1}-done",
                      metrics={"completion_tokens_total": meter.completion}, force=True)
            chunk_idx += 1
            if not ok:
                stop_reason = f"trend rule after chunk {chunk_idx}: {verdict}"
                break
        if stop_reason is None and chunk_idx >= MAX_CHUNKS:
            stop_reason = f"chunk cap reached ({MAX_CHUNKS})"

        summary = (f"stopped: {stop_reason}; best={state.get('best_ckpt_id', 'base (no chunk improved)')}; "
                   f"completion tokens spent={meter.completion:,}")
        print(f"\nCampaign {summary}")
        _append_notes(f"\n**Stop:** {summary}\n")
        rs.finish(note=summary)
    except BaseException as e:
        rs.fail(f"{type(e).__name__}: {e}")
        raise


if __name__ == "__main__":
    main()
