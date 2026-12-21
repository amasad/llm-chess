"""
shortlist_campaign -- harness-assisted pick RL (task #187)
==========================================================

Design doc: ``docs/research/SHORTLIST_PICK_DESIGN.md``. The r1zero_v2
campaign skeleton (arm-file launcher, run-status contract, crash-safe state,
token budget box, mandatory review latch, eval-only chunk resume) applied to
the shortlist-pick lane:

* engine proposes a top-K shortlist, the model reasons and picks one;
* reward is the pick's regret among the candidates' *cached* cp labels --
  ZERO Stockfish calls during training (no engine, no scoring pool);
* legality is out of the optimization problem entirely: off-list output is a
  wrong answer at the reward floor and the harness only ever plays shortlist
  members, so benches measure strength (match score vs SF0) not forfeits.

Modes (via the ``Shortlist Pick RL`` workflow's arm file)::

    echo shakedown > chess-trainer/artifacts/.arm-shortlist-pick   # gates, no spend on optimizer
    echo run       > chess-trainer/artifacts/.arm-shortlist-pick   # baselines + 1 boxed chunk
    echo continue  > chess-trainer/artifacts/.arm-shortlist-pick   # reviewed fresh box; resume phase

Pre-registered decisions live in :mod:`shortlist_eval` (base no-go, ordered
gate, bench-noise inconclusive rule) and in the shakedown gates below
(saturation kill: a high runtime skip rate on the pre-filtered corpus means
the base already picks near-best -- the lane dies, no reward improvisation).
"""

from __future__ import annotations

import json
import math
import os
import statistics
import sys
import time
from dataclasses import asdict


SHAKEDOWN = os.environ.get("SLP_SHAKEDOWN", "") not in ("", "0")


def _setdefaults() -> None:
    d = os.environ.setdefault
    d("CHESS_PROVIDER", "river")
    d("RIVER_BASE_MODEL", "nvidia/GLM-5.2-NVFP4")
    d("RIVER_TEXT_PROMPT_MODELS", "nvidia/GLM-5.2-NVFP4")
    d("RIVER_SAMPLE_TIMEOUT", "300")
    d("RIVER_SAMPLE_BATCH", "8")
    d("CKPT_PREFIX", "slp_")
    d("RL_COT", "1")
    d("COT_MAX_TOKENS", "1024")
    d("RIVER_KEEP_UNCLOSED_THINK", "1")
    d("RL_REGRET_REWARD", "1")        # reuses the v2 curve knobs
    d("RL_OUTCOME_REWARD", "0")
    d("RL_ENTROPY_COEF", "0.01")
    d("RL_EXPLORE_TEMPERATURE", "1.0")
    d("RL_TEMPERATURE", "0.8")
    d("RL_LR", "2e-5")
    d("RL_BATCH_SIZE", "16")
    d("RL_GROUP_SIZE", "8")
    d("LORA_RANK", "32")


_setdefaults()

from chess_trainer.config import Config, CONFIG  # noqa: E402
from chess_trainer import checkpoints, chess_core, river_io, rl_env  # noqa: E402
from chess_trainer import shortlist_corpus, shortlist_eval, shortlist_harness  # noqa: E402
from chess_trainer.pointer_file import append_marked_text_once  # noqa: E402
from chess_trainer.run_status import RunStatus, env_int  # noqa: E402
from chess_trainer.rl_train import regret_group_advantages  # noqa: E402
from chess_trainer.r1zero_campaign import (  # noqa: E402
    TokenMeter, _make_batch_sampler, _per_token_surprisal,
)
from chess_trainer.r1zero_v2 import _decompose  # noqa: E402  (same diagnostics)

RUN_ID = os.environ.get("RUN_ID", "slp_rl")
CHUNK_STEPS = env_int("SLP_CHUNK_STEPS", 16)
MAX_CHUNKS = env_int("SLP_MAX_CHUNKS", 1)     # multi-chunk scaling is out of scope
BENCH_GAMES = env_int("SLP_BENCH_GAMES", 50)
SESSION_TOKEN_BUDGET = env_int("SLP_SESSION_TOKEN_BUDGET", 3_000_000)
CONTINUATION_TOKEN_BUDGET = env_int("SLP_CONTINUATION_TOKEN_BUDGET", 6_000_000)
COST_PER_GROUP_CAP = env_int("SLP_COST_PER_GROUP_CAP", 8_000)
STRATA = {"midgame": 0.6, "endgame": 0.2, "tactics": 0.2}

_ART = os.path.normpath(os.path.join(os.path.dirname(__file__), "..", "artifacts"))
ARM_FILE = os.path.join(_ART, ".arm-shortlist-pick")
RUNS_DIR = os.path.join(_ART, "runs")
STATE_FILE = os.path.join(RUNS_DIR, "shortlist_pick.state.json")
TRANSCRIPT_DIR = os.path.join(RUNS_DIR, "shortlist_pick_transcripts")
SHAKEDOWN_REPORT = os.path.join(RUNS_DIR, "shortlist_pick_shakedown_report.json")
NOTES_PATH = os.environ.get(
    "SLP_NOTES",
    os.path.normpath(os.path.join(os.path.dirname(__file__), "..", "SHORTLIST_PICK_CAMPAIGN.md")),
)


def _load_state() -> dict:
    # Torn-write tolerant (valid-prefix recovery) + atomic writes, shared
    # with every other campaign sidecar.
    from chess_trainer import campaign_resume

    return campaign_resume.load_state(STATE_FILE)


def _save_state(state: dict) -> None:
    from chess_trainer import campaign_resume

    campaign_resume.save_state(STATE_FILE, state)


def _append_notes(text: str) -> None:
    with open(NOTES_PATH, "a") as f:
        f.write(text)


def _budget_projection(shakedown: dict, config: Config, *,
                       completion_tokens: int, session_start_tokens: int,
                       session_budget: int = SESSION_TOKEN_BUDGET) -> dict:
    """Pre-registered chunk-launch budget gate, usable before model creation."""
    cost_per_group = float(shakedown.get("cost_per_accepted_group_tokens", 0))
    skip_rate = float(shakedown.get("skip_rate", 0.0))
    planned_groups = CHUNK_STEPS * config.rl_batch_size * (1.0 - skip_rate)
    spent = max(0, int(completion_tokens) - int(session_start_tokens))
    remaining = max(0, session_budget - spent)
    forecast = cost_per_group * planned_groups
    launch_cap = 0.6 * remaining
    return {
        "completion_tokens_spent": spent,
        "completion_tokens_remaining": remaining,
        "planned_accepted_groups": planned_groups,
        "forecast_completion_tokens": round(forecast),
        "launch_cap_completion_tokens": round(launch_cap),
        "passes": forecast <= launch_cap,
    }


def _arm_mode() -> str | None:
    """Read and consume one explicit launch authorization."""
    if not os.path.exists(ARM_FILE):
        return None
    mode = open(ARM_FILE).read().strip()
    if mode not in {"run", "continue"}:
        raise RuntimeError(
            f"Invalid shortlist-pick arm mode {mode!r}; expected run|continue")
    os.remove(ARM_FILE)
    return mode


def _begin_continuation(state: dict, meter: TokenMeter) -> int:
    """Open one fresh bounded session inside the reviewed continuation box."""
    total_start = int(state.setdefault(
        "continuation_start_tokens", meter.completion))
    total_spent = max(0, meter.completion - total_start)
    total_remaining = max(0, CONTINUATION_TOKEN_BUDGET - total_spent)
    if total_remaining <= 0:
        raise river_io.CompletionTokenBudgetExceeded(
            "reviewed shortlist continuation token box exhausted: "
            f"{total_spent:,}/{CONTINUATION_TOKEN_BUDGET:,}")
    session_budget = min(SESSION_TOKEN_BUDGET, total_remaining)
    state["session_start_tokens"] = meter.completion
    state["continuation_session_budget"] = session_budget
    state["continuation_total_spent"] = total_spent
    state["continuation_total_remaining"] = total_remaining
    state["continuation_approved"] = True
    state.pop("budget_stop", None)
    state.pop("review_required", None)
    _save_state(state)
    return session_budget


def _cached_partial_bench(label: str, ckpt: str | None) -> dict | None:
    """Summarize durable bench shards without treating them as a 50-game gate."""
    path = os.path.join(RUNS_DIR, f"shortlist_bench_{label}.json")
    try:
        cached = json.load(open(path))
        if cached.get("ckpt") != (ckpt or "BASE"):
            return None
        shards = list(cached.get("shards", []))
    except (OSError, ValueError, TypeError):
        return None
    if not shards:
        return None
    report = shortlist_harness.ShortlistReport(policy="model")
    for raw in shards:
        report.games += int(raw["games"])
        report.wins += int(raw["wins"])
        report.draws += int(raw["draws"])
        report.losses += int(raw["losses"])
        report.picks += int(raw["picks"])
        report.off_list += int(raw["off_list"])
        report.top1 += int(raw["top1"])
        report.forced += int(raw["forced"])
        report.pick_regrets.extend(raw["pick_regrets"])
        report.game_plies.extend(raw["game_plies"])
    metrics = report.as_metrics()
    metrics["complete"] = report.games == BENCH_GAMES
    metrics["target_games"] = BENCH_GAMES
    return metrics


class CorpusLoader:
    """Deterministic, stratum-aware walk over the shortlist corpus."""

    def __init__(self, path: str | None = None):
        rows = shortlist_corpus.load(path or shortlist_corpus.DEFAULT_PATH)
        self.by_stratum: dict[str, list[dict]] = {}
        for r in rows:
            self.by_stratum.setdefault(r["stratum"], []).append(r)
        self.cursors = {s: 0 for s in self.by_stratum}

    def take(self, n: int) -> list[dict]:
        out: list[dict] = []
        strata = [s for s in STRATA if self.by_stratum.get(s)]
        if not strata:
            raise RuntimeError("shortlist corpus is empty")
        want = {s: max(0, round(n * w)) for s, w in STRATA.items()}
        for s in strata:
            rows = self.by_stratum[s]
            for _ in range(min(want.get(s, 0), n - len(out))):
                out.append(rows[self.cursors[s] % len(rows)])
                self.cursors[s] += 1
        i = 0
        while len(out) < n:
            s = strata[i % len(strata)]
            rows = self.by_stratum[s]
            out.append(rows[self.cursors[s] % len(rows)])
            self.cursors[s] += 1
            i += 1
        return out


def _prompts_for(rows: list[dict]):
    import chess

    return [chess_core.render_shortlist_prompt(chess.Board(r["fen"]), list(r["cands"]))
            for r in rows]


def _save_transcripts(gstep: int, rows, group_samples, scored) -> None:
    os.makedirs(TRANSCRIPT_DIR, exist_ok=True)
    path = os.path.join(TRANSCRIPT_DIR, f"step{gstep:03d}.txt")
    with open(path, "a") as f:
        for row, samples, rewards in list(zip(rows, group_samples, scored))[:2]:
            f.write(f"\n===== step {gstep} [shortlist] | FEN {row['fen']} =====\n")
            for s, mr in zip(samples[:3], rewards[:3]):
                f.write(f"--- reward={mr.reward:+.3f} onlist={mr.legal} move={mr.move_uci}\n")
                f.write(s.text.strip()[:2000] + "\n")


# --------------------------------------------------------------------------- #
# One GRPO step (no engine, no scoring pool: pure label lookups)
# --------------------------------------------------------------------------- #
def _rl_step(model, tokenizer, config: Config, meter: TokenMeter,
             corpus: CorpusLoader, gstep: int, rs: RunStatus, *,
             train: bool = True, collect_groups: list | None = None,
             sampling_accounting=None) -> dict:
    explore_t = config.rl_explore_temperature or config.rl_temperature
    group_params = river_io.make_sampling_params(config, temperature=explore_t)
    t0 = time.time()
    gen_before = river_io._session_gen

    rs.update(step=gstep, phase="save-sampler", force=True)
    if train:
        ck = river_io.save_inference_checkpoint(model, f"slp-sampler-s{gstep}")
        sc = river_io.RiverSamplingClient(checkpoint=ck,
                                          sampling_accounting=sampling_accounting)
    else:
        sc = river_io.RiverSamplingClient(checkpoint=getattr(model, "_ckpt", None),
                                          sampling_accounting=sampling_accounting)
    group_sampler = _make_batch_sampler(sc, tokenizer, group_params, meter)

    rows = corpus.take(config.rl_batch_size)
    prompts = _prompts_for(rows)
    rs.update(step=gstep, phase="rollout", force=True)
    ts = time.time()
    group_samples = group_sampler(prompts, config.rl_group_size)
    t_sample = time.time() - ts
    scored = shortlist_eval.score_shortlist_groups(
        [(r["cands"], [s.text for s in g]) for r, g in zip(rows, group_samples)],
        config,
    )

    datums, all_rewards, onlist_all, reason_chars = [], [], [], []
    skip_counts = {"all_illegal": 0, "flat_legal": 0}
    kinds = {"quality": 0, "legality_only": 0}
    decomp_acc = {"legality": 0.0, "quality": 0.0, "entropy": 0.0}
    illegal_outranks = 0
    for gi, (row, samples, group_rewards) in enumerate(zip(rows, group_samples, scored)):
        rewards = [mr.reward for mr in group_rewards]
        onlist = [mr.legal for mr in group_rewards]
        all_rewards.extend(rewards)
        onlist_all.extend(onlist)
        for s in samples:
            reason_chars.append(len(rl_env._reasoning_span(s.text)))
        surprisals = [_per_token_surprisal(s) for s in samples]
        adv, kind = regret_group_advantages(rewards, onlist, surprisals, config)
        if adv is None:
            skip_counts[kind] = skip_counts.get(kind, 0) + 1
            continue
        kinds[kind] = kinds.get(kind, 0) + 1
        if any(onlist) and not all(onlist):
            worst_on = min(a for a, l in zip(adv, onlist) if l)
            illegal_outranks += sum(1 for a, l in zip(adv, onlist) if not l and a >= worst_on)
        d = _decompose(rewards, onlist, surprisals, adv, config)
        for kk in decomp_acc:
            decomp_acc[kk] += d[kk]
        if collect_groups is not None:
            collect_groups.append({"rewards": rewards, "legal": onlist,
                                   "advantages": adv, "kind": kind, "decomp": d,
                                   "fen": row["fen"]})
        prompt_ids = river_io.encode(tokenizer, prompts[gi])
        for s, a in zip(samples, adv):
            lp = river_io.require_action_logprobs(s)
            datums.append(river_io.build_rl_datum(prompt_ids, s.token_ids, lp, a))

    _save_transcripts(gstep, rows, group_samples, scored)

    loss = float("nan")
    t_train = 0.0
    if datums and train:
        rs.update(step=gstep, phase="train", force=True)
        tt = time.time()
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
        river_io.optim_step(model, config.rl_learning_rate)
        t_train = time.time() - tt

    accepted = kinds["quality"] + kinds["legality_only"]
    wall = time.time() - t0
    total_var = sum(decomp_acc.values()) or 1.0
    session_resets = river_io._session_gen - gen_before
    stats = {
        "lane": "shortlist",
        "mean_reward": statistics.fmean(all_rewards) if all_rewards else float("nan"),
        "on_list_rate": sum(onlist_all) / len(onlist_all) if onlist_all else float("nan"),
        "groups": len(rows),
        "groups_accepted": accepted,
        "skip_rate": 1.0 - accepted / len(rows) if rows else float("nan"),
        "var_share_quality": decomp_acc["quality"] / total_var,
        "var_share_entropy": decomp_acc["entropy"] / total_var,
        "illegal_outranks_legal": illegal_outranks,
        "datums": len(datums),
        "loss_per_token": loss,
        "avg_reason_chars": statistics.fmean(reason_chars) if reason_chars else 0.0,
        "completion_tokens_total": meter.completion,
        "session_resets": session_resets,
        "step_wall_s": round(wall, 1),
        "phase_sample_s": round(t_sample, 1),
        "phase_train_s": round(t_train, 1),
    }
    print(
        f"step {gstep:03d} [shortlist] | reward={stats['mean_reward']:+.3f} | "
        f"on-list={stats['on_list_rate']:.0%} | acc={accepted}/{len(rows)} "
        f"(skip {stats['skip_rate']:.0%}) | var Q/E={stats['var_share_quality']:.0%}/"
        f"{stats['var_share_entropy']:.0%} | datums={len(datums)} | "
        f"reason={stats['avg_reason_chars']:.0f}ch | wall={wall:.0f}s | "
        f"tok={meter.completion:,}"
    )
    # Pre-registered wedge kill (design doc section 7).
    if session_resets >= 3:
        raise RuntimeError(f"KILL: {session_resets} River session resets in one "
                           "step -- poisoned channel; resume later via state file")
    rs.update(step=gstep + 1, phase="done", metrics=stats, force=True)
    return stats


def _audit_groundedness(limit: int = 30) -> float:
    from chess_trainer import r1zero_v2 as v2

    prev = v2.TRANSCRIPT_DIR
    try:
        v2.TRANSCRIPT_DIR = TRANSCRIPT_DIR
        return v2._audit_groundedness(limit=limit)
    finally:
        v2.TRANSCRIPT_DIR = prev


def _eval_pack_for(ckpt: str | None, tokenizer, config: Config, meter: TokenMeter,
                   pack: list[dict], sampling_accounting=None) -> dict:
    sc = river_io.RiverSamplingClient(checkpoint=ckpt,
                                      sampling_accounting=sampling_accounting)

    def sample_fn(prompts, n, temperature):
        params = river_io.make_sampling_params(config, temperature=temperature)
        batched = _make_batch_sampler(sc, tokenizer, params, meter)
        return [[s.text for s in g] for g in batched(prompts, n)]

    return shortlist_eval.evaluate_pack(sample_fn, pack, config)


def _harness_bench(ckpt: str | None, tokenizer, config: Config, rs: RunStatus,
                   label: str, bench_step: int, sampling_accounting=None) -> dict:
    """50-game harness bench of a MODEL checkpoint (greedy picks).

    Full reasoning games are long enough for the workflow to be reaped.  Cache
    deterministic four-game shards atomically: a reboot loses at most one
    shard, then resumes the same 50-game policy instead of replaying hours.
    """
    sc = river_io.RiverSamplingClient(checkpoint=ckpt,
                                      sampling_accounting=sampling_accounting)
    params = river_io.make_sampling_params(config, temperature=0.0)

    def pick_texts_fn(prompts):
        batched = _make_batch_sampler(sc, tokenizer, params, TokenMeter({}))
        return [g[0].text for g in batched(prompts, 1)]

    def heartbeat(done, total):
        rs.update(phase=f"harnessbench:{label}",
                  bench_progress={"policy": "shortlist", "games_done": done,
                                  "games": total})

    rs.update(phase=f"harnessbench:{label}", force=True)
    cache_path = os.path.join(RUNS_DIR, f"shortlist_bench_{label}.json")
    checkpoint_key = ckpt or "BASE"
    shards: list[dict] = []
    try:
        cached = json.load(open(cache_path))
        if (cached.get("ckpt") == checkpoint_key
                and int(cached.get("games_target", -1)) == BENCH_GAMES):
            shards = list(cached.get("shards", []))
    except (OSError, ValueError, TypeError):
        pass

    done = sum(int(s.get("games", 0)) for s in shards)
    if done:
        print(f"  restored {done}/{BENCH_GAMES} shortlist bench games from cache")
        heartbeat(done, BENCH_GAMES)
    shard_games = env_int("SLP_BENCH_SHARD_GAMES", 4)
    while done < BENCH_GAMES:
        n = min(shard_games, BENCH_GAMES - done)

        def shard_heartbeat(shard_done, _shard_total):
            heartbeat(done + shard_done, BENCH_GAMES)

        part = shortlist_harness.play_shortlist_games(
            config, n, picker="model", pick_texts_fn=pick_texts_fn,
            seed=0, game_offset=done, wave=n,
            progress_callback=shard_heartbeat,
        )
        shards.append(asdict(part))
        done += n
        tmp = cache_path + ".tmp"
        with open(tmp, "w") as f:
            json.dump({"ckpt": checkpoint_key, "games_target": BENCH_GAMES,
                       "shards": shards}, f)
        os.replace(tmp, cache_path)
        heartbeat(done, BENCH_GAMES)

    report = shortlist_harness.ShortlistReport(policy="model")
    for raw in shards:
        report.games += int(raw["games"])
        report.wins += int(raw["wins"])
        report.draws += int(raw["draws"])
        report.losses += int(raw["losses"])
        report.picks += int(raw["picks"])
        report.off_list += int(raw["off_list"])
        report.top1 += int(raw["top1"])
        report.forced += int(raw["forced"])
        report.pick_regrets.extend(raw["pick_regrets"])
        report.game_plies.extend(raw["game_plies"])
    shortlist_harness.print_report(report, 0, label=label)
    metrics = report.as_metrics()
    rs.record_bench_once(
        bench_step,
        record_key=f"shortlist_harness_bench:{label}:{ckpt or 'BASE'}",
        greedy=metrics,
        sampler_path=ckpt or "(untrained base)",
        source="shortlist_harness_bench",
    )
    return metrics


def _floor_ceiling_benches(config: Config, state: dict, rs: RunStatus) -> None:
    """The free (no-model) baseline rows: random floor + top-1 ceiling."""
    for picker, key in (("random", "bench_random"), ("top1", "bench_top1")):
        if key in state:
            continue
        rs.update(phase=f"harnessbench:{picker}", force=True)
        rep = shortlist_harness.play_shortlist_games(config, BENCH_GAMES, picker=picker)
        shortlist_harness.print_report(rep, 0)
        state[key] = rep.as_metrics()
        rs.record_bench_once(0, record_key=f"shortlist_harness_bench:{picker}",
                             greedy=state[key], sampler_path=f"({picker} baseline)",
                             source="shortlist_harness_bench")
        _save_state(state)


# --------------------------------------------------------------------------- #
# Shakedown (pre-registered gates; no optimizer steps)
# --------------------------------------------------------------------------- #
def run_shakedown(config: Config) -> None:
    target_groups = env_int("SLP_SHAKE_GROUPS", 320)
    print(f"=== Shortlist-pick SHAKEDOWN ({target_groups}+ groups, no optimizer steps) ===")
    print(config.summary())
    corpus_path, _ = shortlist_corpus.build()
    if not corpus_path:
        print("corpus build paused (budget) -- re-arm shakedown to continue")
        sys.exit(1)
    rs = RunStatus(RUN_ID + "_shakedown", kind="rl",
                   total_steps=math.ceil(target_groups / config.rl_batch_size),
                   phase="init")
    meter = TokenMeter({})
    corpus = CorpusLoader()
    groups: list = []
    stats_per_step: list[dict] = []
    try:
        tokenizer = river_io.get_tokenizer()

        class _Base:
            _ckpt = None

        gstep = 0
        while len(groups) < target_groups:
            stats = _rl_step(_Base(), tokenizer, config, meter, corpus, gstep, rs,
                             train=False, collect_groups=groups)
            stats_per_step.append(stats)
            gstep += 1

        accepted = groups
        n_seen = sum(s["groups"] for s in stats_per_step)
        skip_rate = 1.0 - len(accepted) / max(1, n_seen)
        illegal_outranks = sum(s["illegal_outranks_legal"] for s in stats_per_step)
        cost_per_group = meter.completion / max(1, len(accepted))
        reason_avg = statistics.fmean(s["avg_reason_chars"] for s in stats_per_step)
        grounded = _audit_groundedness(limit=30)
        mixed = [g for g in accepted if g["decomp"]["legal_adv_std"] > 0]
        onlist_adv_std = statistics.fmean(g["decomp"]["legal_adv_std"] for g in mixed) if mixed else 0.0
        q_on = sum(g["decomp"]["quality_legal"] for g in accepted)
        e_on = sum(g["decomp"]["entropy_legal"] for g in accepted)

        gates = {
            "onlist_allocation_floor": onlist_adv_std >= 0.6,
            "quality_dominates_among_onlist": q_on > e_on,
            # SATURATION KILL (the old lane's death): high runtime skip on a
            # spread-pre-filtered corpus means the base already picks
            # near-best -- pre-registered kill, never a reward patch.
            "skip_rate_healthy": skip_rate <= 0.40,
            "illegal_outranks_zero": illegal_outranks == 0,
            "reason_alive": reason_avg >= 40,
            "grounded": grounded == grounded and grounded >= 0.6,
            "cost_per_group_ok": cost_per_group < COST_PER_GROUP_CAP,
        }
        report = {
            "groups_seen": n_seen, "groups_accepted": len(accepted),
            "skip_rate": skip_rate,
            "onlist_adv_std_mean": onlist_adv_std,
            "quality_var_among_onlist": q_on, "entropy_var_among_onlist": e_on,
            "illegal_outranks_legal": illegal_outranks,
            "grounded_claim_rate": grounded, "avg_reason_chars": reason_avg,
            "completion_tokens": meter.completion, "requests": meter.requests,
            "cost_per_accepted_group_tokens": round(cost_per_group),
            "cost_per_group_cap": COST_PER_GROUP_CAP,
            "per_step": stats_per_step, "gates": gates,
            "all_gates_pass": all(gates.values()),
            "groups": [{k: g[k] for k in ("rewards", "legal", "advantages",
                                          "kind", "decomp")} for g in accepted],
        }
        os.makedirs(RUNS_DIR, exist_ok=True)
        json.dump(report, open(SHAKEDOWN_REPORT, "w"), indent=2)
        print("\n--- SHAKEDOWN REPORT ---")
        for k, v in report.items():
            if k not in ("per_step", "groups"):
                print(f"  {k}: {v}")
        print(f"report -> {SHAKEDOWN_REPORT}")
        rs.finish(note=f"shakedown {'PASS' if report['all_gates_pass'] else 'FAIL'}: "
                       f"onlistAdvStd={onlist_adv_std:.2f} skip={skip_rate:.0%} "
                       f"grounded={grounded:.0%} cost={cost_per_group:.0f}tok/group")
        if not report["all_gates_pass"]:
            print("SHAKEDOWN GATES FAILED -- fix or kill; never launch on a failed shakedown.")
            sys.exit(1)
    except BaseException as e:
        rs.fail(f"{type(e).__name__}: {e}")
        raise


# --------------------------------------------------------------------------- #
# Campaign
# --------------------------------------------------------------------------- #
def main(config: Config = CONFIG) -> None:
    if SHAKEDOWN:
        run_shakedown(config)
        return
    mode = _arm_mode()
    if mode is None:
        print(f"Disarmed launcher: echo run|continue|shakedown > {ARM_FILE}, then restart.")
        sys.exit(0)
    continuing = mode == "continue"
    print(f"Arm file consumed: {ARM_FILE} ({mode})")

    state = _load_state()
    if not os.path.exists(SHAKEDOWN_REPORT):
        print("Refusing to launch: no shakedown report. Run mode 'shakedown' first.")
        sys.exit(1)
    rep = json.load(open(SHAKEDOWN_REPORT))
    if not rep.get("all_gates_pass"):
        print("Refusing to launch: last shakedown failed its gates.")
        sys.exit(1)

    meter = TokenMeter(state.get("tokens", {}))
    session_budget = (
        _begin_continuation(state, meter)
        if continuing else SESSION_TOKEN_BUDGET
    )
    rs = RunStatus(RUN_ID, kind="rl", total_steps=MAX_CHUNKS * CHUNK_STEPS, phase="init")
    print(config.summary())
    print(f"Shortlist-pick: base={river_io.get_base_model()} chunks<={MAX_CHUNKS} x "
           f"{CHUNK_STEPS} steps, session box {session_budget:,} "
          f"(spent {meter.completion:,})")

    try:
        projection = _budget_projection(
            rep, config,
            completion_tokens=meter.completion,
            session_start_tokens=int(state.get("session_start_tokens", meter.completion)),
            session_budget=session_budget,
        )
        if not projection["passes"] and not state.get("steps_done"):
            partial = _cached_partial_bench("base", None)
            if partial:
                state["base_bench_partial"] = partial
            state["budget_stop"] = projection
            state["review_required"] = True
            state["tokens"] = meter.as_dict()
            _save_state(state)
            if not os.path.exists(NOTES_PATH):
                _append_notes(
                    "# Shortlist-pick campaign: engine shortlists, model reasons and picks\n\n"
                    "| row | pack top-1 | mean regret | blunder-pick | off-list | "
                    "bench match | verdict |\n|---|---|---|---|---|---|---|\n"
                )
            if state.get("base_pack") and state.get("label_baselines"):
                _append_baseline_rows(
                    state, state["base_pack"], state["label_baselines"])
            note = (
                "pre-registered budget-forecast stop before optimizer step 1: "
                f"forecast {projection['forecast_completion_tokens']:,} tokens > "
                f"60% launch cap {projection['launch_cap_completion_tokens']:,} "
                f"(remaining {projection['completion_tokens_remaining']:,}); "
                f"base bench {partial['games'] if partial else 0}/{BENCH_GAMES} "
                "games is incomplete and not a gate result"
            )
            append_marked_text_once(
                NOTES_PATH, "slp-budget-stop",
                "\n**Verdict — STOP before training.** " + note + ". "
                "The frozen pack, random floor, top-1 ceiling, and partial base "
                "harness bench are retained; no trained checkpoint or ordered "
                "post-training gate is claimed.\n",
            )
            print(note)
            rs.finish(note=note, metrics={"budget_forecast": projection})
            return

        review_approved = (
            continuing
            or os.environ.get("SLP_REVIEW_APPROVED", "") not in ("", "0")
        )
        if state.get("review_required") and not review_approved:
            summary = (f"stopped: mandatory continuation review required; "
                       f"best={state.get('best_ckpt_id', 'none improved')}; "
                       f"tokens={meter.completion:,}")
            print(summary)
            rs.finish(note=summary)
            return
        if review_approved:
            state.pop("review_required", None)
            if not continuing:
                state.pop("session_start_tokens", None)

        session_start = int(state.get("session_start_tokens", meter.completion))
        state["session_start_tokens"] = session_start

        def _record_usage(prompt_tokens, completion_tokens, requests):
            meter.add(prompt_tokens, completion_tokens, requests)
            state["tokens"] = meter.as_dict()
            _save_state(state)

        sampling_accounting = river_io.SamplingAccounting(
            session_budget, _record_usage, spent=meter.completion - session_start)
        _save_state(state)

        corpus_path, pack_path = shortlist_corpus.build()
        if not corpus_path:
            raise RuntimeError("corpus build paused (budget) -- re-arm to continue")
        pack = shortlist_corpus.load(pack_path)
        tokenizer = river_io.get_tokenizer()
        resume_ckpt = state.get("train_ckpt")
        model = (river_io.make_training_client_from_checkpoint(resume_ckpt)
                 if resume_ckpt else river_io.make_training_client(config))
        if resume_ckpt:
            print(f"Resuming training from {resume_ckpt}")

        if not os.path.exists(NOTES_PATH):
            _append_notes(
                "# Shortlist-pick campaign: engine shortlists, model reasons and picks\n\n"
                f"Base `{river_io.get_base_model()}`, K={config.shortlist_k} multipv "
                f"depth {config.shortlist_depth}, reward = regret among candidates "
                "(cached labels, zero engine at train time), harness plays only "
                "shortlist members. Design: docs/research/SHORTLIST_PICK_DESIGN.md.\n\n"
                "| row | pack top-1 | mean regret | blunder-pick | off-list | "
                "bench match | verdict |\n|---|---|---|---|---|---|---|\n"
            )

        # ---- baselines (free floor/ceiling + untrained base), cached in state
        if "label_baselines" not in state:
            state["label_baselines"] = shortlist_eval.label_baselines(pack)
            _save_state(state)
        _floor_ceiling_benches(config, state, rs)
        if "base_pack" not in state:
            rs.update(phase="evalpack:base", force=True)
            state["base_pack"] = _eval_pack_for(None, tokenizer, config, meter,
                                                pack, sampling_accounting)
            _save_state(state)
        optimizer_first = (
            continuing
            and not state.get("steps_done")
            and not state.get("pending_chunk")
            and not state.get("chunks")
        )
        pending_gate = bool(state.get("pending_chunk"))
        if "base_bench" not in state and not optimizer_first and not pending_gate:
            state["base_bench"] = _harness_bench(None, tokenizer, config, rs,
                                                 "base", 0, sampling_accounting)
            state["tokens"] = meter.as_dict()
            _save_state(state)

        bp = state["base_pack"]
        lb = state["label_baselines"]
        _append_baseline_rows(state, bp, lb)

        # ---- pre-registered no-go: base already near-top-1 ------------------
        no_go, no_go_note = shortlist_eval.base_no_go(bp)
        print(f"base no-go check: {no_go_note}")
        if no_go and not int(os.environ.get("SLP_FORCE", "0")):
            _append_notes(f"\n**Stop (pre-registered):** {no_go_note}\n")
            rs.finish(note=no_go_note)
            return

        # ---- budget forecast kill (design doc section 7) --------------------
        cost_per_group = float(rep.get("cost_per_accepted_group_tokens", 0))
        skip = float(rep.get("skip_rate", 0.0))
        planned = CHUNK_STEPS * config.rl_batch_size * (1.0 - skip)
        remaining = session_budget - (meter.completion - session_start)
        forecast = cost_per_group * planned
        if forecast > 0.6 * remaining:
            raise RuntimeError(
                f"KILL (budget forecast): chunk needs ~{forecast:,.0f} completion "
                f"tokens > 60% of remaining box ({remaining:,})")

        chunks_done: list[dict] = state.get("chunks", [])
        chunk_idx = len(chunks_done)
        corpus = CorpusLoader()
        stop_reason = None
        wedge_steps = 0
        while chunk_idx < MAX_CHUNKS:
            print(f"\n===== chunk {chunk_idx + 1}/{MAX_CHUNKS} =====")
            pending = state.get("pending_chunk")
            if pending and int(pending.get("chunk", -1)) == chunk_idx + 1:
                ick = str(pending["ckpt"])
                steps_total = int(pending["steps_total"])
                print(f"Resuming evaluation-only for chunk {chunk_idx + 1} from {ick}")
            else:
                first_step = max(0, int(state.get("steps_done", 0)) - chunk_idx * CHUNK_STEPS)
                reason_low = 0
                for step in range(first_step, CHUNK_STEPS):
                    gstep = chunk_idx * CHUNK_STEPS + step
                    try:
                        stats = _rl_step(model, tokenizer, config, meter, corpus,
                                         gstep, rs,
                                         sampling_accounting=sampling_accounting)
                    except river_io.RiverSampleWedgeError:
                        wedge_steps += 1
                        if wedge_steps >= 2:
                            raise RuntimeError(
                                "KILL: 2 consecutive steps ended in a session "
                                "wedge -- fail the run, resume via state file")
                        raise
                    wedge_steps = 0
                    reason_low = reason_low + 1 if stats["avg_reason_chars"] < 40 else 0
                    if reason_low >= 2:
                        raise RuntimeError(
                            "KILL: reason_chars collapsed 2 consecutive steps")
                    tck = river_io.save_training_checkpoint(model, f"slp-train-s{gstep}")
                    checkpoints.save_pointer(checkpoints.RL, tck)
                    state.update(train_ckpt=tck, tokens=meter.as_dict(),
                                 steps_done=gstep + 1)
                    _save_state(state)
                steps_total = (chunk_idx + 1) * CHUNK_STEPS
                ick = river_io.save_inference_checkpoint(model, f"slp-chunk{chunk_idx + 1}")
                checkpoints.save_pointer(checkpoints.RL_SAMPLER, ick)
                pending = {"chunk": chunk_idx + 1, "steps_total": steps_total, "ckpt": ick}
                state["pending_chunk"] = pending
                _save_state(state)

            if "pack" not in pending:
                rs.update(phase=f"evalpack:chunk{chunk_idx + 1}", force=True)
                pending["pack"] = _eval_pack_for(ick, tokenizer, config, meter,
                                                 pack, sampling_accounting)
                _save_state(state)
            new_pack = pending["pack"]
            pack_ok, pack_verdict = shortlist_eval.pick_pack_gate(
                new_pack, state["base_pack"])
            if not pack_ok:
                verdict = (
                    pack_verdict
                    + " | game gate not run: frozen-pack prerequisite failed"
                )
                grounded_floor = float(rep.get("grounded_claim_rate", 0.0)) - 0.05
                gr = float(new_pack.get("grounded_claim_rate") or 0.0)
                if gr == gr and gr < grounded_floor:
                    verdict += (
                        f" | GROUNDEDNESS KILL ({gr:.0%} < floor "
                        f"{grounded_floor:.0%})"
                    )
                if "ckpt_id" not in pending:
                    pending["ckpt_id"] = checkpoints.register_checkpoint_once(
                        checkpoints.RL, ick,
                        label=(
                            f"Shortlist-pick chunk {chunk_idx + 1} "
                            f"({steps_total} steps), STOP at pack gate: "
                            f"top1={new_pack['top1_pick_rate']:.0%} "
                            f"regret={new_pack['mean_regret_cp']:.0f}cp"
                        ),
                        # Shortlist-pick emits a bare move completion; terse-only.
                        modes=["terse"],
                        metrics={
                            "frozen_pick_pack": new_pack,
                            "label_baselines": lb,
                            "ordered_gate": verdict,
                            "game_bench_skipped": True,
                            "completion_tokens_spent": meter.completion,
                        },
                    )
                    _save_state(state)
                ckpt_id = str(pending["ckpt_id"])
                append_marked_text_once(
                    NOTES_PATH, f"slp-chunk-{chunk_idx + 1}-{ckpt_id}",
                    f"| chunk {chunk_idx + 1} ({steps_total} steps) | "
                    f"{new_pack['top1_pick_rate']:.0%} | "
                    f"{new_pack['mean_regret_cp']:.0f}cp | "
                    f"{new_pack['blunder_pick_rate']:.0%} | "
                    f"{new_pack['off_list_rate']:.0%} | -- | {verdict} |\n",
                )
                chunk_result = {
                    "chunk": chunk_idx + 1,
                    "ckpt": ick,
                    "ckpt_id": ckpt_id,
                    "pack": new_pack,
                    "bench": None,
                    "verdict": verdict,
                    "completion_tokens": meter.completion,
                }
                if not any(
                    int(c.get("chunk", -1)) == chunk_idx + 1
                    and c.get("ckpt") == ick
                    for c in chunks_done
                ):
                    chunks_done.append(chunk_result)
                state.update(
                    chunks=chunks_done,
                    tokens=meter.as_dict(),
                    review_required=True,
                    final_verdict=verdict,
                )
                state.pop("pending_chunk", None)
                _save_state(state)
                summary = (
                    f"STOP after chunk {chunk_idx + 1}: {verdict}; "
                    f"checkpoint={ckpt_id}; tokens={meter.completion:,}"
                )
                print(summary)
                append_marked_text_once(
                    NOTES_PATH, "slp-final-pack-stop",
                    "\n**Final verdict — STOP.** " + summary + ". The remaining "
                    "model-game benches were not run because the ordered "
                    "frozen-pack prerequisite failed; game results cannot "
                    "rescue worse picks.\n",
                )
                rs.finish(
                    note=summary,
                    metrics={
                        "frozen_pick_pack": new_pack,
                        "ordered_gate": verdict,
                        "game_bench_skipped": True,
                    },
                )
                return
            # The reviewed continuation starts the optimizer immediately.  The
            # unfinished base game baseline is still required for the ordered
            # gate, but it runs after the checkpoint exists and resumes from
            # deterministic four-game shards across bounded sessions.
            if "base_bench" not in state:
                state["base_bench"] = _harness_bench(
                    None, tokenizer, config, rs, "base", 0, sampling_accounting)
                state["tokens"] = meter.as_dict()
                _save_state(state)
            if "bench" not in pending:
                pending["bench"] = _harness_bench(ick, tokenizer, config, rs,
                                                  f"chunk{chunk_idx + 1}",
                                                  steps_total, sampling_accounting)
                _save_state(state)
            bench = pending["bench"]

            ok, verdict = shortlist_eval.ordered_gate(
                new_pack, state["base_pack"], bench, state["base_bench"])
            grounded_floor = float(rep.get("grounded_claim_rate", 0.0)) - 0.05
            gr = float(new_pack.get("grounded_claim_rate") or 0.0)
            if gr == gr and gr < grounded_floor:
                ok = False
                verdict += f" | GROUNDEDNESS KILL ({gr:.0%} < floor {grounded_floor:.0%})"
            print(f"chunk {chunk_idx + 1}: {verdict}")

            if "ckpt_id" not in pending:
                pending["ckpt_id"] = checkpoints.register_checkpoint_once(
                    checkpoints.RL, ick,
                    label=(f"Shortlist-pick chunk {chunk_idx + 1} ({steps_total} steps): "
                           f"top1={new_pack['top1_pick_rate']:.0%} "
                           f"regret={new_pack['mean_regret_cp']:.0f}cp "
                           f"match={bench['match_score']}"),
                    # Shortlist-pick emits a bare move completion; terse-only.
                    modes=["terse"],
                    metrics={"frozen_pick_pack": new_pack,
                             "harness_bench": bench,
                             "label_baselines": lb,
                             "ordered_gate": verdict,
                             "completion_tokens_spent": meter.completion},
                )
                _save_state(state)
            ckpt_id = str(pending["ckpt_id"])
            append_marked_text_once(
                NOTES_PATH, f"slp-chunk-{chunk_idx + 1}-{ckpt_id}",
                f"| chunk {chunk_idx + 1} ({steps_total} steps) | "
                f"{new_pack['top1_pick_rate']:.0%} | {new_pack['mean_regret_cp']:.0f}cp | "
                f"{new_pack['blunder_pick_rate']:.0%} | {new_pack['off_list_rate']:.0%} | "
                f"{bench['match_score']} | {verdict} |\n",
            )
            chunk_result = {"chunk": chunk_idx + 1, "ckpt": ick, "ckpt_id": ckpt_id,
                            "pack": new_pack, "bench": bench, "verdict": verdict,
                            "completion_tokens": meter.completion}
            if not any(int(c.get("chunk", -1)) == chunk_idx + 1 and c.get("ckpt") == ick
                       for c in chunks_done):
                chunks_done.append(chunk_result)
            if ok:
                state["best_ckpt_id"] = ckpt_id
            state.update(chunks=chunks_done, tokens=meter.as_dict())
            state.pop("pending_chunk", None)
            state["review_required"] = True
            _save_state(state)
            chunk_idx += 1
            stop_reason = f"chunk {chunk_idx} done -- mandatory review (verdict: {verdict})"
            break  # one bounded chunk per session, always review

        if stop_reason is None:
            stop_reason = f"chunk cap reached ({MAX_CHUNKS})"
        summary = (f"stopped: {stop_reason}; best={state.get('best_ckpt_id', 'none improved')}; "
                   f"tokens={meter.completion:,}")
        print(f"\nCampaign {summary}")
        _append_notes(f"\n**Stop:** {summary}\n")
        rs.finish(note=summary)
    except river_io.CompletionTokenBudgetExceeded as e:
        state["review_required"] = True
        state["tokens"] = meter.as_dict()
        _save_state(state)
        note = (
            f"paused at bounded token box: {e}; phase is crash-safe; "
            "re-arm with explicit continue to open the next reviewed session"
        )
        print(note)
        rs.finish(note=note)
        return
    except BaseException as e:
        rs.fail(f"{type(e).__name__}: {e}")
        raise


def _append_baseline_rows(state: dict, base_pack: dict, lb: dict) -> None:
    rand, top1 = lb["random_pick"], lb["always_top1"]
    br, bt = state.get("bench_random", {}), state.get("bench_top1", {})
    bb = state.get("base_bench") or state.get("base_bench_partial") or {}
    base_verdict = (
        "baseline" if bb.get("complete", state.get("base_bench") is not None)
        else f"incomplete baseline ({bb.get('games', 0)}/{bb.get('target_games', BENCH_GAMES)})"
    )
    append_marked_text_once(
        NOTES_PATH, "slp-baselines",
        f"| random-pick floor | {rand['top1_pick_rate']:.0%} | "
        f"{rand['mean_regret_cp']:.0f}cp | {rand['blunder_pick_rate']:.0%} | -- | "
        f"{br.get('match_score', '?')} | free baseline |\n"
        f"| always-top-1 ceiling | 100% | 0cp | 0% | -- | "
        f"{bt.get('match_score', '?')} | free baseline |\n"
        f"| untrained base | {base_pack['top1_pick_rate']:.0%} | "
        f"{base_pack['mean_regret_cp']:.0f}cp | {base_pack['blunder_pick_rate']:.0%} | "
        f"{base_pack['off_list_rate']:.0%} | {bb.get('match_score', '?')} | "
        f"{base_verdict} |\n",
    )


if __name__ == "__main__":
    main()
