"""
r1zero_v2 -- regret-based reward campaign (pure RL, GLM-5.2 on River)
=====================================================================

The v1 campaign (``r1zero_campaign``) proved pure RLVR moves sampled
completion (20% -> 34%) but stalled: the blended reward let immediate
legality dominate advantage variance (~63%), terminal outcomes were absent,
and greedy never left 0%. v2 (design: ``docs/research/R1ZERO_V2_DESIGN.md``,
reviewed + approved) replaces it with:

* **regret reward** (flat zone 20cp, clip 800cp, two-tier illegal band,
  reasoning-presence folded into format enforcement, no outcome blend);
* **two-stage variance allocation** (``rl_train.regret_group_advantages``):
  quality normalized within the LEGAL subset; illegal pinned a fixed gap
  below; skip gates on the legal-subset spread;
* **lane schedule** over an 8-step cycle: 5 corpus steps (Q-label scored,
  free), 1 tactics step, 1 on-policy step (Stockfish-scored), 1 trajectory
  step (the existing greedy-continuation outcome machinery at full weight --
  the only place outcome signal lives);
* **precomputed labels**: ChessBench per-move win% -> regret by lookup, with
  spread pre-filtering before any sampling spend (``regret_corpus``);
* **true multi-prompt River batching** + within-step pipeline (sub-batch k+1
  samples remotely while sub-batch k scores locally) + per-phase telemetry;
* **frozen eval pack + ordered gate** (``frozen_eval``) instead of the
  completion-only trend rule.

Shakedown (pre-registered gates, no training spend)::

    R1Z2_SHAKEDOWN=1 CHESS_PROVIDER=river PYTHONPATH=chess-trainer \
        python -u -m chess_trainer.r1zero_v2

Campaign launch (arm-file guarded)::

    touch chess-trainer/artifacts/.arm-r1zero-v2
    # restart the "R1Zero V2 RL" workflow
"""

from __future__ import annotations

import json
import math
import os
import statistics
import sys
import time
from concurrent.futures import ThreadPoolExecutor


SHAKEDOWN = os.environ.get("R1Z2_SHAKEDOWN", "") not in ("", "0")


def _setdefaults() -> None:
    d = os.environ.setdefault
    d("CHESS_PROVIDER", "river")
    d("RIVER_BASE_MODEL", "nvidia/GLM-5.2-NVFP4")
    d("RIVER_TEXT_PROMPT_MODELS", "nvidia/GLM-5.2-NVFP4")
    d("RIVER_SAMPLE_TIMEOUT", "300")
    d("RIVER_SAMPLE_BATCH", "8")
    d("CKPT_PREFIX", "r1z2_")
    d("RL_COT", "1")
    d("COT_MAX_TOKENS", "1024")
    d("RIVER_KEEP_UNCLOSED_THINK", "1")
    # --- the v2 reward (design doc section 1) ---
    d("RL_REGRET_REWARD", "1")
    d("COT_REASON_BONUS", "0")        # removed; presence enforced via format
    d("RL_OUTCOME_REWARD", "0")       # no outcome blend in position batches
    d("RL_ENTROPY_COEF", "0.01")
    d("RL_EXPLORE_TEMPERATURE", "1.0")
    d("RL_TEMPERATURE", "0.8")
    d("RL_LR", "2e-5")
    d("RL_ONPOLICY", "1")
    d("RL_PREFIX_MIN_PLIES", "0")
    d("RL_PREFIX_MAX_PLIES", "40")
    d("RL_POSITIONS_PER_GAME", "4")
    d("RL_BATCH_SIZE", "16")
    d("RL_GROUP_SIZE", "8")
    d("RL_REHEARSAL_WEIGHT", "0")
    d("RL_BOUNDARY_GATE", "0")
    d("LORA_RANK", "32")
    # Scoring pool sized for the CURRENT core count (the v1 baseline was
    # measured while the box was silently pinned to 2 cores).
    d("RL_SCORE_WORKERS", str(max(4, (os.cpu_count() or 4) - 1)))
    # Trajectory-lane continuation window (v1's adaptive end point).
    d("RL_OUTCOME_ROLLOUT_PLIES", "24")


_setdefaults()

from chess_trainer.config import Config, CONFIG  # noqa: E402
from chess_trainer import checkpoints, chess_core, frozen_eval, regret_corpus, rl_env  # noqa: E402
from chess_trainer import completion_benchmark as cb  # noqa: E402
from chess_trainer import river_io  # noqa: E402
from chess_trainer import stockfish_engine as sf  # noqa: E402
from chess_trainer.pointer_file import append_marked_text_once  # noqa: E402
from chess_trainer.run_status import RunStatus, env_int  # noqa: E402
from chess_trainer.rl_train import regret_group_advantages  # noqa: E402
from chess_trainer.r1zero_campaign import (  # noqa: E402  (env already set by us)
    TokenMeter, _make_batch_sampler, _make_move_sampler, _median, _per_token_surprisal,
)

RUN_ID = os.environ.get("RUN_ID", "r1zero_v2")
CHUNK_STEPS = env_int("R1Z2_CHUNK_STEPS", 8)
MAX_CHUNKS = env_int("R1Z2_MAX_CHUNKS", 4)
WIDE_GAMES = env_int("R1Z2_WIDE_GAMES", 50)
BENCH_MAX_PLIES = env_int("R1Z2_BENCH_MAX_PLIES", 60)
TOKEN_BUDGET = env_int("R1Z2_TOKEN_BUDGET", 40_000_000)
SESSION_TOKEN_BUDGET = env_int("R1Z2_SESSION_TOKEN_BUDGET", 2_000_000)
SUB_BATCHES = env_int("R1Z2_SUB_BATCHES", 4)
ONPOLICY_REPLACE = 0.15   # design doc: 15% of corpus-lane positions
PRIOR_BEST_ID = os.environ.get("R1Z2_PRIOR_BEST_ID", "r1z_rl-f2ccf372")
PRIOR_BEST_STEPS = env_int("R1Z2_PRIOR_BEST_STEPS", 16)
# v1 attempt-3 measured burn: ~7.4M tokens over 16 steps x 16 groups
# => ~29k completion tokens per accepted group (the shakedown cost gate).
PRIOR_COST_PER_GROUP = env_int("R1Z2_PRIOR_COST_PER_GROUP", 29_000)

_ART = os.path.normpath(os.path.join(os.path.dirname(__file__), "..", "artifacts"))
ARM_FILE = os.path.join(_ART, ".arm-r1zero-v2")
RUNS_DIR = os.path.join(_ART, "runs")
STATE_FILE = os.path.join(RUNS_DIR, "r1zero_v2.state.json")
TRANSCRIPT_DIR = os.path.join(RUNS_DIR, "r1zero_v2_transcripts")
SHAKEDOWN_REPORT = os.path.join(RUNS_DIR, "r1zero_v2_shakedown_report.json")
NOTES_PATH = os.environ.get(
    "R1Z2_NOTES",
    os.path.normpath(os.path.join(os.path.dirname(__file__), "..", "R1ZERO_V2_CAMPAIGN.md")),
)

# Lane schedule over an 8-step cycle (design doc section 3).
LANES = ["corpus", "corpus", "corpus", "corpus", "corpus", "tactics", "onpolicy", "trajectory"]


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


def _append_notes_once(record_key: str, text: str) -> None:
    append_marked_text_once(NOTES_PATH, record_key, text)


# --------------------------------------------------------------------------- #
# Corpus lanes: positions + free Q-label scoring
# --------------------------------------------------------------------------- #
class CorpusLoader:
    """Deterministic, stratum-aware walk over the built corpus."""

    def __init__(self, path: str | None = None):
        rows = regret_corpus.load(path or regret_corpus.DEFAULT_PATH)
        self.by_stratum: dict[str, list[dict]] = {}
        for r in rows:
            self.by_stratum.setdefault(r["stratum"], []).append(r)
        self.cursors: dict[str, int] = {s: 0 for s in self.by_stratum}

    def take(self, stratum_weights: dict[str, float], n: int) -> list[dict]:
        out: list[dict] = []
        strata = [s for s in stratum_weights if self.by_stratum.get(s)]
        if not strata:
            raise RuntimeError(f"corpus has no rows for strata {list(stratum_weights)}")
        want = {s: max(0, round(n * w)) for s, w in stratum_weights.items()}
        for s in strata:
            rows = self.by_stratum[s]
            for _ in range(min(want.get(s, 0), n - len(out))):
                out.append(rows[self.cursors[s] % len(rows)])
                self.cursors[s] += 1
        i = 0
        while len(out) < n:  # top up round-robin if rounding fell short
            s = strata[i % len(strata)]
            out.append(self.by_stratum[s][self.cursors[s] % len(self.by_stratum[s])])
            self.cursors[s] += 1
            i += 1
        return out


LANE_STRATA = {
    "corpus": {"midgame": 0.6, "endgame": 0.2, "defensive": 0.2},
    "tactics": {"tactics": 1.0},
}


def _positions_from_rows(rows: list[dict], config: Config):
    import chess

    positions, qmaps = [], []
    for r in rows:
        board = chess.Board(r["fen"])
        positions.append(rl_env.RLPosition(board=board, prompt=chess_core.render_prompt(board, config.rl_cot)))
        qmaps.append(r["q"])
    return positions, qmaps


def _score_with_qmap(board, text: str, qmap: dict[str, float], config: Config):
    """Grade one candidate by Q-label lookup, reusing compute_reward's exact
    math (the evaluate seam supplies the looked-up value). Returns None when
    the candidate's legal move has no label (fall back to Stockfish)."""
    parsed = rl_env._parse_rl_move(text, board, config)
    if parsed.legal and parsed.move is not None:
        uci = parsed.move.uci()
        if uci not in qmap:
            return None
        cp_after = regret_corpus.cp_from_winprob(qmap[uci])
        baseline = max(regret_corpus.cp_from_winprob(q) for q in qmap.values())
        return rl_env.compute_reward(
            None, board, text, config,
            baseline_cp=baseline, evaluate=lambda b, cp=cp_after: -cp,
        )
    # Illegal/unparsable: compute_reward never touches the engine.
    return rl_env.compute_reward(None, board, text, config, baseline_cp=0,
                                 evaluate=lambda b: 0)


def _score_groups(pool, graded, qmaps, config: Config):
    """Score (board, texts) groups: Q-lookup where labeled, pooled Stockfish
    for the rest (exact two-pass path, unchanged)."""
    out: list[list | None] = [None] * len(graded)
    fallback_idx: list[int] = []
    for i, ((board, texts), qmap) in enumerate(zip(graded, qmaps)):
        if qmap is None:
            fallback_idx.append(i)
            continue
        rewards = []
        ok = True
        for t in texts:
            mr = _score_with_qmap(board, t, qmap, config)
            if mr is None:
                ok = False
                break
            rewards.append(mr)
        if ok:
            out[i] = rewards
        else:
            fallback_idx.append(i)
    if fallback_idx:
        scored = rl_env.score_batch(pool, [graded[i] for i in fallback_idx], config)
        for i, s in zip(fallback_idx, scored):
            out[i] = s
    return out


# --------------------------------------------------------------------------- #
# Advantage diagnostics (variance decomposition for the shakedown gates)
# --------------------------------------------------------------------------- #
def _decompose(rewards, legal_flags, surprisals, advantages, config: Config) -> dict:
    """Split a group's final advantages into legality / quality / entropy
    component variances (shares of the summed component variance)."""
    n = len(rewards)
    legal_idx = [i for i in range(n) if legal_flags[i]]
    q_comp = [0.0] * n
    if len(legal_idx) > 1:
        lr = [rewards[i] for i in legal_idx]
        m, s = statistics.fmean(lr), statistics.pstdev(lr)
        if s >= config.rl_legal_spread_floor:
            for i in legal_idx:
                q_comp[i] = max(-config.rl_adv_clip, min(config.rl_adv_clip, (rewards[i] - m) / (s + 1e-6)))
    e_comp = [0.0] * n
    if config.rl_entropy_coef > 0 and len(legal_idx) > 1:
        ls = [surprisals[i] for i in legal_idx]
        m, s = statistics.fmean(ls), statistics.pstdev(ls)
        if s > 0:
            cap = config.rl_adv_entropy_cap
            for i in legal_idx:
                e_comp[i] = max(-cap, min(cap, config.rl_entropy_coef * (surprisals[i] - m) / (s + 1e-6)))
    l_comp = [a - q - e for a, q, e in zip(advantages, q_comp, e_comp)]

    def var(xs):
        return statistics.pvariance(xs) if len(xs) > 1 else 0.0

    # Among-legal allocation metrics (the amended gate 1, design §8a): quality
    # spread must survive normalization within the legal subset.
    legal_adv = [advantages[i] for i in legal_idx]
    return {
        "legality": var(l_comp), "quality": var(q_comp), "entropy": var(e_comp),
        "legal_adv_std": statistics.pstdev(legal_adv) if len(legal_adv) > 1 else 0.0,
        "quality_legal": var([q_comp[i] for i in legal_idx]),
        "entropy_legal": var([e_comp[i] for i in legal_idx]),
    }


# --------------------------------------------------------------------------- #
# One v2 GRPO step (pipelined sub-batches, per-phase telemetry)
# --------------------------------------------------------------------------- #
def _rl_step(
    model,
    tokenizer,
    config: Config,
    engine,
    pool,
    meter: TokenMeter,
    corpus: CorpusLoader,
    harvest_cache: list,
    gstep: int,
    rs: RunStatus,
    *,
    train: bool = True,
    collect_groups: list | None = None,
    sampling_accounting=None,
) -> dict:
    lane = LANES[gstep % len(LANES)]
    explore_t = config.rl_explore_temperature or config.rl_temperature
    group_params = river_io.make_sampling_params(config, temperature=explore_t)
    t_phase = {"save": 0.0, "harvest": 0.0, "sample": 0.0, "score": 0.0, "train": 0.0}
    t0 = time.time()

    rs.update(step=gstep, phase=f"{lane}:save-sampler", force=True)
    if train:
        ck = river_io.save_inference_checkpoint(model, f"r1z2-sampler-s{gstep}")
        sc = river_io.RiverSamplingClient(
            checkpoint=ck, sampling_accounting=sampling_accounting
        )
    else:  # shakedown: measure on fixed weights, save nothing
        sc = river_io.RiverSamplingClient(
            checkpoint=getattr(model, "_ckpt", None),
            sampling_accounting=sampling_accounting,
        )
    t_phase["save"] = time.time() - t0

    group_sampler = _make_batch_sampler(sc, tokenizer, group_params, meter)
    greedy_sampler = _make_move_sampler(sc, tokenizer, config, meter, 0.0)
    harvest_sampler = _make_move_sampler(sc, tokenizer, config, meter, config.rl_temperature)

    # ---- assemble the lane's positions -------------------------------------
    t1 = time.time()
    qmaps: list
    if lane in ("corpus", "tactics"):
        rows = corpus.take(LANE_STRATA[lane], config.rl_batch_size)
        batch, qmaps = _positions_from_rows(rows, config)
        # 15% on-policy replacement once a harvest cache exists (design 3).
        n_rep = int(len(batch) * ONPOLICY_REPLACE)
        if harvest_cache and n_rep:
            for j in range(min(n_rep, len(harvest_cache))):
                batch[j] = harvest_cache[(gstep * n_rep + j) % len(harvest_cache)]
                qmaps[j] = None
    else:  # onpolicy / trajectory: positions from the model's own games
        rs.update(step=gstep, phase=f"{lane}:harvest", force=True)
        batch = rl_env.generate_onpolicy_positions(
            sc, tokenizer, engine, config, config.rl_batch_size,
            seed=gstep, move_sampler=harvest_sampler,
        )
        qmaps = [None] * len(batch)
        # refresh the shared cache for the corpus lanes (design doc: refreshed
        # every cycle from the model's own recent games)
        harvest_cache[:] = batch
    if not batch:
        raise RuntimeError(f"lane {lane}: no positions")
    t_phase["harvest"] = time.time() - t1

    # ---- pipelined sample -> score over sub-batches -------------------------
    n_sub = max(1, min(SUB_BATCHES, len(batch)))
    size = math.ceil(len(batch) / n_sub)
    subs = [list(range(i, min(i + size, len(batch)))) for i in range(0, len(batch), size)]
    group_samples: list = [None] * len(batch)
    scored: list = [None] * len(batch)
    outcome_diag: list[dict] = []
    trajectory = lane == "trajectory"
    if trajectory:
        import dataclasses
        traj_cfg = dataclasses.replace(config, rl_outcome_weight=1.0)

    def _sample(idxs):
        t = time.time()
        g = group_sampler([batch[i].prompt for i in idxs], config.rl_group_size)
        return g, time.time() - t

    def _score(idxs, samples):
        graded = [(batch[i].board, [s.text for s in samples[k]]) for k, i in enumerate(idxs)]
        if trajectory:
            return rl_env.score_batch_outcome(pool, graded, traj_cfg, engine,
                                              greedy_sampler, diagnostics=outcome_diag)
        return _score_groups(pool, graded, [qmaps[i] for i in idxs], config)

    rs.update(step=gstep, phase=f"{lane}:rollout", force=True)
    with ThreadPoolExecutor(max_workers=1) as ex:
        fut = ex.submit(_sample, subs[0])
        for k, idxs in enumerate(subs):
            samples, dt = fut.result()
            t_phase["sample"] += dt
            if k + 1 < len(subs):
                fut = ex.submit(_sample, subs[k + 1])  # overlap with scoring below
            ts = time.time()
            sub_scored = _score(idxs, samples)
            t_phase["score"] += time.time() - ts
            for j, i in enumerate(idxs):
                group_samples[i] = samples[j]
                scored[i] = sub_scored[j]

    # ---- advantages + datums -------------------------------------------------
    datums: list[dict] = []
    all_rewards: list[float] = []
    legal_all: list[bool] = []
    reason_chars: list[int] = []
    skip_counts = {"all_illegal": 0, "flat_legal": 0}
    kinds = {"quality": 0, "legality_only": 0}
    decomp_acc = {"legality": 0.0, "quality": 0.0, "entropy": 0.0}
    illegal_outranks = 0
    for pos, samples, group_rewards in zip(batch, group_samples, scored):
        rewards = [mr.reward for mr in group_rewards]
        legal = [mr.legal for mr in group_rewards]
        all_rewards.extend(rewards)
        legal_all.extend(legal)
        for s in samples:
            reason_chars.append(len(rl_env._reasoning_span(s.text)))
        surprisals = [_per_token_surprisal(s) for s in samples]
        adv, kind = regret_group_advantages(rewards, legal, surprisals, config)
        if adv is None:
            skip_counts[kind] = skip_counts.get(kind, 0) + 1
            continue
        kinds[kind] = kinds.get(kind, 0) + 1
        if any(l for l in legal) and not all(legal):
            worst_legal = min(a for a, l in zip(adv, legal) if l)
            illegal_outranks += sum(1 for a, l in zip(adv, legal) if not l and a >= worst_legal)
        d = _decompose(rewards, legal, surprisals, adv, config)
        for kk in decomp_acc:
            decomp_acc[kk] += d[kk]
        if collect_groups is not None:
            collect_groups.append({"lane": lane, "rewards": rewards, "legal": legal,
                                   "advantages": adv, "kind": kind, "decomp": d,
                                   "fen": pos.board.fen()})
        prompt_ids = river_io.encode(tokenizer, pos.prompt)
        for s, a in zip(samples, adv):
            lp = river_io.require_action_logprobs(s)
            datums.append(river_io.build_rl_datum(prompt_ids, s.token_ids, lp, a))

    _save_transcripts(gstep, lane, batch, group_samples, scored)

    loss = float("nan")
    if datums and train:
        rs.update(step=gstep, phase=f"{lane}:train", force=True)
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
        t_phase["train"] = time.time() - tt

    groups_total = len(batch)
    accepted = kinds["quality"] + kinds["legality_only"]
    wall = time.time() - t0
    n_cand = len(all_rewards) or 1
    total_var = sum(decomp_acc.values()) or 1.0
    stats = {
        "lane": lane,
        "mean_reward": statistics.fmean(all_rewards) if all_rewards else float("nan"),
        "legal_rate": sum(legal_all) / len(legal_all) if legal_all else float("nan"),
        "groups": groups_total,
        "groups_accepted": accepted,
        "skip_rate": 1.0 - accepted / groups_total if groups_total else float("nan"),
        "legality_only_rate": kinds["legality_only"] / max(1, accepted),
        "var_share_legality": decomp_acc["legality"] / total_var,
        "var_share_quality": decomp_acc["quality"] / total_var,
        "var_share_entropy": decomp_acc["entropy"] / total_var,
        "illegal_outranks_legal": illegal_outranks,
        "datums": len(datums),
        "loss_per_token": loss,
        "avg_reason_chars": statistics.fmean(reason_chars) if reason_chars else 0.0,
        "completion_tokens_total": meter.completion,
        "phase_save_s": round(t_phase["save"], 1),
        "phase_harvest_s": round(t_phase["harvest"], 1),
        "phase_sample_s": round(t_phase["sample"], 1),
        "phase_score_s": round(t_phase["score"], 1),
        "phase_train_s": round(t_phase["train"], 1),
        "step_wall_s": round(wall, 1),
        "examples_per_h": round(n_cand / wall * 3600.0, 1),
    }
    step_tok = meter.completion - getattr(_rl_step, "_last_tokens", 0)
    _rl_step._last_tokens = meter.completion
    stats["tokens_per_h"] = round(step_tok / wall * 3600.0, 1)
    if trajectory and outcome_diag:
        n_out = len(outcome_diag)
        stats["outcome_survive_frac"] = sum(1 for d in outcome_diag if d["survived"]) / n_out
        stats["outcome_terminal_frac"] = sum(1 for d in outcome_diag if d["terminal"]) / n_out
    print(
        f"step {gstep:03d} [{lane}] | reward={stats['mean_reward']:+.3f} | "
        f"legal={stats['legal_rate']:.0%} | acc={accepted}/{groups_total} "
        f"(skip {stats['skip_rate']:.0%}, leg-only {stats['legality_only_rate']:.0%}) | "
        f"var L/Q/E={stats['var_share_legality']:.0%}/{stats['var_share_quality']:.0%}/"
        f"{stats['var_share_entropy']:.0%} | datums={len(datums)} | "
        f"reason={stats['avg_reason_chars']:.0f}ch | "
        f"wall={wall:.0f}s (sample {t_phase['sample']:.0f} / score {t_phase['score']:.0f} "
        f"/ train {t_phase['train']:.0f}) | tok={meter.completion:,}"
    )
    rs.update(step=gstep + 1, phase=f"{lane}:done", metrics=stats, force=True)
    return stats


_rl_step._last_tokens = 0


def _save_transcripts(gstep: int, lane: str, batch, group_samples, scored) -> None:
    os.makedirs(TRANSCRIPT_DIR, exist_ok=True)
    path = os.path.join(TRANSCRIPT_DIR, f"step{gstep:03d}_{lane}.txt")
    with open(path, "a") as f:
        for pos, samples, rewards in list(zip(batch, group_samples, scored))[:2]:
            f.write(f"\n===== step {gstep} [{lane}] | FEN {pos.board.fen()} =====\n")
            for s, mr in zip(samples[:3], rewards[:3]):
                f.write(f"--- reward={mr.reward:+.3f} legal={mr.legal} move={mr.move_uci}\n")
                f.write(s.text.strip()[:2000] + "\n")


_HDR_RE = __import__("re").compile(r"^===== .*?FEN (.+?) =====$", __import__("re").M)


def _audit_groundedness(limit: int = 30) -> float:
    """Scripted audit: verify piece-on-square claims in saved transcripts.

    Transcript layout (``_save_transcripts``): a ``===== ... FEN <fen> =====``
    header line, then ``---``-prefixed candidate blocks until the next header.
    Returns the mean per-candidate verified-claim fraction over up to
    ``limit`` candidates that made at least one claim, or ``nan`` if none.
    """
    import chess as _c

    audits: list[float] = []
    if not os.path.isdir(TRANSCRIPT_DIR):
        return float("nan")
    for name in sorted(os.listdir(TRANSCRIPT_DIR)):
        text = open(os.path.join(TRANSCRIPT_DIR, name)).read()
        headers = list(_HDR_RE.finditer(text))
        for h, hdr in enumerate(headers):
            try:
                b = _c.Board(hdr.group(1).strip())
            except ValueError:
                continue
            end = headers[h + 1].start() if h + 1 < len(headers) else len(text)
            for part in text[hdr.end():end].split("\n--- ")[1:] or \
                    text[hdr.end():end].split("---")[1:]:
                ok, tot = frozen_eval.groundedness(part, b)
                if tot:
                    audits.append(ok / tot)
                if len(audits) >= limit:
                    return statistics.fmean(audits)
    return statistics.fmean(audits) if audits else float("nan")


# --------------------------------------------------------------------------- #
# Frozen pack evaluation of a checkpoint (metered sample_fn)
# --------------------------------------------------------------------------- #
def _eval_pack_for(ckpt: str | None, tokenizer, config: Config, meter: TokenMeter,
                   pack: list[dict], sampling_accounting=None) -> dict:
    sc = river_io.RiverSamplingClient(
        checkpoint=ckpt, sampling_accounting=sampling_accounting
    )

    def sample_fn(prompts, n, temperature):
        params = river_io.make_sampling_params(config, temperature=temperature)
        batched = _make_batch_sampler(sc, tokenizer, params, meter)
        return [[s.text for s in g] for g in batched(prompts, n)]

    return frozen_eval.evaluate_pack(sample_fn, pack, config)


# --------------------------------------------------------------------------- #
# 50+50 wide bench (greedy + shipped vote policy)
# --------------------------------------------------------------------------- #
def _wide_bench(ckpt: str | None, tokenizer, config: Config, rs: RunStatus,
                games: int, label: str, bench_step: int,
                sampling_accounting=None) -> dict:
    from chess_trainer.evaluate import sampled_batch_policy

    sc = river_io.RiverSamplingClient(
        checkpoint=ckpt, sampling_accounting=sampling_accounting
    )
    print(f"\nWide bench ({label}): {games}+{games} vs SF0, max_plies={BENCH_MAX_PLIES}, "
          f"ckpt={ckpt or 'BASE'}")
    cache_path = os.path.join(RUNS_DIR, f"r1z2_bench_{label}.greedy.json")
    sampled_cache_path = os.path.join(RUNS_DIR, f"r1z2_bench_{label}.sampled.json")

    def _load_cache(path: str) -> dict | None:
        if not os.path.exists(path):
            return None
        try:
            cached = json.load(open(path))
            if str(cached.get("ckpt", "")) != (ckpt or "BASE"):
                return None
            return cached
        except Exception:
            return None

    def _save_cache(path: str, metrics: dict, mfp: float) -> None:
        tmp = path + ".tmp"
        with open(tmp, "w") as f:
            json.dump({"ckpt": ckpt or "BASE", "metrics": metrics, "mfp": mfp}, f)
        os.replace(tmp, path)

    def _heartbeat(policy: str):
        phase = f"widebench:{label}:{policy}"

        def report(done: int, total: int) -> None:
            rs.update(
                phase=phase,
                bench_progress={"policy": policy, "games_done": done, "games": total},
            )

        return report

    cached = _load_cache(cache_path)
    sampled_cached = _load_cache(sampled_cache_path)
    with sf.open_engine() as engine:
        if cached:
            print(f"  greedy half restored from cache")
            greedy_metrics, greedy_mfp = cached["metrics"], cached["mfp"]
        else:
            rs.update(phase=f"widebench:{label}:greedy", force=True)
            greedy = cb.run_completion_benchmark(
                sc, tokenizer, engine, config, games, skill_level=0,
                max_plies=BENCH_MAX_PLIES,
                progress_callback=_heartbeat("greedy"),
                game_cache=f"{cache_path}.games.jsonl", ckpt=ckpt,
                owner_run=RUN_ID,
            )
            cb.print_report(greedy, 0, policy_label=f"{label} greedy")
            greedy_metrics = greedy.as_metrics()
            greedy_mfp = _median(greedy.forfeit_plies)
            _save_cache(cache_path, greedy_metrics, greedy_mfp)
        if sampled_cached:
            print(f"  sampled half restored from cache")
            sampled_metrics, sampled_mfp = (
                sampled_cached["metrics"],
                sampled_cached["mfp"],
            )
        else:
            rs.update(phase=f"widebench:{label}:sampled", force=True)
            sampled = cb.run_completion_benchmark(
                sc, tokenizer, engine, config, games, skill_level=0,
                max_plies=BENCH_MAX_PLIES,
                batch_policy=sampled_batch_policy(sc, tokenizer, config),
                progress_callback=_heartbeat("sampled"),
                game_cache=f"{sampled_cache_path}.games.jsonl", ckpt=ckpt,
                owner_run=RUN_ID,
            )
            n, t = config.eval_sampled_samples, config.eval_sampled_temperature
            cb.print_report(sampled, 0, policy_label=f"{label} sampled best-of-{n} @ T={t}")
            sampled_metrics = sampled.as_metrics()
            sampled_mfp = _median(sampled.forfeit_plies)
            _save_cache(sampled_cache_path, sampled_metrics, sampled_mfp)
    record_key = f"r1zero_v2_wide_bench:{label}:{ckpt or 'BASE'}"
    rs.record_bench_once(
        bench_step,
        record_key=record_key,
        greedy=greedy_metrics,
        sampled=sampled_metrics,
        sampler_path=ckpt or "(untrained base)",
        source="r1zero_v2_wide_bench",
    )
    for path in (cache_path, sampled_cache_path):
        try:
            os.remove(path)
        except OSError:
            pass
    return {"greedy": greedy_metrics, "sampled": sampled_metrics,
            "greedy_mfp": greedy_mfp, "sampled_mfp": sampled_mfp}


def _resolve_prior_best() -> str | None:
    entry = checkpoints.get_checkpoint(PRIOR_BEST_ID)
    if entry:
        return entry.get("sampler_path") or entry.get("path")
    return None


# --------------------------------------------------------------------------- #
# Shakedown (pre-registered gates; no training spend)
# --------------------------------------------------------------------------- #
def run_shakedown(config: Config) -> None:
    target_groups = env_int("R1Z2_SHAKE_GROUPS", 320)
    print(f"=== R1-Zero v2 SHAKEDOWN ({target_groups}+ real groups, no optimizer steps) ===")
    print(config.summary())
    regret_corpus.build()
    rs = RunStatus(RUN_ID + "_shakedown", kind="rl",
                   total_steps=math.ceil(target_groups / config.rl_batch_size), phase="init")
    meter = TokenMeter({})
    corpus = CorpusLoader()
    harvest_cache: list = []
    groups: list = []
    stats_per_step: list[dict] = []
    t0 = time.time()
    try:
        tokenizer = river_io.get_tokenizer()

        class _Base:  # untrained base: no training client needed
            _ckpt = None
        gstep = 0
        with sf.open_engine() as engine, sf.EnginePool(size=config.rl_score_workers) as pool:
            while len(groups) < target_groups:
                # walk the real lane schedule so the mixture is measured too
                stats = _rl_step(_Base(), tokenizer, config, engine, pool, meter,
                                 corpus, harvest_cache, gstep, rs,
                                 train=False, collect_groups=groups)
                stats_per_step.append(stats)
                gstep += 1
        wall = time.time() - t0

        accepted = [g for g in groups]
        var_tot = {"legality": 0.0, "quality": 0.0, "entropy": 0.0}
        for g in accepted:
            for k in var_tot:
                var_tot[k] += g["decomp"][k]
        total_var = sum(var_tot.values()) or 1.0
        shares = {k: v / total_var for k, v in var_tot.items()}
        n_groups_seen = sum(s["groups"] for s in stats_per_step)
        skip_rate = 1.0 - len(accepted) / max(1, n_groups_seen)
        leg_only = sum(1 for g in accepted if g["kind"] == "legality_only") / max(1, len(accepted))
        illegal_outranks = sum(s["illegal_outranks_legal"] for s in stats_per_step)
        cost_per_group = meter.completion / max(1, len(accepted))
        reason_avg = statistics.fmean(s["avg_reason_chars"] for s in stats_per_step)

        # scripted groundedness audit over >=30 transcript candidates
        grounded = _audit_groundedness(limit=30)

        # Amended gate 1 (design §8a): allocation measured among LEGAL
        # candidates -- quality spread must survive normalization there.
        mixed = [g for g in accepted if g["decomp"]["legal_adv_std"] > 0]
        legal_adv_std = statistics.fmean(g["decomp"]["legal_adv_std"] for g in mixed) if mixed else 0.0
        q_leg = sum(g["decomp"]["quality_legal"] for g in accepted)
        e_leg = sum(g["decomp"]["entropy_legal"] for g in accepted)

        gates = {
            # §8a amendment 1: allocation floor + quality dominance among legals
            "legal_allocation_floor": legal_adv_std >= 0.6,
            "quality_dominates_among_legal": q_leg > e_leg,
            # §8a amendment 2: upper bound only (pre-filter pays the lower bound)
            "skip_rate_healthy": skip_rate <= 0.60,
            # §8a amendment 3
            "legality_only_ok": leg_only < 0.30,
            "illegal_outranks_zero": illegal_outranks == 0,
            # §8a amendment 4: non-vacuous + 60% sanity floor; measured value
            # becomes the campaign groundedness baseline (drift gated per chunk)
            "grounded": grounded == grounded and grounded >= 0.6,
            "reason_alive": reason_avg >= 40,
            "cost_beats_prior": cost_per_group < PRIOR_COST_PER_GROUP,
        }
        report = {
            "groups_seen": n_groups_seen, "groups_accepted": len(accepted),
            "variance_shares_global_ungated": shares,
            "legal_adv_std_mean": legal_adv_std,
            "quality_var_among_legal": q_leg, "entropy_var_among_legal": e_leg,
            "skip_rate": skip_rate,
            "legality_only_rate": leg_only, "illegal_outranks_legal": illegal_outranks,
            "grounded_claim_rate": grounded, "avg_reason_chars": reason_avg,
            "completion_tokens": meter.completion, "prompt_tokens": meter.prompt,
            "requests": meter.requests, "wall_s": round(wall, 1),
            "cost_per_accepted_group_tokens": round(cost_per_group),
            "prior_cost_per_group_tokens": PRIOR_COST_PER_GROUP,
            "per_step": stats_per_step, "gates": gates,
            "all_gates_pass": all(gates.values()),
            # raw per-group data so gate metrics can be recomputed offline
            "groups": [{k: g[k] for k in ("lane", "rewards", "legal", "advantages",
                                          "kind", "decomp")} for g in accepted],
        }
        os.makedirs(RUNS_DIR, exist_ok=True)
        json.dump(report, open(SHAKEDOWN_REPORT, "w"), indent=2)
        print("\n--- SHAKEDOWN REPORT ---")
        for k, v in report.items():
            if k != "per_step":
                print(f"  {k}: {v}")
        print(f"report -> {SHAKEDOWN_REPORT}")
        rs.finish(note=f"shakedown {'PASS' if report['all_gates_pass'] else 'FAIL'}: "
                       f"legalAdvStd={legal_adv_std:.2f} skip={skip_rate:.0%} "
                       f"grounded={grounded:.0%} cost={cost_per_group:.0f}tok/group")
        if not report["all_gates_pass"]:
            print("SHAKEDOWN GATES FAILED -- fix or kill; never launch chunks on a failed shakedown.")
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
    if not os.path.exists(ARM_FILE):
        print(f"Disarmed launcher: touch {ARM_FILE} and restart this workflow.")
        sys.exit(0)
    os.remove(ARM_FILE)
    print(f"Arm file consumed: {ARM_FILE}")

    state = _load_state()
    if os.path.exists(SHAKEDOWN_REPORT):
        rep = json.load(open(SHAKEDOWN_REPORT))
        if not rep.get("all_gates_pass"):
            print("Refusing to launch: last shakedown failed its gates.")
            sys.exit(1)
    else:
        print("Refusing to launch: no shakedown report found. Run R1Z2_SHAKEDOWN=1 first.")
        sys.exit(1)

    meter = TokenMeter(state.get("tokens", {}))
    total_steps = MAX_CHUNKS * CHUNK_STEPS
    rs = RunStatus(RUN_ID, kind="rl", total_steps=total_steps, phase="init")
    print(config.summary())
    print(f"R1-Zero v2: base={river_io.get_base_model()} chunks<={MAX_CHUNKS} x {CHUNK_STEPS} "
          f"steps, token budget {TOKEN_BUDGET:,} (spent {meter.completion:,})")

    try:
        review_approved = os.environ.get("R1Z2_REVIEW_APPROVED", "") not in ("", "0")
        if state.get("review_required") and not review_approved:
            summary = (
                f"stopped: mandatory continuation review required; "
                f"best={state.get('best_ckpt_id', 'none improved')}; "
                f"tokens={meter.completion:,}"
            )
            print(summary)
            rs.finish(note=summary)
            return
        if review_approved:
            state.pop("review_required", None)
            state.pop("continuation_session_start_tokens", None)

        session_start_tokens = int(
            state.get("continuation_session_start_tokens", meter.completion)
        )
        state["continuation_session_start_tokens"] = session_start_tokens

        def _record_usage(prompt_tokens: int, completion_tokens: int, requests: int) -> None:
            meter.add(prompt_tokens, completion_tokens, requests)
            state["tokens"] = meter.as_dict()
            _save_state(state)

        session_spent = meter.completion - session_start_tokens
        sampling_accounting = river_io.SamplingAccounting(
            SESSION_TOKEN_BUDGET,
            _record_usage,
            spent=session_spent,
        )
        _save_state(state)

        regret_corpus.build()
        pack_path = frozen_eval.build_pack()
        pack = frozen_eval.load_pack(pack_path)
        tokenizer = river_io.get_tokenizer()
        resume_ckpt = state.get("train_ckpt")
        if resume_ckpt:
            print(f"Resuming training from {resume_ckpt}")
            model = river_io.make_training_client_from_checkpoint(resume_ckpt)
        else:
            model = river_io.make_training_client(config)

        if not os.path.exists(NOTES_PATH):
            _append_notes(
                "# R1-Zero v2 campaign: regret-based reward (design-reviewed)\n\n"
                f"Base `{river_io.get_base_model()}`, reward = clipped/flat-zone regret "
                "(no outcome blend in position lanes), two-stage variance allocation, "
                "lane schedule 5xcorpus/1xtactics/1xonpolicy/1xtrajectory per 8 steps, "
                f"ordered checkpoint gate. Budget: {MAX_CHUNKS}x{CHUNK_STEPS} steps, "
                f"{TOKEN_BUDGET:,} completion tokens.\n\n"
                "| chunk | steps | pack greedy legal | mean regret | blunder | bench greedy "
                "| bench sampled | verdict |\n|---|---|---|---|---|---|---|---|\n"
            )

        # Reference evals: untouched base + prior campaign best, once.
        if "base_pack" not in state:
            rs.update(phase="evalpack:base", force=True)
            state["base_pack"] = _eval_pack_for(
                None, tokenizer, config, meter, pack, sampling_accounting
            )
            _save_state(state)
        if "base_bench" not in state:
            state["base_bench"] = _wide_bench(
                None, tokenizer, config, rs, WIDE_GAMES, "base", 0,
                sampling_accounting,
            )
            state["tokens"] = meter.as_dict()
            _save_state(state)
        prior_ckpt = _resolve_prior_best()
        if prior_ckpt and "prior_pack" not in state:
            rs.update(phase="evalpack:prior", force=True)
            state["prior_pack"] = _eval_pack_for(
                prior_ckpt, tokenizer, config, meter, pack, sampling_accounting
            )
            _save_state(state)
        if prior_ckpt and "prior_bench" not in state:
            state["prior_bench"] = _wide_bench(prior_ckpt, tokenizer, config, rs,
                                               WIDE_GAMES, "prior", 0,
                                               sampling_accounting)
            state["tokens"] = meter.as_dict()
            _save_state(state)

        corpus = CorpusLoader()
        harvest_cache: list = []
        chunks_done: list[dict] = state.get("chunks", [])
        chunk_idx = len(chunks_done)
        session_start_chunk = chunk_idx
        stop_reason = None
        while chunk_idx < MAX_CHUNKS:
            if meter.completion >= TOKEN_BUDGET:
                stop_reason = f"token budget reached ({meter.completion:,})"
                break
            print(f"\n===== chunk {chunk_idx + 1}/{MAX_CHUNKS} =====")
            pending = frozen_eval.pending_chunk_for(state, chunk_idx + 1)
            if pending:
                steps_total = int(pending["steps_total"])
                ick = str(pending["ckpt"])
                print(
                    f"Resuming evaluation-only for chunk {chunk_idx + 1} "
                    f"from {ick}"
                )
            else:
                first_step = max(
                    0,
                    int(state.get("steps_done", 0)) - chunk_idx * CHUNK_STEPS,
                )
                reason_low = 0
                with sf.open_engine() as engine, sf.EnginePool(size=config.rl_score_workers) as pool:
                    for step in range(first_step, CHUNK_STEPS):
                        gstep = chunk_idx * CHUNK_STEPS + step
                        stats = _rl_step(model, tokenizer, config, engine, pool, meter,
                                         corpus, harvest_cache, gstep, rs,
                                         sampling_accounting=sampling_accounting)
                        # Pre-registered collapse guard (design doc section 1).
                        reason_low = reason_low + 1 if stats["avg_reason_chars"] < 40 else 0
                        if reason_low >= 2:
                            raise RuntimeError(
                                "KILL: reason_chars collapsed for 2 consecutive steps -- "
                                "reinstate the gated reason bonus per the pre-registered plan")
                        tck = river_io.save_training_checkpoint(model, f"r1z2-train-s{gstep}")
                        checkpoints.save_pointer(checkpoints.RL, tck)
                        state.update(train_ckpt=tck, tokens=meter.as_dict(), steps_done=gstep + 1)
                        _save_state(state)

                steps_total = (chunk_idx + 1) * CHUNK_STEPS
                ick = river_io.save_inference_checkpoint(model, f"r1z2-chunk{chunk_idx + 1}")
                checkpoints.save_pointer(checkpoints.RL_SAMPLER, ick)
                pending = {
                    "chunk": chunk_idx + 1,
                    "steps_total": steps_total,
                    "ckpt": ick,
                }
                state["pending_chunk"] = pending
                state["tokens"] = meter.as_dict()
                _save_state(state)

            if "pack" not in pending:
                rs.update(phase=f"evalpack:chunk{chunk_idx + 1}", force=True)
                pending["pack"] = _eval_pack_for(
                    ick, tokenizer, config, meter, pack, sampling_accounting
                )
                state["tokens"] = meter.as_dict()
                _save_state(state)
            new_pack = pending["pack"]
            if "bench" not in pending:
                pending["bench"] = _wide_bench(
                    ick, tokenizer, config, rs, WIDE_GAMES,
                    f"chunk{chunk_idx + 1}", steps_total,
                    sampling_accounting,
                )
                state["tokens"] = meter.as_dict()
                _save_state(state)
            bench = pending["bench"]
            ref_pack = state.get("prior_pack") or state["base_pack"]
            ref_bench = state.get("prior_bench") or state["base_bench"]
            promoted, promotion_verdict = frozen_eval.ordered_gate(
                new_pack, ref_pack, bench, ref_bench
            )
            grounded_baseline = float(rep.get("grounded_claim_rate", float("nan")))
            grounded_floor = grounded_baseline - 0.05
            continue_ok, continuation_verdict = frozen_eval.continuation_gate(
                new_pack, state["base_pack"], bench, state["base_bench"],
                groundedness_floor=grounded_floor,
            )
            verdict = f"{promotion_verdict} || {continuation_verdict}"
            print(f"chunk {chunk_idx + 1} promotion: {promotion_verdict}")
            print(f"chunk {chunk_idx + 1} continuation: {continuation_verdict}")
            if "ckpt_id" not in pending:
                pending["ckpt_id"] = checkpoints.register_checkpoint_once(
                    checkpoints.RL,
                    ick,
                    label=(
                        f"R1-Zero v2 chunk {chunk_idx + 1} ({steps_total} steps): "
                        f"pack legal={new_pack['greedy_legal_rate']:.0%} "
                        f"regret={new_pack['mean_regret_cp']:.0f}cp "
                        f"greedy={bench['greedy']['completion_rate']:.0%} "
                        f"sampled={bench['sampled']['completion_rate']:.0%}"
                    ),
                    modes=["cot"],
                    metrics={
                        "frozen_pack": new_pack,
                        "wide_bench": {"games": WIDE_GAMES, **bench},
                        "ordered_gate": verdict,
                        "completion_tokens_spent": meter.completion,
                    },
                )
                _save_state(state)
            ckpt_id = str(pending["ckpt_id"])

            _append_notes_once(
                f"r1zero-v2-chunk-{chunk_idx + 1}-{ckpt_id}",
                f"| {chunk_idx + 1} | {steps_total} | "
                f"{new_pack['greedy_legal_rate']:.0%} | "
                f"{new_pack['mean_regret_cp']:.0f}cp | "
                f"{new_pack['blunder_rate']:.0%} | "
                f"{bench['greedy']['completion_rate']:.0%} | "
                f"{bench['sampled']['completion_rate']:.0%} | {verdict} |\n",
            )

            chunk_result = {
                "chunk": chunk_idx + 1,
                "ckpt": ick,
                "ckpt_id": ckpt_id,
                "pack": new_pack,
                "bench": bench,
                "verdict": verdict,
                "promotion_verdict": promotion_verdict,
                "continuation_verdict": continuation_verdict,
                "completion_tokens": meter.completion,
            }
            if not any(
                int(c.get("chunk", -1)) == chunk_idx + 1
                and c.get("ckpt") == ick
                for c in chunks_done
            ):
                chunks_done.append(chunk_result)
            if promoted:
                state["best_ckpt_id"] = ckpt_id
                state["prior_pack"] = new_pack   # next chunk is judged vs the new best
                state["prior_bench"] = bench
            state.update(chunks=chunks_done, tokens=meter.as_dict())
            state.pop("pending_chunk", None)
            state["review_required"] = True
            _save_state(state)
            chunk_idx += 1
            stop_after = int(os.environ.get("R1Z2_STOP_AFTER_CHUNKS", "1"))
            stop_reason = frozen_eval.post_chunk_stop_reason(
                continuation_ok=continue_ok,
                continuation_verdict=continuation_verdict,
                promoted=promoted,
                promotion_verdict=promotion_verdict,
                steps_total=steps_total,
                prior_best_steps=PRIOR_BEST_STEPS,
                chunks_this_session=chunk_idx - session_start_chunk,
                stop_after=stop_after,
            )
            if stop_reason is not None:
                break
        if stop_reason is None:
            stop_reason = f"chunk cap reached ({MAX_CHUNKS})"
        summary = (f"stopped: {stop_reason}; best={state.get('best_ckpt_id', 'none improved')}; "
                   f"tokens={meter.completion:,}")
        print(f"\nCampaign {summary}")
        _append_notes(f"\n**Stop:** {summary}\n")
        rs.finish(note=summary)
    except BaseException as e:
        rs.fail(f"{type(e).__name__}: {e}")
        raise


if __name__ == "__main__":
    main()
