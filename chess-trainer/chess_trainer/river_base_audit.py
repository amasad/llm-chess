"""
river_base_audit -- can any of River's big bases play chess out of the box?
===========================================================================

We hold $10k of free River credits and want to try the R1-Zero recipe: CoT RL
with verifiable outcome rewards straight from a pretrained base, no SFT.
Viability hinges on ONE number per candidate base: out-of-the-box chess
competence. Pure RL needs reward variance from rollout one -- a base that
already finishes some games gives GRPO a gradient; a ~0%-legal base yields
all-failure groups and learns nothing (the zero-variance-group skip).

This module benchmarks each *untrained* catalog base under the CoT prompt
(think briefly, then commit one UCI move in ``<move>`` tags) with the exact
standard metrics every checkpoint reports -- 20 greedy + 20 sampled games vs
Stockfish skill 0 (completion rate, match score, median forfeit ply), a
seeded move-quality probe (legal rate, cp loss), per-move token/latency cost,
raw transcripts for inspection, and the practical RL constraints (max LoRA
rank River accepts, games/hour, token burn per game).

Measurement only: no training, no registry writes, no serving changes.

Chunkable -- one model per invocation; results are appended to
``artifacts/river_base_audit_results.json`` so an interrupted campaign
resumes without repeating finished models::

    CHESS_PROVIDER=river RIVER_AUDIT_MODEL=qwen35b  python -m chess_trainer.river_base_audit
    CHESS_PROVIDER=river RIVER_AUDIT_MODEL=all      python -m chess_trainer.river_base_audit
    RIVER_AUDIT_MODEL=report python -m chess_trainer.river_base_audit

Progress is visible through the standard status CLI (run ``river-base-audit``).
Bench rows pre-set ``suspect=False``: the legality plausibility floor guards
*trained* checkpoints; an untrained base near 0% legal is an expected result.

Catalog note: the plan named ``nvidia/GLM-5.1-NVFP4``, but the live catalog
(2026-07-21) serves ``nvidia/GLM-5.2-NVFP4`` -- we audit what is actually
hosted.
"""

from __future__ import annotations

import json
import os
import time
from dataclasses import replace

from chess_trainer.config import Config, CONFIG
from chess_trainer import chess_core, rl_env, run_status
from chess_trainer import completion_benchmark as cb
from chess_trainer import stockfish_engine as sf


RUN_ID = "river-base-audit"
_RESULTS_FILE = os.path.join(CONFIG.data_dir, "river_base_audit_results.json")

# CoT budget: same as the 35B native-eval cot arm (1024 covers a short trace
# plus the <move> tag; the </move> stop usually fires long before).
COT_MAX_TOKENS = int(os.environ.get("RIVER_COT_MAX_TOKENS", "1024"))

# Bound runaway games -- a cap ends the game as a draw (counts as completed).
MAX_PLIES = int(os.environ.get("RIVER_AUDIT_MAX_PLIES", "60"))

GAMES = int(os.environ.get("RIVER_AUDIT_GAMES", "20"))
N_POSITIONS = int(os.environ.get("RIVER_AUDIT_POSITIONS", "8"))

# LoRA ranks to probe (highest first; stop at the first accepted).
_RANK_PROBES = (128, 64, 32)

MODELS = {
    "qwen35b": "Qwen/Qwen3.6-35B-A3B-FP8",
    "qwen397b": "Qwen/Qwen3.5-397B-A17B-FP8",
    "kimi": "nvidia/Kimi-K2.6-NVFP4",
    "glm": "nvidia/GLM-5.2-NVFP4",
}
REPORT_ORDER = ["qwen35b", "qwen397b", "kimi", "glm"]


def _cot_config(config: Config) -> Config:
    return replace(config, rl_cot=True, native_thinking=False,
                   cot_max_tokens=COT_MAX_TOKENS)


def _load_results() -> dict:
    if not os.path.exists(_RESULTS_FILE):
        return {}
    with open(_RESULTS_FILE) as f:
        return json.load(f)


def _save_result(key: str, payload: dict) -> None:
    data = _load_results()
    data[key] = payload
    os.makedirs(os.path.dirname(_RESULTS_FILE), exist_ok=True)
    tmp = _RESULTS_FILE + ".tmp"
    with open(tmp, "w") as f:
        json.dump(data, f, indent=2)
    os.replace(tmp, _RESULTS_FILE)
    print(f"\nsaved '{key}' result -> {_RESULTS_FILE}")


def _median(xs: list) -> float:
    if not xs:
        return float("nan")
    s = sorted(xs)
    mid = len(s) // 2
    return float(s[mid]) if len(s) % 2 else (s[mid - 1] + s[mid]) / 2.0


def probe_max_lora_rank(base_model: str) -> dict:
    """Find the largest LoRA rank River accepts for ``base_model``.

    Tries ranks high-to-low via ``session.create_model``; the first accepted
    rank wins. Rank 32 foreclosed the greedy axis on the 35B SFT lane, so this
    cap is a hard constraint on RL upside for every candidate. Errors are
    recorded, never raised -- the bench must not die on a probe.
    """
    from chess_trainer.river_io import get_session
    import river_client  # type: ignore

    session = get_session()
    tried: dict[str, str] = {}
    for rank in _RANK_PROBES:
        try:
            session.create_model(
                base_model, lora=river_client.LoraConfig(rank=rank), timeout=120,
            )
            tried[str(rank)] = "accepted"
            return {"max_rank_accepted": rank, "probes": tried}
        except Exception as exc:  # noqa: BLE001 -- record and try the next rank
            tried[str(rank)] = f"{type(exc).__name__}: {exc}"
    return {"max_rank_accepted": None, "probes": tried}


def _measure_cost(sampling_client, tokenizer, positions, config: Config,
                  keep_samples: int = 4):
    """Greedy one move per position; token counts, wall clock, transcripts."""
    from chess_trainer.provider_io import make_sampling_params, sample_moves

    sp = make_sampling_params(config, temperature=0.0)
    token_counts: list[int] = []
    texts: list[str] = []
    per_move_secs: list[float] = []
    for pos in positions:
        prompt = chess_core.render_prompt(pos.board, config.rl_cot)
        t0 = time.time()
        s = sample_moves(sampling_client, tokenizer, prompt, 1, sp)[0]
        per_move_secs.append(time.time() - t0)
        token_counts.append(len(s.token_ids))
        if len(texts) < keep_samples:
            texts.append(s.text)
    n = max(1, len(positions))
    return {
        "moves": len(positions),
        "avg_completion_tokens": sum(token_counts) / n,
        "median_completion_tokens": _median(token_counts),
        "avg_seconds_per_move": sum(per_move_secs) / n,
        "median_seconds_per_move": _median(per_move_secs),
        "samples": texts,
    }


def evaluate_model(key: str, config: Config) -> dict:
    from chess_trainer.evaluate import measure_move_quality, sampled_batch_policy
    from chess_trainer.river_io import RiverSamplingClient

    base_model = MODELS[key]
    cfg = _cot_config(config)
    # Without this, a spontaneous <think> block cut by the </move> stop is
    # stripped to an empty completion (the model often commits its move inside
    # the trace) -- see the 35B native-eval parsing trap.
    os.environ.setdefault("RIVER_KEEP_UNCLOSED_THINK", "1")

    print(f"\n--- Auditing untrained base: {base_model} ({key}) ---")
    print(f"    cot_max_tokens={COT_MAX_TOKENS} games={GAMES} max_plies={MAX_PLIES}")
    sampling_client = RiverSamplingClient(base_model=base_model, checkpoint=None)
    tokenizer = sampling_client.get_tokenizer()

    # Same seeded position procedure as every base eval (terse config, seed 123).
    positions = rl_env.sample_positions(
        replace(config, rl_cot=False, native_thinking=False), n=N_POSITIONS, seed=123
    )

    with sf.open_engine() as engine:
        t0 = time.time()
        greedy = cb.run_completion_benchmark(
            sampling_client, tokenizer, engine, cfg, GAMES,
            skill_level=0, max_plies=MAX_PLIES,
        )
        greedy_secs = time.time() - t0
        t0 = time.time()
        sampled = cb.run_completion_benchmark(
            sampling_client, tokenizer, engine, cfg, GAMES,
            skill_level=0, max_plies=MAX_PLIES,
            batch_policy=sampled_batch_policy(sampling_client, tokenizer, cfg),
        )
        sampled_secs = time.time() - t0
        mq = measure_move_quality(sampling_client, tokenizer, engine, positions, cfg)
        cost = _measure_cost(sampling_client, tokenizer, positions, cfg)

    rank = probe_max_lora_rank(base_model)

    tokens_per_move = cost["avg_completion_tokens"]
    n_vote = cfg.eval_sampled_samples

    def _burn(report, samples_per_move):
        model_plies = report.avg_game_plies / 2.0
        return {
            "wall_secs_total": None,  # filled below
            "games_per_hour": None,
            "est_completion_tokens_per_game": round(
                model_plies * tokens_per_move * samples_per_move
            ),
        }

    greedy_burn = _burn(greedy, 1)
    greedy_burn["wall_secs_total"] = round(greedy_secs, 1)
    greedy_burn["games_per_hour"] = round(GAMES / (greedy_secs / 3600.0), 1)
    sampled_burn = _burn(sampled, n_vote)
    sampled_burn["wall_secs_total"] = round(sampled_secs, 1)
    sampled_burn["games_per_hour"] = round(GAMES / (sampled_secs / 3600.0), 1)

    def _completion(report):
        return {
            "completion_rate": report.completion_rate,
            "match_score": report.score,
            "avg_game_plies": report.avg_game_plies,
            "forfeit_plies": sorted(report.forfeit_plies),
            "median_forfeit_ply": _median(report.forfeit_plies),
            "games": report.games,
        }

    return {
        "model": base_model,
        "prompt_style": "reason-then-<move> CoT prompt (chess_core.render_prompt, "
                        "cot=True); stop=['</move>']; RIVER_KEEP_UNCLOSED_THINK=1",
        "cot_max_tokens": COT_MAX_TOKENS,
        "max_plies_cap": MAX_PLIES,
        "greedy": _completion(greedy),
        "sampled": _completion(sampled),
        "sampled_policy": f"best-of-{n_vote} legal @ T={cfg.eval_sampled_temperature}",
        "move_quality": {
            "n": mq.n,
            "legal_rate": mq.legal_rate,
            "avg_cp_loss": mq.avg_centipawn_loss,
        },
        "cost": {k: v for k, v in cost.items() if k != "samples"},
        "burn": {"greedy": greedy_burn, "sampled": sampled_burn},
        "lora_rank": rank,
        "samples": cost["samples"],
    }


def print_report(data: dict) -> None:
    present = [k for k in REPORT_ORDER if k in data]
    if not present:
        print("No models audited yet.")
        return

    def cell(v, fmt):
        try:
            return fmt.format(v)
        except (ValueError, TypeError):
            return str(v)

    width = 26
    header = f"  {'metric':<30}" + "".join(f" | {k:>{width}}" for k in present)
    print("\n" + "=" * len(header))
    print("River untrained bases under the CoT prompt (20+20 games vs SF skill 0)")
    print("=" * len(header))
    print(header)
    print("  " + "-" * (len(header) - 2))

    def row(name, getter, fmt):
        cells = "".join(f" | {cell(getter(data[k]), fmt):>{width}}" for k in present)
        print(f"  {name:<30}{cells}")

    row("greedy completion", lambda d: d["greedy"]["completion_rate"], "{:.0%}")
    row("greedy match score", lambda d: d["greedy"]["match_score"], "{:.2f}")
    row("greedy median forfeit ply", lambda d: d["greedy"]["median_forfeit_ply"], "{:.0f}")
    row("sampled completion", lambda d: d["sampled"]["completion_rate"], "{:.0%}")
    row("sampled match score", lambda d: d["sampled"]["match_score"], "{:.2f}")
    row("sampled median forfeit ply", lambda d: d["sampled"]["median_forfeit_ply"], "{:.0f}")
    row("move legal rate", lambda d: d["move_quality"]["legal_rate"], "{:.0%}")
    row("avg cp loss (legal only)", lambda d: d["move_quality"]["avg_cp_loss"], "{:.0f}")
    row("median tokens / move", lambda d: d["cost"]["median_completion_tokens"], "{:.0f}")
    row("avg sec / move", lambda d: d["cost"]["avg_seconds_per_move"], "{:.2f}")
    row("greedy games / hour", lambda d: d["burn"]["greedy"]["games_per_hour"], "{:.1f}")
    row("est tokens / greedy game",
        lambda d: d["burn"]["greedy"]["est_completion_tokens_per_game"], "{:d}")
    row("max LoRA rank accepted", lambda d: d["lora_rank"]["max_rank_accepted"], "{}")
    print("=" * len(header))

    for k in present:
        print(f"\nSample completions -- {data[k]['model']}:")
        for i, s in enumerate(data[k].get("samples", [])):
            snippet = s if len(s) < 700 else s[:380] + " ... " + s[-280:]
            print(f"  [{i}] {snippet!r}")


def _bench_row(key: str, payload: dict) -> dict:
    """suspect=False pre-set deliberately: the plausibility floor guards
    *trained* checkpoints; an untrained base near 0% legal is expected."""
    return {
        "arm": key,
        "label": f"untrained base {payload['model']} (CoT prompt)",
        "greedy": {
            "completion_rate": payload["greedy"]["completion_rate"],
            "match_score": payload["greedy"]["match_score"],
            "games": payload["greedy"]["games"],
        },
        "sampled": {
            "completion_rate": payload["sampled"]["completion_rate"],
            "match_score": payload["sampled"]["match_score"],
            "games": payload["sampled"]["games"],
        },
        "move_quality": {"legal_rate": payload["move_quality"]["legal_rate"]},
        "max_tokens_budget": payload["cot_max_tokens"],
        "suspect": False,
        "suspect_note": "untrained base under a prompting-only arm; near-0% "
                        "legality is an expected result, not a generation failure",
    }


def run_model_with_status(key: str, config: Config) -> None:
    data = _load_results()
    done_before = [k for k in REPORT_ORDER if k in data]
    rs = run_status.RunStatus(
        RUN_ID, kind="eval", total_steps=len(REPORT_ORDER),
        phase=f"model:{key}", note="River big-base audit (measurement only)",
    )
    rs.update(step=len(done_before), force=True)
    try:
        payload = evaluate_model(key, config)
    except BaseException as exc:  # noqa: BLE001 -- fail() then re-raise
        rs.fail(f"model {key}: {exc}")
        raise
    _save_result(key, payload)
    data = _load_results()
    done = [k for k in REPORT_ORDER if k in data]
    rs.record_bench(len(done), **_bench_row(key, payload))
    rs.update(step=len(done), phase=f"model:{key}:done", force=True)
    if all(k in data for k in REPORT_ORDER):
        rs.finish(note="all models audited")
        print_report(data)
    else:
        missing = [k for k in REPORT_ORDER if k not in data]
        print(f"\n(models still to audit: {missing})")


def main(config: Config = CONFIG) -> None:
    which = os.environ.get("RIVER_AUDIT_MODEL", "report").strip().lower()
    if which == "report":
        print_report(_load_results())
        return
    if which == "all":
        data = _load_results()
        todo = [k for k in REPORT_ORDER if k not in data]
        if not todo:
            print("All models already audited.")
            print_report(data)
            return
        for k in todo:
            run_model_with_status(k, config)
        return
    if which not in MODELS:
        raise SystemExit(
            f"Unknown RIVER_AUDIT_MODEL={which!r}; choose from "
            f"{list(MODELS)}, 'all', or 'report'."
        )
    run_model_with_status(which, config)


if __name__ == "__main__":
    main()
