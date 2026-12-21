"""
cot_eval -- did chain-of-thought actually help?
===============================================

The CoT experiment is only worth keeping if reasoning-before-moving produces
*stronger moves*, not just "reasoning theater". This module runs the honest,
side-by-side comparison the task asks for:

* the **terse baseline** (the checkpoint CoT was warm-started from, played the
  normal one-move way), versus
* the **CoT checkpoint** (same weights + a short CoT RL run, played with the
  reasoning prompt and delimited-move parsing).

For each it reports the trustworthy strength signal -- greedy **full-game
completion rate + forfeit ply** (see :mod:`completion_benchmark`) -- plus move
**centipawn loss**, the CoT **format-compliance** rate, and the **sampling cost**
(tokens and wall-clock per move) so the latency tax of reasoning is explicit.

Run it after a CoT run (both pointers must exist)::

    CKPT_PREFIX='' python -m chess_trainer.cot_eval

Checkpoints resolve through ``checkpoints.resolve_eval_checkpoint``: ``COT_EVAL_BASELINE`` / ``COT_EVAL_COT`` accept a registry id,
``default``, ``pointer:<name>``, or a raw sampler URI. The defaults stay on
the historical lanes as *explicit* flat-pointer overrides
(``pointer:v2_rl_sampler`` / ``pointer:cot_rl_sampler``), and the resolution
is printed into the report -- bare pointer names are refused.
Everything here is read-only: it never trains, and never touches the registry or
the deployed default.
"""

from __future__ import annotations

import os
import time
from dataclasses import dataclass, replace

import chess

from chess_trainer.config import Config, CONFIG
from chess_trainer import checkpoints, chess_core, rl_env
from chess_trainer import completion_benchmark as cb
from chess_trainer import stockfish_engine as sf
from chess_trainer.tinker_io import make_service_client, make_sampling_params, sample_moves
from chess_trainer.evaluate import measure_move_quality


@dataclass
class SamplingCost:
    """How expensive one move is to generate under a given prompt style."""

    moves: int
    avg_completion_tokens: float
    avg_seconds_per_move: float


@dataclass
class ArmResult:
    """Everything measured for one arm (terse baseline or CoT)."""

    label: str
    completion: cb.CompletionReport
    move_quality: "object"  # evaluate.MoveQuality
    cost: SamplingCost
    format_rate: float | None  # CoT only: share of legal moves that used the tag
    samples: list[str]         # a few raw completions, for the write-up


def _sampling_client(path: str):
    return make_service_client().create_sampling_client(model_path=path)


def measure_sampling_cost_and_format(
    sampling_client,
    tokenizer,
    positions: list,
    config: Config,
    keep_samples: int = 3,
) -> tuple[SamplingCost, float | None, list[str]]:
    """Generate one greedy move per position, timing it and (for CoT) recording
    how often the final move came from a proper ``<move>`` tag.

    Returns ``(cost, format_rate, sample_texts)``. ``format_rate`` is ``None`` for
    the terse arm (no delimiter to comply with)."""
    sp = make_sampling_params(config, temperature=0.0)
    total_tokens = 0
    tagged = 0
    legal = 0
    texts: list[str] = []
    t0 = time.time()
    for pos in positions:
        prompt = chess_core.render_prompt(pos.board, config.rl_cot)
        samples = sample_moves(sampling_client, tokenizer, prompt, 1, sp)
        s = samples[0]
        total_tokens += len(s.token_ids)
        if len(texts) < keep_samples:
            texts.append(s.text)
        if config.rl_cot:
            parsed = chess_core.parse_cot_move(s.text, pos.board)
            if parsed.legal:
                legal += 1
                if parsed.format_ok:
                    tagged += 1
    elapsed = time.time() - t0
    n = max(1, len(positions))
    cost = SamplingCost(
        moves=len(positions),
        avg_completion_tokens=total_tokens / n,
        avg_seconds_per_move=elapsed / n,
    )
    format_rate = (tagged / legal) if (config.rl_cot and legal) else (None if not config.rl_cot else 0.0)
    return cost, format_rate, texts


def evaluate_arm(
    label: str,
    sampler_path: str,
    config: Config,
    engine,
    positions: list,
    completion_games: int,
) -> ArmResult:
    print(f"\n--- Evaluating arm: {label} ---")
    print(f"    checkpoint: {sampler_path}")
    print(f"    cot={config.rl_cot}  max_tokens={config.cot_max_tokens if config.rl_cot else config.max_move_tokens}")
    sampling_client = _sampling_client(sampler_path)
    tokenizer = sampling_client.get_tokenizer()

    # 1) Strength: greedy full-game completion vs Stockfish skill 0.
    completion = cb.run_completion_benchmark(
        sampling_client, tokenizer, engine, config, completion_games, skill_level=0
    )
    # 2) Move quality: legality + centipawn loss on the shared position set.
    mq = measure_move_quality(sampling_client, tokenizer, engine, positions, config)
    # 3) Cost + (CoT) format compliance + a few raw completions.
    cost, format_rate, samples = measure_sampling_cost_and_format(
        sampling_client, tokenizer, positions, config
    )
    return ArmResult(label, completion, mq, cost, format_rate, samples)


def _print_comparison(baseline: ArmResult, cot: ArmResult) -> None:
    def row(name: str, a, b, fmt="{}"):
        print(f"  {name:<26} | {fmt.format(a):>22} | {fmt.format(b):>22}")

    print("\n" + "=" * 76)
    print("CoT vs terse baseline (greedy)")
    print("=" * 76)
    print(f"  {'metric':<26} | {baseline.label:>22} | {cot.label:>22}")
    print("  " + "-" * 74)
    row("completion rate", baseline.completion.completion_rate, cot.completion.completion_rate, "{:.0%}")
    row("match score", baseline.completion.score, cot.completion.score, "{:.2f}")
    row("avg game plies", baseline.completion.avg_game_plies, cot.completion.avg_game_plies, "{:.0f}")
    bm = _median_or_nan(baseline.completion.forfeit_plies)
    cm = _median_or_nan(cot.completion.forfeit_plies)
    row("median forfeit ply", bm, cm, "{:.0f}")
    row("move legal rate", baseline.move_quality.legal_rate, cot.move_quality.legal_rate, "{:.0%}")
    row("avg cp loss (lower=better)", baseline.move_quality.avg_centipawn_loss, cot.move_quality.avg_centipawn_loss, "{:.0f}")
    row("avg completion tokens", baseline.cost.avg_completion_tokens, cot.cost.avg_completion_tokens, "{:.1f}")
    row("avg sec / move", baseline.cost.avg_seconds_per_move, cot.cost.avg_seconds_per_move, "{:.2f}")
    if cot.format_rate is not None:
        row("CoT format compliance", float("nan"), cot.format_rate, "{:.0%}")
    print("=" * 76)

    print("\nSample CoT completions (first few):")
    for i, s in enumerate(cot.samples):
        print(f"  [{i}] {s!r}")


def _median_or_nan(xs: list[int]) -> float:
    if not xs:
        return float("nan")
    s = sorted(xs)
    mid = len(s) // 2
    return float(s[mid]) if len(s) % 2 else (s[mid - 1] + s[mid]) / 2.0


def main(config: Config = CONFIG) -> None:
    baseline_spec = os.environ.get("COT_EVAL_BASELINE", "pointer:v2_rl_sampler")
    cot_spec = os.environ.get("COT_EVAL_COT", "pointer:cot_rl_sampler")
    # Registry-first resolution: fails closed on bare pointer
    # names, state paths, and empty pointers. cot_eval's output IS its printed
    # report, so the resolution stamp goes right at the top of it.
    baseline_path, baseline_res = checkpoints.resolve_eval_checkpoint(
        baseline_spec, purpose="cot_eval baseline"
    )
    cot_path, cot_res = checkpoints.resolve_eval_checkpoint(
        cot_spec, purpose="cot_eval CoT arm"
    )
    print(f"baseline checkpoint: {baseline_res}")
    print(f"CoT checkpoint:      {cot_res}")

    games = int(os.environ.get("COT_EVAL_GAMES", config.completion_games))
    n_positions = int(os.environ.get("COT_EVAL_POSITIONS", 20))

    # Shared, fixed position set so move-quality/cost are compared apples-to-apples.
    terse_cfg = replace(config, rl_cot=False)
    cot_cfg = replace(config, rl_cot=True)
    positions = rl_env.sample_positions(terse_cfg, n=n_positions, seed=123)

    with sf.open_engine() as engine:
        baseline = evaluate_arm("terse baseline", baseline_path, terse_cfg, engine, positions, games)
        cot = evaluate_arm("CoT", cot_path, cot_cfg, engine, positions, games)

    _print_comparison(baseline, cot)


if __name__ == "__main__":
    main()
