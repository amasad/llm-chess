"""
native_eval -- native Qwen3 thinking vs our custom reasoning (head-to-head)
==========================================================================

The base model, ``Qwen/Qwen3-8B``, is a *hybrid reasoning* model: through its
instruct chat template it can emit a native ``<think>...</think>`` trace before
answering. Our whole pipeline ignores that -- it drives Qwen3 as a raw
base-completion model and the CoT experiments hand-rolled their own reasoning
format. Before investing more in the custom CoT, this module settles the
question with a head-to-head on identical positions and one cost budget:

* **terse baseline** -- the trained terse checkpoint (``v2_rl_sampler``), the way
  the app plays: read position -> one UCI move.
* **native thinking** -- the *untrained* base model driven through the chat
  template with thinking on (``config.native_thinking``). This is chess reasoning
  *borrowed* from Qwen3's general training, not taught.
* **custom CoT** -- our reason-then-``<move>`` checkpoint (``cot_rl_sampler``),
  reasoning we *taught* with grounded SFT + a reason-aware RL reward.

For each arm it reports the trustworthy strength signal -- greedy **full-game
completion rate + forfeit ply** (see :mod:`completion_benchmark`) -- plus move
**centipawn loss**, **illegal-move rate**, and the **cost** (completion tokens
and wall-clock per move) so the latency tax of reasoning is explicit.

Because native thinking is slow (a long trace per move), the script is
**chunkable**: it evaluates one arm per invocation and appends the result to a
JSON file, then prints the full comparison once all three arms are present.

    # run each arm (each is a separate, time-bounded process)
    NATIVE_EVAL_ARM=terse  python -m chess_trainer.native_eval
    NATIVE_EVAL_ARM=cot    python -m chess_trainer.native_eval
    NATIVE_EVAL_ARM=native python -m chess_trainer.native_eval
    # then print the table (also printed automatically when the last arm lands)
    NATIVE_EVAL_ARM=report python -m chess_trainer.native_eval

Everything is read-only: it never trains and never touches the registry or the
deployed default. All three arms share one fixed position set (seeded) so
move-quality and cost are apples-to-apples.
"""

from __future__ import annotations

import json
import os
import time
from dataclasses import replace

import chess

from chess_trainer.config import Config, CONFIG
from chess_trainer import checkpoints, chess_core, rl_env
from chess_trainer import completion_benchmark as cb
from chess_trainer import stockfish_engine as sf
from chess_trainer.evaluate import measure_move_quality, model_move, _draw_candidates
from chess_trainer.frozen_eval import groundedness
from chess_trainer.tinker_io import (
    make_service_client,
    make_sampling_params,
    sample_moves,
)


_RESULTS_FILE = os.path.join(CONFIG.data_dir, "native_eval_results.json")


# ---------------------------------------------------------------------------
# Few-shot grounded-CoT prefix (task #191).
#
# The big terse SFT checkpoints were never trained to reason -- the question is
# whether their chess knowledge grounds *prompted* reasoning. This builds an
# in-context prefix of worked examples in our grounded-CoT trace format
# (reason, then <move>uci</move>): fixed, phase-spanning positions, each
# relabeled with a strong Stockfish multipv search and narrated by the same
# board-accurate trace synthesizer the CoT SFT corpus uses -- so every fact in
# the examples is true by construction, and the format shown in-context is
# byte-identical to the CoT prompt/completion contract the parser expects.
# ---------------------------------------------------------------------------
_FEWSHOT_FENS = [
    # opening (after 1.e4 e5 2.Nf3): develop / fight for the centre
    "rnbqkbnr/pppp1ppp/8/4p3/4P3/5N2/PPPP1PPP/RNBQKB1R b KQkq - 1 2",
    # middlegame: mixed material, tactics on the board
    "r2q1rk1/pp2bppp/2n1bn2/2pp4/8/1P2PN2/PBQPBPPP/RN3RK1 w - - 4 10",
    # endgame: rook + pawns
    "8/5pk1/4p1p1/3p3p/3P3P/4PKP1/5P2/8 w - - 0 40",
]


def build_fewshot_prefix(config: Config, k: int = 3) -> str:
    """Render up to ``k`` grounded worked examples as a prompt prefix.

    Each block is exactly one CoT prompt + its grounded completion, separated by
    a blank line, so the model sees `<prompt>\\n <reasoning>\\n<move>uci</move>`
    repeated -- and the real query is just one more such block."""
    import random

    from chess_trainer import cot_data_pipeline as cdp

    blocks: list[str] = []
    with sf.open_engine() as engine:
        for fen in _FEWSHOT_FENS[:k]:
            board = chess.Board(fen)
            scored = sf.top_moves_with_pv(engine, board, k=3, depth=config.teacher_depth)
            rng = random.Random(hash(fen) & 0xFFFFFFFF)
            reasoning, move = cdp.synthesize_reasoning(board, scored, rng)
            blocks.append(
                chess_core.render_prompt(board, cot=True)
                + chess_core.render_cot_completion(reasoning, move)
            )
    return "\n\n".join(blocks) + "\n\n"

# The arms, in report order. Each spec is (label, checkpoint spec or None,
# config-mutator). A ``None`` spec means "the untrained base model"; anything
# else resolves through checkpoints.resolve_eval_checkpoint (registry id,
# "default", "pointer:<name>", or a raw URI -- bare pointer names are refused). Defaults stay on the historical lane pointers, explicitly.
ARMS = {
    "terse": {
        "label": "terse baseline",
        "pointer": os.environ.get("NATIVE_EVAL_TERSE", "pointer:v2_rl_sampler"),
        "cfg": lambda c: replace(c, rl_cot=False, native_thinking=False),
    },
    "native": {
        "label": "native thinking (base)",
        "pointer": None,  # untrained base model
        "cfg": lambda c: replace(c, rl_cot=False, native_thinking=True),
    },
    "cot": {
        # Custom CoT distilled from Stockfish (templated, post-hoc grounding).
        "label": "custom CoT (SF-distilled)",
        "pointer": os.environ.get("NATIVE_EVAL_COT", "pointer:cot_rl_sampler"),
        "cfg": lambda c: replace(c, rl_cot=True, native_thinking=False),
    },
    "cotf": {
        # Custom CoT distilled from a frontier model (gpt-5.6): reasons first,
        # rejection-sampled to keep only legal+strong causal traces.
        "label": "custom CoT (frontier-distilled)",
        "pointer": os.environ.get("NATIVE_EVAL_COTF", "pointer:cotf_rl_sampler"),
        "cfg": lambda c: replace(c, rl_cot=True, native_thinking=False),
    },
    # --- task #191: does the big terse SFT base reason when *prompted*? -----
    # All three arms drive the SAME large terse SFT checkpoint (30M-row scale
    # run by default) -- only the prompting changes. No training anywhere.
    "sft_terse": {
        "label": "big SFT, terse (baseline)",
        "pointer": os.environ.get("NATIVE_EVAL_SFT", "pointer:scale30m_sft_sampler"),
        "cfg": lambda c: replace(c, rl_cot=False, native_thinking=False),
    },
    "sft_native": {
        "label": "big SFT, native <think>",
        "pointer": os.environ.get("NATIVE_EVAL_SFT", "pointer:scale30m_sft_sampler"),
        "cfg": lambda c: replace(c, rl_cot=False, native_thinking=True),
    },
    "sft_fewshot": {
        # Few-shot grounded-CoT prompting: worked reason-then-<move> examples
        # in-context (see build_fewshot_prefix); parsed/stopped like custom CoT.
        "label": "big SFT, few-shot CoT",
        "pointer": os.environ.get("NATIVE_EVAL_SFT", "pointer:scale30m_sft_sampler"),
        "cfg": lambda c: replace(c, rl_cot=True, native_thinking=False,
                                 prompt_prefix=build_fewshot_prefix(c)),
    },
    # --- task #192: the MIXED-format SFT checkpoint (terse rows + grounded
    # CoT traces in one corpus). Both arms drive the SAME checkpoint -- only
    # the prompting changes: the trained terse interface vs the trained CoT
    # (reason-then-<move>) interface.
    "mix_terse": {
        "label": "mixed SFT, terse prompt",
        "pointer": os.environ.get("NATIVE_EVAL_MIX", "pointer:mix_sft_sampler"),
        "cfg": lambda c: replace(c, rl_cot=False, native_thinking=False),
    },
    "mix_cot": {
        "label": "mixed SFT, CoT prompt",
        "pointer": os.environ.get("NATIVE_EVAL_MIX", "pointer:mix_sft_sampler"),
        "cfg": lambda c: replace(c, rl_cot=True, native_thinking=False),
    },
}
REPORT_ORDER = ["terse", "native", "cot", "cotf", "sft_terse", "sft_native",
                "sft_fewshot", "mix_terse", "mix_cot"]
# The arms the task-#191 report actually compares (subset present -> print).
SFT_REPORT_ORDER = ["sft_terse", "sft_native", "sft_fewshot", "native"]
# The task-#192 comparison: mixed checkpoint (both interfaces) vs the pure-terse
# baseline and its failed few-shot prompting from #191.
MIX_REPORT_ORDER = ["sft_terse", "sft_fewshot", "mix_terse", "mix_cot"]


def _load_results() -> dict:
    if not os.path.exists(_RESULTS_FILE):
        return {}
    with open(_RESULTS_FILE) as f:
        return json.load(f)


def _save_result(arm: str, payload: dict) -> None:
    data = _load_results()
    data[arm] = payload
    os.makedirs(os.path.dirname(_RESULTS_FILE), exist_ok=True)
    with open(_RESULTS_FILE, "w") as f:
        json.dump(data, f, indent=2)
    print(f"\nsaved '{arm}' result -> {_RESULTS_FILE}")


def _sampling_client_for(spec: str | None, config: Config):
    """Build an arm's sampling client, resolving *what to grade* through
    ``checkpoints.resolve_eval_checkpoint`` (registry-first).

    Returns ``(sampling_client, provenance)``; the provenance dict is stamped
    into the arm's saved payload so a result can never look registry-
    authoritative when it actually graded a flat pointer or an ad-hoc path.
    ``None`` still means the untrained base model.
    """
    sc = make_service_client()
    if spec is None:
        print(f"    checkpoint: <untrained base model {config.model_name}>")
        return sc.create_sampling_client(base_model=config.model_name), {
            "resolution": "base_model",
            "model": config.model_name,
        }
    path, provenance = checkpoints.resolve_eval_checkpoint(spec, purpose="native_eval")
    print(f"    checkpoint: {spec} -> {path} [{provenance['resolution']}]")
    return sc.create_sampling_client(model_path=path), provenance


def _reasoning_span(text: str, config: Config) -> str:
    """The pre-move reasoning region of a completion, per prompt style."""
    if config.native_thinking:
        return text.split("</think>")[0]
    if config.rl_cot:
        return text.split("<move>")[0]
    return ""  # terse: there is no reasoning to audit


def _measure_cost(sampling_client, tokenizer, positions, config: Config, keep_samples: int = 3):
    """Greedy one move per position; time it and record completion-token counts,
    a few raw completions for the write-up, and the scripted groundedness audit
    (do the piece-on-square claims in each reasoning trace match the real
    board?). Uses the same prompt/stop path as ``model_move`` so the cost
    matches how the arm actually plays."""
    sp = make_sampling_params(config, temperature=0.0)
    total_tokens = 0
    texts: list[str] = []
    g_ok = g_total = 0
    reason_chars = 0
    t0 = time.time()
    for pos in positions:
        if config.native_thinking:
            prompt = chess_core.render_native_prompt(pos.board, tokenizer)
        else:
            prompt = config.prompt_prefix + chess_core.render_prompt(pos.board, config.rl_cot)
        s = sample_moves(sampling_client, tokenizer, prompt, 1, sp)[0]
        total_tokens += len(s.token_ids)
        span = _reasoning_span(s.text, config)
        reason_chars += len(span.strip())
        ok, tot = groundedness(span, pos.board)
        g_ok += ok
        g_total += tot
        if len(texts) < keep_samples:
            texts.append(s.text)
    elapsed = time.time() - t0
    n = max(1, len(positions))
    return {
        "moves": len(positions),
        "avg_completion_tokens": total_tokens / n,
        "avg_seconds_per_move": elapsed / n,
        "samples": texts,
        "avg_reason_chars": reason_chars / n,
        "grounded_claims": g_total,
        "grounded_claim_rate": (g_ok / g_total) if g_total else None,
    }


def _measure_sampled_legality(sampling_client, tokenizer, positions, config: Config) -> dict:
    """Legality under the shipped best-of-N policy: draw the config's sampled-N
    candidates per position and report the per-sample legal fraction plus how
    often the majority vote had at least one legal candidate to play."""
    legal = total = vote_ok = fallback_legal = 0
    for pos in positions:
        parsed = _draw_candidates(
            sampling_client, tokenizer, pos.board, config,
            n_samples=config.eval_sampled_samples,
            temperature=config.eval_sampled_temperature,
        )
        total += len(parsed)
        n_legal = sum(1 for p in parsed if p.legal and p.move is not None)
        legal += n_legal
        # Legal moves the fallback scanner rescued from a badly-formatted
        # completion (task #193) -- these inflate sampled_legal_rate without
        # reflecting clean-format competence.
        fallback_legal += sum(
            1 for p in parsed if p.legal and p.move is not None and not p.format_ok
        )
        vote_ok += bool(n_legal)
    n = max(1, len(positions))
    return {
        "samples_per_position": config.eval_sampled_samples,
        "temperature": config.eval_sampled_temperature,
        "sampled_legal_rate": legal / max(1, total),
        "sampled_fallback_legal_rate": fallback_legal / max(1, total),
        "vote_legal_rate": vote_ok / n,
    }


def evaluate_arm(arm: str, config: Config, games: int, n_positions: int) -> dict:
    spec = ARMS[arm]
    cfg = spec["cfg"](config)
    print(f"\n--- Evaluating arm: {spec['label']} ({arm}) ---")
    print(f"    native_thinking={cfg.native_thinking}  rl_cot={cfg.rl_cot}")
    sampling_client, checkpoint_resolution = _sampling_client_for(spec["pointer"], cfg)
    tokenizer = sampling_client.get_tokenizer()

    # Shared, fixed position set so move-quality/cost compare apples-to-apples.
    # Built with a plain terse config (native/cot don't change which positions we
    # score, only how we prompt for them) and a fixed seed across arms.
    positions = rl_env.sample_positions(replace(config, rl_cot=False, native_thinking=False),
                                        n=n_positions, seed=123)

    with sf.open_engine() as engine:
        completion = cb.run_completion_benchmark(
            sampling_client, tokenizer, engine, cfg, games, skill_level=0
        )
        mq = measure_move_quality(sampling_client, tokenizer, engine, positions, cfg)
        cost = _measure_cost(sampling_client, tokenizer, positions, cfg)
        sampled = _measure_sampled_legality(sampling_client, tokenizer, positions, cfg)

    payload = {
        "label": spec["label"],
        # What was actually graded: registry entry, explicit
        # pointer override, raw path, or the untrained base -- so a saved
        # result can never masquerade as registry-authoritative.
        "checkpoint_resolution": checkpoint_resolution,
        "completion": {
            "completion_rate": completion.completion_rate,
            "match_score": completion.score,
            "avg_game_plies": completion.avg_game_plies,
            "forfeit_plies": sorted(completion.forfeit_plies),
            "games": completion.games,
        },
        "move_quality": {
            "n": mq.n,
            "legal_rate": mq.legal_rate,
            "illegal_rate": (1.0 - mq.legal_rate) if mq.legal_rate == mq.legal_rate else float("nan"),
            "avg_cp_loss": mq.avg_centipawn_loss,
            # Parse-origin split (task #193): a legal move recovered by the
            # fallback scanner is not clean-format competence -- see MoveQuality.
            "format_ok_rate": mq.format_ok_rate,
            "fallback_legal_rate": mq.fallback_legal_rate,
        },
        "sampled": sampled,
        "cost": {k: v for k, v in cost.items() if k != "samples"},
        "samples": cost["samples"],
    }
    return payload


def _median_or_nan(xs: list[int]) -> float:
    if not xs:
        return float("nan")
    s = sorted(xs)
    mid = len(s) // 2
    return float(s[mid]) if len(s) % 2 else (s[mid - 1] + s[mid]) / 2.0


def print_report(data: dict) -> None:
    present = [a for a in REPORT_ORDER if a in data]
    if not present:
        print("No arms evaluated yet.")
        return

    def cell(v, fmt):
        try:
            return fmt.format(v)
        except (ValueError, TypeError):
            return str(v)

    labels = [data[a]["label"] for a in present]
    width = 24
    header = f"  {'metric':<28}" + "".join(f" | {l:>{width}}" for l in labels)
    print("\n" + "=" * len(header))
    print("Native Qwen3 thinking vs custom reasoning (greedy)")
    print("=" * len(header))
    print(header)
    print("  " + "-" * (len(header) - 2))

    def row(name, getter, fmt):
        cells = "".join(f" | {cell(getter(data[a]), fmt):>{width}}" for a in present)
        print(f"  {name:<28}{cells}")

    row("completion rate", lambda d: d["completion"]["completion_rate"], "{:.0%}")
    row("match score", lambda d: d["completion"]["match_score"], "{:.2f}")
    row("avg game plies", lambda d: d["completion"]["avg_game_plies"], "{:.0f}")
    row("median forfeit ply", lambda d: _median_or_nan(d["completion"]["forfeit_plies"]), "{:.0f}")
    row("move legal rate (greedy)", lambda d: d["move_quality"]["legal_rate"], "{:.0%}")
    row("illegal-move rate", lambda d: d["move_quality"]["illegal_rate"], "{:.0%}")
    # Parse-origin split (task #193): if "legal via fallback" is nonzero, that
    # share of the legal rate came from the gibberish-tolerant fallback scanner
    # (last legal UCI token anywhere in the completion), not a clean answer.
    row("clean-format rate (greedy)", lambda d: d["move_quality"].get("format_ok_rate", "n/a"), "{:.0%}")
    row("legal via fallback (greedy)", lambda d: d["move_quality"].get("fallback_legal_rate", "n/a"), "{:.0%}")
    row("legal rate (sampled)", lambda d: d.get("sampled", {}).get("sampled_legal_rate", "n/a"), "{:.0%}")
    row("legal via fallback (sampled)", lambda d: d.get("sampled", {}).get("sampled_fallback_legal_rate", "n/a"), "{:.0%}")
    row("vote-legal rate (bo-N)", lambda d: d.get("sampled", {}).get("vote_legal_rate", "n/a"), "{:.0%}")
    row("avg cp loss (lower=better)", lambda d: d["move_quality"]["avg_cp_loss"], "{:.0f}")
    row("avg completion tokens", lambda d: d["cost"]["avg_completion_tokens"], "{:.1f}")
    row("avg sec / move", lambda d: d["cost"]["avg_seconds_per_move"], "{:.2f}")
    row("avg reasoning chars", lambda d: d["cost"].get("avg_reason_chars", "n/a"), "{:.0f}")
    row("grounded claims checked", lambda d: d["cost"].get("grounded_claims", "n/a"), "{:.0f}")
    row("grounded-claim rate", lambda d: d["cost"].get("grounded_claim_rate", "n/a"), "{:.0%}")
    print("=" * len(header))

    for a in present:
        print(f"\nSample completions -- {data[a]['label']}:")
        for i, s in enumerate(data[a].get("samples", [])):
            snippet = s if len(s) < 600 else s[:300] + " ... " + s[-260:]
            print(f"  [{i}] {snippet!r}")


def main(config: Config = CONFIG) -> None:
    arm = os.environ.get("NATIVE_EVAL_ARM", "report").strip().lower()
    games = int(os.environ.get("NATIVE_EVAL_GAMES", 4))
    n_positions = int(os.environ.get("NATIVE_EVAL_POSITIONS", 8))

    if arm == "report":
        print_report(_load_results())
        return
    if arm not in ARMS:
        raise SystemExit(f"Unknown NATIVE_EVAL_ARM={arm!r}; choose from {list(ARMS)} or 'report'.")

    payload = evaluate_arm(arm, config, games, n_positions)
    _save_result(arm, payload)

    data = _load_results()
    if arm in MIX_REPORT_ORDER and all(a in data for a in MIX_REPORT_ORDER):
        print_report(data)
    elif all(a in data for a in SFT_REPORT_ORDER):
        print_report(data)
    else:
        missing = [a for a in SFT_REPORT_ORDER if a not in data]
        print(f"\n(task-#191 arms still to run: {missing})")


if __name__ == "__main__":
    main()
