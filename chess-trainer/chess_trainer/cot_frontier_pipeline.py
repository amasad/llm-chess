"""
cot_frontier_pipeline -- grounded, rejection-sampled *frontier* reasoning traces
================================================================================

The templated CoT dataset (:mod:`cot_data_pipeline`) is board-accurate by
construction, but its traces are **post-hoc**: Stockfish is asked for the best
move first, then prose is written to justify it. The reasoning never *derives*
the move, so supervised fine-tuning on it teaches the *shape* of reasoning, not a
causal search -- which is exactly why that SFT model reasoned fluently yet still
committed illegal "book" moves (see ``COT_EXPERIMENT.md``).

This module builds the better data the experiment pointed to: reasoning traces
written by a **frontier model** that reasons *first, without being told the
answer*, kept only when the move it independently lands on is both legal and
strong. Two ideas do the work:

* **Grounding (fix board-misreads).** Frontier LLMs hallucinate piece positions
  from a bare FEN. So each prompt hands the model the *true* board -- FEN, an
  ASCII diagram, the move history, and the **full list of legal moves in UCI** --
  before asking it to reason. It cannot invent an illegal move or a piece that is
  not there, but it is *not* told Stockfish's evaluation or best move, so the
  reasoning stays causal.

* **Rejection sampling (keep only causal, correct traces).** The move the model
  chooses is graded against a fresh Stockfish ``multipv`` search. A trace is kept
  only if the move is legal *and* within ``cot_frontier_max_cp_loss`` centipawns
  of the engine's best (or is the best). Rejected positions are re-sampled up to
  ``attempts`` times. What survives is a trace whose reasoning genuinely led to a
  good, legal move -- the causal signal the templated data lacks. Frontier traces
  also naturally weigh candidates and self-correct, which templates never do.

Output format is byte-identical to the templated dataset (the same
``{prompt, completion, best_move, fen}`` rows ``sft_train`` already consumes), so
training needs no new code -- just point ``SFT_DATASET_PATH`` at this file::

    # provision OPENAI_API_KEY first (frontier calls are billed to that account)
    COT_FRONTIER_GAMES=40 COT_FRONTIER_MAX_PLIES=50 \\
        python -u -m chess_trainer.cot_frontier_pipeline
    # chunked (append + dedup by FEN; use a fresh seed each call)
    COT_FRONTIER_GAMES=20 GEN_SEED=1 python -u -m chess_trainer.cot_frontier_pipeline
"""

from __future__ import annotations

import json
import os
import random
import time
from concurrent.futures import ThreadPoolExecutor
from typing import Callable

import chess

from chess_trainer.config import Config, CONFIG
from chess_trainer import chess_core
from chess_trainer import data_pipeline
from chess_trainer import openrouter_io
from chess_trainer import stockfish_engine as sf
from chess_trainer.cot_data_pipeline import CoTExample, _load_seen_fens


DEFAULT_FRONTIER_DATASET_PATH = "chess-trainer/artifacts/cot_frontier_dataset.jsonl"

# One prompt per position for the frontier trace generator. It is *grounded* --
# the model gets the real board and the real legal-move list so it cannot misread
# the position or invent an illegal move -- but it is deliberately NOT told
# Stockfish's evaluation or best move, so the reasoning it writes is its own.
_FRONTIER_INSTRUCTION = (
    "You are a strong chess player. Analyse the position below and choose the best "
    "move for the side to move. Write your reasoning as natural prose, in at most "
    "five short sentences, in this order: FIRST state the position's immediate "
    "tactical facts -- any checks available, pieces that are attacked, hanging, or "
    "pinned, and capture threats for either side (if the position is quiet, say so "
    "and name the key positional feature instead). THEN give the tactical "
    "motivation for your chosen move -- what threat it makes, meets, or exploits, "
    "and why the move is forced if it is. FINALLY justify it against at least one "
    "concrete alternative move, saying why the alternative fails or is worse. "
    "You must choose from the listed legal moves. End with your final move in UCI "
    "notation wrapped in <move></move> tags, for example <move>e2e4</move>, and "
    "stop right after the closing tag."
)


def _frontier_prompt(board: chess.Board) -> str:
    """The grounded natural-language prompt handed to the frontier model.

    Includes the FEN, an ASCII diagram, the move history, whose move it is, and
    the exhaustive legal-move list in UCI -- everything needed to reason
    accurately, and nothing that reveals the engine's answer."""
    moves = " ".join(m.uci() for m in board.move_stack) or "(none)"
    side = "White" if board.turn == chess.WHITE else "Black"
    legal = " ".join(m.uci() for m in board.legal_moves)
    return (
        f"{_FRONTIER_INSTRUCTION}\n\n"
        f"Move history (UCI): {moves}\n"
        f"Side to move: {side}\n"
        f"FEN: {board.fen()}\n"
        f"Board (uppercase = White, lowercase = Black, . = empty):\n"
        f"{chess_core.ascii_board(board)}\n\n"
        f"Legal moves (UCI): {legal}\n\n"
        f"Reasoning:"
    )


# --------------------------------------------------------------------------- #
# The frontier sampler: a callable turning prompts into raw completion texts.
# Isolated behind a seam so the pipeline can be driven by a deterministic fake
# in tests (no OpenAI, no network) exactly the way rl_env injects a move sampler.
# --------------------------------------------------------------------------- #
def make_openai_sampler(
    model: str | None = None,
    workers: int = 8,
    reasoning_effort: str = "low",
    max_output_tokens: int = 2000,
) -> Callable[[list[str]], list[str]]:
    """Build a batched frontier sampler backed by the OpenAI Responses API.

    Returns a ``Callable[[list[str]], list[str]]`` that maps prompts to raw
    completion texts (one per prompt, order-preserving), fanning the calls out
    across ``workers`` threads. The OpenAI client is created once and shared (it
    is thread-safe).

    Key lookup order (mirrors the OpenAI Python SDK's own env-var precedence):

    1. ``AI_INTEGRATIONS_OPENAI_API_KEY`` + ``AI_INTEGRATIONS_OPENAI_BASE_URL``
       (Replit AI Integrations proxy — uses Replit credits, no user key needed).
    2. ``OPENAI_API_KEY`` (standard user key).

    For non-reasoning models (anything that isn't an ``o-`` series or ``*-sol``
    variant) the ``reasoning`` parameter is omitted from the Responses API call
    because it causes a 400 for standard GPT models.
    """
    from openai import OpenAI  # lazy: only needed when actually generating

    # Prefer Replit AI proxy if both vars are present; fall back to user key.
    proxy_base = os.environ.get("AI_INTEGRATIONS_OPENAI_BASE_URL", "")
    proxy_key  = os.environ.get("AI_INTEGRATIONS_OPENAI_API_KEY", "")
    user_key   = os.environ.get("OPENAI_API_KEY", "")

    if proxy_base and proxy_key:
        client = OpenAI(api_key=proxy_key, base_url=proxy_base)
        print(f"  frontier sampler: Replit AI proxy ({proxy_base[:60]})")
    elif user_key:
        client = OpenAI()
        print("  frontier sampler: user OPENAI_API_KEY")
    else:
        raise RuntimeError(
            "cot_frontier_pipeline needs either OPENAI_API_KEY or the Replit AI "
            "integration env vars (AI_INTEGRATIONS_OPENAI_BASE_URL + "
            "AI_INTEGRATIONS_OPENAI_API_KEY) to call the frontier model."
        )

    model = model or CONFIG.cot_frontier_model
    # Reasoning effort is only valid for o-series and *-sol (thinking) models;
    # standard GPT models like gpt-5.6-terra reject it with a 400 error.
    _is_reasoning_model = (
        model.startswith("o") or model.endswith("-sol") or "-o" in model
    )
    usage = {"calls": 0, "input_tokens": 0, "output_tokens": 0,
             "starved_retries": 0}
    _lock = __import__("threading").Lock()

    def _one(prompt: str) -> str:
        # Reasoning models spend their output budget on hidden thinking first;
        # when it runs out the visible reply is EMPTY but billed in full. The
        # OpenRouter sampler below and the arena's serving harness both treat
        # that as starvation and retry once with a doubled budget; mirror it
        # here so an o-series/*-sol generator probe doesn't burn a full-price
        # rejection-sampling attempt on an empty reply that would then read as
        # an "illegal move".
        max_tokens = max_output_tokens
        starve_retry_done = False
        last_err: Exception | None = None
        for attempt in range(4):
            try:
                kwargs: dict = dict(
                    model=model,
                    input=prompt,
                    max_output_tokens=max_tokens,
                )
                if _is_reasoning_model:
                    kwargs["reasoning"] = {"effort": reasoning_effort}
                resp = client.responses.create(**kwargs)
                out_tokens = 0
                with _lock:
                    usage["calls"] += 1
                    u = getattr(resp, "usage", None)
                    if u is not None:
                        usage["input_tokens"] += getattr(u, "input_tokens", 0) or 0
                        out_tokens = getattr(u, "output_tokens", 0) or 0
                        usage["output_tokens"] += out_tokens
                text = resp.output_text or ""
                starved = not text.strip() and out_tokens > 0
                if starved and not starve_retry_done:
                    starve_retry_done = True
                    max_tokens = max_tokens * 2
                    with _lock:
                        usage["starved_retries"] += 1
                    print(f"  frontier reply starved (hidden reasoning ate the "
                          f"budget); retrying once with max_output_tokens={max_tokens}")
                    continue
                return text
            except Exception as e:
                err_str = str(e)
                # Quota / auth errors are permanent — abort the whole run rather
                # than burning retries and masking the root cause.
                if "insufficient_quota" in err_str or "invalid_api_key" in err_str:
                    raise RuntimeError(
                        f"OpenAI hard error (not retrying): {e}\n"
                        "Top up your OpenAI credits or provide a valid key."
                    ) from e
                last_err = e
                time.sleep(1.5 * (attempt + 1))
        # Exhausted retries: surface an empty completion (the caller rejects it)
        # rather than aborting a long generation over one flaky call.
        print(f"  frontier call failed after retries: {type(last_err).__name__}: {last_err}")
        return ""

    def sampler(prompts: list[str]) -> list[str]:
        if not prompts:
            return []
        with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
            return list(pool.map(_one, prompts))

    sampler.usage = usage  # cost accounting for the caller (calls + tokens)
    return sampler


def make_openrouter_sampler(
    model: str,
    workers: int = 8,
    reasoning_effort: str = "low",
    max_output_tokens: int = 2000,
) -> Callable[[list[str]], list[str]]:
    """Build a batched frontier sampler backed by OpenRouter's chat API.

    Same contract as :func:`make_openai_sampler` -- prompts in, raw completion
    texts out, order preserved, ``.usage`` attached -- so the generation and
    rejection-sampling code below cannot tell the two providers apart. This is
    the seam that lets a *chess-playing* frontier model (Claude Opus 5, which
    the arena rates well above the gpt generation that failed this lane) write
    the traces without touching the grounded prompt or the accept gates.

    Sampling knobs stay off: current Claude reasoning models reject
    ``temperature``/``top_p`` and explicit thinking budgets, so
    ``reasoning_effort`` (OpenRouter's unified parameter) is the only lever --
    see :mod:`chess_trainer.openrouter_io` for the protocol quirks.
    """
    creds = openrouter_io.credentials()
    if creds is None:
        raise RuntimeError(
            "cot_frontier_pipeline needs OpenRouter credentials to call "
            f"{model!r}. " + openrouter_io.UNAVAILABLE_MESSAGE
        )
    base_url, api_key, source = creds
    url = openrouter_io.chat_url(base_url)
    print(f"  frontier sampler: OpenRouter {model} via {source} (effort={reasoning_effort})")

    usage = {"calls": 0, "input_tokens": 0, "output_tokens": 0,
             "reasoning_tokens": 0, "cost_usd": 0.0, "starved_retries": 0}
    _lock = __import__("threading").Lock()

    def _one(prompt: str) -> str:
        # Reasoning models spend their output budget on hidden thinking first;
        # when it runs out the visible reply is EMPTY but billed in full (task
        # #427: 42/60 Opus calls at a 2000-token budget). The arena's harness
        # already treats that as starvation and retries with a doubled budget
        # (see webapp/arena.py); mirror it here so an offline generator probe
        # doesn't burn a full-price rejection-sampling attempt on an empty
        # reply that would then read as an "illegal move".
        max_tokens = max_output_tokens
        starve_retry_done = False
        last_err: Exception | None = None
        for attempt in range(4):
            payload = {
                "model": model,
                "max_tokens": max_tokens,
                "messages": [{"role": "user", "content": prompt}],
                "reasoning": {"effort": reasoning_effort},
                # Ask OpenRouter to bill the call back to us in the response, so the
                # campaign reports the real spend instead of a price-table estimate.
                "usage": {"include": True},
            }
            try:
                data = openrouter_io.request_chat(url, payload, api_key)
                choices = data.get("choices") or []
                message = (choices[0].get("message") or {}) if choices else {}
                spent = openrouter_io.usage_of(data)
                with _lock:
                    usage["calls"] += 1
                    for k, v in spent.items():
                        usage[k] += v
                text = message.get("content") or ""
                starved = not text.strip() and spent["output_tokens"] > 0
                if starved and not starve_retry_done:
                    starve_retry_done = True
                    max_tokens = max_tokens * 2
                    with _lock:
                        usage["starved_retries"] += 1
                    print(f"  frontier reply starved (hidden reasoning ate the "
                          f"budget); retrying once with max_tokens={max_tokens}")
                    continue
                return text
            except Exception as e:
                if openrouter_io.is_permanent_error(e):
                    raise RuntimeError(
                        f"OpenRouter hard error (not retrying): {e}\n"
                        "Top up Replit credits or provide a valid key."
                    ) from e
                last_err = e
                time.sleep(1.5 * (attempt + 1))
        print(f"  frontier call failed after retries: {type(last_err).__name__}: {last_err}")
        return ""

    def sampler(prompts: list[str]) -> list[str]:
        if not prompts:
            return []
        with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
            return list(pool.map(_one, prompts))

    sampler.usage = usage
    return sampler


def make_frontier_sampler(model: str | None = None, **kwargs) -> Callable[[list[str]], list[str]]:
    """The sampler for ``model``, routed by id the way the arena routes players.

    Provider-qualified ids (``anthropic/claude-opus-5``) go to OpenRouter; bare
    ids (``gpt-5.6-luna``) go to the OpenAI Responses API. Callers just set
    ``COT_FRONTIER_MODEL`` and never pick a client.
    """
    model = model or CONFIG.cot_frontier_model
    if openrouter_io.is_openrouter_model(model):
        return make_openrouter_sampler(model, **kwargs)
    return make_openai_sampler(model, **kwargs)


# --------------------------------------------------------------------------- #
# Acceptance: legal + close-to-best (grounded rejection sampling).
# --------------------------------------------------------------------------- #
def _cp_loss(
    engine,
    board: chess.Board,
    move: chess.Move,
    scored: list[sf.ScoredMove],
    best_cp: int,
    depth: int,
) -> int:
    """Centipawns the ``move`` gives up versus Stockfish's best in ``board``.

    Uses the eval already computed by the ``multipv`` search when the move is one
    of the top candidates (the common case -- a good frontier move usually is);
    otherwise it evaluates the resulting position directly. Never negative."""
    for s in scored:
        if s.move == move:
            return max(0, best_cp - s.cp)
    after = board.copy()
    after.push(move)
    cp_move = -sf.evaluate_cp(engine, after, depth=depth)
    return max(0, best_cp - cp_move)


def extract_reasoning(text: str) -> str:
    """The reasoning span of a frontier completion: everything before the first
    ``<move>`` tag, with a stray leading "Reasoning:" echo and surrounding
    whitespace removed. ``render_cot_completion`` re-normalises it into the
    canonical training target."""
    lower = text.lower()
    idx = lower.find("<move>")
    reasoning = text[:idx] if idx != -1 else text
    reasoning = reasoning.strip()
    if reasoning.lower().startswith("reasoning:"):
        reasoning = reasoning[len("reasoning:"):].strip()
    return reasoning


def _config_knobs(config: Config) -> dict:
    """Read the frontier-dataset knobs from the environment (kept out of Config so
    the dataset can be sized independently of the terse/templated pipelines)."""
    return {
        "games": int(os.environ.get("COT_FRONTIER_GAMES", "40")),
        # Position-source knobs (exposed for reuse: ply-range/blend recipes and
        # alternative position sources can size their own slices).
        "min_plies": int(os.environ.get("COT_FRONTIER_MIN_PLIES", "0")),
        "max_plies": int(os.environ.get("COT_FRONTIER_MAX_PLIES", str(config.max_plies))),
        "top_k": int(os.environ.get("COT_FRONTIER_TOP_K", "5")),
        "depth": int(os.environ.get("COT_FRONTIER_DEPTH", str(config.teacher_depth))),
        "max_cp_loss": int(os.environ.get("COT_FRONTIER_MAX_CP_LOSS", str(config.cot_frontier_max_cp_loss))),
        "attempts": int(os.environ.get("COT_FRONTIER_ATTEMPTS", "2")),
        "max_positions": int(os.environ.get("COT_FRONTIER_MAX_POSITIONS", "0")),  # 0 = no cap
        "workers": int(os.environ.get("COT_FRONTIER_WORKERS", "8")),
    }


def _collect_positions(
    engine,
    config: Config,
    seed: int,
    seen: set[str],
    knobs: dict,
) -> list[tuple[chess.Board, list[sf.ScoredMove], int, int]]:
    """Walk explore-games (same distribution as the other pipelines) and return
    new, deduplicated ``(board, scored, best_cp, ply)`` tuples with Stockfish's
    top-K analysis attached. All Stockfish work happens here, on one thread.
    Positions before ``min_plies`` are walked through but not emitted (the
    ply-range knob tasks like ply-blend recipes reuse)."""
    rng = random.Random(seed)
    out: list[tuple[chess.Board, list[sf.ScoredMove], int, int]] = []
    cap = knobs["max_positions"]
    for _game in range(knobs["games"]):
        board = chess.Board()
        for _ply in range(knobs["max_plies"]):
            if board.is_game_over():
                break
            fen = board.fen()
            if _ply >= knobs["min_plies"] and fen not in seen:
                seen.add(fen)
                scored = sf.top_moves_with_pv(engine, board, k=knobs["top_k"], depth=knobs["depth"])
                if scored:
                    out.append((board.copy(), scored, scored[0].cp, _ply))
                    if cap and len(out) >= cap:
                        return out
            board.push(data_pipeline._explore_move(engine, board, config, rng))
    return out


def generate_frontier_examples(
    engine,
    config: Config,
    seed: int,
    seen: set[str],
    sampler: Callable[[list[str]], list[str]],
    sink: Callable[[list[CoTExample]], None] | None = None,
    stats: dict | None = None,
    positions: list[tuple[chess.Board, list[sf.ScoredMove], int, int]] | None = None,
    records: list[dict] | None = None,
) -> list[CoTExample]:
    """Generate grounded, rejection-sampled frontier CoT examples.

    Positions are gathered (with Stockfish top-K) up front, then traces are
    sampled from ``sampler`` in rejection-sampling rounds: every still-pending
    position is sampled once per round (the whole batch fanned out through the
    sampler at once), each candidate is graded against Stockfish, and only the
    legal, close-to-best ones are accepted. Pending positions are re-sampled for
    up to ``attempts`` rounds. Returns all accepted examples.

    If ``sink`` is given it is called with each round's *newly* accepted examples
    as soon as that round is graded, so a long run persists incrementally and a
    timeout mid-run keeps the rounds already completed.

    If ``stats`` (a dict) is given it is filled in place with acceptance/cost
    accounting: positions attempted, sampler calls, accepted count, and the
    sampler's token usage when it exposes a ``usage`` attribute.

    ``positions`` overrides the default explore-game walk with a caller-supplied
    ``(board, scored, best_cp, ply)`` list -- how a *paired* comparison generates
    traces on someone else's positions (e.g. the commentary slice's FENs) instead
    of its own sample. ``records``, when given, is appended with one dict per
    position per round -- legality, the graded cp loss and the raw text, kept or
    not -- which is the only way to see the ungated move quality that acceptance
    filtering would otherwise hide."""
    knobs = _config_knobs(config)
    if positions is None:
        positions = _collect_positions(engine, config, seed, seen, knobs)
    print(f"Frontier generation: {len(positions)} new positions to attempt.", flush=True)

    accepted: list[CoTExample] = []
    calls = 0
    pending = list(positions)
    for rnd in range(max(1, knobs["attempts"])):
        if not pending:
            break
        prompts = [_frontier_prompt(b) for (b, _s, _bc, _p) in pending]
        texts = sampler(prompts)
        calls += len(prompts)
        if len(texts) != len(pending):
            raise ValueError(f"sampler returned {len(texts)} texts for {len(pending)} prompts")

        round_accepted: list[CoTExample] = []
        still: list[tuple[chess.Board, list[sf.ScoredMove], int, int]] = []
        for (board, scored, best_cp, ply), text in zip(pending, texts):
            record: dict | None = None
            if records is not None:
                record = {"fen": board.fen(), "ply": ply, "round": rnd + 1,
                          "legal": False, "cp_loss": None, "move": None,
                          "accepted": False, "text": text}
                records.append(record)
            parsed = chess_core.parse_cot_move(text, board)
            if not (parsed.legal and parsed.move is not None):
                still.append((board, scored, best_cp, ply))
                continue
            loss = _cp_loss(engine, board, parsed.move, scored, best_cp, knobs["depth"])
            if record is not None:
                record.update(legal=True, cp_loss=loss, move=parsed.move.uci())
            if loss > knobs["max_cp_loss"] and parsed.move != scored[0].move:
                still.append((board, scored, best_cp, ply))
                continue
            reasoning = extract_reasoning(text)
            if not reasoning:
                still.append((board, scored, best_cp, ply))
                continue
            if record is not None:
                record["accepted"] = True
            round_accepted.append(
                CoTExample(
                    prompt=chess_core.render_prompt(board, cot=True),
                    completion=chess_core.render_cot_completion(reasoning, parsed.move),
                    best_move=parsed.move.uci(),
                    fen=board.fen(),
                    ply=ply,
                )
            )
        accepted.extend(round_accepted)
        if sink and round_accepted:
            sink(round_accepted)
        print(
            f"  round {rnd + 1}: accepted {len(accepted)} / {len(positions)} "
            f"(retrying {len(still)})",
            flush=True,
        )
        pending = still

    if stats is not None:
        stats.update({
            "positions": len(positions),
            "accepted": len(accepted),
            "prompts_sent": calls,
            "acceptance_rate": round(len(accepted) / max(1, len(positions)), 4),
        })
        usage = getattr(sampler, "usage", None)
        if usage:
            stats["usage"] = dict(usage)
    return accepted


def build_frontier_dataset(
    config: Config = CONFIG,
    out_path: str = DEFAULT_FRONTIER_DATASET_PATH,
    seed: int | None = None,
    append: bool = True,
    sampler: Callable[[list[str]], list[str]] | None = None,
) -> int:
    """Generate a frontier CoT dataset and (by default) *append* it to ``out_path``
    with dedup by FEN across prior chunks. Returns the number of rows added.

    ``sampler`` defaults to the OpenAI Responses-API sampler; inject a fake to
    generate offline (tests)."""
    if seed is None:
        seed = int(os.environ.get("GEN_SEED", "0"))
    knobs = _config_knobs(config)
    if sampler is None:
        sampler = make_frontier_sampler(config.cot_frontier_model, workers=knobs["workers"])

    seen = _load_seen_fens(out_path) if append else set()
    if append and seen:
        print(f"Existing frontier dataset: {len(seen)} unique FENs in {out_path}")

    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    # Persist incrementally (append + flush per round) so a long, chunked run keeps
    # every completed round even if a later one is interrupted by a timeout.
    mode = "a" if append else "w"
    out = open(out_path, mode)

    def _sink(rows: list[CoTExample]) -> None:
        for ex in rows:
            out.write(ex.to_json() + "\n")
        out.flush()

    try:
        with sf.open_engine() as engine:
            examples = generate_frontier_examples(engine, config, seed, seen, sampler, sink=_sink)
    finally:
        out.close()
    print(f"Frontier dataset: added {len(examples)} traces to {out_path}")
    return len(examples)


if __name__ == "__main__":
    seed = int(os.environ.get("GEN_SEED", "0"))
    print(f"Building frontier CoT SFT dataset: seed={seed} model={CONFIG.cot_frontier_model}")
    build_frontier_dataset(CONFIG, seed=seed)
    rows = data_pipeline.load_dataset(DEFAULT_FRONTIER_DATASET_PATH)
    for i, row in enumerate(rows[:2]):
        print(f"\nEXAMPLE {i}")
        print(row["prompt"])
        print("completion:", repr(row["completion"]))
    print(f"\nTotal traces in dataset: {len(rows)}")
