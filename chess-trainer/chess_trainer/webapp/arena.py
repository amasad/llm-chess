"""
arena -- exhibition ring: anything vs. anything, move by move
=============================================================

The arena started as a single hardwired matchup ("our engine vs. GPT") to
*show* the walkthrough's headline fight instead of asserting it. It is now a
general exhibition ring: each side of a game is a **participant** --

* ``engine``    -- our fine-tuned model at any registered checkpoint (the
  shipped decoding policy, including the never-forfeit constrained rescue),
* ``gpt``       -- an OpenAI chat model with the illegal-move retry loop,
* ``claude``    -- an Anthropic model through Replit's AI gateway (same retry
  loop, same rate budget, same honesty flags; no personal Anthropic key),
* ``stockfish`` -- real Stockfish at a preset strength (the same
  ``stockfish_engine`` the training/benchmark code uses; the weakest presets
  reuse the Elo ladder's calibrated random-move-mixing rungs, because a
  node-starved Skill 0 is still ~1310 Elo).

Design choices, mirroring ``server.py``:

* **Stateless stepping.** There is no server-side game session. Each
  ``POST /engine/arena/step`` carries the full UCI history plus both
  participant specs and plays exactly one ply for the side to move. The
  browser drives the loop, so pausing, resuming, or refreshing mid-game can
  never desync or leak sessions.
* **The server is the rules authority.** python-chess validates every move.
* **Honest bookkeeping.** A chat LLM gets up to ``ARENA_GPT_ATTEMPTS`` tries
  per move (with the illegal attempt quoted back and legal moves listed); if
  all fail we play a random legal move and *say so* (``source: "fallback"``).
  Our engine's sampling likewise reports when it fell back. Stockfish never
  plays an illegal move. The UI can then show exactly how much of each side's
  play was rescued -- the same honesty rule the benchmarks follow.
* **Fair inputs.** Every chat LLM sees the exact same prompt text our model is
  trained on (move history + FEN + "reply in UCI"), plus standard chat
  framing -- GPT and Claude get byte-identical prompts, retry text, attempt
  budget and per-minute rate budget, so a matchup compares models, not
  harnesses.
"""

from __future__ import annotations

import json
import os
import random
import threading
import time
import uuid
from collections import OrderedDict, deque
from dataclasses import dataclass
from typing import Callable, Literal

import chess
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from chess_trainer import chess_core
from chess_trainer import openrouter_io
from chess_trainer.config import CONFIG

# GPT gets this many total attempts per move (first try + corrections).
ARENA_GPT_ATTEMPTS = int(os.environ.get("ARENA_GPT_ATTEMPTS", "3"))
# Reasoning models spend output tokens thinking before the visible reply, so
# the budget must comfortably exceed the ~5 characters of UCI we ask for.
ARENA_GPT_MAX_OUTPUT_TOKENS = int(os.environ.get("ARENA_GPT_MAX_OUTPUT_TOKENS", "1200"))
# Default ply cap: long enough for real endgames, short enough to bound cost.
ARENA_DEFAULT_MAX_PLIES = int(os.environ.get("ARENA_MAX_PLIES", "200"))
# How many legal moves we quote back to GPT after an illegal attempt.
_LEGAL_HINT_CAP = 24
# Global cap on *LLM* steps per minute, shared by every paid chat participant
# (GPT and Claude draw from the same budget -- both spend real money and the
# endpoint is unauthenticated, like the rest of the dev engine server). This
# bounds the worst case if someone scripts the endpoint. A live game makes one
# LLM call every few seconds, so the default never throttles honest viewing.
# ``ARENA_GPT_RATE_PER_MIN`` is still honored as the legacy name.
ARENA_LLM_RATE_PER_MIN = int(
    os.environ.get("ARENA_LLM_RATE_PER_MIN")
    or os.environ.get("ARENA_GPT_RATE_PER_MIN", "30")
)
_llm_step_times: deque[float] = deque()
_rate_lock = threading.Lock()


def _check_llm_rate() -> None:
    """Sliding-window limiter for paid LLM steps (GPT *and* Claude share one
    budget); raises 429 when exhausted."""
    now = time.monotonic()
    with _rate_lock:
        while _llm_step_times and now - _llm_step_times[0] > 60.0:
            _llm_step_times.popleft()
        if len(_llm_step_times) >= ARENA_LLM_RATE_PER_MIN:
            raise HTTPException(
                status_code=429,
                detail="LLM move rate limit reached; wait a moment and resume.",
            )
        _llm_step_times.append(now)

# --------------------------------------------------------------------------- #
# GPT harness (task #321)
# --------------------------------------------------------------------------- #
# GPT used to play through the *worst possible* harness: every ply a fresh
# stateless Responses call, reasoning discarded each move, no reasoning-effort
# setting, and a token budget a reasoning model can burn entirely on hidden
# thinking -- an empty visible reply then counted as an "illegal" attempt and,
# after 3 of those, a RANDOM move played on GPT's behalf. Per OpenAI's ARC-AGI-3
# writeup, chain carry-over + effort alone can move long-horizon scores a lot.
# The improved harness therefore:
#   * chains responses within a game (previous_response_id), capped per game;
#   * applies a configurable reasoning effort, only to models that accept it;
#   * detects reasoning-token starvation (empty text, tokens spent) and retries
#     with a doubled budget instead of burning an illegal-move attempt.
# ``ARENA_GPT_HARNESS=legacy`` restores the old behavior exactly -- that is the
# control arm of the harness A/B (see gpt_elo.py).

# Chain responses within a game (previous_response_id) unless disabled.
ARENA_GPT_CHAIN = os.environ.get("ARENA_GPT_CHAIN", "1") == "1"
# Reset the chain after this many chained calls in one game (cost bound: a
# runaway chain re-bills accumulated reasoning context every call).
ARENA_GPT_CHAIN_CAP = int(os.environ.get("ARENA_GPT_CHAIN_CAP", "60"))
# Reasoning effort for models that accept it ("" = never send the parameter).
ARENA_GPT_REASONING_EFFORT = os.environ.get("ARENA_GPT_REASONING_EFFORT", "medium")
# Starvation retries per move: empty visible reply with output tokens spent
# doubles the budget (up to 2^retries * base) instead of counting an attempt.
ARENA_GPT_STARVE_RETRIES = int(os.environ.get("ARENA_GPT_STARVE_RETRIES", "2"))
# "improved" (default) or "legacy" (the old stateless harness, for the A/B).
ARENA_GPT_HARNESS = os.environ.get("ARENA_GPT_HARNESS", "improved")


@dataclass
class GptReply:
    """One completer call's result. Plain-string completers (tests, legacy)
    are normalised into this."""

    text: str
    response_id: str | None = None
    input_tokens: int = 0
    output_tokens: int = 0
    starved: bool = False  # empty visible text but output tokens were spent


@dataclass
class GptHarnessConfig:
    """How the GPT participant talks to the API. ``legacy()`` reproduces the
    pre-#321 harness exactly (the A/B control)."""

    chain: bool = True
    chain_cap: int = 60
    reasoning_effort: str | None = "medium"
    starve_retries: int = 2
    max_output_tokens: int = 1200
    attempts: int = 3

    @classmethod
    def from_env(cls, reasoning_effort: str | None = None) -> "GptHarnessConfig":
        if ARENA_GPT_HARNESS == "legacy":
            return cls.legacy()
        effort = reasoning_effort if reasoning_effort is not None else ARENA_GPT_REASONING_EFFORT
        return cls(
            chain=ARENA_GPT_CHAIN,
            chain_cap=ARENA_GPT_CHAIN_CAP,
            reasoning_effort=effort or None,
            starve_retries=ARENA_GPT_STARVE_RETRIES,
            max_output_tokens=ARENA_GPT_MAX_OUTPUT_TOKENS,
            attempts=ARENA_GPT_ATTEMPTS,
        )

    @classmethod
    def legacy(cls) -> "GptHarnessConfig":
        return cls(
            chain=False,
            reasoning_effort=None,
            starve_retries=0,
            max_output_tokens=ARENA_GPT_MAX_OUTPUT_TOKENS,
            attempts=ARENA_GPT_ATTEMPTS,
        )


def supports_reasoning(model: str) -> bool:
    """Whether the model accepts the ``reasoning`` parameter. Same heuristic as
    the frontier-trace pipeline: o-series and *-sol thinking models do;
    standard GPT models reject it with a 400."""
    return model.startswith("o") or model.endswith("-sol") or "-o" in model


# Models observed to 400 on a parameter at runtime -- never send it again.
_NO_REASONING: set[str] = set()
_NO_CHAIN: set[str] = set()

# Chain cache: (model, uci-history-after-a-GPT-move) -> (response_id, chain_len).
# The arena is stateless per HTTP step, so the chain handle lives here, keyed by
# the exact position GPT last moved into; the next step for that game looks up
# history[:-1] (the opponent has moved exactly once in between). A cache miss
# just means a fresh stateless call -- pause/refresh can never break a game.
_CHAIN_CACHE: OrderedDict[tuple[str, tuple[str, ...]], tuple[str, int]] = OrderedDict()
_CHAIN_CACHE_CAP = 512
_chain_lock = threading.Lock()


def _chain_get(model: str, history: tuple[str, ...]) -> tuple[str, int] | None:
    with _chain_lock:
        val = _CHAIN_CACHE.get((model, history))
        if val is not None:
            _CHAIN_CACHE.move_to_end((model, history))
        return val


def _chain_put(model: str, history: tuple[str, ...], response_id: str, length: int) -> None:
    with _chain_lock:
        _CHAIN_CACHE[(model, history)] = (response_id, length)
        _CHAIN_CACHE.move_to_end((model, history))
        while len(_CHAIN_CACHE) > _CHAIN_CACHE_CAP:
            _CHAIN_CACHE.popitem(last=False)


# The type of a "completer": (model, prompt, **kwargs) -> GptReply | str. The
# default talks to OpenAI; tests inject a fake (plain (model, prompt) -> str
# completers are still accepted and normalised).
Completer = Callable[..., "GptReply | str"]

_OPENAI_CLIENT = None  # created lazily, reused across requests


def _default_models() -> list[str]:
    """GPT models offered in the UI. ``ARENA_GPT_MODELS`` (comma-separated)
    overrides; the first entry is the default. We default to the frontier
    model the CoT trace pipeline already uses successfully with this key,
    plus a small cheap fallback."""
    raw = os.environ.get("ARENA_GPT_MODELS")
    if raw:
        models = [m.strip() for m in raw.split(",") if m.strip()]
        if models:
            return models
    models = [CONFIG.cot_frontier_model, "gpt-5.6-sol", "gpt-5.6-luna"]
    return list(dict.fromkeys(models))  # dedupe, keep order


def _openai_complete(
    model: str,
    prompt: str,
    *,
    previous_response_id: str | None = None,
    max_output_tokens: int | None = None,
    reasoning_effort: str | None = None,
) -> GptReply:
    """One shot against the OpenAI Responses API (the call pattern proven by
    the frontier-trace pipeline), now harness-aware:

    * ``previous_response_id`` chains the model's own reasoning across moves
      (``store=True`` so the next step can chain onto this reply);
    * ``reasoning_effort`` is sent only to models that accept it;
    * a parameter the model 400s on is dropped, remembered, and the call
      retried once -- no hard regression on models without the feature;
    * an empty visible reply with output tokens spent is flagged ``starved``
      (hidden reasoning ate the whole budget) so the caller can grow the
      budget instead of scoring an illegal move.
    """
    global _OPENAI_CLIENT
    from openai import OpenAI  # lazy: only needed when an arena game runs

    if _OPENAI_CLIENT is None:
        _OPENAI_CLIENT = OpenAI(timeout=120.0)

    kwargs: dict = dict(
        model=model,
        input=prompt,
        max_output_tokens=max_output_tokens or ARENA_GPT_MAX_OUTPUT_TOKENS,
    )
    if reasoning_effort and supports_reasoning(model) and model not in _NO_REASONING:
        kwargs["reasoning"] = {"effort": reasoning_effort}
    if previous_response_id and model not in _NO_CHAIN:
        kwargs["previous_response_id"] = previous_response_id
        kwargs["store"] = True
    elif previous_response_id is not None or (
        ARENA_GPT_HARNESS != "legacy" and ARENA_GPT_CHAIN and model not in _NO_CHAIN
    ):
        # A chain is (or may soon be) wanted: store so the next move can chain.
        kwargs["store"] = True

    for _ in range(3):  # at most: drop reasoning, drop chain, final call
        try:
            resp = _OPENAI_CLIENT.responses.create(**kwargs)
            break
        except Exception as exc:
            msg = str(exc)
            if "reasoning" in kwargs and ("reasoning" in msg and "400" in msg or "Unsupported parameter" in msg and "reasoning" in msg):
                _NO_REASONING.add(model)
                kwargs.pop("reasoning")
                continue
            if "previous_response_id" in kwargs and (
                "previous_response_id" in msg or "store" in msg
            ):
                _NO_CHAIN.add(model)
                kwargs.pop("previous_response_id")
                kwargs.pop("store", None)
                continue
            raise
    text = resp.output_text or ""
    usage = getattr(resp, "usage", None)
    out_toks = getattr(usage, "output_tokens", 0) or 0
    return GptReply(
        text=text,
        response_id=getattr(resp, "id", None),
        input_tokens=getattr(usage, "input_tokens", 0) or 0,
        output_tokens=out_toks,
        starved=not text.strip() and out_toks > 0,
    )


def _gpt_prompt(board: chess.Board, failed: list[str]) -> str:
    """The prompt every chat participant sees (GPT and Claude get identical
    text): chat framing + the exact terse prompt our model is trained on, plus
    (on retries) the illegal attempts and a legal-move list."""
    parts = [
        "You are playing a game of chess. Reply with exactly one legal move in "
        "UCI notation (for example e2e4 or e7e8q). Reply with the move only -- "
        "no commentary.",
        "",
        chess_core.render_prompt(board),
    ]
    if failed:
        legal = [m.uci() for m in board.legal_moves]
        random.shuffle(legal)  # don't bias retries toward a1-side moves
        shown = ", ".join(sorted(legal[:_LEGAL_HINT_CAP]))
        parts += [
            "",
            f"Your previous attempt(s) were illegal in this position: {', '.join(failed)}.",
            f"Choose one of these legal moves instead: {shown}.",
        ]
    return "\n".join(parts)


@dataclass
class GptMoveResult:
    move: chess.Move
    source: str  # "model" | "fallback"
    attempts: int  # completer calls made (incl. starvation re-asks)
    detail: str | None
    chained: bool = False  # this move continued a reasoning chain
    input_tokens: int = 0
    output_tokens: int = 0


def _call_completer(completer: Completer, model: str, prompt: str, **kwargs) -> GptReply:
    """Call a completer, tolerating plain ``(model, prompt) -> str`` fakes."""
    try:
        reply = completer(model, prompt, **kwargs)
    except TypeError:
        reply = completer(model, prompt)
    if isinstance(reply, GptReply):
        return reply
    return GptReply(text=reply or "")


def _gpt_move(
    board: chess.Board,
    model: str,
    completer: Completer,
    history: list[str] | None = None,
    cfg: GptHarnessConfig | None = None,
) -> GptMoveResult:
    """Ask a chat model (GPT or Claude) for a move, retrying with feedback on
    illegal attempts. The completer is the only provider-specific part.

    Harness behavior (``cfg``):
    * **chaining** -- the model's previous move of this game left a state
      handle in the chain cache (keyed by the history right after that move);
      we pass it as ``previous_response_id`` so the model keeps its own thread
      across moves (an OpenAI response id, or a Claude transcript handle), and
      store the new handle for the next move (reset past ``chain_cap``).
    * **starvation** -- an empty reply with output tokens spent means hidden
      reasoning consumed the budget: re-ask with a doubled budget (up to
      ``starve_retries`` times) *without* burning an illegal-move attempt.
    * exhausted attempts / API errors still yield the honest random-legal
      ``fallback``.
    """
    cfg = cfg or GptHarnessConfig.from_env()
    history = list(history or [m.uci() for m in board.move_stack])

    prev_id: str | None = None
    chain_len = 0
    if cfg.chain and history:
        got = _chain_get(model, tuple(history[:-1]))
        if got is not None:
            prev_id, chain_len = got
            if chain_len >= cfg.chain_cap:  # bounded cost: start a fresh chain
                prev_id, chain_len = None, 0

    failed: list[str] = []
    detail: str | None = None
    attempts = 0
    illegal_tries = 0
    starves_left = max(0, cfg.starve_retries)
    budget = cfg.max_output_tokens
    chained = prev_id is not None
    in_toks = out_toks = 0

    while illegal_tries < max(1, cfg.attempts):
        attempts += 1
        try:
            reply = _call_completer(
                completer,
                model,
                _gpt_prompt(board, failed),
                previous_response_id=prev_id,
                max_output_tokens=budget,
                reasoning_effort=cfg.reasoning_effort,
            )
        except Exception as exc:  # API/network trouble must not kill the game
            detail = f"API error: {exc}"
            break
        in_toks += reply.input_tokens
        out_toks += reply.output_tokens
        if cfg.chain and reply.response_id:
            # Later calls chain onto the newest response (keeps the model's
            # view of its own illegal attempt / starvation in context).
            prev_id = reply.response_id
            chain_len += 1
        if reply.starved and starves_left > 0:
            # Token starvation is a harness failure, not an illegal move.
            starves_left -= 1
            budget = min(budget * 2, cfg.max_output_tokens * 8)
            detail = f"reasoning-token starvation; retrying with budget {budget}"
            continue
        parsed = chess_core.parse_model_move(reply.text, board)
        if parsed.legal and parsed.move is not None:
            if cfg.chain and prev_id and chain_len < cfg.chain_cap:
                _chain_put(model, tuple(history + [parsed.move.uci()]), prev_id, chain_len)
            return GptMoveResult(
                parsed.move, "model", attempts, None,
                chained=chained, input_tokens=in_toks, output_tokens=out_toks,
            )
        illegal_tries += 1
        token = (parsed.raw or reply.text or "").strip().split()[:1]
        failed.append(token[0] if token else "(empty reply)")
        detail = f"illegal reply: {failed[-1]}"
    return GptMoveResult(
        random.choice(list(board.legal_moves)), "fallback", attempts, detail,
        chained=chained, input_tokens=in_toks, output_tokens=out_toks,
    )


# --------------------------------------------------------------------------- #
# Claude participant (task #413)
# --------------------------------------------------------------------------- #
# Claude plays through Replit's AI gateway -- an Anthropic-compatible proxy
# whose credentials are provisioned for the repl, so no personal Anthropic key
# is needed (calls are billed to Replit credits). The gateway's env contract is
# the same pair the frontier-trace pipeline already uses for OpenAI:
# ``AI_INTEGRATIONS_ANTHROPIC_BASE_URL`` + ``AI_INTEGRATIONS_ANTHROPIC_API_KEY``.
# A personal ``ANTHROPIC_API_KEY`` is accepted as a second precedence (same
# order ``cot_frontier_pipeline`` uses); with neither, the participant fails
# loudly -- /config reports it unavailable and a step 503s rather than quietly
# feeding the arena random "Claude" moves.
#
# Everything else is deliberately the GPT harness, unchanged: the same prompt
# text, the same illegal-move retry loop with quoted-back legal moves, the same
# starvation handling, the same random-legal ``fallback`` bookkeeping and the
# same per-minute rate budget. The one genuine API difference is state: the
# Messages API has no ``previous_response_id``, so carry-over means resending
# the conversation. The completer therefore hands the shared harness an opaque
# transcript *handle* in the ``response_id`` slot -- chaining, the per-game
# chain cap and the chain cache all work untouched (see ``_gpt_move``).

# Models the gateway exposes (Opus first: the arena's headline matchup). The
# gateway serves this list only -- an unlisted model 404s -- so
# ``ARENA_CLAUDE_MODELS`` (comma-separated) is the override for when the
# gateway's catalog moves on. The first entry is the UI default.
_GATEWAY_CLAUDE_MODELS = [
    "claude-opus-4-7",
    "claude-opus-4-6",
    "claude-opus-4-5",
    "claude-opus-4-1",
    "claude-sonnet-4-6",
    "claude-sonnet-4-5",
    "claude-haiku-4-5",
]
# Thinking models spend output tokens before the visible reply and the gateway
# runs Opus with adaptive thinking, so the budget must comfortably exceed the
# ~5 characters of UCI we ask for (8192 is the gateway skill's floor).
ARENA_CLAUDE_MAX_OUTPUT_TOKENS = int(
    os.environ.get("ARENA_CLAUDE_MAX_OUTPUT_TOKENS", "8192")
)
ARENA_CLAUDE_TIMEOUT = float(os.environ.get("ARENA_CLAUDE_TIMEOUT", "120"))
# Pinned Messages API version (the gateway forwards this header verbatim).
ANTHROPIC_VERSION = os.environ.get("ANTHROPIC_VERSION", "2023-06-01")
# Hard cap on a carried transcript: one game of chained moves stays cheap, but
# a long game must not re-bill an unbounded history every call.
_CLAUDE_TRANSCRIPT_MSG_CAP = int(os.environ.get("ARENA_CLAUDE_TRANSCRIPT_MSGS", "40"))
_CLAUDE_TRANSCRIPT_STORE_CAP = 512

CLAUDE_UNAVAILABLE_MESSAGE = (
    "Claude is not configured: set up Replit's Anthropic AI integration so "
    "AI_INTEGRATIONS_ANTHROPIC_BASE_URL and AI_INTEGRATIONS_ANTHROPIC_API_KEY "
    "are present (no personal key needed), or set ANTHROPIC_API_KEY."
)


def _anthropic_credentials() -> tuple[str, str, str] | None:
    """``(base_url, api_key, source)`` for the Anthropic Messages API, or None.

    Precedence mirrors ``cot_frontier_pipeline.make_openai_sampler``: Replit's
    AI gateway first (no personal key, billed to Replit credits), a personal
    ``ANTHROPIC_API_KEY`` second.
    """
    base = os.environ.get("AI_INTEGRATIONS_ANTHROPIC_BASE_URL", "").strip()
    key = os.environ.get("AI_INTEGRATIONS_ANTHROPIC_API_KEY", "").strip()
    if base and key:
        return base, key, "replit-ai-gateway"
    user_key = os.environ.get("ANTHROPIC_API_KEY", "").strip()
    if user_key:
        return "https://api.anthropic.com", user_key, "anthropic-api-key"
    return None


def claude_available() -> bool:
    """Whether a Claude participant can actually play right now."""
    return _anthropic_credentials() is not None


def _default_claude_models() -> list[str]:
    """Claude models offered in the UI; first entry is the default."""
    raw = os.environ.get("ARENA_CLAUDE_MODELS")
    if raw:
        models = [m.strip() for m in raw.split(",") if m.strip()]
        if models:
            return list(dict.fromkeys(models))
    return list(_GATEWAY_CLAUDE_MODELS)


def claude_harness_config(
    reasoning_effort: str | None = None, *, openrouter: bool = False
) -> GptHarnessConfig:
    """The GPT harness, retargeted at Claude: same attempts, same chaining and
    starvation policy, Anthropic's larger output budget.

    Reasoning effort differs by provider: the Anthropic gateway's Messages API
    has no effort parameter (thinking is adaptive; explicit budgets 400 on
    Opus), so gateway models never send one. OpenRouter exposes the unified
    ``reasoning: {"effort": ...}`` knob (verified live on Opus 5: reasoning
    tokens spent, clean UCI reply), so OpenRouter Claudes get the same default
    effort as GPT reasoning models -- optimizing the opponent is what makes a
    loss against it meaningful."""
    cfg = GptHarnessConfig.from_env(reasoning_effort=reasoning_effort)
    cfg.max_output_tokens = ARENA_CLAUDE_MAX_OUTPUT_TOKENS
    if not openrouter:
        cfg.reasoning_effort = None
    return cfg


# Transcript store: handle -> the message list that produced it. The handle is
# what the shared harness carries as ``previous_response_id``.
_CLAUDE_TRANSCRIPTS: OrderedDict[str, list[dict]] = OrderedDict()
_claude_lock = threading.Lock()


def _transcript_get(handle: str | None) -> list[dict]:
    if not handle:
        return []
    with _claude_lock:
        msgs = _CLAUDE_TRANSCRIPTS.get(handle)
        if msgs is None:
            return []
        _CLAUDE_TRANSCRIPTS.move_to_end(handle)
        return list(msgs)


def _transcript_put(messages: list[dict]) -> str:
    handle = f"claude-{uuid.uuid4().hex}"
    with _claude_lock:
        _CLAUDE_TRANSCRIPTS[handle] = list(messages)
        while len(_CLAUDE_TRANSCRIPTS) > _CLAUDE_TRANSCRIPT_STORE_CAP:
            _CLAUDE_TRANSCRIPTS.popitem(last=False)
    return handle


def _trim_transcript(messages: list[dict]) -> list[dict]:
    """Keep the tail within the message cap, and keep it a valid conversation
    (the Messages API requires the first message to be the user's)."""
    if len(messages) > _CLAUDE_TRANSCRIPT_MSG_CAP:
        messages = messages[-_CLAUDE_TRANSCRIPT_MSG_CAP:]
    while messages and messages[0].get("role") != "user":
        messages = messages[1:]
    return messages


def _anthropic_messages_url(base_url: str) -> str:
    """Full Messages endpoint for a base URL, however the gateway spells it
    (``.../anthropic``, ``.../anthropic/v1`` and a trailing slash all work --
    the same normalisation the Anthropic SDK's ``base_url`` does)."""
    base = base_url.rstrip("/")
    if base.endswith("/v1/messages"):
        return base
    if base.endswith("/v1"):
        return f"{base}/messages"
    return f"{base}/v1/messages"


def _anthropic_request(url: str, payload: dict, api_key: str, timeout: float) -> dict:
    """POST one Messages request. Isolated so tests can stub the network.

    Uses urllib rather than the ``anthropic`` SDK on purpose: the engine server
    needs one plain JSON POST, and installing a package here would restart every
    workflow in the repl (including long training runs).
    """
    import urllib.error
    import urllib.request

    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode(),
        headers={
            "content-type": "application/json",
            "accept": "application/json",
            "x-api-key": api_key,
            "anthropic-version": ANTHROPIC_VERSION,
        },
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode())
    except urllib.error.HTTPError as exc:  # surface the API's own complaint
        body = ""
        try:
            body = exc.read().decode()[:400]
        except Exception:
            pass
        raise RuntimeError(f"Anthropic {exc.code}: {body or exc.reason}") from exc


def _anthropic_complete(
    model: str,
    prompt: str,
    *,
    previous_response_id: str | None = None,
    max_output_tokens: int | None = None,
    reasoning_effort: str | None = None,  # accepted for harness parity; unused
) -> GptReply:
    """One shot against the Anthropic Messages API through Replit's gateway.

    ``previous_response_id`` is a transcript handle from an earlier call of the
    same game: the model's own prior replies are resent so it keeps its thread
    (the Messages API's equivalent of OpenAI's response chaining), and the new
    handle comes back in ``response_id`` for the next move.

    Nothing else is sent. In particular ``temperature``/``top_p``/``top_k`` are
    omitted (deprecated on current Opus -- a non-default value is a 400) and no
    explicit thinking budget is set (unsupported; thinking is adaptive), so a
    reply that spends its whole budget on hidden thinking comes back empty and
    is flagged ``starved`` for the shared harness to re-ask with a bigger one.
    """
    creds = _anthropic_credentials()
    if creds is None:
        raise RuntimeError(CLAUDE_UNAVAILABLE_MESSAGE)
    base_url, api_key, _source = creds

    messages = _trim_transcript(
        _transcript_get(previous_response_id) + [{"role": "user", "content": prompt}]
    )
    payload = {
        "model": model,
        "max_tokens": max_output_tokens or ARENA_CLAUDE_MAX_OUTPUT_TOKENS,
        "messages": messages,
    }
    data = _anthropic_request(
        _anthropic_messages_url(base_url), payload, api_key, ARENA_CLAUDE_TIMEOUT
    )

    text = "".join(
        block.get("text") or ""
        for block in (data.get("content") or [])
        if isinstance(block, dict) and block.get("type") == "text"
    )
    usage = data.get("usage") or {}
    in_toks = int(usage.get("input_tokens") or 0)
    out_toks = int(usage.get("output_tokens") or 0)

    # Only a reply with visible text extends the transcript; an empty
    # (starved) one leaves the handle where it was, so the retry re-asks from
    # the same conversation instead of stacking duplicate user turns.
    handle = previous_response_id
    if text.strip():
        handle = _transcript_put(messages + [{"role": "assistant", "content": text}])
    return GptReply(
        text=text,
        response_id=handle,
        input_tokens=in_toks,
        output_tokens=out_toks,
        starved=not text.strip() and out_toks > 0,
    )


# --------------------------------------------------------------------------- #
# Claude via OpenRouter (Opus 5 / Fable 5)
# --------------------------------------------------------------------------- #
# The Anthropic gateway's catalog tops out at Opus 4.7; the newer Claude
# generations (Opus 5, Fable 5) are served by OpenRouter, which Replit also
# proxies (``AI_INTEGRATIONS_OPENROUTER_BASE_URL``/``_API_KEY``, billed to
# Replit credits; a personal ``OPENROUTER_API_KEY`` is the second precedence).
# OpenRouter speaks the OpenAI chat-completions protocol, which -- like the
# Messages API -- is stateless, so these models reuse the exact same
# transcript-handle chaining, retry loop, honesty flags and shared rate budget
# as the gateway Claudes. Routing is by model id: provider-qualified ids
# (``anthropic/claude-opus-5``) go to OpenRouter, bare ids to the gateway.
_OPENROUTER_CLAUDE_MODELS = [
    "anthropic/claude-opus-5",
    "anthropic/claude-fable-5",
    "anthropic/claude-opus-5-fast",
]
ARENA_OPENROUTER_TIMEOUT = float(os.environ.get("ARENA_OPENROUTER_TIMEOUT", "180"))

OPENROUTER_UNAVAILABLE_MESSAGE = (
    "This Claude model is served via OpenRouter, which is not configured: set "
    "up Replit's OpenRouter AI integration so AI_INTEGRATIONS_OPENROUTER_BASE_URL "
    "and AI_INTEGRATIONS_OPENROUTER_API_KEY are present (no personal key "
    "needed), or set OPENROUTER_API_KEY."
)


def _openrouter_credentials() -> tuple[str, str, str] | None:
    """``(base_url, api_key, source)`` for OpenRouter, or None.

    Same precedence shape as ``_anthropic_credentials``: Replit's AI gateway
    first, a personal ``OPENROUTER_API_KEY`` second.
    """
    return openrouter_io.credentials()


def openrouter_available() -> bool:
    """Whether the OpenRouter-served Claude models can actually play."""
    return openrouter_io.available()


def _openrouter_claude_models() -> list[str]:
    """OpenRouter-served Claude models offered in the UI (first = default)."""
    raw = os.environ.get("ARENA_OPENROUTER_CLAUDE_MODELS")
    if raw:
        models = [m.strip() for m in raw.split(",") if m.strip()]
        if models:
            return list(dict.fromkeys(models))
    return list(_OPENROUTER_CLAUDE_MODELS)


def is_openrouter_model(model: str) -> bool:
    """Provider-qualified ids (``anthropic/claude-opus-5``) route to OpenRouter."""
    return openrouter_io.is_openrouter_model(model)


def _openrouter_chat_url(base_url: str) -> str:
    """Full chat-completions endpoint, however the base URL is spelled."""
    return openrouter_io.chat_url(base_url)


def _openrouter_request(url: str, payload: dict, api_key: str, timeout: float) -> dict:
    """POST one chat-completions request. Isolated so tests can stub the network."""
    return openrouter_io.request_chat(url, payload, api_key, timeout)


def _openrouter_complete(
    model: str,
    prompt: str,
    *,
    previous_response_id: str | None = None,
    max_output_tokens: int | None = None,
    reasoning_effort: str | None = None,
) -> GptReply:
    """One shot against OpenRouter's chat-completions API.

    Identical contract to ``_anthropic_complete``: ``previous_response_id`` is
    a transcript handle (chat completions are stateless too), and a reply whose
    whole budget went to hidden reasoning comes back empty and is flagged
    ``starved``. ``reasoning_effort`` maps to OpenRouter's unified
    ``reasoning`` parameter (thinking happens server-side; only the visible
    answer joins the transcript -- chat completions cannot replay traces).
    """
    creds = _openrouter_credentials()
    if creds is None:
        raise RuntimeError(OPENROUTER_UNAVAILABLE_MESSAGE)
    base_url, api_key, _source = creds

    messages = _trim_transcript(
        _transcript_get(previous_response_id) + [{"role": "user", "content": prompt}]
    )
    payload = {
        "model": model,
        "max_tokens": max_output_tokens or ARENA_CLAUDE_MAX_OUTPUT_TOKENS,
        "messages": messages,
    }
    if reasoning_effort:
        payload["reasoning"] = {"effort": reasoning_effort}
    data = _openrouter_request(
        _openrouter_chat_url(base_url), payload, api_key, ARENA_OPENROUTER_TIMEOUT
    )

    choices = data.get("choices") or []
    message = (choices[0].get("message") or {}) if choices else {}
    text = message.get("content") or ""
    usage = data.get("usage") or {}
    in_toks = int(usage.get("prompt_tokens") or 0)
    out_toks = int(usage.get("completion_tokens") or 0)

    # Same rule as the gateway completer: only a visible reply extends the
    # transcript; a starved one keeps the old handle for the retry.
    handle = previous_response_id
    if text.strip():
        handle = _transcript_put(messages + [{"role": "assistant", "content": text}])
    return GptReply(
        text=text,
        response_id=handle,
        input_tokens=in_toks,
        output_tokens=out_toks,
        starved=not text.strip() and out_toks > 0,
    )


# --------------------------------------------------------------------------- #
# Stockfish participant
# --------------------------------------------------------------------------- #
# Preset ladder. The two weakest rungs reuse the Elo ladder's calibrated
# random-move-mixing recipe (Skill 0 alone never drops below ~1310 -- node
# starvation does not weaken Stockfish, so genuinely weak opponents must mix
# in random legal moves). Elo numbers for the sfmix rungs come from
# ``artifacts/elo_calibration.json`` when present; skill rungs carry rough
# community estimates (marked approximate in the label).
_STOCKFISH_PRESETS: list[dict] = [
    {"id": "sfmix-20", "skill": 0, "nodes": 16, "p_random": 0.20, "approx_elo": 960},
    {"id": "sfmix-10", "skill": 0, "nodes": 16, "p_random": 0.10, "approx_elo": 1090},
    {"id": "skill-0", "skill": 0, "time": 0.05, "p_random": 0.0, "approx_elo": 1350},
    {"id": "skill-3", "skill": 3, "time": 0.05, "p_random": 0.0, "approx_elo": 1500},
    {"id": "skill-6", "skill": 6, "time": 0.05, "p_random": 0.0, "approx_elo": 1700},
    {"id": "skill-10", "skill": 10, "time": 0.05, "p_random": 0.0, "approx_elo": 1900},
]
_DEFAULT_STOCKFISH_LEVEL = "skill-0"

_CALIBRATION_PATH = os.path.join(CONFIG.data_dir, "elo_calibration.json")
# Measured GPT Elo results (written by chess_trainer.gpt_elo; read by /config
# so the UI labels come from measurement, not guesses).
GPT_ELO_PATH = os.path.join(CONFIG.data_dir, "gpt_elo.json")


def gpt_elo_labels() -> dict:
    """Per-model measured Elo for the UI: prefer the improved-harness rating
    (the harness the arena actually plays now), fall back to any harness."""
    try:
        with open(GPT_ELO_PATH) as fh:
            doc = json.load(fh)
    except Exception:
        return {}
    out: dict = {}
    for model, harnesses in (doc.get("models") or {}).items():
        entry = harnesses.get("improved") or next(iter(harnesses.values()), None)
        if not entry:
            continue
        fit = entry.get("elo") or {}
        out[model] = {
            "display": fit.get("display"),
            "elo": fit.get("elo"),
            "ciLow": fit.get("ci_low"),
            "ciHigh": fit.get("ci_high"),
            "harness": entry.get("harness"),
            "measuredAt": entry.get("created"),
        }
    return out


def _calibrated_elo(preset_id: str) -> float | None:
    """Calibrated Elo for a preset from the ladder's calibration file, if any."""
    try:
        with open(_CALIBRATION_PATH) as fh:
            rungs = json.load(fh).get("rungs", {})
        elo = rungs.get(preset_id, {}).get("elo")
        return float(elo) if elo is not None else None
    except Exception:
        return None


def stockfish_levels() -> list[dict]:
    """The presets as the UI sees them: id, label, Elo (calibrated where the
    ladder has measured the rung, approximate otherwise)."""
    out = []
    for p in _STOCKFISH_PRESETS:
        calibrated = _calibrated_elo(p["id"])
        elo = calibrated if calibrated is not None else p["approx_elo"]
        if p["p_random"] > 0:
            desc = f"Skill 0, {int(p['p_random'] * 100)}% random moves"
        else:
            desc = f"Skill {p['skill']}"
        out.append(
            {
                "id": p["id"],
                "label": f"Stockfish {desc}",
                "elo": round(elo),
                "eloCalibrated": calibrated is not None,
            }
        )
    return out


_sf_lock = threading.Lock()
_sf_engine = None  # one lazily-opened Stockfish subprocess, reused across steps


def _stockfish_move_real(board: chess.Board, level_id: str) -> chess.Move:
    """One Stockfish move at the preset strength.

    A single subprocess is kept open and shared (guarded by a lock -- arena
    steps are quick and serial per game, so contention is negligible). If the
    subprocess has died we reopen once.
    """
    global _sf_engine
    import chess.engine

    preset = next((p for p in _STOCKFISH_PRESETS if p["id"] == level_id), None)
    if preset is None:
        raise HTTPException(status_code=400, detail=f"Unknown Stockfish level: {level_id}")

    # The calibrated weak rungs mix random legal moves (see module comment).
    if preset["p_random"] > 0 and random.random() < preset["p_random"]:
        return random.choice(list(board.legal_moves))

    with _sf_lock:
        for attempt in (1, 2):
            if _sf_engine is None:
                _sf_engine = chess.engine.SimpleEngine.popen_uci(CONFIG.stockfish_path)
                _sf_engine.configure({"Threads": 1})
            try:
                _sf_engine.configure({"Skill Level": preset["skill"]})
                limit = (
                    chess.engine.Limit(nodes=preset["nodes"])
                    if preset.get("nodes")
                    else chess.engine.Limit(time=preset.get("time", 0.05))
                )
                result = _sf_engine.play(board, limit, game=object())
                _sf_engine.configure({"Skill Level": 20})
                assert result.move is not None
                return result.move
            except (chess.engine.EngineTerminatedError, chess.engine.EngineError):
                # Dead subprocess: drop the handle and retry once with a fresh one.
                try:
                    _sf_engine.close()
                except Exception:
                    pass
                _sf_engine = None
                if attempt == 2:
                    raise
    raise RuntimeError("unreachable")  # pragma: no cover


# --------------------------------------------------------------------------- #
# Participants
# --------------------------------------------------------------------------- #
class Participant(BaseModel):
    """One side of an arena game."""

    type: Literal["engine", "gpt", "claude", "stockfish"]
    # engine: which registered checkpoint (default: the pinned one).
    checkpointId: str | None = None
    # gpt/claude: which model (default: first entry of that provider's list).
    model: str | None = None
    # gpt: per-request reasoning effort override ("low"/"medium"/"high";
    # only sent to models that accept it). Claude has no such parameter.
    reasoningEffort: str | None = None
    # stockfish: which preset level.
    level: str | None = None


def _participant_label(p: Participant) -> str:
    """Short human-readable name for result strings and the move log."""
    if p.type == "engine":
        return "Engine" if not p.checkpointId else f"Engine ({p.checkpointId})"
    if p.type == "gpt":
        return p.model or "GPT"
    if p.type == "claude":
        return p.model or "Claude"
    lvl = p.level or _DEFAULT_STOCKFISH_LEVEL
    for entry in stockfish_levels():
        if entry["id"] == lvl:
            return entry["label"]
    return f"Stockfish ({lvl})"


class ArenaStep(BaseModel):
    history: list[str] = []
    # The two sides of the game. Legacy clients (engine-vs-GPT only) may omit
    # these and send engineColor/checkpointId/gptModel instead.
    white: Participant | None = None
    black: Participant | None = None
    # ---- legacy fields (pre-participant contract) -------------------------
    engineColor: str | None = None
    checkpointId: str | None = None
    gptModel: str | None = None
    # -----------------------------------------------------------------------
    maxPlies: int = Field(default=ARENA_DEFAULT_MAX_PLIES, ge=10, le=400)

    def participants(self) -> tuple[Participant, Participant]:
        """Resolve (white, black), translating the legacy contract if needed."""
        if self.white is not None and self.black is not None:
            return self.white, self.black
        # Legacy: our engine on engineColor, GPT on the other side.
        engine_color = "black" if self.engineColor == "black" else "white"
        engine = Participant(type="engine", checkpointId=self.checkpointId)
        gpt = Participant(type="gpt", model=self.gptModel)
        return (engine, gpt) if engine_color == "white" else (gpt, engine)


def _outcome_reason(board: chess.Board) -> str:
    if board.is_checkmate():
        return "checkmate"
    if board.is_stalemate():
        return "stalemate"
    if board.is_insufficient_material():
        return "insufficient material"
    if board.is_fifty_moves() or board.is_seventyfive_moves():
        return "fifty-move rule"
    if board.is_repetition(3) or board.is_fivefold_repetition():
        return "repetition"
    return "game over"


def _arena_state(
    board: chess.Board, white: Participant, black: Participant, max_plies: int
) -> dict:
    """Serialize the shared, side-agnostic view of the game."""
    turn = "white" if board.turn == chess.WHITE else "black"
    status = "playing"
    winner = None  # "white" | "black" | None
    result = None
    reason = None

    outcome = chess_core.settled_outcome(board)
    if outcome is not None:
        reason = _outcome_reason(board)
        if outcome.winner is None:
            status, result = "draw", f"Draw ({reason})"
        else:
            winner = "white" if outcome.winner == chess.WHITE else "black"
            status = "over"
            name = _participant_label(white if winner == "white" else black)
            result = f"{name} ({winner}) wins ({reason})"
    elif len(board.move_stack) >= max_plies:
        status, reason = "draw", "move cap"
        result = f"Draw (move cap: {max_plies} plies)"

    last = None
    if board.move_stack:
        lm = board.peek()
        last = {"from": chess.square_name(lm.from_square), "to": chess.square_name(lm.to_square)}

    return {
        "fen": board.fen(),
        "history": [m.uci() for m in board.move_stack],
        "turn": turn,
        "participants": {
            "white": white.model_dump(),
            "black": black.model_dump(),
        },
        "status": status,
        "result": result,
        "resultReason": reason,
        "winner": winner,
        "lastMove": last,
        "check": board.is_check(),
    }


def create_router(
    engine_move_fn,
    gpt_completer: Completer = _openai_complete,
    claude_completer: Completer = _anthropic_complete,
    openrouter_completer: Completer = _openrouter_complete,
) -> APIRouter:
    """Build the arena router.

    ``engine_move_fn(board, checkpoint_id)`` is ``server._engine_move`` in
    production (shipped sampling + constrained rescue of our checkpoint);
    tests pass a stub. ``gpt_completer`` and ``claude_completer`` are swapped
    out in tests so no network is involved.
    """
    router = APIRouter(prefix="/engine/arena")

    @router.get("/config")
    def arena_config() -> dict:
        models = _default_models()
        claude_models = _default_claude_models()
        openrouter_models = _openrouter_claude_models()
        gpt_available = bool(os.environ.get("OPENAI_API_KEY"))
        cl_available = claude_available()
        or_available = openrouter_available()
        return {
            # Engine and Stockfish participants are always available; the chat
            # participants need credentials. "available" keeps its legacy
            # meaning (can GPT play?) so old clients degrade exactly as before.
            "available": gpt_available,
            "gptAvailable": gpt_available,
            "models": models,
            "defaultModel": models[0],
            # Claude through Replit's AI gateway (no personal key needed).
            "claudeAvailable": cl_available,
            "claudeModels": claude_models,
            "defaultClaudeModel": claude_models[0],
            "claudeError": None if cl_available else CLAUDE_UNAVAILABLE_MESSAGE,
            # Newer Claude generations (Opus 5 / Fable 5) served via
            # OpenRouter; provider-qualified ids route there.
            "openrouterAvailable": or_available,
            "openrouterClaudeModels": openrouter_models,
            "openrouterError": None if or_available else OPENROUTER_UNAVAILABLE_MESSAGE,
            "stockfishLevels": stockfish_levels(),
            "defaultStockfishLevel": _DEFAULT_STOCKFISH_LEVEL,
            "attemptsPerMove": ARENA_GPT_ATTEMPTS,
            "defaultMaxPlies": ARENA_DEFAULT_MAX_PLIES,
            "harness": ARENA_GPT_HARNESS,
            "reasoningEffort": ARENA_GPT_REASONING_EFFORT or None,
            # Measured GPT Elo (from the gpt_elo ladder runs), per model --
            # the UI shows these instead of guessing.
            "gptElo": gpt_elo_labels(),
            "error": None if gpt_available else "OPENAI_API_KEY is not configured.",
        }

    @router.post("/step")
    def arena_step(req: ArenaStep) -> dict:
        white, black = req.participants()
        try:
            board = chess_core.board_from_uci_moves(req.history)
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"Invalid move history: {exc}") from exc

        state = _arena_state(board, white, black, req.maxPlies)
        if state["status"] != "playing":
            raise HTTPException(status_code=400, detail="Game is already over.")

        turn = state["turn"]
        mover = white if turn == "white" else black
        start = time.perf_counter()
        chained = False

        if mover.type == "engine":
            try:
                move, from_model, checkpoint_id, _reasoning, _truncated = engine_move_fn(
                    board, mover.checkpointId
                )
            except Exception as exc:
                # A checkpoint whose serving backend was retired must fail
                # fast with a clear message, not a long waking timeout.
                from chess_trainer.webapp.server import (
                    CheckpointNotServedError,
                    _NOT_SERVED_MESSAGE,
                )

                if isinstance(exc, CheckpointNotServedError):
                    raise HTTPException(
                        status_code=503,
                        detail={
                            "code": "checkpoint_not_served",
                            "message": _NOT_SERVED_MESSAGE,
                        },
                    ) from exc
                raise
            source = "vote" if from_model else "fallback"
            attempts = 1
            detail = None if from_model else "no legal move among engine samples"
            model_used = checkpoint_id
        elif mover.type in ("gpt", "claude"):
            # One shared code path: same prompt, same retry loop, same honesty
            # flags, same rate budget -- only the credentials, model list and
            # completer differ, so a GPT-vs-Claude game compares models.
            if mover.type == "gpt":
                if not os.environ.get("OPENAI_API_KEY"):
                    raise HTTPException(
                        status_code=503, detail="OPENAI_API_KEY is not configured."
                    )
                model_used = mover.model or _default_models()[0]
                completer = gpt_completer
                cfg = GptHarnessConfig.from_env(reasoning_effort=mover.reasoningEffort)
            else:
                model_used = mover.model or _default_claude_models()[0]
                if is_openrouter_model(model_used):
                    if not openrouter_available():
                        raise HTTPException(
                            status_code=503, detail=OPENROUTER_UNAVAILABLE_MESSAGE
                        )
                    completer = openrouter_completer
                else:
                    if not claude_available():
                        raise HTTPException(
                            status_code=503, detail=CLAUDE_UNAVAILABLE_MESSAGE
                        )
                    completer = claude_completer
                cfg = claude_harness_config(
                    mover.reasoningEffort,
                    openrouter=is_openrouter_model(model_used),
                )
            _check_llm_rate()
            res = _gpt_move(board, model_used, completer, req.history, cfg)
            move, source, attempts, detail = res.move, res.source, res.attempts, res.detail
            chained = res.chained
        else:  # stockfish
            level = mover.level or _DEFAULT_STOCKFISH_LEVEL
            try:
                move = _stockfish_move_real(board, level)
            except HTTPException:
                raise
            except Exception as exc:  # engine trouble must not 500 opaquely
                raise HTTPException(
                    status_code=503, detail=f"Stockfish unavailable: {exc}"
                ) from exc
            source, attempts, detail, model_used = "model", 1, None, level

        san = board.san(move)
        board.push(move)
        thinking_ms = int((time.perf_counter() - start) * 1000)

        state = _arena_state(board, white, black, req.maxPlies)
        state["move"] = {
            "side": turn,
            "participant": mover.type,
            "uci": move.uci(),
            "san": san,
            "source": source,  # "vote"/"model" = produced by the player, "fallback" = random rescue
            "attempts": attempts,
            "detail": detail,
            "model": model_used,
            "thinkingMs": thinking_ms,
            # Chat participants only: this move continued the model's own
            # thread from its previous move (OpenAI previous_response_id /
            # Claude transcript carry-over).
            "chained": chained,
        }
        return state

    return router
