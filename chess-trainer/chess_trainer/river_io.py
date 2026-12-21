"""
river_io -- the bridge to River (console.river.ai)
===================================================

This is the River provider backend.  It exposes the *same public interface*
as ``tinker_io`` and ``fireworks_io`` (same ``Sample`` dataclass, same
function signatures) so callers that go through ``provider_io`` need no
changes when the provider is switched.

What River gives us vs Tinker and Fireworks
--------------------------------------------
* **On-policy RL support**: River's ``importance_sampling`` loss function
  accepts per-token logprobs and advantages, so both SFT *and* RL port
  natively -- unlike Fireworks, which only supports managed batch SFT jobs.
* **Batched async sampling**: ``session.submit_sample()`` returns a pending
  handle with ``.result()``, enabling the same "submit all, then collect"
  latency-hiding pattern as Tinker's futures.
* **Durable ``river://`` checkpoint URIs**: ``save_weights(name,
  mode="training"|"inference")`` returns a path that survives across
  sessions; resume via ``create_model(checkpoint=path)``.
* **Dynamic model catalog**: ``client.get_capabilities()`` lists current
  models; no Qwen3-8B -- we default to the small Qwen MoE
  (``Qwen/Qwen3.6-35B-A3B-FP8``).

Reasoning-model handling
-------------------------
Every model in the River catalog is a reasoning model that emits
``<think>…</think>`` before the answer.  Our move parser strips this via
``_strip_thinking`` before returning text to callers.

**Important**: the terse (non-CoT, non-native) path uses a River-specific
token budget (``RIVER_MAX_MOVE_TOKENS``, default 300) and an empty stop
list so the model can finish its thinking trace before emitting the move.
Using the global ``max_move_tokens=8`` (sized for bare-move providers) or
``stop=["\n"]`` (which fires mid-thought when the thinking trace spans
multiple lines) causes the model to exhaust its token budget inside the
thinking block and produce no move -- the root cause of the 12.5% greedy
legality observed on the first River speed-bench arm.  See
``docs/research/RIVER_DIAGNOSTIC.md`` for the full analysis.

SFT datum convention (River)
------------------------------
``{input_ids, target_tokens, weights}``

The shift and mask are identical to Tinker's ``cross_entropy`` convention::

    full             = prompt_ids + completion_ids
    input_ids        = full[:-1]           (what the model reads)
    target_tokens    = full[1:]            (what it predicts at each step)
    weights          = [0]*(p-1) + [1]*c  (train only on completion tokens)

Loss is token-*summed*, not averaged (River aggregates by sum across the
completion tokens for consistent gradients regardless of move length).
LoRA rank must be ≤ 32 (River platform limit).

RL datum convention (River)
-----------------------------
``{input_ids, attention_mask, old_logprobs, advantages}``

River's ``importance_sampling`` loss shifts internally, so we supply the
full sequence (prompt + completion) in ``input_ids`` without the off-by-one
shift that the SFT path applies::

    input_ids    = prompt_ids + completion_ids    (full, no shift)
    attention_mask = [1] * len(input_ids)
    old_logprobs   = [0.0]*(prompt_len-1) + list(action_logprobs) + [0.0]
                     # completion-aligned at prompt_len-1; trailing 0.0
    advantages     = [0.0]*(prompt_len-1) + [advantage]*len(action_ids) + [0.0]

Configuration
-------------
RIVER_API_KEY    -- River bearer token (from Replit Secrets)
RIVER_BASE_MODEL -- base model override (default: ``Qwen/Qwen3.6-35B-A3B-FP8``)
"""

from __future__ import annotations

import os
import re
import threading
import time
from dataclasses import dataclass
from typing import Optional

# Re-export Sample from tinker_io so callers use one definition.
from chess_trainer.tinker_io import Sample  # noqa: F401

# Default base model: the small Qwen MoE available on River's catalog.
# Override via RIVER_BASE_MODEL if the catalog changes or a larger model is wanted.
_DEFAULT_BASE_MODEL = "Qwen/Qwen3.6-35B-A3B-FP8"

# Module-level client cache (created lazily on first use to avoid import-time errors
# when RIVER_API_KEY is not set in non-River provider paths).
_client = None


# ---------------------------------------------------------------------------
# Client construction
# ---------------------------------------------------------------------------
def _get_api_key() -> str:
    key = os.environ.get("RIVER_API_KEY", "")
    if not key:
        raise EnvironmentError(
            "RIVER_API_KEY is not set. "
            "Add it via Replit Secrets before using the River provider. "
            "Obtain a key from console.river.ai."
        )
    return key


def get_client():
    """Return the (lazily-created) River client, constructing it if needed.

    Raises ``EnvironmentError`` if RIVER_API_KEY is not set, so callers
    get a clear error at launch rather than a confusing AttributeError later.
    """
    global _client
    if _client is None:
        import river_client  # type: ignore

        _client = river_client.Client(api_key=_get_api_key())
    return _client


# Module-level session (River training/sampling ops live inside a session with
# an auto-heartbeat).  We hold one open for the process lifetime.
#
# Session creation MUST be locked: batch_sample_moves fires up to 16 worker
# threads at once, and on the first call each raced get_session(), every one
# opening its own session context and overwriting ``_session``.  Requests then
# landed on orphaned sessions and hung forever (observed as a stack of
# heartbeat_loop threads and a main thread stuck in ``f.result()``).
_session = None
_session_ctx = None
_session_gen = 0
_session_lock = threading.Lock()


def _acquire_session():
    """Return ``(session, generation)``, opening a session if needed.

    The generation counter lets callers report *which* session failed:
    ``reset_session(gen=...)`` tears down only that generation, so when many
    worker threads hit the same dead channel at once the first complaint
    resets it and the rest retry on the replacement instead of thrashing.
    """
    global _session, _session_ctx, _session_gen
    if _session is None:
        with _session_lock:
            if _session is None:
                client = get_client()
                _session_ctx = client.session(app="chess-trainer")
                _session = _session_ctx.__enter__()
                _session_gen += 1
    return _session, _session_gen


def get_session():
    """Return the single live River Session, opening one (with heartbeat) if
    needed.  Thread-safe: exactly one session per process."""
    return _acquire_session()[0]


def reset_session(reason: str = "", gen: int | None = None) -> None:
    """Discard the cached session *and* client so the next call builds a
    fresh gRPC channel.

    Sessions pin the channel they were created on, and the SDK waits on it
    essentially forever (deadline-less heartbeat RPCs, 30-minute transport
    tolerance), so after a transport wedge the cached session poisons every
    later call in the process -- it must be replaced, never retried.
    Teardown of the dead objects runs on a daemon thread because their own
    close paths can block on the dead channel.
    """
    global _session, _session_ctx, _session_gen, _client
    with _session_lock:
        if gen is not None and gen != _session_gen:
            return  # a peer already replaced this generation
        ctx, _session, _session_ctx = _session_ctx, None, None
        client, _client = _client, None
        _session_gen += 1
    if reason:
        print(f"[river_io] resetting River session ({reason})")

    def _teardown(ctx=ctx, client=client) -> None:
        if ctx is not None:
            try:
                ctx.__exit__(None, None, None)
            except Exception:
                pass
        if client is not None:
            try:
                client.close()
            except Exception:
                pass

    threading.Thread(
        target=_teardown, daemon=True, name="river-session-teardown"
    ).start()
def get_base_model() -> str:
    """Return the River base model to use for training and inference.

    Reads RIVER_BASE_MODEL from the environment; if not set, queries the live
    catalog and picks the first Qwen MoE entry.  There is deliberately NO
    silent fallback: a transient catalog failure once meant "train on a
    hard-coded default", which can waste an entire run on the wrong base.
    If the catalog is unreachable, or it no longer lists the expected Qwen
    MoE, this raises -- pin the base explicitly with RIVER_BASE_MODEL to
    proceed.
    """
    override = os.environ.get("RIVER_BASE_MODEL", "")
    if override:
        return override

    try:
        client = get_client()
        caps = client.get_capabilities()
        models = caps.get("models", []) if isinstance(caps, dict) else list(caps)
    except Exception as exc:
        raise RuntimeError(
            f"River capability resolution failed ({type(exc).__name__}: {exc}); "
            "refusing to guess a base model. Set RIVER_BASE_MODEL explicitly "
            f"(the historical default was {_DEFAULT_BASE_MODEL!r}) or retry "
            "once the catalog is reachable."
        ) from exc

    # Prefer the small Qwen MoE if it appears in the catalog.
    for m in models:
        name = m if isinstance(m, str) else m.get("name", "")
        if "Qwen3.6" in name or "35B-A3B" in name:
            return name

    names = [m if isinstance(m, str) else m.get("name", "?") for m in models]
    raise RuntimeError(
        "River catalog no longer lists the expected Qwen MoE base "
        f"(saw {names!r}); refusing to fall back to an arbitrary model -- "
        "catalog entries differ wildly in cost and rank caps. Set "
        "RIVER_BASE_MODEL explicitly to the base you intend to train."
    )


# ---------------------------------------------------------------------------
# Tokenizer (loaded from HuggingFace; same approach as fireworks_io)
# ---------------------------------------------------------------------------
def get_tokenizer(model_name: str | None = None):
    """Load the HuggingFace tokenizer for the configured River base model.

    River models are hosted on HuggingFace-compatible infrastructure; we load
    the tokenizer directly from the Hub so we don't need a training session
    open just to tokenize.
    """
    hf_name = model_name or os.environ.get("RIVER_BASE_MODEL", _DEFAULT_BASE_MODEL)
    try:
        # river_client.load_tokenizer knows the catalog's tokenizer aliases.
        from river_client import load_tokenizer  # type: ignore

        return load_tokenizer(base_model=hf_name)
    except ImportError:
        from transformers import AutoTokenizer  # type: ignore

        return AutoTokenizer.from_pretrained(hf_name, trust_remote_code=True)


def encode(tokenizer, text: str) -> list[int]:
    return tokenizer.encode(text, add_special_tokens=False)


def decode(tokenizer, token_ids: list[int]) -> str:
    return tokenizer.decode(token_ids)


# ---------------------------------------------------------------------------
# Thinking-token handling
# ---------------------------------------------------------------------------
_THINK_RE = re.compile(r"<think>.*?</think>", re.DOTALL)


def _strip_thinking(text: str) -> str:
    """Remove ``<think>…</think>`` blocks emitted by River reasoning models.

    River's catalog consists entirely of reasoning models.  They typically
    emit a chain-of-thought trace inside ``<think>…</think>`` before the
    actual answer.  Our move parser expects a bare UCI move (or CoT-formatted
    move), so we strip the thinking block before returning the text to callers.
    """
    stripped = _THINK_RE.sub("", text).strip()
    # Fallback: if the model opened <think> but never closed it (truncation),
    # drop everything from the opening tag onward.  With
    # RIVER_KEEP_UNCLOSED_THINK=1, keep the trace content instead (remove only
    # the tag): needed when a *stop sequence* (e.g. "</move>") fires inside the
    # thinking block but the answer the parser wants was emitted in the trace
    # itself -- dropping it would misreport the move as absent.
    if "<think>" in stripped:
        if os.environ.get("RIVER_KEEP_UNCLOSED_THINK", "") not in ("", "0"):
            stripped = stripped.replace("<think>", " ").strip()
        else:
            stripped = stripped[: stripped.index("<think>")].strip()
    return stripped


# ---------------------------------------------------------------------------
# Sampling params
# ---------------------------------------------------------------------------
@dataclass
class _RiverSamplingParams:
    """Sampling params in River's expected shape (mirrors _FireworksSamplingParams)."""

    max_tokens: int
    temperature: float
    stop: list[str]


def make_sampling_params(
    config=None,
    temperature: float | None = None,
    cot: bool | None = None,
    native: bool | None = None,
    dense: bool | None = None,
) -> "_RiverSamplingParams":
    """Build River sampling params from the chess-trainer config.

    Mirrors the tinker_io.make_sampling_params signature so provider_io can
    call either backend transparently.

    Terse (non-CoT, non-native) path uses a River-specific token budget:
    ``RIVER_MAX_MOVE_TOKENS`` (default 300) instead of the global
    ``max_move_tokens=8``.  River models always emit a ``<think>...</think>``
    block before the bare move; 8 tokens are exhausted inside the thinking
    prefix, producing no move.  300 tokens accommodates a brief thinking
    trace (~250 tokens) plus the UCI move (~5 tokens).

    Stop sequences are left empty for the terse path so a multi-line
    thinking trace does not prematurely terminate generation.  The global
    default ``stop=["\\n"]`` would fire on the first newline *inside*
    the thinking block, leaving an unclosed ``<think>`` tag that
    ``_strip_thinking`` strips to an empty string.  We rely on max_tokens
    as the only terminator; ``_strip_thinking`` extracts the bare move
    from whatever the model emits.

    CoT and native-thinking paths are unchanged: they already use large
    budgets and purpose-built stop sequences.
    """
    from chess_trainer.config import CONFIG
    from chess_trainer.chess_core import (
        COT_STOP_SEQUENCES,
        NATIVE_STOP_SEQUENCES,
    )

    cfg = config or CONFIG
    use_native = cfg.native_thinking if native is None else native
    use_dense = cfg.dense_cot if dense is None else dense
    use_cot = cfg.rl_cot if cot is None else cot
    if use_native:
        max_tokens = cfg.native_thinking_max_tokens
        stop = NATIVE_STOP_SEQUENCES
    elif use_dense:
        from chess_trainer.chess_core import DENSE_STOP_SEQUENCES

        # Dense enumerate-and-score trace: whole scored move list + <move> tag.
        max_tokens = cfg.dense_max_tokens
        stop = DENSE_STOP_SEQUENCES
    elif use_cot:
        max_tokens = cfg.cot_max_tokens
        stop = COT_STOP_SEQUENCES
    else:
        # River-specific terse path: large budget to clear the thinking trace.
        # Override with RIVER_MAX_MOVE_TOKENS if you want a different ceiling.
        max_tokens = int(os.environ.get("RIVER_MAX_MOVE_TOKENS", "300"))
        stop = []   # no stop sequences -- rely on max_tokens + _strip_thinking

    return _RiverSamplingParams(
        max_tokens=max_tokens,
        temperature=cfg.rl_temperature if temperature is None else temperature,
        stop=stop,
    )


# ---------------------------------------------------------------------------
# Sampling client (stateless handle for inference/eval)
# ---------------------------------------------------------------------------
class RiverSamplingClient:
    """Lightweight per-checkpoint handle for River inference.

    Mirrors FireworksSamplingClient's interface: pinned base model and
    optional checkpoint at construction time; ``get_tokenizer()`` as on the
    Tinker path.
    """

    def __init__(
        self,
        base_model: str | None = None,
        checkpoint: str | None = None,
        sampling_accounting=None,
    ):
        self.base_model = base_model or get_base_model()
        self.checkpoint = checkpoint  # river:// path, or None for base model
        # Optional duck-typed accounting hook used by boxed campaigns.  It
        # reserves the worst-case completion tokens before each provider call
        # and records actual usage afterward.  Keeping it on the lightweight
        # client makes training, pack eval, and game benches share one cap.
        self.sampling_accounting = sampling_accounting

    def get_tokenizer(self):
        return get_tokenizer(self.base_model)


# Models whose serving stack rejects prompt_token_ids (send decoded text
# instead).  Seeded from env RIVER_TEXT_PROMPT_MODELS (comma-separated) and
# grown at runtime when a backend answers "texts cannot be empty and tokenizer
# must be initialized" (observed on nvidia/GLM-5.2-NVFP4's SGLang stack).
_TEXT_PROMPT_MODELS: set = {
    m.strip()
    for m in os.environ.get("RIVER_TEXT_PROMPT_MODELS", "").split(",")
    if m.strip()
}


def _use_text_prompts(base_model: str) -> bool:
    return base_model in _TEXT_PROMPT_MODELS


class RiverSampleWedgeError(RuntimeError):
    """A River SDK call blew through its wall-clock budget without returning.

    The SDK's own ``timeout=`` can fail to fire when the transport dies (its
    wait loop parks inside deadline-less heartbeat RPCs and tolerates 30
    minutes of transport silence), so sampling enforces an outer bound and
    treats crossing it as proof the session's channel is poisoned.
    """


class CompletionTokenBudgetExceeded(RuntimeError):
    """A River request cannot fit inside the campaign's remaining token box."""


class SamplingAccounting:
    """Thread-safe request reservations and actual token accounting.

    ``batch_sample_moves`` fans provider chunks out concurrently.  Reserving
    each chunk's configured maximum before submission proves returned
    completion tokens cannot cross ``completion_limit`` even when calls overlap.
    ``on_usage`` receives actual prompt/completion usage after every successful
    provider chunk and can persist it for crash-safe campaign resumes.
    """

    def __init__(self, completion_limit: int, on_usage=None, *, spent: int = 0):
        self.completion_limit = max(0, int(completion_limit))
        self.on_usage = on_usage
        self.spent = max(0, int(spent))
        self.reserved = 0
        self._lock = threading.Lock()
        if self.spent > self.completion_limit:
            raise CompletionTokenBudgetExceeded(
                f"observed completion spend {self.spent:,} already exceeds "
                f"limit {self.completion_limit:,}"
            )

    @property
    def remaining(self) -> int:
        with self._lock:
            return max(0, self.completion_limit - self.spent - self.reserved)

    def parallelism(self, max_reservation: int, requested: int) -> int:
        """Safe concurrent-call count under worst-case output reservations."""
        need = max(1, int(max_reservation))
        with self._lock:
            slots = (self.completion_limit - self.spent - self.reserved) // need
        if slots < 1:
            raise CompletionTokenBudgetExceeded(
                f"next River request needs a {need:,}-token reservation but "
                f"only {self.remaining:,} remain"
            )
        return max(1, min(int(requested), int(slots)))

    def reserve(self, max_completion_tokens: int) -> int:
        amount = max(0, int(max_completion_tokens))
        with self._lock:
            remaining = self.completion_limit - self.spent - self.reserved
            if amount > remaining:
                raise CompletionTokenBudgetExceeded(
                    f"next River request needs a {amount:,}-token reservation "
                    f"but only {max(0, remaining):,} remain"
                )
            self.reserved += amount
        return amount

    def release(self, reservation: int) -> None:
        with self._lock:
            self.reserved -= int(reservation)
            if self.reserved < 0:
                raise AssertionError("completion-token reservation underflow")

    def settle(
        self,
        reservation: int,
        *,
        prompt_tokens: int,
        completion_tokens: int,
        requests: int,
    ) -> None:
        actual = max(0, int(completion_tokens))
        with self._lock:
            self.reserved -= int(reservation)
            if self.reserved < 0:
                raise AssertionError("completion-token reservation underflow")
            if actual > int(reservation):
                raise AssertionError(
                    f"River returned {actual:,} completion tokens beyond its "
                    f"{int(reservation):,}-token request maximum"
                )
            self.spent += actual
            if self.spent + self.reserved > self.completion_limit:
                raise AssertionError("completion-token budget invariant violated")
            if self.on_usage is not None:
                # Run under the same lock: campaign persistence callbacks must
                # observe monotonically increasing usage across worker threads.
                self.on_usage(
                    int(prompt_tokens), actual, int(requests)
                )


def _watchdog_call(fn, wall_secs: float, what: str = "River sample call"):
    """Run ``fn()`` under a hard wall-clock bound.

    The call runs on a daemon thread; if it fails to finish in ``wall_secs``
    the caller gets ``RiverSampleWedgeError`` and moves on.  The abandoned
    thread unblocks (and exits) once ``reset_session()`` closes the dead
    channel out from under it.

    ``what`` labels the wedge message -- sampling is not the only thing that
    can block forever on a dead channel; training-session calls
    (``forward_backward``/``optim_step``/``save_weights``/``submit_sample``)
    ride the same transport and borrow this watchdog rather than growing
    copies of it.
    """
    done = threading.Event()
    box: dict = {}

    def _run() -> None:
        try:
            box["result"] = fn()
        except BaseException as exc:  # noqa: BLE001 -- forwarded to the caller
            box["error"] = exc
        finally:
            done.set()

    threading.Thread(target=_run, daemon=True, name="river-sample-call").start()
    if not done.wait(wall_secs):
        raise RiverSampleWedgeError(
            f"{what} did not return within {wall_secs:.0f}s wall clock"
        )
    if "error" in box:
        raise box["error"]
    return box["result"]


def _sample_one(
    params: _RiverSamplingParams,
    prompt_ids: list[int],
    num_samples: int,
    tokenizer,
    base_model: str,
    checkpoint: str | None,
) -> list[Sample]:
    """Single-prompt convenience wrapper over :func:`_sample_batch`."""
    return _sample_batch(params, [prompt_ids], num_samples, tokenizer, base_model, checkpoint)[0]


def _sample_batch(
    params: _RiverSamplingParams,
    prompt_ids_list: list[list[int]],
    num_samples: int,
    tokenizer,
    base_model: str,
    checkpoint: str | None,
) -> list[list[Sample]]:
    """Submit ONE sampling request carrying many prompts and collect results.

    Uses ``session.sample()`` — the session-scoped call is the one that
    accepts a ``checkpoint`` argument (Client.sample does not), so the same
    path serves both saved checkpoints and the raw base model.

    ``session.sample`` accepts a LIST of prompts and returns one inner list of
    samples per prompt.  The v1 campaigns only ever sent singleton lists, so
    River never saw a real batch (the confirmed throughput bug); callers now
    chunk prompts to ``config.river_sample_batch`` and land here with genuine
    multi-prompt requests.
    """
    # The SDK default timeout is 86400s -- one lost RPC would hang a bench for
    # a day.  Cap it (RIVER_SAMPLE_TIMEOUT, seconds) and enforce it with an
    # *outer* wall-clock watchdog: the SDK's own timeout never fires once the
    # transport dies (see RiverSampleWedgeError), observed as multi-hour
    # sampled-bench stalls.  Any non-format failure poisons the cached
    # session, so each retry resets it and acquires a fresh channel.
    timeout = float(os.environ.get("RIVER_SAMPLE_TIMEOUT", "900"))
    attempts = int(os.environ.get("RIVER_SAMPLE_ATTEMPTS", "3"))
    wall = timeout + float(os.environ.get("RIVER_SAMPLE_WATCHDOG_GRACE", "120"))
    last_exc: Exception | None = None
    for attempt in range(attempts):
        session, gen = _acquire_session()
        kwargs = dict(
            base_model=base_model,
            checkpoint=checkpoint,
            num_samples=num_samples,
            max_tokens=params.max_tokens,
            temperature=params.temperature,
            stop=params.stop or None,
            logprobs=0,  # request sampled-token logprobs
            tokenizer=tokenizer,
            timeout=timeout,
        )
        if _use_text_prompts(base_model):
            # Some backends (observed: nvidia/GLM-5.2-NVFP4's SGLang stack)
            # reject prompt_token_ids with "texts cannot be empty and
            # tokenizer must be initialized"; send the decoded text instead.
            kwargs["prompts"] = [decode(tokenizer, ids) for ids in prompt_ids_list]
        else:
            kwargs["prompt_token_ids"] = list(prompt_ids_list)
        try:
            result = _watchdog_call(lambda: session.sample(**kwargs), wall)
            break
        except Exception as exc:  # noqa: BLE001 -- bounded retries, then re-raise
            last_exc = exc
            fmt = ("texts cannot be empty" in str(exc)
                   and not _use_text_prompts(base_model))
            if fmt:
                # Format rejection: the channel is fine, just switch encodings.
                _TEXT_PROMPT_MODELS.add(base_model)
                print(f"[river_io] {base_model} rejects prompt_token_ids; "
                      f"switching to text prompts and retrying")
            else:
                reset_session(f"sample failure: {type(exc).__name__}: {exc}",
                              gen=gen)
            if attempt == attempts - 1:
                raise
            if not fmt:
                print(f"[river_io] sample attempt {attempt + 1}/{attempts} failed "
                      f"({exc}); retrying on a fresh session")
    else:  # pragma: no cover
        raise last_exc  # type: ignore[misc]
    # session.sample returns list[list[Sample]] (one inner list per prompt).
    if len(result) != len(prompt_ids_list):
        raise RuntimeError(
            f"River returned {len(result)} prompt groups for "
            f"{len(prompt_ids_list)} prompts -- refusing to misalign a batch"
        )
    return [[_to_sample(s, tokenizer) for s in group] for group in result]

def _extract_think_trace(text: str) -> str | None:
    """Return the content inside the first ``<think>…</think>`` block, or None.

    Used to preserve the reasoning trace before ``_strip_thinking`` removes it
    so the web UI can display it alongside the chosen move.
    """
    m = _THINK_RE.search(text)
    if m:
        inner = text[m.start() + len("<think>") : m.end() - len("</think>")].strip()
        return inner if inner else None
    # Unclosed <think> block (truncated generation): capture everything after the tag.
    if "<think>" in text:
        inner = text[text.index("<think>") + len("<think>") :].strip()
        return inner if inner else None
    return None


def _to_sample(rs, tokenizer) -> Sample:
    """Convert a river_client Sample into our provider-neutral Sample."""
    token_ids = list(getattr(rs, "tokens", None) or [])
    logprobs = getattr(rs, "logprobs", None)
    if logprobs is not None:
        logprobs = list(logprobs)
    text = getattr(rs, "text", None)
    if text is None:
        text = decode(tokenizer, token_ids) if token_ids else ""
    reasoning = _extract_think_trace(text)
    return Sample(text=_strip_thinking(text), token_ids=token_ids, logprobs=logprobs, reasoning=reasoning)
def sample_moves(
    sampling_client,  # RiverSamplingClient or None
    tokenizer,
    prompt: str,
    num_samples: int,
    sampling_params: _RiverSamplingParams,
) -> list[Sample]:
    """Generate ``num_samples`` candidates for one prompt via River."""
    return batch_sample_moves(
        sampling_client, tokenizer, [prompt], num_samples, sampling_params
    )[0]


def batch_sample_moves(
    sampling_client,  # RiverSamplingClient or None
    tokenizer,
    prompts: list[str],
    num_samples: int,
    sampling_params: _RiverSamplingParams,
) -> list[list[Sample]]:
    """Sample answers for many prompts as genuinely batched requests.

    Prompts are packed into multi-prompt ``session.sample`` requests of
    ``CONFIG.river_sample_batch`` prompts each (the SDK accepts a list; the v1
    campaigns sent per-prompt singletons through a thread pool, so River never
    saw a real batch).  Chunks still fan out concurrently through a thread
    pool for latency hiding; results come back aligned with ``prompts``.
    Set ``RIVER_SAMPLE_BATCH=1`` to restore the legacy singleton behavior.
    """
    import concurrent.futures

    from chess_trainer.config import CONFIG

    sc = sampling_client or RiverSamplingClient()
    base_model = sc.base_model if sc else get_base_model()
    checkpoint = getattr(sc, "checkpoint", None)
    accounting = getattr(sc, "sampling_accounting", None)

    if not prompts:
        return []
    chunk_size = max(1, CONFIG.river_sample_batch)
    chunks = [prompts[i : i + chunk_size] for i in range(0, len(prompts), chunk_size)]

    def _one_chunk(chunk: list[str]) -> list[list[Sample]]:
        ids = [encode(tokenizer, p) for p in chunk]
        reservation = None
        if accounting is not None:
            reservation = accounting.reserve(
                len(chunk) * num_samples * sampling_params.max_tokens
            )
        try:
            result = _sample_batch(
                sampling_params, ids, num_samples, tokenizer, base_model, checkpoint
            )
        except BaseException:
            if reservation is not None:
                accounting.release(reservation)
            raise
        if reservation is not None:
            accounting.settle(
                reservation,
                prompt_tokens=sum(len(x) for x in ids) * num_samples,
                completion_tokens=sum(len(s.token_ids) for group in result for s in group),
                requests=len(chunk),
            )
        return result

    max_workers = min(len(chunks), 16)
    if accounting is not None:
        max_reservation = max(
            len(chunk) * num_samples * sampling_params.max_tokens
            for chunk in chunks
        )
        max_workers = accounting.parallelism(max_reservation, max_workers)
    with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as ex:
        futs = [ex.submit(_one_chunk, c) for c in chunks]
        out: list[list[Sample]] = []
        for f in futs:
            out.extend(f.result())
        return out


def require_action_logprobs(sample: Sample) -> list[float]:
    """Return logprobs or raise -- same contract as tinker_io."""
    if sample.logprobs is None:
        raise RuntimeError(
            "River sampler returned no per-token logprobs. "
            "Ensure the model request includes logprobs=True."
        )
    if len(sample.logprobs) != len(sample.token_ids):
        raise RuntimeError(
            f"logprobs/token length mismatch: "
            f"{len(sample.logprobs)} vs {len(sample.token_ids)}."
        )
    return sample.logprobs


# ---------------------------------------------------------------------------
# SFT datum builder (River convention)
# ---------------------------------------------------------------------------
def build_sft_datum(
    tokenizer,
    prompt: str,
    completion: str,
    weight: float = 1.0,
) -> dict:
    """Build a River SFT training datum from a (prompt, completion) pair.

    River's SFT datum is a plain dict with:
        input_ids      -- full[:-1]           (what the model reads)
        target_tokens  -- full[1:]            (what it predicts)
        weights        -- [0]*(p-1) + [w]*c   (train only on completion)

    The shift and mask are identical to Tinker's ``cross_entropy`` convention.
    Loss is token-summed (not averaged) -- River computes sum(weight * ce_loss)
    over the completion region.
    """
    prompt_ids = encode(tokenizer, prompt)
    completion_ids = encode(tokenizer, completion)
    return build_sft_datum_from_ids(prompt_ids, completion_ids, weight=weight)


def build_sft_datum_from_ids(
    prompt_ids: list[int],
    completion_ids: list[int],
    weight: float = 1.0,
) -> dict:
    """Same as :func:`build_sft_datum` but from pre-encoded token-id lists."""
    full = prompt_ids + completion_ids
    input_ids = full[:-1]
    target_tokens = full[1:]
    weights = [0.0] * (len(prompt_ids) - 1) + [float(weight)] * len(completion_ids)

    assert len(target_tokens) == len(weights) == len(input_ids), (
        f"River SFT datum length mismatch: input_ids={len(input_ids)}, "
        f"target_tokens={len(target_tokens)}, weights={len(weights)}"
    )
    return {
        "input_ids": input_ids,
        "target_tokens": target_tokens,
        "weights": weights,
    }


# ---------------------------------------------------------------------------
# RL datum builder (River importance_sampling convention)
# ---------------------------------------------------------------------------
def build_rl_datum(
    prompt_ids: list[int],
    action_ids: list[int],
    action_logprobs: list[float],
    advantage: float,
) -> dict:
    """Build a River RL datum for importance_sampling loss.

    River's RL datum is:
        input_ids      -- prompt_ids + action_ids   (full sequence, no shift)
        attention_mask -- [1] * len(input_ids)
        old_logprobs   -- completion-aligned, starts at prompt_len-1:
                          [0.0]*(p-1) + list(action_logprobs) + [0.0]
        advantages     -- same alignment:
                          [0.0]*(p-1) + [advantage]*len(action_ids) + [0.0]

    The server shifts internally, so input_ids is NOT shifted here.
    The trailing 0.0 pads both arrays to match the full sequence length.

    Fails loudly if action_logprobs are missing (no zero-fill -- that would
    silently corrupt the importance weights).
    """
    if not action_logprobs:
        raise RuntimeError(
            "River RL datum requires action_logprobs; got empty list. "
            "Ensure the sampler is configured to return per-token logprobs."
        )

    input_ids = prompt_ids + action_ids
    attn_mask = [1] * len(input_ids)
    pad = len(prompt_ids) - 1
    # Trailing 0.0 aligns with the last input_ids position (the final action
    # token); River's server expects arrays of length == len(input_ids).
    old_logprobs = [0.0] * pad + list(action_logprobs) + [0.0]
    advantages = [0.0] * pad + [float(advantage)] * len(action_ids) + [0.0]

    assert len(old_logprobs) == len(advantages) == len(input_ids), (
        f"River RL datum length mismatch: input_ids={len(input_ids)}, "
        f"old_logprobs={len(old_logprobs)}, advantages={len(advantages)}"
    )
    return {
        "input_ids": input_ids,
        "attention_mask": attn_mask,
        "old_logprobs": old_logprobs,
        "advantages": advantages,
    }


# ---------------------------------------------------------------------------
# Training session management
# ---------------------------------------------------------------------------
def make_service_client():
    """Return the River client (no separate 'service client' concept on River)."""
    return get_client()


def make_training_client(config=None):
    """Create a fresh River training session for the configured base model.

    Returns a River session object.  The session is stateful: it holds the
    LoRA adapter weights and optimizer state for the duration of a training run.
    River supports LoRA rank ≤ 32 (platform limit).
    """
    from chess_trainer.config import CONFIG

    cfg = config or CONFIG
    rank = min(cfg.lora_rank, 32)  # River hard-limits rank to 32
    if cfg.lora_rank > 32:
        print(
            f"[river_io] WARNING: lora_rank={cfg.lora_rank} exceeds River's "
            f"maximum of 32; clamping to 32."
        )

    from river_client import LoraConfig  # type: ignore

    session = get_session()
    base_model = get_base_model()
    model = session.create_model(base_model, lora=LoraConfig(rank=rank))
    print(f"[river_io] Training model created: base={base_model} rank={rank}")
    return model


def make_training_client_from_checkpoint(checkpoint_path: str):
    """Resume a training session from an existing river:// checkpoint.

    ``checkpoint_path`` must be a ``river://`` path returned by a previous
    ``save_weights(mode='training')`` call.
    """
    session = get_session()
    model = session.create_model(get_base_model(), checkpoint=checkpoint_path)
    print(f"[river_io] Training model resumed from: {checkpoint_path}")
    return model


# ---------------------------------------------------------------------------
# Training primitives (guarded wrappers over the River session API)
# ---------------------------------------------------------------------------
# The eval sampler learned the dead-channel lesson (watchdog + session reset);
# these wrappers apply the SAME lesson to the training paths. Every call that
# can block on the session's gRPC channel runs under a wall clock; on a wedge
# the poisoned session is torn down and the error propagates, so a dead
# channel stops the run loudly instead of freezing it forever. There is no
# transparent retry here: the in-session model state dies with the channel,
# so the only honest recovery is fail-loud + resume from the last durable
# checkpoint.
def _train_wall_secs() -> float:
    """Wall-clock bound for one training-session call.

    RIVER_TRAIN_STEP_TIMEOUT (seconds, default 900; 0 disables) -- mirrors the
    Tinker trainer's SFT_STEP_TIMEOUT semantics.
    """
    return float(os.environ.get("RIVER_TRAIN_STEP_TIMEOUT", "900"))


def _run_train_op(fn, what: str):
    """Run a blocking training-session call under the wall clock.

    On wedge: reset the module session (the channel is poisoned and the
    in-session model is gone with it) and re-raise so the run fails loudly
    and resumes from its last durable checkpoint. Server-side failures
    (``RiverError``) propagate untouched -- and do NOT reset the session,
    which may still be healthy.
    """
    wall = _train_wall_secs()
    if wall <= 0:
        return fn()
    gen = _session_gen
    try:
        return _watchdog_call(fn, wall, what=f"River {what}")
    except RiverSampleWedgeError:
        reset_session(f"training wedge: {what} exceeded {wall:.0f}s", gen=gen)
        raise


def resolve_training_op(op, what: str = "forward_backward"):
    """Resolve a training operation and assert it actually completed.

    River's sync ``forward_backward``/``optim_step`` return resolved results
    (``ForwardResult``/``OptimStepResult``); the ``submit_*`` variants return
    pending handles. This boundary makes that explicit instead of assumed:
    a pending handle is resolved here (under the wall clock, so server-side
    failures surface as raised ``RiverError``), and anything that still lacks
    a ``metrics`` mapping is rejected -- status/checkpoints must never advance
    past training that may not have happened.
    """
    result_fn = getattr(op, "result", None)
    if callable(result_fn):
        op = _run_train_op(result_fn, f"{what} result()")
    metrics = getattr(op, "metrics", None)
    if not isinstance(metrics, dict):
        raise RuntimeError(
            f"River {what} returned {type(op).__name__} with no metrics "
            "mapping -- refusing to treat an unresolved or failed operation "
            "as a completed training step."
        )
    return op


def forward_backward(model, data: list[dict], loss_fn: str = "cross_entropy"):
    """Run a forward+backward pass (batch of datums) and return the resolved result.

    For SFT: loss_fn="cross_entropy"
    For RL:  loss_fn="importance_sampling"

    Guarded: wall-clock bound + session teardown on wedge, and the result is
    resolved/asserted before returning, so a server-side failure raises here
    instead of reading as silently-empty metrics.
    """
    fb = _run_train_op(
        lambda: model.forward_backward(data, loss_fn=loss_fn),
        f"forward_backward({loss_fn})",
    )
    return resolve_training_op(fb, f"forward_backward({loss_fn})")


def optim_step(model, lr: float):
    """Apply the accumulated gradients (Adam optimizer step). Guarded; see above."""
    opt = _run_train_op(lambda: model.optim_step(lr=lr), "optim_step")
    return resolve_training_op(opt, "optim_step")


def resolve_checkpoint_op(op, what: str = "save_weights") -> str:
    """Resolve a ``save_weights`` operation and return its checkpoint path.

    The same resolve-or-refuse boundary as :func:`resolve_training_op`, but
    for checkpoint saves: a pending handle is resolved under the wall clock
    (so a server-side failure raises instead of vanishing), and the resolved
    object must carry a non-empty ``path``. Without this, a pending or failed
    save could be stringified into the resume/inference pointer and the
    campaign would advance past a checkpoint that never happened.
    """
    result_fn = getattr(op, "result", None)
    if callable(result_fn):
        op = _run_train_op(result_fn, f"{what} result()")
    path = getattr(op, "path", None)
    if not isinstance(path, str) or not path.strip():
        raise RuntimeError(
            f"River {what} returned {type(op).__name__} without a checkpoint "
            "path -- refusing to persist an unresolved or failed save as a "
            "checkpoint pointer."
        )
    return path


def save_training_checkpoint(model, name: str) -> str:
    """Save resumable (training-state) weights and return the river:// path."""
    what = f"save_weights(training, {name})"
    ckpt = _run_train_op(lambda: model.save_weights(name, mode="training"), what)
    path = resolve_checkpoint_op(ckpt, what)
    print(f"[river_io] Training checkpoint saved: {path}")
    return path


def save_inference_checkpoint(model, name: str) -> str:
    """Save inference-ready weights and return the river:// path."""
    what = f"save_weights(inference, {name})"
    ckpt = _run_train_op(lambda: model.save_weights(name, mode="inference"), what)
    path = resolve_checkpoint_op(ckpt, what)
    print(f"[river_io] Inference checkpoint saved: {path}")
    return path


def session_sample_batch(
    model,
    tokenizer,
    prompts: list[str],
    params: _RiverSamplingParams,
    num_samples: int = 1,
) -> list[list[Sample]]:
    """Sample from a live training model using batched submit/poll futures.

    Uses ``model.submit_sample()`` so the samples reflect the *current*
    in-session weights (used for on-policy RL rollouts).  Submits all futures
    before collecting, hiding per-request latency.

    Guarded like the eval sampler (:func:`_sample_batch`): every submit and
    every ``result()`` runs under the wall clock, so a dead channel raises
    ``RiverSampleWedgeError`` instead of freezing the run forever. Unlike the
    eval path there is NO retry-on-fresh-session: the live training model
    exists only inside the wedged session, so the honest recovery is to tear
    the session down and fail loudly -- the run restarts from its last
    durable checkpoint.
    """
    timeout = float(os.environ.get("RIVER_SAMPLE_TIMEOUT", "900"))
    grace = float(os.environ.get("RIVER_SAMPLE_WATCHDOG_GRACE", "120"))
    wall = timeout + grace
    gen = _session_gen

    def _guarded(fn, what: str):
        try:
            return _watchdog_call(fn, wall, what=what)
        except RiverSampleWedgeError:
            reset_session(f"training-sampler wedge: {what}", gen=gen)
            raise

    futures = []
    for prompt in prompts:
        prompt_ids = encode(tokenizer, prompt)
        handle = _guarded(
            lambda ids=prompt_ids: model.submit_sample(
                prompt_token_ids=[ids],
                num_samples=num_samples,
                max_tokens=params.max_tokens,
                temperature=params.temperature,
                stop=params.stop or None,
                logprobs=0,  # sampled-token logprobs (needed for RL old_logprobs)
                timeout=timeout,  # cap the SDK's own polling deadline too
            ),
            "River training submit_sample",
        )
        futures.append(handle)

    results = []
    for handle in futures:
        # list[list[Sample]] -- one inner list per prompt
        response = _guarded(handle.result, "River training sample result()")
        group = [_to_sample(s, tokenizer) for s in response[0]]
        results.append(group)
    return results


# ---------------------------------------------------------------------------
# High-level SFT trainer (called from river_sft.py)
# ---------------------------------------------------------------------------
def run_sft(
    dataset_path: str,
    run_id: str,
    rs,  # RunStatus instance
    config=None,
) -> str:
    """Full in-loop SFT training on River.

    Unlike Fireworks (which offloads training to a managed job), River runs
    forward_backward / optim_step in our Python loop -- identical to the Tinker
    path.  This gives us per-step visibility and lets us checkpoint mid-epoch.

    Returns the river:// inference checkpoint path.
    """
    import json
    import random

    from chess_trainer.config import CONFIG
    from chess_trainer import checkpoints, data_pipeline

    cfg = config or CONFIG
    dataset_path = dataset_path or data_pipeline.DEFAULT_DATASET_PATH

    rs.update(phase="init", force=True)

    # Launch-guard: fail early and loudly if the key or model are missing.
    _get_api_key()
    base_model = get_base_model()
    print(f"[river_sft] Base model: {base_model}")
    print(f"[river_sft] Dataset: {dataset_path}")
    print(f"[river_sft] LoRA rank: {min(cfg.lora_rank, 32)} (clamped to River max=32)")

    # Load dataset
    rs.update(phase="load_dataset", force=True)
    rows: list[dict] = []
    with open(dataset_path) as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    if not rows:
        raise RuntimeError(
            f"[river_sft] Dataset at {dataset_path!r} is empty. "
            "Run data_pipeline first or point SFT_DATASET_PATH at a non-empty file."
        )
    print(f"[river_sft] Loaded {len(rows)} training rows.")

    # Tokenize
    rs.update(phase="tokenize", force=True)
    tokenizer = get_tokenizer(base_model)
    encoded = [
        (encode(tokenizer, row["prompt"]), encode(tokenizer, row["completion"]))
        for row in rows
    ]
    print(f"[river_sft] Tokenized {len(encoded)} rows.")

    # Resume sidecar: written at every mid-epoch checkpoint so a workflow
    # reboot (task merges restart all workflows) doesn't send the run back to
    # step 0.  The shuffle is seeded per-epoch so the data order is
    # reproducible across restarts.  Opt out with RUN_RESUME=0.
    resume_path = os.path.normpath(
        os.path.join(
            os.path.dirname(__file__), "..", "artifacts", "runs",
            f"{run_id}.resume.json",
        )
    )
    resume: dict | None = None
    if os.environ.get("RUN_RESUME", "1") != "0" and os.path.exists(resume_path):
        with open(resume_path) as f:
            resume = json.load(f)
        print(
            f"[river_sft] Resume sidecar found: step {resume['step']} "
            f"(epoch {resume['epoch']}) from {resume['checkpoint']}"
        )

    # Create training session (fresh, or resumed from the last checkpoint)
    rs.update(phase="create_session", force=True)
    if resume:
        session = make_training_client_from_checkpoint(resume["checkpoint"])
    else:
        session = make_training_client(cfg)

    # Training loop
    rs.update(phase="train", force=True)
    batch_size = cfg.sft_batch_size
    lr = cfg.sft_learning_rate
    epochs = cfg.sft_epochs
    total_steps = epochs * ((len(encoded) + batch_size - 1) // batch_size)
    rs._total_steps = total_steps

    shuffle_seed = int(os.environ.get("SFT_SHUFFLE_SEED", "20260716"))
    step = resume["step"] if resume else 0
    start_epoch = resume["epoch"] if resume else 0
    for epoch in range(start_epoch, epochs):
        random.Random(shuffle_seed + epoch).shuffle(encoded)
        first_batch = resume["next_batch_start"] if resume and epoch == start_epoch else 0
        for batch_start in range(first_batch, len(encoded), batch_size):
            batch = encoded[batch_start: batch_start + batch_size]
            data = [build_sft_datum_from_ids(p, c) for p, c in batch]
            # One batched forward_backward per optimizer step (River takes a
            # list of datums), then apply gradients.  The ForwardResult carries
            # server-computed metrics (token-summed loss + token count); we log
            # a per-token loss so the "loss went down" sanity check is auditable
            # for River runs (it wasn't for the first speed-bench arm).
            #
            # Both calls go through the guarded module-level wrappers: wall
            # clock (a dead channel raises instead of freezing the run) and
            # resolve-or-assert (a pending/failed op raises instead of reading
            # as empty metrics) -- step/status/checkpoints only advance past
            # training that verifiably happened.
            fb = forward_backward(session, data, loss_fn="cross_entropy")
            optim_step(session, lr)
            step += 1
            metrics = fb.metrics
            loss = metrics.get("loss")
            n_tokens = metrics.get("tokens")
            step_metrics: dict = {}
            if loss is not None:
                step_metrics["loss"] = float(loss)
                # Loss is token-summed on River; normalize when we know the
                # token count so the curve is comparable across batch shapes.
                if n_tokens:
                    step_metrics["loss_per_token"] = float(loss) / float(n_tokens)
            rs.update(step=step, phase="train", metrics=step_metrics or None)
            if loss is not None and step % 25 == 0:
                per_tok = step_metrics.get("loss_per_token")
                per_tok_str = f" loss/token={per_tok:.4f}" if per_tok is not None else ""
                print(f"[river_sft] step {step}/{total_steps} loss={float(loss):.2f}{per_tok_str}")

            # Mid-epoch checkpoint (if requested) + resume sidecar
            if cfg.sft_checkpoint_every and step % cfg.sft_checkpoint_every == 0:
                ckpt_name = f"{run_id}_sft_step{step}"
                train_path = save_training_checkpoint(session, ckpt_name)
                checkpoints.save_pointer(checkpoints.SFT, train_path)
                os.makedirs(os.path.dirname(resume_path), exist_ok=True)
                tmp = resume_path + ".tmp"
                with open(tmp, "w") as f:
                    json.dump(
                        {
                            "step": step,
                            "epoch": epoch,
                            "next_batch_start": batch_start + batch_size,
                            "checkpoint": train_path,
                            "shuffle_seed": shuffle_seed,
                        },
                        f,
                    )
                os.replace(tmp, resume_path)
                print(f"[river_sft] Mid-epoch checkpoint: {train_path}")

    # Save final checkpoints
    rs.update(phase="save_checkpoint", force=True)
    final_name = f"{run_id}_sft_final"
    train_path = save_training_checkpoint(session, final_name)
    infer_path = save_inference_checkpoint(session, final_name + "_infer")

    # Register in checkpoint registry (append-only, never touches 'default')
    river_train_path = f"river://{train_path}" if not train_path.startswith("river://") else train_path
    river_infer_path = f"river://{infer_path}" if not infer_path.startswith("river://") else infer_path

    checkpoints.save_pointer(checkpoints.SFT, river_train_path)
    checkpoints.save_pointer(checkpoints.SFT_SAMPLER, river_infer_path)
    ckpt_id = checkpoints.register_checkpoint(
        checkpoints.SFT,
        river_infer_path,
        label=f"River SFT ({run_id})",
        modes=checkpoints.modes_from_env("SFT_MODES"),
    )
    rs.finish(
        state_path=river_train_path,
        sampler_path=river_infer_path,
        checkpoint_id=ckpt_id,
    )
    # The run is done -- drop the resume sidecar so a later run with the same
    # RUN_ID starts fresh.
    if os.path.exists(resume_path):
        os.remove(resume_path)
    print(f"[river_sft] SFT complete.")
    print(f"  Training checkpoint : {river_train_path}")
    print(f"  Inference checkpoint: {river_infer_path}")
    print(f"  Registry id         : {ckpt_id}")
    return river_infer_path


# ---------------------------------------------------------------------------
# Smoke RL (a few steps of importance_sampling GRPO -- portability validation)
# ---------------------------------------------------------------------------
def run_rl_smoke(
    session,
    tokenizer,
    config=None,
    rs=None,
) -> dict:
    """Run a few smoke RL steps on River using importance_sampling loss.

    This validates that the RL datum layout (completion-aligned logprobs +
    advantages at prompt_len-1) maps correctly onto River's server-side shift.
    It does NOT run a full GRPO campaign -- use rl_train.py for that (which
    stays on Tinker where on-policy rollouts are supported end-to-end).

    Returns a dict with per-step diagnostics.
    """
    from chess_trainer.config import CONFIG
    from chess_trainer import chess_core
    import chess
    import random

    cfg = config or CONFIG
    n_steps = min(cfg.rl_steps, 5)  # smoke: at most 5 steps
    lr = cfg.rl_learning_rate

    params = _RiverSamplingParams(
        max_tokens=cfg.max_move_tokens,
        temperature=cfg.rl_temperature,
        stop=["\n"],
    )

    results = []
    board = chess.Board()

    for step in range(n_steps):
        prompt = chess_core.render_prompt(board, cot=False)
        prompt_ids = encode(tokenizer, prompt)

        # Sample a group of candidate moves from the live session
        group = session_sample_batch(session, tokenizer, [prompt], params, num_samples=cfg.rl_group_size)[0]

        # Score each candidate (simple legality-based reward for smoke validation)
        rewards = []
        for s in group:
            parsed = chess_core.parse_move(s.text, board, cot=False)
            rewards.append(1.0 if parsed.move else -1.0)

        mean_r = sum(rewards) / max(len(rewards), 1)
        std_r = (sum((r - mean_r) ** 2 for r in rewards) / max(len(rewards), 1)) ** 0.5

        if std_r < 1e-6:
            print(f"[river_rl_smoke] step={step} collapsed group (std={std_r:.2e}), skipping.")
            results.append({"step": step, "skipped": True, "mean_reward": mean_r})
            # Advance to next position to avoid looping on the same collapsed group
            board = chess.Board()
            continue

        # Build RL datums and submit as one batch. Missing logprobs FAIL the
        # smoke run -- the standing rule (matching build_rl_datum /
        # require_action_logprobs) is fail, never zero-fill or skip. A smoke
        # that silently validates fewer samples than it claims is how a broken
        # provider path gets declared healthy.
        data = []
        for s, r in zip(group, rewards):
            adv = (r - mean_r) / (std_r + 1e-8)
            lp = require_action_logprobs(s)
            data.append(build_rl_datum(prompt_ids, s.token_ids, lp, adv))

        forward_backward(session, data, loss_fn="importance_sampling")
        optim_step(session, lr)

        n_legal = sum(1 for r in rewards if r > 0)
        print(
            f"[river_rl_smoke] step={step} "
            f"legal={n_legal}/{len(group)} "
            f"mean_reward={mean_r:.3f} std={std_r:.3f}"
        )
        results.append({
            "step": step,
            "legal": n_legal,
            "group_size": len(group),
            "mean_reward": mean_r,
            "std_reward": std_r,
        })
        if rs:
            rs.update(step=step + 1, phase="rl_smoke")

        # Advance board position randomly to vary the distribution
        legal = list(board.legal_moves)
        if legal and random.random() < 0.5:
            board.push(random.choice(legal))
        else:
            board = chess.Board()

    return {"steps": results}
