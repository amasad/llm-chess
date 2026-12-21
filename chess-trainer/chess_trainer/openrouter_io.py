"""
openrouter_io -- the one OpenRouter chat-completions seam
=========================================================

OpenRouter serves the model generations Replit's per-vendor AI gateways do not
carry (the Anthropic gateway's catalog tops out at Opus 4.7; Opus 5 / Fable 5
live here), and Replit proxies it too, so calls are billed to Replit credits
with no personal key.

Two callers need it -- the arena (Claude plays chess) and the frontier CoT
trace generator (Claude *writes reasoning* about chess) -- and the quirks below
are easy to get wrong in a way that only shows up as a live 400/404, so they
live in exactly one module:

* **Never invent path segments.** Replit's proxy mounts the API directly on its
  base URL (``<base>/chat/completions``); inserting ``/v1`` returns
  INVALID_ENDPOINT. openrouter.ai itself wants ``/api/v1/...``, which the
  personal-key branch bakes into its base. So: append, never rewrite.
* **Sampling knobs are not accepted.** Current Claude reasoning models 400 on
  ``temperature`` / ``top_p`` / ``top_k`` and on explicit thinking budgets. The
  only strength lever is OpenRouter's unified ``reasoning: {"effort": ...}``,
  and leaving it unset costs real quality.
* **Ask for the bill.** ``usage: {"include": true}`` makes the response carry
  the credit ``cost`` of that call, which beats re-deriving it from a price
  table that changes without notice.

Credential precedence mirrors the other providers: Replit's AI gateway first,
a personal ``OPENROUTER_API_KEY`` second.
"""

from __future__ import annotations

import json
import os

DEFAULT_TIMEOUT = float(os.environ.get("OPENROUTER_TIMEOUT", "180"))

UNAVAILABLE_MESSAGE = (
    "This model is served via OpenRouter, which is not configured: set "
    "up Replit's OpenRouter AI integration so AI_INTEGRATIONS_OPENROUTER_BASE_URL "
    "and AI_INTEGRATIONS_OPENROUTER_API_KEY are present (no personal key "
    "needed), or set OPENROUTER_API_KEY."
)


def credentials() -> tuple[str, str, str] | None:
    """``(base_url, api_key, source)`` for OpenRouter, or None when unconfigured."""
    base = os.environ.get("AI_INTEGRATIONS_OPENROUTER_BASE_URL", "").strip()
    key = os.environ.get("AI_INTEGRATIONS_OPENROUTER_API_KEY", "").strip()
    if base and key:
        return base, key, "replit-ai-gateway"
    user_key = os.environ.get("OPENROUTER_API_KEY", "").strip()
    if user_key:
        return "https://openrouter.ai/api/v1", user_key, "openrouter-api-key"
    return None


def available() -> bool:
    """Whether OpenRouter-served models can be called at all."""
    return credentials() is not None


def is_openrouter_model(model: str) -> bool:
    """Provider-qualified ids (``anthropic/claude-opus-5``) route to OpenRouter."""
    return "/" in model


def chat_url(base_url: str) -> str:
    """Full chat-completions endpoint, however the base URL is spelled."""
    base = base_url.rstrip("/")
    if base.endswith("/chat/completions"):
        return base
    return f"{base}/chat/completions"


def request_chat(
    url: str, payload: dict, api_key: str, timeout: float = DEFAULT_TIMEOUT
) -> dict:
    """POST one chat-completions request. Isolated so tests can stub the network."""
    import urllib.error
    import urllib.request

    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode(),
        headers={
            "content-type": "application/json",
            "accept": "application/json",
            "authorization": f"Bearer {api_key}",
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
        raise RuntimeError(f"OpenRouter {exc.code}: {body or exc.reason}") from exc


def is_permanent_error(err: BaseException | str) -> bool:
    """True for errors no retry can fix (bad key, exhausted credits).

    Callers abort the whole run on these rather than burning retries and
    masking the root cause -- the same rule the OpenAI sampler applies to
    ``insufficient_quota`` / ``invalid_api_key``.
    """
    text = str(err).lower()
    return (
        "openrouter 401" in text
        or "openrouter 402" in text
        or "openrouter 403" in text
        or "insufficient" in text
        or "invalid_api_key" in text
    )


def usage_of(data: dict) -> dict:
    """``{input_tokens, output_tokens, reasoning_tokens, cost_usd}`` for one reply.

    ``cost_usd`` is OpenRouter's own accounting (present when the request asked
    for ``usage: {"include": true}``); it is 0.0 when the field is absent, and
    callers should report the token counts alongside it rather than silently
    treating a missing bill as a free call.
    """
    usage = data.get("usage") or {}
    details = usage.get("completion_tokens_details") or {}
    return {
        "input_tokens": int(usage.get("prompt_tokens") or 0),
        "output_tokens": int(usage.get("completion_tokens") or 0),
        "reasoning_tokens": int(details.get("reasoning_tokens") or 0),
        "cost_usd": float(usage.get("cost") or 0.0),
    }
