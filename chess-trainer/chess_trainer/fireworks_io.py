"""
fireworks_io -- the bridge to Fireworks AI
==========================================

This is the Fireworks AI provider backend.  It exposes the *same public
interface* as ``tinker_io`` (same ``Sample`` dataclass, same function
signatures) so callers that go through ``provider_io`` need no changes when
the provider is switched.

What Fireworks gives us vs Tinker
----------------------------------
* **Faster inference**: Fireworks runs dedicated GPU deployments with sub-
  second TTFT, compared to Tinker's shared CPU-backed sampler.
* **Managed SFT jobs**: Upload a JSONL file and submit a fine-tuning job via
  the REST API.  No need to orchestrate forward_backward / optim_step loops.
* **RFT (RL fine-tuning)**: Fireworks supports RL loss methods with an
  external reward-function endpoint -- compatible with Stockfish grading, but
  requires exposing the reward evaluator as an HTTP service.
* **Logprobs on every completion**: The completions endpoint returns per-token
  logprobs natively; RL importance-sampling can use them directly.

What is NOT available on Fireworks
-----------------------------------
* **On-policy mid-loop harvesting**: Fireworks RFT is a batch job with a fixed
  prompt file + reward endpoint; it cannot do multi-ply rollouts that call the
  model mid-game (the current rl_env rollout loop).  RL stays on Tinker until
  that gap is closed.  See FIREWORKS_FEASIBILITY.md for the full gap analysis.
* **Real-time tokenizer from the training client**: We load the HuggingFace
  tokenizer directly (``transformers`` library) instead of asking a training
  client for it.

Configuration
-------------
FIREWORKS_API_KEY   -- Fireworks bearer token (in Replit Secrets)
FIREWORKS_ACCOUNT   -- account resource name (default: auto-resolved on first call)
FIREWORKS_MODEL     -- deployed model path for *inference*
                       (e.g. ``accounts/YOUR_ACCT/models/chess-engine-v1``)
                       Set this after deploying a fine-tuned adapter.
FIREWORKS_BASE_MODEL -- base model for fine-tuning jobs
                       (default: accounts/fireworks/models/qwen3-8b)
"""

from __future__ import annotations

import json
import os
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass
from typing import Iterator, Optional

# Re-export Sample from tinker_io so provider_io callers use one definition.
from chess_trainer.tinker_io import Sample  # noqa: F401

_API_BASE = "https://api.fireworks.ai"
_ACCOUNT: str | None = None  # cached lazily

# How long inference requests keep retrying while a scaled-to-zero deployment
# wakes before giving up with EngineWakingError. The play server sets this
# lower than batch jobs would want so the UI never appears frozen.
_WAKE_WAIT_DEFAULT = float(os.environ.get("FIREWORKS_WAKE_WAIT", "240"))


class EngineWakingError(RuntimeError):
    """The scale-to-zero deployment is still waking (or hit a wake-up capacity
    failure like RESOURCE_EXHAUSTED) and did not answer within the bounded
    retry window. Callers should surface a friendly "engine is waking up, try
    again shortly" message instead of a generic failure."""

    def __init__(self, detail: str = ""):
        msg = (
            "The engine's GPU is waking up from idle and isn't ready yet. "
            "This can take a minute or two — please try again shortly."
        )
        if detail:
            msg += f" ({detail})"
        super().__init__(msg)


class FireworksHTTPError(RuntimeError):
    """Runtime-compatible HTTP failure with a machine-readable status code."""

    def __init__(self, message: str, status_code: int):
        super().__init__(message)
        self.status_code = status_code


# ---------------------------------------------------------------------------
# HTTP helpers
# ---------------------------------------------------------------------------
def _headers() -> dict[str, str]:
    key = os.environ.get("FIREWORKS_API_KEY", "")
    if not key:
        raise EnvironmentError(
            "FIREWORKS_API_KEY is not set. "
            "Add it via Replit Secrets before using the Fireworks provider."
        )
    return {
        "Authorization": f"Bearer {key}",
        "Content-Type": "application/json",
        # Cloudflare in front of api.fireworks.ai rejects the default
        # Python-urllib user agent from datacenter egress IPs (error 1010).
        "User-Agent": "chess-trainer/1.0 (Replit deployment)",
    }


def _get(path: str) -> dict:
    url = f"{_API_BASE}{path}"
    req = urllib.request.Request(url, headers=_headers())
    try:
        with urllib.request.urlopen(req, timeout=30) as r:
            return json.loads(r.read())
    except urllib.error.HTTPError as e:
        body = e.read().decode()
        raise FireworksHTTPError(
            f"Fireworks GET {path} failed ({e.code}): {body}", e.code
        ) from e


def _post(path: str, body: dict, timeout: int = 60, scale_up_wait: float | None = None) -> dict:
    """POST to the Fireworks API.

    The serving deployment is configured to scale to zero when idle, so the
    first request after a quiet period gets a 503 with code
    ``DEPLOYMENT_SCALING_UP`` while the GPU wakes. That is not an error -- we
    retry with backoff for up to ``scale_up_wait`` seconds before giving up.

    A scaled-to-zero deployment can also briefly answer inference requests
    with a 404 ``NOT_FOUND`` ("Model not found ... and/or not deployed")
    before its route registers -- observed live 2026-07-17 against a READY
    min-replica-0 deployment. For inference paths that 404 is retried on the
    same backoff; on non-inference paths (datasets, jobs) a 404 stays fatal.
    """
    import time as _time

    url = f"{_API_BASE}{path}"
    data = json.dumps(body).encode()
    if scale_up_wait is None:
        scale_up_wait = _WAKE_WAIT_DEFAULT
    deadline = _time.monotonic() + scale_up_wait
    delay = 3.0
    while True:
        req = urllib.request.Request(url, data=data, headers=_headers(), method="POST")
        try:
            with urllib.request.urlopen(req, timeout=timeout) as r:
                return json.loads(r.read())
        except urllib.error.HTTPError as e:
            body_text = e.read().decode()
            waking = (e.code == 503 and "DEPLOYMENT_SCALING_UP" in body_text) or (
                path.startswith("/inference/")
                and (
                    (e.code == 404 and "NOT_FOUND" in body_text)
                    # Bare envoy 502/503s ("upstream connect error ... reset")
                    # also surface while a scaled-to-zero deployment wakes.
                    or e.code in (502, 503)
                    # Wake-up capacity failure: the deployment couldn't grab a
                    # GPU. Retrying briefly can succeed; past the deadline it
                    # must surface as "waking", never hang the caller.
                    or (e.code == 429 or "RESOURCE_EXHAUSTED" in body_text)
                )
            )
            if waking and _time.monotonic() + delay < deadline:
                _time.sleep(delay)
                delay = min(delay * 1.5, 15.0)
                continue
            if waking:
                # Bounded retry window exhausted while still waking: distinct
                # error so the play server can tell players to retry shortly.
                raise EngineWakingError(f"HTTP {e.code} after {scale_up_wait:.0f}s") from e
            print(
                f"[fireworks_io] POST {path} failed ({e.code}): {body_text[:500]}",
                file=sys.stderr,
                flush=True,
            )
            raise RuntimeError(f"Fireworks POST {path} failed ({e.code}): {body_text}") from e
        except (TimeoutError, urllib.error.URLError) as e:
            # Socket-level stall (observed while a wake-up capacity failure
            # blocks the request with no HTTP response). Never let it hang the
            # move request: retry within the same window, then report waking.
            if not path.startswith("/inference/"):
                raise
            if _time.monotonic() + delay < deadline:
                _time.sleep(delay)
                delay = min(delay * 1.5, 15.0)
                continue
            raise EngineWakingError(f"no response after {scale_up_wait:.0f}s") from e


# ---------------------------------------------------------------------------
# Account resolution
# ---------------------------------------------------------------------------
def get_account() -> str:
    """Return the Fireworks account resource name, resolving once from the API."""
    global _ACCOUNT
    if _ACCOUNT:
        return _ACCOUNT
    # Allow explicit override (useful when the API key belongs to an org account).
    override = os.environ.get("FIREWORKS_ACCOUNT", "")
    if override:
        _ACCOUNT = override
        return _ACCOUNT
    resp = _get("/v1/accounts")
    accounts = resp.get("accounts", [])
    if not accounts:
        raise RuntimeError("No Fireworks accounts found for this API key.")
    _ACCOUNT = accounts[0]["name"]
    return _ACCOUNT


# ---------------------------------------------------------------------------
# Tokenizer (loaded from HuggingFace; no Tinker dependency)
# ---------------------------------------------------------------------------
def get_tokenizer(model_name: str | None = None):
    """Load the HuggingFace tokenizer for the base model directly.

    Unlike the Tinker path (which fetches the tokenizer from the training
    client), this downloads it from the Hub if not already cached locally.
    The result is a standard HuggingFace ``PreTrainedTokenizer``.
    """
    try:
        from transformers import AutoTokenizer  # type: ignore
    except ImportError as e:
        raise ImportError(
            "transformers is required for the Fireworks provider. "
            "Install it with: pip install transformers"
        ) from e

    hf_name = model_name or os.environ.get("MODEL_NAME", "Qwen/Qwen3-8B")
    # Use fast=False to avoid tiktoken-based tokenizers that aren't needed here.
    tokenizer = AutoTokenizer.from_pretrained(hf_name, trust_remote_code=True)
    return tokenizer


def encode(tokenizer, text: str) -> list[int]:
    return tokenizer.encode(text, add_special_tokens=False)


def decode(tokenizer, token_ids: list[int]) -> str:
    return tokenizer.decode(token_ids)


# ---------------------------------------------------------------------------
# Sampling params -- mirror the tinker_io interface
# ---------------------------------------------------------------------------
@dataclass
class _FireworksSamplingParams:
    """Sampling params in Fireworks' expected shape."""
    max_tokens: int
    temperature: float
    stop: list[str]


def make_sampling_params(
    config=None,
    temperature: float | None = None,
    cot: bool | None = None,
    native: bool | None = None,
    dense: bool | None = None,
) -> "_FireworksSamplingParams":
    """Build Fireworks sampling params from the chess-trainer config.

    Mirrors the tinker_io.make_sampling_params signature so provider_io can
    call either backend transparently.
    """
    from chess_trainer.config import CONFIG
    from chess_trainer.chess_core import (
        STOP_SEQUENCES,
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
        max_tokens = cfg.max_move_tokens
        stop = STOP_SEQUENCES

    return _FireworksSamplingParams(
        max_tokens=max_tokens,
        temperature=cfg.rl_temperature if temperature is None else temperature,
        stop=stop,
    )


# ---------------------------------------------------------------------------
# Inference -- call the Fireworks completions API
# ---------------------------------------------------------------------------
def _inference_model() -> str:
    """Return the deployed model ID to use for inference.

    Preference order:
    1. FIREWORKS_MODEL env var (a deployed fine-tuned adapter, set after training)
    2. FIREWORKS_BASE_MODEL env var
    3. The default Qwen3-8B base model (serverless if enabled by account)
    """
    m = os.environ.get("FIREWORKS_MODEL", "")
    if m:
        return m
    return os.environ.get("FIREWORKS_BASE_MODEL", "accounts/fireworks/models/qwen3-8b")


def resolve_model_for_path(path: str | None) -> str:
    """Map a checkpoint sampler path to a Fireworks model identifier.

    Only ``fireworks://`` paths pin a specific checkpoint.  Any other scheme
    (e.g. a legacy ``tinker://`` registry entry) is NOT a valid Fireworks
    model — we warn and fall back to the configured Fireworks default
    (``FIREWORKS_MODEL`` / base model) instead of passing the bogus string
    through to the API.
    """
    if path and path.startswith("fireworks://"):
        return path.removeprefix("fireworks://")
    fallback = _inference_model()
    if path:
        print(
            f"[fireworks_io] WARNING: checkpoint path '{path}' is not a "
            f"fireworks:// pointer; falling back to the configured Fireworks "
            f"model '{fallback}'."
        )
    return fallback


class FireworksSamplingClient:
    """Lightweight per-checkpoint handle for Fireworks inference.

    Fireworks inference is stateless REST, but callers (the play server,
    evaluate) need a deterministic per-checkpoint model binding — resolving the
    model from a global env var at request time would let one checkpoint's load
    silently redirect another's requests.  This object pins the model at load
    time and mirrors the parts of Tinker's sampling-client surface the callers
    use (``get_tokenizer``).
    """

    def __init__(self, model: str | None = None):
        self.model = model or _inference_model()

    def get_tokenizer(self):
        return get_tokenizer()


def _completions(prompt: str, params: _FireworksSamplingParams, n: int,
                 model: str | None = None) -> list[Sample]:
    """Call /inference/v1/completions and return a list of Samples with logprobs.

    Fireworks returns per-token logprobs when ``logprobs=1`` is set.  We
    request one token's worth of top logprobs -- enough for importance sampling.
    """
    body: dict = {
        "model": model or _inference_model(),
        "prompt": prompt,
        "n": n,
        "max_tokens": params.max_tokens,
        "temperature": params.temperature,
        "logprobs": 1,  # per-token logprob of the chosen token
    }
    if params.stop:
        body["stop"] = params.stop

    resp = _post("/inference/v1/completions", body, timeout=120)

    samples: list[Sample] = []
    for choice in resp.get("choices", []):
        text = choice.get("text", "")
        lp_obj = choice.get("logprobs", {}) or {}
        # Fireworks format: {"tokens": [...], "token_logprobs": [...], "text_offset": [...]}
        token_strings = lp_obj.get("tokens", [])
        logprob_values = lp_obj.get("token_logprobs", [])
        # Encode the text to token IDs (the same tokenizer the model used --
        # used for RL datum building only, so approximate encoding is acceptable).
        # We don't hold a tokenizer here; callers that need exact token_ids for
        # RL should pass the tokenizer via batch_sample_moves. For play/eval
        # the token_ids field is unused, so we leave it empty.
        logprobs: list[float] | None = logprob_values if logprob_values else None
        # token_ids: we can't recover them without the tokenizer here.
        # For RL use batch_sample_moves which has the tokenizer available.
        samples.append(Sample(text=text, token_ids=[], logprobs=logprobs))
    return samples


def _completions_stream(
    prompt: str,
    params: _FireworksSamplingParams,
    model: str | None = None,
) -> Iterator[str]:
    """Stream text delta chunks from the Fireworks SSE completions API.

    Yields ``str`` delta chunks as they arrive from the server.  The caller
    accumulates them to get the full completion text.  Retries on transient
    scale-up 503/404s with the same backoff as ``_post``.

    Note: ``n`` is forced to 1 — the Fireworks streaming endpoint only
    supports a single candidate per request.
    """
    body: dict = {
        "model": model or _inference_model(),
        "prompt": prompt,
        "n": 1,
        "max_tokens": params.max_tokens,
        "temperature": params.temperature,
        "stream": True,
    }
    if params.stop:
        body["stop"] = params.stop

    url = f"{_API_BASE}/inference/v1/completions"
    data = json.dumps(body).encode()
    deadline = time.monotonic() + min(300.0, _WAKE_WAIT_DEFAULT)
    delay = 3.0
    while True:
        req = urllib.request.Request(
            url, data=data, headers=_headers(), method="POST"
        )
        try:
            with urllib.request.urlopen(req, timeout=120) as resp:
                for raw_line in resp:
                    line = raw_line.decode("utf-8").rstrip("\r\n")
                    if not line or not line.startswith("data: "):
                        continue
                    payload = line[6:]
                    if payload == "[DONE]":
                        return
                    try:
                        ev = json.loads(payload)
                        delta = ev["choices"][0].get("text", "")
                        if delta:
                            yield delta
                    except (json.JSONDecodeError, KeyError, IndexError):
                        continue
            return
        except urllib.error.HTTPError as e:
            body_text = e.read().decode()
            waking = (e.code == 503 and "DEPLOYMENT_SCALING_UP" in body_text) or (
                e.code in (404, 429, 502, 503)
                and (
                    "NOT_FOUND" in body_text
                    or "RESOURCE_EXHAUSTED" in body_text
                    or "upstream connect" in body_text.lower()
                    or e.code in (429, 502, 503)
                )
            )
            if waking and time.monotonic() + delay < deadline:
                time.sleep(delay)
                delay = min(delay * 1.5, 15.0)
                continue
            if waking:
                raise EngineWakingError(f"HTTP {e.code}") from e
            print(
                f"[fireworks_io] stream {url} failed ({e.code}): {body_text[:300]}",
                file=sys.stderr,
                flush=True,
            )
            raise RuntimeError(
                f"Fireworks stream failed ({e.code}): {body_text[:200]}"
            ) from e
        except (TimeoutError, urllib.error.URLError) as e:
            # Socket stall during wake-up; retry within the window, then
            # surface a distinct waking error instead of hanging the stream.
            if time.monotonic() + delay < deadline:
                time.sleep(delay)
                delay = min(delay * 1.5, 15.0)
                continue
            raise EngineWakingError("stream got no response") from e


def _client_model(sampling_client) -> str | None:
    """Extract the pinned model from a FireworksSamplingClient, if given."""
    return getattr(sampling_client, "model", None)


def sample_moves(
    sampling_client,  # FireworksSamplingClient or None
    tokenizer,
    prompt: str,
    num_samples: int,
    sampling_params: _FireworksSamplingParams,
) -> list[Sample]:
    """Generate ``num_samples`` candidates for one prompt via Fireworks.

    If ``sampling_client`` is a :class:`FireworksSamplingClient`, its pinned
    model is used; otherwise the env-var default is resolved per request.
    This keeps the call signature compatible with ``tinker_io.sample_moves``.
    """
    samples = _completions(prompt, sampling_params, num_samples,
                           model=_client_model(sampling_client))
    if tokenizer is not None:
        # Re-encode text -> token_ids so RL datum building works correctly.
        for s in samples:
            s.token_ids = encode(tokenizer, s.text)
    return samples


def batch_sample_moves(
    sampling_client,  # FireworksSamplingClient or None
    tokenizer,
    prompts: list[str],
    num_samples: int,
    sampling_params: _FireworksSamplingParams,
) -> list[list[Sample]]:
    """Sample answers for many prompts.

    Fireworks supports ``n>1`` in a single call, but not batching of different
    prompts in one request.  We submit them concurrently using threads since the
    Fireworks latency is network-bound.
    """
    import concurrent.futures

    model = _client_model(sampling_client)

    def _one(prompt: str) -> list[Sample]:
        samples = _completions(prompt, sampling_params, num_samples, model=model)
        if tokenizer is not None:
            for s in samples:
                s.token_ids = encode(tokenizer, s.text)
        return samples

    with concurrent.futures.ThreadPoolExecutor(max_workers=min(len(prompts), 16)) as ex:
        futs = [ex.submit(_one, p) for p in prompts]
        return [f.result() for f in futs]


def score_completions(
    prompt: str,
    completions: list[str],
    *,
    sampling_client=None,
    model: str | None = None,
    max_workers: int | None = None,
) -> list[float]:
    """Teacher-forced total logprob of each ``completion`` after ``prompt``.

    The Fireworks completions API supports ``echo=True`` + ``logprobs`` with
    ``max_tokens=0``: it returns the per-token logprobs of the *prompt* itself
    without generating anything. Sending ``prompt + completion`` and summing
    the logprobs of the tokens whose ``text_offset`` falls inside the
    completion span reproduces Tinker's ``compute_logprobs`` scoring -- the
    piece the legality-constrained greedy rescue needs (GREEDY_GAP_VERDICT.md).

    Raises instead of zero-filling when the API returns no logprobs or an
    empty completion span -- a silent 0.0 would corrupt the argmax ranking.
    """
    import concurrent.futures

    m = model or _client_model(sampling_client) or _inference_model()

    def _one(completion: str) -> float:
        body = {
            "model": m,
            "prompt": prompt + completion,
            "max_tokens": 0,
            "echo": True,
            "logprobs": 1,
            "temperature": 0.0,
        }
        resp = _post("/inference/v1/completions", body, timeout=120)
        choices = resp.get("choices") or []
        lp = (choices[0].get("logprobs") if choices else None) or {}
        offsets = lp.get("text_offset") or []
        values = lp.get("token_logprobs") or []
        span = [
            v for off, v in zip(offsets, values) if off >= len(prompt)
        ]
        if not span or any(v is None for v in span):
            raise RuntimeError(
                "Fireworks echo scoring returned no usable logprobs for the "
                f"completion span (model {m}, {len(values)} prompt tokens) -- "
                "cannot rank constrained moves correctly."
            )
        return float(sum(span))

    worker_cap = 16 if max_workers is None else max(1, int(max_workers))
    with concurrent.futures.ThreadPoolExecutor(
        max_workers=min(len(completions), worker_cap) or 1
    ) as ex:
        return list(ex.map(_one, completions))


def require_action_logprobs(sample: Sample) -> list[float]:
    """Return logprobs or raise -- same contract as tinker_io."""
    if sample.logprobs is None:
        raise RuntimeError(
            "Fireworks sampler returned no per-token logprobs. "
            "Ensure logprobs=1 is set in the request."
        )
    return sample.logprobs


# ---------------------------------------------------------------------------
# SFT job launch (managed fine-tuning via Fireworks API)
# ---------------------------------------------------------------------------
def _base_model_for_finetuning() -> str:
    return os.environ.get("FIREWORKS_BASE_MODEL", "accounts/fireworks/models/qwen3-8b")


def upload_training_file(jsonl_path: str, dataset_id: str | None = None) -> str:
    """Upload a JSONL dataset to Fireworks and return the dataset resource name.

    Fireworks expects chat-formatted JSONL (each line: ``{"messages": [...]}``)
    for SFT.  The caller is responsible for converting the chess-trainer
    ``{"prompt": ..., "completion": ...}`` rows to this format first.

    Flow (verified live 2026-07-16):
      1. ``POST /v1/{account}/datasets``  — create the dataset record
      2. ``POST /v1/{account}/datasets/{id}:upload`` — multipart file upload
      3. ``GET`` the dataset until state READY

    Returns the dataset resource name (``accounts/.../datasets/<id>``).
    """
    account = get_account()
    key = os.environ.get("FIREWORKS_API_KEY", "")
    if not key:
        raise EnvironmentError("FIREWORKS_API_KEY not set")

    if dataset_id is None:
        import re
        import time as _time
        stem = os.path.splitext(os.path.basename(jsonl_path))[0]
        stem = re.sub(r"[^a-z0-9-]", "-", stem.lower()).strip("-")[:40] or "dataset"
        dataset_id = f"{stem}-{int(_time.time())}"

    n_rows = sum(1 for line in open(jsonl_path) if line.strip())

    # 1. Create the dataset record.
    resp = _post(f"/v1/{account}/datasets", {
        "datasetId": dataset_id,
        "dataset": {
            "displayName": dataset_id,
            "userUploaded": {},
            "exampleCount": str(n_rows),
        },
    })
    dataset_name = resp.get("name") or f"{account}/datasets/{dataset_id}"

    # 2. Upload the file (multipart/form-data; no requests library needed).
    # The multipart body is staged to a temp file and streamed from disk so a
    # multi-GB dataset never has to fit in memory (2M-row corpora are ~1GB+).
    boundary = "----FireworksDatasetBoundary"
    head = (
        f"--{boundary}\r\n"
        f'Content-Disposition: form-data; name="file"; filename="dataset.jsonl"\r\n'
        f"Content-Type: application/octet-stream\r\n\r\n"
    ).encode()
    tail = f"\r\n--{boundary}--\r\n".encode()
    body_path = jsonl_path + ".multipart.tmp"
    with open(body_path, "wb") as out, open(jsonl_path, "rb") as f:
        out.write(head)
        while True:
            chunk = f.read(8 * 1024 * 1024)
            if not chunk:
                break
            out.write(chunk)
        out.write(tail)
    headers = {
        "Authorization": f"Bearer {key}",
        "Content-Type": f"multipart/form-data; boundary={boundary}",
        "Content-Length": str(os.path.getsize(body_path)),
    }
    url = f"{_API_BASE}/v1/{account}/datasets/{dataset_id}:upload"
    try:
        with open(body_path, "rb") as body_f:
            req = urllib.request.Request(url, data=body_f, headers=headers, method="POST")
            try:
                with urllib.request.urlopen(req, timeout=3600) as r:
                    json.loads(r.read() or b"{}")
            except urllib.error.HTTPError as e:
                raise RuntimeError(
                    f"Dataset upload failed ({e.code}): {e.read().decode()}"
                ) from e
    finally:
        try:
            os.remove(body_path)
        except OSError:
            pass

    # 3. Wait for the dataset to be READY.
    import time as _time
    for _ in range(60):
        ds = _get(f"/v1/{dataset_name}")
        state = ds.get("state", "")
        if state == "READY":
            return dataset_name
        if state in ("FAILED", "UNSPECIFIED"):
            raise RuntimeError(f"Dataset entered state {state}: {ds}")
        _time.sleep(5)
    raise RuntimeError(f"Dataset {dataset_name} not READY after 5 minutes")


def launch_sft_job(
    file_name: str,
    *,
    lora_rank: int = 32,
    n_epochs: int = 1,
    learning_rate: float = 2e-4,
    batch_size: int = 64,
    job_display_name: str | None = None,
    base_model: str | None = None,
    warm_start_from: str | None = None,
) -> str:
    """Launch a Fireworks supervised fine-tuning job and return the job resource name.

    The job runs asynchronously; poll it with ``get_sft_job_status``.

    ``lora_rank=0`` launches a FULL-PARAMETER job (no separate flag exists;
    verified live 2026-07-19 -- see fw-custom-base-finetune notes). Pass
    ``base_model`` to override the env-resolved base (e.g. to continue from a
    previous job's ``outputModel``), or ``warm_start_from`` to use the
    dedicated warm-start field instead.

    Returns the job resource name (e.g. ``accounts/.../supervisedFineTuningJobs/job-123``).
    """
    account = get_account()
    # Flat fields (Training V2); "hyperparameters" object and "batchSize" are
    # rejected — verified live 2026-07-16.
    body = {
        "baseModel": base_model or _base_model_for_finetuning(),
        "dataset": file_name,
        "loraRank": lora_rank,
        "epochs": n_epochs,
        "learningRate": learning_rate,
        "batchSizeSamples": batch_size,
    }
    if warm_start_from:
        body["warmStartFrom"] = warm_start_from
    if job_display_name:
        body["displayName"] = job_display_name

    resp = _post(f"/v1/{account}/supervisedFineTuningJobs", body)
    return resp["name"]


def get_sft_job_status(job_name: str) -> dict:
    """Poll the status of a Fireworks SFT job.

    Returns the full job dict; the key fields are:
      ``state``  -- RUNNING | COMPLETED | FAILED
      ``model``  -- the fine-tuned model resource name (when COMPLETED)
    """
    return _get(f"/v1/{job_name}")


def wait_for_sft_job(job_name: str, poll_interval_s: int = 30, timeout_s: int = 86400,
                     on_poll=None) -> dict:
    """Block until the SFT job finishes and return the completed job dict.

    Polls every ``poll_interval_s`` seconds and times out after ``timeout_s``
    seconds.  Progress is printed to stdout so the run-status contract can pick
    it up.
    """
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        job = get_sft_job_status(job_name)
        state = job.get("state", "UNKNOWN")
        print(f"[fireworks_sft] job={job_name} state={state}")
        if on_poll is not None:
            # Keep the run-status doc warm so the status CLI doesn't flag the
            # run STALE? while the remote job is legitimately training.
            on_poll(state)
        # Live states are JOB_STATE_* (e.g. JOB_STATE_RUNNING); accept both.
        if state in ("COMPLETED", "JOB_STATE_COMPLETED"):
            return job
        if state in ("FAILED", "JOB_STATE_FAILED", "JOB_STATE_CANCELLED"):
            raise RuntimeError(f"Fireworks SFT job failed: {job.get('status', job.get('error', 'unknown error'))}")
        time.sleep(poll_interval_s)
    raise TimeoutError(f"Fireworks SFT job timed out after {timeout_s}s")


def deploy_fine_tuned_model(model_name: str, display_name: str | None = None) -> str:
    """Create a dedicated deployment for a fine-tuned model and return its resource name.

    This is required because Qwen3-8B does not support serverless inference on
    Fireworks; a dedicated deployment must be created to serve it.  The
    FIREWORKS_MODEL env var should be set to the result so the sampling path
    uses it.

    Returns the deployed model resource name.
    """
    account = get_account()
    body = {
        "model": model_name,
        "deployment": {
            "dedicatedDeployment": {}
        }
    }
    if display_name:
        body["displayName"] = display_name
    resp = _post(f"/v1/{account}/deployedModels", body)
    return resp.get("name", "")

def list_deployments() -> list[dict]:
    """Return every deployment on the account, following all result pages."""
    account = get_account()
    path = f"/v1/{account}/deployments"
    deployments: list[dict] = []
    seen_tokens: set[str] = set()
    while True:
        resp = _get(path)
        if not isinstance(resp, dict):
            raise RuntimeError("Fireworks deployment list returned a non-object response")
        page = resp.get("deployments", [])
        if not isinstance(page, list):
            raise RuntimeError("Fireworks deployment list has invalid deployments")
        deployments.extend(page)
        token = resp.get("nextPageToken")
        if not token:
            return deployments
        if not isinstance(token, str) or token in seen_tokens:
            raise RuntimeError("Fireworks deployment list has an invalid pagination token")
        seen_tokens.add(token)
        path = (
            f"/v1/{account}/deployments?pageToken="
            f"{urllib.parse.quote(token, safe='')}"
        )


@dataclass(frozen=True)
class DeploymentTeardownProof:
    deployment_id: str
    terminal_state: str


def require_teardown_proof(
    proof: DeploymentTeardownProof, deployment_id: str
) -> DeploymentTeardownProof:
    """Validate a teardown proof before a caller records successful cleanup."""
    if (
        not isinstance(proof, DeploymentTeardownProof)
        or proof.deployment_id != deployment_id
        or proof.terminal_state not in ("DELETED", "ABSENT")
    ):
        raise ValueError(
            f"valid teardown proof required for deployment {deployment_id!r}"
        )
    return proof


def _is_typed_http_404(error: BaseException) -> bool:
    """Recognize HTTP 404 by type/status while walking explicit exception causes."""
    current: BaseException | None = error
    seen: set[int] = set()
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        if isinstance(current, urllib.error.HTTPError) and current.code == 404:
            return True
        if (
            isinstance(current, FireworksHTTPError)
            and current.status_code == 404
        ):
            return True
        current = current.__cause__
    return False


def verify_deployment_teardown(
    deployment_id: str,
    *,
    get=None,
    list_deployments=None,
    attempts: int = 120,
    poll_seconds: float = 5,
) -> DeploymentTeardownProof:
    """Require independent item-GET and complete account-list teardown evidence."""
    if not isinstance(deployment_id, str) or not deployment_id:
        raise ValueError("deployment_id must be a nonempty string")
    if attempts < 1:
        raise ValueError("attempts must be at least 1")

    get_fn = get or (lambda resource_id: _get(f"/v1/{resource_id}"))
    list_fn = list_deployments or globals()["list_deployments"]
    last_get_state = "UNKNOWN"
    last_list_state = "UNKNOWN"

    for attempt in range(attempts):
        get_terminal: str | None = None
        try:
            deployment = get_fn(deployment_id)
        except Exception as exc:
            if _is_typed_http_404(exc):
                get_terminal = "ABSENT"
                last_get_state = "ABSENT"
            else:
                raise RuntimeError(
                    f"could not verify teardown GET for {deployment_id}"
                ) from exc
        else:
            if not isinstance(deployment, dict):
                raise RuntimeError("deployment GET returned a non-object response")
            returned_name = deployment.get("name")
            if returned_name is not None and returned_name != deployment_id:
                raise RuntimeError("deployment GET returned the wrong resource")
            state = deployment.get("state")
            if not isinstance(state, str) or not state:
                raise RuntimeError("deployment GET response has no valid state")
            last_get_state = state
            if state == "DELETED":
                get_terminal = "DELETED"

        try:
            deployments = list_fn()
        except Exception as exc:
            raise RuntimeError(
                f"could not verify deployment list for {deployment_id}"
            ) from exc
        if not isinstance(deployments, list):
            raise RuntimeError("deployment list returned a non-list response")

        matching = []
        for deployment in deployments:
            if not isinstance(deployment, dict):
                raise RuntimeError("deployment list contains a non-object entry")
            name = deployment.get("name")
            if not isinstance(name, str) or not name:
                raise RuntimeError("deployment list entry has no valid name")
            if name == deployment_id:
                matching.append(deployment)

        list_terminal = not matching
        if matching:
            states = [deployment.get("state") for deployment in matching]
            if any(not isinstance(state, str) or not state for state in states):
                raise RuntimeError("matching deployment list entry has no valid state")
            last_list_state = ",".join(states)
            list_terminal = all(state == "DELETED" for state in states)
        else:
            last_list_state = "ABSENT"

        if get_terminal is not None and list_terminal:
            return DeploymentTeardownProof(deployment_id, get_terminal)
        if attempt + 1 < attempts:
            time.sleep(poll_seconds)

    raise RuntimeError(
        f"deployment teardown not verified after {attempts} attempts: "
        f"{deployment_id} GET={last_get_state} list={last_list_state}"
    )


def teardown_deployment(
    deployment_id: str,
    *,
    attempts: int = 120,
    poll_seconds: float = 5,
) -> DeploymentTeardownProof:
    """Delete a canonical Fireworks deployment and independently prove teardown."""
    import re

    if not isinstance(deployment_id, str) or not re.fullmatch(
        r"accounts/[^/?#]+/deployments/[^/?#]+", deployment_id
    ):
        raise ValueError(
            "deployment_id must be accounts/<account>/deployments/<deployment>"
        )

    url = f"{_API_BASE}/v1/{deployment_id}?ignore_checks=true"
    request = urllib.request.Request(
        url, headers=_headers(), method="DELETE"
    )
    try:
        with urllib.request.urlopen(request, timeout=20):
            pass
    except urllib.error.HTTPError as exc:
        if exc.code != 404:
            body = exc.read().decode()
            raise FireworksHTTPError(
                f"Fireworks DELETE {deployment_id} failed ({exc.code}): {body}",
                exc.code,
            ) from exc

    return verify_deployment_teardown(
        deployment_id, attempts=attempts, poll_seconds=poll_seconds
    )


def convert_dataset_to_fireworks_format(
    src_jsonl: str,
    dst_jsonl: str,
    *,
    system_prompt: str = (
        "You are a chess engine. Given a board position, output a legal UCI move."
    ),
) -> int:
    """Convert chess-trainer SFT JSONL to Fireworks chat fine-tuning format.

    chess-trainer format (one per line):
        {"prompt": "<position text>", "completion": "e2e4"}

    Fireworks SFT format:
        {"messages": [
            {"role": "system", "content": "..."},
            {"role": "user", "content": "<position text>"},
            {"role": "assistant", "content": "e2e4"}
        ]}

    Returns the number of rows written.

    Note: Fireworks SFT applies a chat template automatically.  This loses the
    per-token weight masking that Tinker's ``cross_entropy`` uses (prompt tokens
    get weight 0, completion tokens weight 1).  In the Fireworks format the
    convention is that the *last assistant turn* is the training target, which
    achieves the same effect under standard causal SFT.
    """
    import os

    os.makedirs(os.path.dirname(dst_jsonl) or ".", exist_ok=True)
    n = 0
    with open(src_jsonl) as f_in, open(dst_jsonl, "w") as f_out:
        for line in f_in:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            prompt = row.get("prompt", "")
            completion = row.get("completion", "")
            fw_row = {
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": prompt},
                    {"role": "assistant", "content": completion},
                ]
            }
            f_out.write(json.dumps(fw_row) + "\n")
            n += 1
    return n


# ---------------------------------------------------------------------------
# High-level SFT trainer (arm-file guarded, run-status reporting)
# ---------------------------------------------------------------------------
def run_sft_job(
    dataset_path: str,
    run_id: str,
    rs,  # RunStatus instance
    config=None,
    *,
    job_display_name: str | None = None,
    system_prompt: str | None = None,
) -> dict:
    """Full SFT pipeline: convert dataset → upload → launch → poll → register.

    This is the Fireworks equivalent of ``sft_train.main()``.  It:
    1. Converts the chess-trainer JSONL to Fireworks chat format.
    2. Uploads the file to Fireworks.
    3. Launches the SFT job with config hyperparameters.
    4. Polls until completion, reporting progress via RunStatus.
    5. Returns the completed job dict (contains the fine-tuned model name).

    After this, the caller should call ``deploy_fine_tuned_model`` to create a
    dedicated deployment, and register the result in the checkpoint registry.
    """
    from chess_trainer.config import CONFIG
    cfg = config or CONFIG

    # Attach mode: poll an existing job instead of launching a new one
    # (e.g. after a crash, or when the job was created out-of-band).
    attach_job = os.environ.get("FW_SFT_ATTACH_JOB", "")
    if attach_job:
        print(f"[fireworks_sft] Attaching to existing job: {attach_job}")
        rs.update(phase="train", force=True)
        job = wait_for_sft_job(
            attach_job, on_poll=lambda s: rs.update(metrics={"fw_state": s})
        )
        model = job.get("outputModel") or job.get("model", "")
        print(f"[fireworks_sft] SFT job completed: {model}")
        job["model"] = model
        return job

    converted_path = dataset_path + ".fireworks.jsonl"
    rs.update(phase="convert_dataset", force=True)
    convert_kwargs = {} if system_prompt is None else {"system_prompt": system_prompt}
    n = convert_dataset_to_fireworks_format(dataset_path, converted_path, **convert_kwargs)
    print(f"[fireworks_sft] Converted {n} rows -> {converted_path}")

    rs.update(phase="upload_dataset", force=True)
    file_name = upload_training_file(converted_path)
    print(f"[fireworks_sft] Uploaded dataset -> {file_name}")

    rs.update(phase="launch_job", force=True)
    job_name = launch_sft_job(
        file_name,
        lora_rank=cfg.lora_rank,
        n_epochs=cfg.sft_epochs,
        learning_rate=cfg.sft_learning_rate,
        batch_size=cfg.sft_batch_size,
        job_display_name=job_display_name or f"chess-sft-{run_id}",
    )
    print(f"[fireworks_sft] SFT job launched: {job_name}")

    rs.update(phase="train", force=True)
    job = wait_for_sft_job(
        job_name, on_poll=lambda s: rs.update(metrics={"fw_state": s})
    )
    model = job.get("outputModel") or job.get("model", "")
    print(f"[fireworks_sft] SFT job completed: {model or 'no model in response'}")
    job["model"] = model
    return job

def ensure_deployment(model_name: str, display_name: str | None = None) -> str:
    """Reuse a READY deployment serving ``model_name`` if one exists, else
    create a dedicated one with the model as its base (that's how Fireworks
    fine-tuned Qwen3-8B models are served; ``deployedModels`` addon attach
    rejects them).  Returns the deployment resource name to pin in the
    ``fireworks://<model>#<deployment>`` checkpoint pointer.

    ``display_name`` names the deployment in the Fireworks console.  Always
    pass a human-readable run/lane name (e.g. ``vote9-outcome-rl``); without
    it the console shows only the opaque auto-generated id and nobody can
    tell which experiment is burning a GPU.
    """
    live = find_live_deployment(model_name)
    if live:
        print(f"[fireworks_io] Reusing warm deployment {live} for {model_name}")
        return live
    print(f"[fireworks_io] No warm deployment for {model_name}; creating a dedicated one.")
    if not display_name:
        # Fall back to the model's trailing segment, which at least beats an
        # opaque deployment id in the console.
        display_name = model_name.rsplit("/", 1)[-1]
    account = get_account()
    resp = _post(f"/v1/{account}/deployments", {
        "baseModel": model_name,
        "displayName": display_name,
        # NOTE: never create with minReplicas=0 -- that wedges the deployment
        # in CREATING (see FIREWORKS_FEASIBILITY.md); scale down after READY.
        "minReplicaCount": 1,
        "maxReplicaCount": 1,
        # Required for non-embeddings engines; mirror the params of the
        # account's existing Qwen3-8B fine-tune deployments.
        "acceleratorType": os.environ.get("FIREWORKS_ACCELERATOR", "NVIDIA_B200_180GB"),
        "acceleratorCount": 1,
        "precision": "BF16",
    })
    name = resp.get("name", "")
    deadline = time.time() + 1800
    while time.time() < deadline:
        dep = _get(f"/v1/{name}")
        state = dep.get("state", "")
        print(f"[fireworks_io] deployment {name} state={state}")
        if state == "READY":
            return name
        if state in ("FAILED", "DELETED"):
            raise RuntimeError(f"Deployment {name} entered state {state}: {dep}")
        time.sleep(20)
    raise TimeoutError(f"Deployment {name} not READY after 30 minutes")

def find_live_deployment(model_name: str | None = None) -> str | None:
    """Return the resource name of a READY deployment, or ``None``.

    With ``model_name`` given, only a deployment serving that base model
    counts.  Without it, any READY deployment is returned (useful for LoRA
    addons that can ride an already-warm base deployment).  Reusing a warm
    deployment avoids both the spin-up wait and a second hourly GPU bill.
    """
    for dep in list_deployments():
        if dep.get("state") != "READY":
            continue
        if model_name and dep.get("baseModel") not in (model_name, None, ""):
            continue
        name = dep.get("name")
        if name:
            return name
    return None

def _chat_completion_letter(
    user_prompt: str,
    *,
    model: str,
    system_prompt: str,
    top_logprobs: int = 5,
) -> tuple[str, list[tuple[str, float]] | None]:
    """One chat completion expected to answer with a single bucket letter.

    Uses the *chat* endpoint (not raw completions) so inference goes through
    the same chat template the Fireworks SFT job trained under -- a raw
    completion against a chat-trained model is a silent format mismatch.

    Returns ``(text, top_logprobs)`` where top_logprobs is a list of
    (token, logprob) alternatives for the FIRST generated token, or ``None``
    if the API didn't return them.
    """
    body: dict = {
        "model": model,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        "max_tokens": 4,
        "temperature": 0.0,
        "logprobs": True,
        "top_logprobs": top_logprobs,
    }
    # Transient 5xx/429s happen right after a deployment turns READY and under
    # burst load; a single blip must not forfeit a whole benchmark game.
    last_err: Exception | None = None
    for attempt in range(6):
        try:
            resp = _post("/inference/v1/chat/completions", body, timeout=120)
            break
        except RuntimeError as e:
            msg = str(e)
            if any(t in msg for t in ("(503)", "(502)", "(429)", "(500)", "reset", "connect error")):
                last_err = e
                time.sleep(min(60, 2 ** attempt * 5))
                continue
            raise
    else:
        raise RuntimeError(f"Fireworks chat completion failed after retries: {last_err}")
    choice = (resp.get("choices") or [{}])[0]
    text = (choice.get("message") or {}).get("content", "") or ""
    tops: list[tuple[str, float]] | None = None
    lp = choice.get("logprobs") or {}
    content = lp.get("content") or []
    if content:
        first = content[0] or {}
        alts = first.get("top_logprobs") or []
        parsed = [
            (a.get("token", ""), float(a["logprob"]))
            for a in alts
            if isinstance(a, dict) and "logprob" in a
        ]
        if parsed:
            tops = parsed
    return text, tops

def batch_score_value_prompts(
    sampling_client,
    prompts: list[str],
    *,
    system_prompt: str,
) -> list[float | None]:
    """Score value-query prompts, returning an expected win% per prompt.

    For each prompt: read the first-token top-logprobs and compute the
    probability-weighted expected win% over the bucket letters present; fall
    back to the bucket midpoint of the greedily generated letter when the API
    returns no logprobs.  ``None`` when the answer isn't a bucket letter at
    all -- the caller decides how a harness treats an unscorable candidate.
    Requests run concurrently (network-bound, one short token each).
    """
    import concurrent.futures
    import math

    from chess_trainer import chess_core

    model = _client_model(sampling_client) or _inference_model()

    def _score(prompt: str) -> float | None:
        text, tops = _chat_completion_letter(
            prompt, model=model, system_prompt=system_prompt
        )
        if tops:
            total_p = 0.0
            acc = 0.0
            for token, logprob in tops:
                bucket = chess_core.letter_to_bucket(token)
                if bucket is None:
                    continue
                p = math.exp(logprob)
                total_p += p
                acc += p * chess_core.bucket_to_win_prob(bucket)
            if total_p > 0:
                return acc / total_p
        bucket = chess_core.parse_value_bucket(text)
        return chess_core.bucket_to_win_prob(bucket) if bucket is not None else None

    with concurrent.futures.ThreadPoolExecutor(max_workers=min(len(prompts), 16)) as ex:
        futs = [ex.submit(_score, p) for p in prompts]
        return [f.result() for f in futs]
