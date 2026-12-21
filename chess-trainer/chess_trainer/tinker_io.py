"""
tinker_io -- the bridge to Tinker
=================================

This is the only module that talks to Tinker, and it is deliberately thin.
Tinker's whole philosophy is that training reduces to a *tiny* set of primitives:

    forward_backward  -- compute the loss and its gradients for a batch
    optim_step        -- apply those gradients (Adam)
    sample            -- generate text from the current weights
    save_state        -- checkpoint

Everything else in this project is ordinary Python around those four calls. If
you understand this file, you understand how Tinker is used; the training scripts
just orchestrate it.

The two ideas worth slowing down for
------------------------------------
**1. Tokenization + the causal "shift".** A language model predicts the *next*
token at every position. So for a sequence ``t = [t0, t1, ..., tN]`` we feed the
model ``t[:-1]`` and ask it to predict ``t[1:]``. The label at position *i* is the
token that actually followed position *i*. Getting this off-by-one right is the
difference between learning and noise.

**2. Loss masking (weights).** During supervised fine-tuning we only want the
model to be graded on the *move it should output*, not on re-predicting the prompt
we handed it. Tinker's ``cross_entropy`` loss takes a ``weights`` vector (one
number per target position); we set it to ``1.0`` on the completion tokens and
``0.0`` everywhere else. Same trick, later, carries the RL ``advantages``.
"""

from __future__ import annotations

import os
import threading
from dataclasses import dataclass

import numpy as np
import tinker
from tinker import types

from chess_trainer.config import Config, CONFIG


# ---------------------------------------------------------------------------
# Client creation. `ServiceClient` reads your TINKER_API_KEY from the
# environment; we never pass keys around in code.
# ---------------------------------------------------------------------------
def make_service_client() -> "tinker.ServiceClient":
    return tinker.ServiceClient()


def make_training_client(config: Config = CONFIG):
    """Create a fresh LoRA training client for the configured base model.

    A LoRA (Low-Rank Adaptation) client trains a small adapter on top of the
    frozen base model -- cheap, fast, and all we need to teach a narrow skill.
    """
    sc = make_service_client()
    return sc.create_lora_training_client(base_model=config.model_name, rank=config.lora_rank)


def get_tokenizer(training_client):
    """The base model's tokenizer (a Hugging Face ``PreTrainedTokenizer``).

    We always use the model's *own* tokenizer -- token ids only mean something to
    the model that produced them.
    """
    return training_client.get_tokenizer()


def encode(tokenizer, text: str) -> list[int]:
    """Text -> token ids. ``add_special_tokens=False`` because we control the
    exact string format ourselves and don't want surprise BOS/EOS tokens shifting
    our carefully-aligned masks."""
    return tokenizer.encode(text, add_special_tokens=False)


def decode(tokenizer, token_ids: list[int]) -> str:
    return tokenizer.decode(token_ids)


# ---------------------------------------------------------------------------
# Building a supervised (SFT) datum.
# ---------------------------------------------------------------------------
def build_sft_datum(tokenizer, prompt: str, completion: str, weight: float = 1.0) -> types.Datum:
    """Turn one (prompt, completion) pair into a Tinker training example.

    Walkthrough of the shift + mask (the heart of the file):

        prompt_ids       = P          (length p)
        completion_ids   = C          (length c)
        full             = P + C      (length p + c)

        model_input      = full[:-1]  -> what the model reads
        target_tokens    = full[1:]   -> what it should predict at each position
        weights          = 0 for the prompt region, 1 for the completion region

    Why ``weights = [0]*(p-1) + [1]*c``? Target position *j* is graded on
    predicting ``full[j+1]``. The completion tokens are ``full[p .. p+c-1]``, so
    they are the labels at target positions ``j = p-1 .. p+c-2`` -- exactly *c*
    positions, and the first of them is "predict the first move token given the
    end of the prompt", which is precisely the decision we care about.

    ``weight`` scales the completion-token loss mask uniformly (default 1.0, the
    historical behavior). The rehearsal anchor uses it to blend a *down-weighted*
    NLL term into an RL step: with cross_entropy the per-token loss is multiplied
    by its weight, so ``weight=w`` is exactly "w times the SFT loss on this pair".
    """
    prompt_ids = encode(tokenizer, prompt)
    completion_ids = encode(tokenizer, completion)
    return build_sft_datum_from_ids(prompt_ids, completion_ids, weight=weight)


def build_sft_datum_from_ids(
    prompt_ids: list[int], completion_ids: list[int], weight: float = 1.0
) -> types.Datum:
    """Same shift + mask as :func:`build_sft_datum`, but from token ids that were
    already encoded. The SFT trainer pre-tokenizes its whole dataset once up
    front (encoding is pure CPU work that never changes between epochs), so the
    hot training loop only assembles Datums instead of re-running the tokenizer
    on every example every epoch."""
    full = prompt_ids + completion_ids

    model_input = types.ModelInput.from_ints(full[:-1])
    target_tokens = full[1:]
    weights = [0.0] * (len(prompt_ids) - 1) + [float(weight)] * len(completion_ids)

    # Sanity: these three must line up or Tinker will (rightly) reject the datum.
    assert len(target_tokens) == len(weights) == model_input.length

    # Note: ``loss_fn_inputs`` values are numeric arrays (TensorData). The token
    # *labels* live under "target_tokens" as int64; the mask under "weights" as
    # float32. (The model_input is the only field that is a ModelInput.)
    return types.Datum(
        model_input=model_input,
        loss_fn_inputs={
            "target_tokens": types.TensorData.from_numpy(np.array(target_tokens, dtype=np.int64)),
            "weights": types.TensorData.from_numpy(np.array(weights, dtype=np.float32)),
        },
    )


# ---------------------------------------------------------------------------
# Building a reinforcement-learning (RL) datum.
#
# Same shift, but now each *action* token carries two extra numbers:
#   * logprobs   -- the log-probability the sampling policy assigned to it
#                   (needed for the importance-sampling correction), and
#   * advantages -- how much better than average this move was (the reward,
#                   centered within its GRPO group; see rl_train).
# The prompt region gets zeros for both.
# ---------------------------------------------------------------------------
def build_rl_datum(
    prompt_ids: list[int],
    action_ids: list[int],
    action_logprobs: list[float],
    advantage: float,
) -> types.Datum:
    full = prompt_ids + action_ids
    model_input = types.ModelInput.from_ints(full[:-1])
    target_tokens = full[1:]

    pad = len(prompt_ids) - 1
    padded_logprobs = [0.0] * pad + list(action_logprobs)
    padded_advantages = [0.0] * pad + [advantage] * len(action_ids)

    assert len(target_tokens) == len(padded_logprobs) == len(padded_advantages) == model_input.length

    return types.Datum(
        model_input=model_input,
        loss_fn_inputs={
            "target_tokens": types.TensorData.from_numpy(np.array(target_tokens, dtype=np.int64)),
            "logprobs": types.TensorData.from_numpy(np.array(padded_logprobs, dtype=np.float32)),
            "advantages": types.TensorData.from_numpy(np.array(padded_advantages, dtype=np.float32)),
        },
    )


# ---------------------------------------------------------------------------
# Sampling helper (used for RL rollouts, evaluation, and interactive play).
# ---------------------------------------------------------------------------
@dataclass
class Sample:
    """One generated answer, with everything downstream code needs.

    ``logprobs`` is ``None`` when the sampler did not return per-token
    log-probabilities. That is fine for greedy eval/play (which ignore them) but
    is a hard error for RL -- see ``sample_moves`` and ``rl_train`` -- because
    ``importance_sampling`` needs the behavior-policy logprobs to be correct. We
    keep it ``None`` rather than fabricating zeros so the mistake can't pass
    silently."""

    text: str
    token_ids: list[int]
    logprobs: list[float] | None
    # Populated by river_io._to_sample when the raw completion contained a
    # <think>…</think> block that was stripped before text was set.  None for
    # Tinker/Fireworks samples and for River samples that emitted no <think>.
    reasoning: str | None = None


def make_sampling_params(
    config: Config = CONFIG,
    temperature: float | None = None,
    cot: bool | None = None,
    native: bool | None = None,
    dense: bool | None = None,
    pick: bool | None = None,
) -> types.SamplingParams:
    from chess_trainer.chess_core import (
        STOP_SEQUENCES,
        COT_STOP_SEQUENCES,
        NATIVE_STOP_SEQUENCES,
        DENSE_STOP_SEQUENCES,
        PICK_STOP_SEQUENCES,
    )

    # Three prompt styles, each with its own token budget + stop condition:
    #   * native thinking -- the biggest budget (a long <think> trace + the answer),
    #     stopping at the chat template's <|im_end|>; requested per-call via
    #     ``native`` or the campaign-wide ``config.native_thinking`` flag.
    #   * chain-of-thought -- a big budget (reasoning + move), stopping at the
    #     closing <move> tag (a newline would truncate the reasoning).
    #   * terse -- a tiny budget, stopping at the first newline (one move, stop).
    # ``cot``/``native`` let a caller (e.g. the webapp, or the eval harness) pick a
    # style per-call; they default to the campaign-wide config flags.
    use_native = config.native_thinking if native is None else native
    use_dense = config.dense_cot if dense is None else dense
    use_pick = config.pick_format if pick is None else pick
    use_cot = config.rl_cot if cot is None else cot
    if use_native:
        max_tokens = config.native_thinking_max_tokens
        stop = NATIVE_STOP_SEQUENCES
    elif use_pick:
        # Harness-enumerated pick: the completion is one <move>uci</move> tag,
        # so the budget is tiny and generation stops at the closing tag.
        max_tokens = config.pick_max_tokens
        stop = PICK_STOP_SEQUENCES
    elif use_dense:
        # Dense enumerate-and-score trace: the whole scored move list + <move>
        # tag needs its own (bigger) budget; stop matches the CoT </move>.
        max_tokens = config.dense_max_tokens
        stop = DENSE_STOP_SEQUENCES
    elif use_cot:
        max_tokens = config.cot_max_tokens
        stop = COT_STOP_SEQUENCES
    else:
        max_tokens = config.max_move_tokens
        stop = STOP_SEQUENCES

    return types.SamplingParams(
        max_tokens=max_tokens,
        temperature=config.rl_temperature if temperature is None else temperature,
        stop=stop,
    )


def _samples_from_response(tokenizer, response) -> list[Sample]:
    samples: list[Sample] = []
    for seq in response.sequences:
        token_ids = list(seq.tokens)
        # Do NOT fabricate logprobs. If the sampler didn't return them, leave
        # them None so RL fails loudly instead of training on wrong ratios.
        logprobs = list(seq.logprobs) if seq.logprobs is not None else None
        samples.append(Sample(text=decode(tokenizer, token_ids), token_ids=token_ids, logprobs=logprobs))
    return samples


# ---------------------------------------------------------------------------
# Hung-session watchdog. A Tinker sampling future can block forever if the
# underlying transport wedges (observed twice: wide benches frozen mid-half at
# game 44/50 and 31/50 with zero output). The SDK exposes no reliable timeout,
# so long-running evals wrap sampling calls in a wall-clock watchdog and, on
# expiry, throw away the sampling client and rebuild it from the sampler path
# (bounded retries). Mirrors river_io's dead-channel watchdog.
# ---------------------------------------------------------------------------
def _sample_timeout() -> float:
    """Wall-clock budget (seconds) for one sampling call; 0 disables."""
    return float(os.environ.get("TINKER_SAMPLE_TIMEOUT", "300"))


def _sample_retries() -> int:
    """How many fresh-session attempts a wedged call gets before failing."""
    return max(1, int(os.environ.get("TINKER_SAMPLE_RETRIES", "3")))


class TinkerSampleWedgeError(RuntimeError):
    """A sampling call exceeded its wall-clock budget (hung session)."""


def _watchdog_call(fn, wall_secs: float):
    """Run ``fn()`` under a hard wall-clock bound.

    The call runs on a daemon thread; if it fails to finish in ``wall_secs``
    the caller gets :class:`TinkerSampleWedgeError` and moves on (the
    abandoned thread is a daemon and dies with the process; once the wedged
    client is dropped its channel is garbage-collected out from under it).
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

    threading.Thread(target=_run, daemon=True, name="tinker-sample-call").start()
    if not done.wait(wall_secs):
        raise TinkerSampleWedgeError(
            f"Tinker sampling call did not return within {wall_secs:.0f}s wall clock"
        )
    if "error" in box:
        raise box["error"]
    return box["result"]


def wall_clock_call(fn, wall_secs: float):
    """Public entry point to the wedge watchdog for callers outside this module.

    Same contract as the internal helper: run ``fn()`` on a daemon thread and
    raise :class:`TinkerSampleWedgeError` if it has not returned within
    ``wall_secs``. Sampling is not the only thing that can wedge -- SFT
    ``forward_backward``/``save_state`` futures block forever on the same dead
    transport -- so the training loop borrows this rather than growing a second
    copy of it."""
    return _watchdog_call(fn, wall_secs)


def await_future(future, what: str = "Tinker operation", *, wall_secs: float | None = None):
    """Resolve ``future.result()`` under a hard wall-clock deadline.

    The shared trainer-side rule: NO raw-future ``.result()`` without a
    deadline. Tinker futures (``forward_backward`` / ``optim_step`` /
    ``save_state`` / ``save_weights_for_sampler`` / ``compute_logprobs``)
    block forever on a dead transport -- the SDK's own timeout never fires
    once the channel is wedged -- so every trainer call site resolves through
    this helper instead of calling ``.result()`` directly.

    Deadline: ``wall_secs`` if given, else TINKER_FUTURE_TIMEOUT seconds
    (default 900; 0 disables). On expiry raises
    :class:`TinkerSampleWedgeError` labelled with ``what``: the run dies
    loudly and its supervisor / checkpoint-resume machinery takes over,
    instead of freezing silently. Errors raised by the future itself
    propagate unchanged.

    (``sft_train`` keeps its own ``_await_training_future``: same watchdog,
    plus the WEDGE_EXIT resumable-exit contract.)
    """
    if wall_secs is None:
        wall_secs = float(os.environ.get("TINKER_FUTURE_TIMEOUT", "900"))
    if wall_secs <= 0:
        return future.result()
    try:
        return _watchdog_call(future.result, wall_secs)
    except TinkerSampleWedgeError:
        raise TinkerSampleWedgeError(
            f"{what} future did not resolve within {wall_secs:.0f}s wall clock"
        ) from None


class ResilientSamplingClient:
    """A sampling client that can be rebuilt after a hung session.

    Wraps ``ServiceClient().create_sampling_client(...)`` behind the sampler
    path it was created from, so a wedged transport can be recovered by
    dropping the raw client and re-creating it -- something a bare
    ``SamplingClient`` cannot do because it doesn't remember its own path.

    Attribute access is forwarded to the raw client, so existing call sites
    (``get_tokenizer``, ``sample``, ``compute_logprobs``) work unchanged.
    The watchdog only engages for calls routed through :func:`run_resilient`
    (which :func:`batch_sample_moves` and the constrained-argmax scorer use).
    """

    def __init__(self, model_path: str | None = None, base_model: str | None = None):
        if not model_path and not base_model:
            raise ValueError("need model_path or base_model")
        self._model_path = model_path
        self._base_model = base_model
        self._lock = threading.Lock()
        self._client = None
        self._generation = 0

    def _make(self):
        sc = make_service_client()
        if self._model_path:
            return sc.create_sampling_client(model_path=self._model_path)
        return sc.create_sampling_client(base_model=self._base_model)

    def client(self):
        """The raw sampling client (created lazily), plus its generation."""
        with self._lock:
            if self._client is None:
                self._client = self._make()
            return self._client, self._generation

    def reset(self, generation: int) -> bool:
        """Drop the raw client so the next :meth:`client` builds a fresh one.

        Generation-guarded: if another thread already reset past
        ``generation`` this is a no-op (first complaint wins), so concurrent
        wedge reports don't tear down a healthy replacement session.
        """
        with self._lock:
            if generation != self._generation:
                return False
            self._client = None
            self._generation += 1
            return True

    def __getattr__(self, name):
        client, _ = self.client()
        return getattr(client, name)


def save_sampler_and_get_resilient_client(training_client, name: str) -> ResilientSamplingClient:
    """Save the trainer's current weights as a sampler and wrap them resiliently.

    Trainer-side replacement for ``training_client.save_weights_and_get_sampling_client()``.
    That convenience method returns a *raw* ``SamplingClient`` that cannot be
    rebuilt after a hung session (it doesn't remember its own path), so a wedged
    transport would freeze an RL rollout forever. Here we save the sampler
    weights explicitly, keep the ``tinker://`` path, and hand back a
    :class:`ResilientSamplingClient` -- every downstream call routed through
    :func:`batch_sample_moves`/:func:`run_resilient` (rollouts, on-policy
    harvesting, outcome samplers) then gets the hung-session watchdog +
    session-rebuild for free. Semantics are otherwise identical: the weights
    snapshot happens here, exactly as before.
    """
    path = await_future(
        training_client.save_weights_for_sampler(name),
        f"save_weights_for_sampler({name})",
    ).path
    return ResilientSamplingClient(model_path=path)


def run_resilient(sampling_client, fn, label: str = "sample"):
    """Run ``fn(raw_client)`` with a hung-session watchdog when possible.

    If ``sampling_client`` is a :class:`ResilientSamplingClient` (and
    ``TINKER_SAMPLE_TIMEOUT`` > 0), the call gets a wall-clock bound; on
    expiry the session is reset and the call retried on a fresh client,
    up to ``TINKER_SAMPLE_RETRIES`` attempts -- a hung Tinker session shows
    up as a logged warning + recovery instead of a silent multi-hour stall.

    Bare clients (raw Tinker ``SamplingClient`` and anything else without its
    own internal watchdog) get the same wall clock but FAIL LOUD on expiry:
    a bare client does not remember its sampler path, so there is nothing
    safe to rebuild and retry in-process. Fireworks/River client wrappers are
    exempt -- both providers carry their own documented watchdogs, and an
    outer wall here could false-trip their internal recovery (e.g. Fireworks
    cold-start wake retries).
    """
    if not isinstance(sampling_client, ResilientSamplingClient):
        wall = _sample_timeout()
        module = type(sampling_client).__module__ or ""
        if wall <= 0 or module.startswith(
            ("chess_trainer.fireworks_io", "chess_trainer.river_io")
        ):
            return fn(sampling_client)
        try:
            return _watchdog_call(lambda: fn(sampling_client), wall)
        except TinkerSampleWedgeError as exc:
            raise TinkerSampleWedgeError(
                f"{label} wedged on a bare sampling client (no recovery "
                f"possible in-process): {exc}. Restart the run, or switch the "
                "caller to ResilientSamplingClient for reset-and-retry."
            ) from exc
    wall = _sample_timeout()
    if wall <= 0:
        raw, _ = sampling_client.client()
        return fn(raw)
    retries = _sample_retries()
    last: TinkerSampleWedgeError | None = None
    for attempt in range(1, retries + 1):
        raw, generation = sampling_client.client()
        try:
            return _watchdog_call(lambda: fn(raw), wall)
        except TinkerSampleWedgeError as exc:
            last = exc
            did_reset = sampling_client.reset(generation)
            print(
                f"[tinker_io] WARNING: hung sampling session detected during "
                f"{label} (attempt {attempt}/{retries}): {exc}. "
                + ("Recreating the sampling session and retrying."
                   if did_reset else
                   "Session already recreated by another caller; retrying."),
                flush=True,
            )
    raise TinkerSampleWedgeError(
        f"{label} still wedged after {retries} fresh-session attempts: {last}"
    )


def batch_sample_moves(
    sampling_client,
    tokenizer,
    prompts: list[str],
    num_samples: int,
    sampling_params: types.SamplingParams,
) -> list[list[Sample]]:
    """Sample answers for **many** prompts concurrently.

    Tinker's ``sample`` returns a *future*, so the speed trick is to submit every
    request first and only then block on the results. That lets the service work
    on the whole batch in parallel instead of us paying one network round-trip per
    prompt in series -- the dominant cost when generating on-policy rollouts (one
    model move per ply per game) and GRPO groups (one call per position).

    Returns a list aligned with ``prompts``; each entry is that prompt's list of
    ``num_samples`` Samples.
    """
    prompt_ids = [encode(tokenizer, p) for p in prompts]

    def _submit_and_collect(client):
        # Submit all requests up front (non-blocking) ...
        futures = [
            client.sample(
                prompt=types.ModelInput.from_ints(ids),
                num_samples=num_samples,
                sampling_params=sampling_params,
            )
            for ids in prompt_ids
        ]
        # ... then collect, so the service runs them concurrently.
        return [_samples_from_response(tokenizer, f.result()) for f in futures]

    # Submission AND collection run under the hung-session watchdog: both can
    # block forever on a dead transport. Resilient clients reset-and-retry;
    # bare clients fail loud (see run_resilient).
    return run_resilient(sampling_client, _submit_and_collect, label="batch_sample_moves")


def sample_moves(
    sampling_client,
    tokenizer,
    prompt: str,
    num_samples: int,
    sampling_params: types.SamplingParams,
) -> list[Sample]:
    """Generate ``num_samples`` candidate answers for one prompt.

    Returns decoded text alongside the raw token ids and per-token logprobs, so
    the RL loop can build datums without re-tokenizing (and risking a mismatch).
    Thin wrapper over :func:`batch_sample_moves` (the single-prompt case).
    """
    return batch_sample_moves(sampling_client, tokenizer, [prompt], num_samples, sampling_params)[0]


def require_action_logprobs(sample: Sample) -> list[float]:
    """Return a sample's per-token logprobs, or raise if they are missing/misaligned.

    RL (``importance_sampling``) is only correct if we know the exact probability
    the sampling policy assigned to each action token. This guard turns a subtle,
    silent RL bug ("why won't it learn?") into an obvious, immediate error.
    """
    if sample.logprobs is None:
        raise RuntimeError(
            "Sampler returned no per-token logprobs; importance_sampling RL cannot "
            "proceed. Check the SDK/sampling configuration before training."
        )
    if len(sample.logprobs) != len(sample.token_ids):
        raise RuntimeError(
            f"logprobs/token length mismatch: {len(sample.logprobs)} vs {len(sample.token_ids)}."
        )
    return sample.logprobs


if __name__ == "__main__":
    # This module can't fully run without a Tinker connection, but we can still
    # exercise the pure token math with a stub tokenizer so the shift/mask logic
    # is verifiable offline.
    class _StubTok:
        """A toy character-level tokenizer: each character is its own token id."""

        def encode(self, text, add_special_tokens=False):
            return [ord(c) for c in text]

        def decode(self, ids):
            return "".join(chr(i) for i in ids)

    tok = _StubTok()
    datum = build_sft_datum(tok, prompt="ABC", completion="XY")
    w = datum.loss_fn_inputs["weights"].to_numpy().tolist()
    tt = [int(t) for t in datum.loss_fn_inputs["target_tokens"].to_numpy().tolist()]
    print("model_input len:", datum.model_input.length)
    print("target tokens   :", [chr(t) for t in tt])
    print("weights         :", w, "  (0 on prompt, 1 on completion)")
    assert w == [0.0, 0.0, 1.0, 1.0]
    print("OK: SFT shift/mask verified with stub tokenizer.")

    # RL datum contract: prompt region zero-padded, action region carries the
    # sampled logprobs and the repeated advantage; all arrays equal length.
    rl = build_rl_datum(prompt_ids=[10, 11, 12], action_ids=[20, 21], action_logprobs=[-0.5, -0.9], advantage=1.5)
    lp = rl.loss_fn_inputs["logprobs"].to_numpy()
    adv = rl.loss_fn_inputs["advantages"].to_numpy()
    assert rl.model_input.length == len(lp) == len(adv) == 4  # (3 + 2) - 1
    # float32 storage means we compare approximately, not with ==.
    assert np.allclose(lp, [0.0, 0.0, -0.5, -0.9])
    assert np.allclose(adv, [0.0, 0.0, 1.5, 1.5])
    print("OK: RL datum alignment verified (logprobs & advantages).")

    # The logprob guard must reject a missing-logprobs sample.
    try:
        require_action_logprobs(Sample(text="e2e4", token_ids=[1, 2], logprobs=None))
        raise AssertionError("guard should have raised")
    except RuntimeError:
        print("OK: missing-logprobs guard raises as expected.")
