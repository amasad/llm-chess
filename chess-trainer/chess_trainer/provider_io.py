"""
provider_io -- provider-agnostic sampling and training surface
=============================================================

This is the *only* module that callers (server.py, evaluate.py, rl_train.py,
sft_train.py) should import for provider-dependent operations.  It reads the
``CHESS_PROVIDER`` environment variable and routes to one of:

    tinker    (default) -- the original Tinker SDK backend  (tinker_io.py)
    fireworks           -- the Fireworks AI REST backend     (fireworks_io.py)
    river               -- the River AI backend              (river_io.py)

All public symbols below have the same signature as their counterparts in
``tinker_io``, so existing callers can swap ``from chess_trainer.tinker_io``
to ``from chess_trainer.provider_io`` without changing any other line.

Provider selection
------------------
Set ``CHESS_PROVIDER=fireworks`` or ``CHESS_PROVIDER=river`` in the
environment (or Replit Secrets) to route inference/training through the
corresponding backend.  The default is ``tinker`` so every existing workflow,
checkpoint, and deployment continues to work unchanged.

When ``CHESS_PROVIDER=fireworks``:
  * ``make_service_client`` returns ``None`` (Fireworks has no service-client
    object; the REST calls use the API key from the environment).
  * ``make_training_client`` raises ``NotImplementedError`` -- RL training is
    not yet ported to Fireworks (see FIREWORKS_FEASIBILITY.md).
  * ``sample_moves`` / ``batch_sample_moves`` call the Fireworks completions
    API instead of Tinker's sample() future.
  * ``make_sampling_params`` builds a ``_FireworksSamplingParams`` instead of
    a Tinker ``SamplingParams`` (same fields, different type -- only the
    provider-specific backends consume this object).

When ``CHESS_PROVIDER=river``:
  * ``make_service_client`` returns the River client singleton.
  * ``make_training_client`` creates a River training session with LoRA
    (rank clamped to 32 -- River's platform limit).
  * Both SFT and RL training are supported via River's ``cross_entropy`` and
    ``importance_sampling`` loss functions respectively.
  * ``sample_moves`` / ``batch_sample_moves`` call River's async sampling API
    with ``<think>`` stripping (River models are reasoning models).
  * ``make_sampling_params`` builds a ``_RiverSamplingParams`` (same fields).
  * ``is_river_path`` / ``resolve_river_inference_model`` handle ``river://``
    checkpoint resolution.
"""

from __future__ import annotations

import os

PROVIDER = os.environ.get("CHESS_PROVIDER", "tinker").lower()

# ---------------------------------------------------------------------------
# Shared: Sample class (defined in tinker_io, re-exported by fireworks_io)
# ---------------------------------------------------------------------------
from chess_trainer.tinker_io import Sample  # noqa: F401 -- shared data class


# ---------------------------------------------------------------------------
# Routing: select symbols from the correct backend at import time.
#
# We import lazily here so that a Fireworks-only environment doesn't need the
# Tinker SDK installed (and vice versa).
# ---------------------------------------------------------------------------
if PROVIDER == "fireworks":
    from chess_trainer.fireworks_io import (  # noqa: F401
        make_sampling_params,
        sample_moves,
        batch_sample_moves,
        require_action_logprobs,
        get_tokenizer as _fw_get_tokenizer,
        encode,
        decode,
    )

    def make_service_client():
        """Fireworks has no service-client object; return None."""
        return None

    def get_tokenizer(training_client=None, model_name: str | None = None):
        """Load the HuggingFace tokenizer for the base model.

        The ``training_client`` argument is accepted for signature parity with
        the Tinker path but ignored -- Fireworks loads the tokenizer directly
        from the Hub via fireworks_io.get_tokenizer.
        """
        return _fw_get_tokenizer(model_name)

    def make_training_client(config=None):
        """RL training on Fireworks is not yet supported.

        Use CHESS_PROVIDER=tinker to run RL training.  See
        FIREWORKS_FEASIBILITY.md for the gap analysis and the roadmap for
        Fireworks RFT support.
        """
        raise NotImplementedError(
            "RL training is not yet ported to Fireworks. "
            "Set CHESS_PROVIDER=tinker (the default) to run RL training.  "
            "See FIREWORKS_FEASIBILITY.md for the roadmap."
        )

    # SFT training is available via fireworks_io.run_sft_job; we expose a
    # thin wrapper that matches the sft_train.main() return-value contract.
    def run_fireworks_sft(config=None, dataset_path: str | None = None) -> str:
        """Launch and wait for a Fireworks SFT job.

        This is the Fireworks equivalent of sft_train.main(). It returns the
        fine-tuned model resource name (a fireworks:// checkpoint pointer).
        """
        from chess_trainer import data_pipeline, checkpoints
        from chess_trainer.fireworks_io import run_sft_job
        from chess_trainer.run_status import RunStatus
        import os as _os

        cfg = config
        if cfg is None:
            from chess_trainer.config import CONFIG
            cfg = CONFIG

        if dataset_path is None:
            dataset_path = _os.environ.get(
                "SFT_DATASET_PATH", data_pipeline.DEFAULT_DATASET_PATH
            )

        run_id = _os.environ.get("RUN_ID", "fw_sft")
        rs = RunStatus(run=run_id, kind="sft", phase="init")

        job = run_sft_job(dataset_path, run_id, rs, config=cfg)
        model_name = job.get("model", "")
        if not model_name:
            raise RuntimeError("Fireworks SFT job completed but returned no model name.")

        # Register the fine-tuned model as a fireworks:// checkpoint pointer.
        # The sampler_path uses the fireworks:// scheme so the server and
        # evaluate code know which provider to use to load it.
        fw_path = f"fireworks://{model_name}"
        checkpoints.save_pointer(checkpoints.SFT, fw_path)
        ckpt_id = checkpoints.register_checkpoint(
            checkpoints.SFT, fw_path,
            label=f"Fireworks SFT ({run_id})",
            modes=checkpoints.modes_from_env("SFT_MODES"),
        )
        rs.finish(
            state_path=fw_path,
            sampler_path=fw_path,
            checkpoint_id=ckpt_id,
        )
        print(f"Fireworks SFT complete. Model: {model_name}")
        return model_name

    # Stubs for Tinker-specific datum builders (not needed on Fireworks path;
    # included so imports like `from provider_io import build_sft_datum` don't
    # fail in code that conditionally uses them).
    def build_sft_datum(*args, **kwargs):
        raise NotImplementedError(
            "Tinker datum builders are not used on the Fireworks provider."
        )

    build_sft_datum_from_ids = build_sft_datum
    build_rl_datum = build_sft_datum

elif PROVIDER == "river":
    from chess_trainer.river_io import (  # noqa: F401
        make_service_client,
        make_training_client,
        encode,
        decode,
        build_sft_datum,
        build_sft_datum_from_ids,
        build_rl_datum,
        make_sampling_params,
        sample_moves,
        batch_sample_moves,
        require_action_logprobs,
        get_tokenizer as _rv_get_tokenizer,
    )

    def get_tokenizer(training_client=None, model_name: str | None = None):
        """Load the HuggingFace tokenizer for the configured River base model.

        ``training_client`` is accepted for signature parity with the Tinker
        path but ignored -- River loads the tokenizer directly from the Hub.
        """
        from chess_trainer.river_io import get_base_model
        name = model_name or get_base_model()
        return _rv_get_tokenizer(name)

else:
    # Default: Tinker
    from chess_trainer.tinker_io import (  # noqa: F401
        make_service_client,
        make_training_client,
        get_tokenizer,
        encode,
        decode,
        build_sft_datum,
        build_sft_datum_from_ids,
        build_rl_datum,
        make_sampling_params,
        sample_moves,
        batch_sample_moves,
        require_action_logprobs,
    )


# ---------------------------------------------------------------------------
# Value-query scoring (action-value distillation; harness-assisted lane)
# ---------------------------------------------------------------------------
def batch_score_value_prompts(
    sampling_client, prompts: list[str], *, system_prompt: str
) -> list[float | None]:
    """Score (position, candidate move) value prompts -> expected win% each.

    Fireworks-only for now: the value-distillation lane trains and serves on
    Fireworks (see fireworks_value_sft), and scoring uses its chat endpoint's
    first-token logprobs. Routed through this seam so callers stay
    provider-agnostic and a Tinker port only has to land here.
    """
    if PROVIDER == "fireworks" or getattr(sampling_client, "model", None):
        from chess_trainer.fireworks_io import batch_score_value_prompts as _fw
        return _fw(sampling_client, prompts, system_prompt=system_prompt)
    raise NotImplementedError(
        "Value scoring is only implemented for the Fireworks provider. "
        "Set CHESS_PROVIDER=fireworks (the value lane trains and serves there)."
    )


# ---------------------------------------------------------------------------
# Checkpoint pointer resolution -- provider-aware
# ---------------------------------------------------------------------------
def is_fireworks_path(path: str | None) -> bool:
    """Return True if ``path`` is a fireworks:// checkpoint pointer."""
    return bool(path) and path.startswith("fireworks://")

def is_river_path(path: str | None) -> bool:
    """Return True if ``path`` is a river:// checkpoint pointer."""
    return bool(path) and path.startswith("river://")
def resolve_inference_model(path: str | None) -> str | None:
    """Strip the fireworks:// scheme from a checkpoint pointer.

    Returns the bare Fireworks model resource name that the API expects, or
    ``None`` if the path is not a Fireworks pointer.
    """
    if is_fireworks_path(path):
        return path[len("fireworks://"):]
    return None

def resolve_river_inference_model(path: str | None) -> str | None:
    """Strip the river:// scheme from a checkpoint pointer.

    Returns the bare River checkpoint path that the API expects, or
    ``None`` if the path is not a River pointer.
    """
    if is_river_path(path):
        return path[len("river://"):]
    return None
