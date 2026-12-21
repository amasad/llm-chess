"""
legal_policy_train -- matched weighted-SFT continuation for one A/B arm
----------------------------------------------------------------------------

This is deliberately a small sibling of :mod:`sft_train`, not a new policy
class.  Both arms start from the same frozen Tinker state and consume the same
ordered schedule of *logical* examples:

* ``control``: every row is ordinary mixed-interface rehearsal;
* ``treatment``: a fixed share of those exact schedule slots is replaced by a
  complete legal-action soft target from :mod:`legal_policy`.

A target position expands to one normal terse completion datum per legal move.
For action ``a``, the completion-only cross-entropy mask is weighted by the
target probability ``q(a)``.  Therefore the loss is

``-sum_a q(a) log P_model(completion_a | prompt)``.

The weights for a position are multiplied by one common scale so their total
completion-token mask equals the ordinary rehearsal row that occupied the same
schedule slot.  That scale does not change the target optimum; it only keeps
gradient mass exposure-matched between arms.  No value head, RL objective,
separate action policy, or harness-assisted inference path is created.
"""

from __future__ import annotations

import hashlib
import json
import os
import time
import uuid
from collections import deque

from tinker import types

from chess_trainer import checkpoints, consumption_ledger, cot_guard  # noqa: E402
from chess_trainer.config import Config  # noqa: E402
from chess_trainer.run_status import RunStatus  # noqa: E402
from chess_trainer.tinker_io import (  # noqa: E402
    await_future,
    build_sft_datum_from_ids,
    encode,
    make_service_client,
)


def _load_json(path: str) -> dict | None:
    if not path or not os.path.exists(path):
        return None
    try:
        with open(path) as f:
            return json.load(f)
    except (OSError, json.JSONDecodeError):
        return None


def _write_json(path: str, obj: dict) -> None:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    tmp = f"{path}.tmp"
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=2, allow_nan=False)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def _load_jsonl(path: str) -> list[dict]:
    rows: list[dict] = []
    with open(path) as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    if not rows:
        raise ValueError(f"empty JSONL input: {path}")
    return rows


def _signature(
    arm: str,
    schedule_path: str,
    parent_state: str,
    config: Config,
    batch_size: int,
    commentary_weight: float = 1.0,
) -> str:
    st = os.stat(schedule_path)
    text = "|".join(
        map(
            str,
            (
                arm,
                os.path.abspath(schedule_path),
                st.st_size,
                st.st_mtime_ns,
                parent_state,
                config.lora_rank,
                config.sft_learning_rate,
                batch_size,
                commentary_weight,
            ),
        )
    )
    return hashlib.sha256(text.encode()).hexdigest()


def matched_exposure_summary(rows: list[dict], treatment: bool) -> dict:
    """Provider-free logical exposure contract for reports and shakedowns."""

    return {
        "logical_examples": len(rows),
        "commentary_examples": sum(r.get("kind") == "commentary" for r in rows),
        "terse_examples": sum(r.get("kind") == "terse" for r in rows),
        "target_positions": sum(
            int(treatment and r.get("target") is not None) for r in rows
        ),
    }


def _logical_datums(
    tokenizer, row: dict, treatment: bool, commentary_weight: float = 1.0
) -> tuple[list, int, float]:
    """Build datums for one schedule slot.

    Returns ``(datums, token_count, completion_weight_mass)``.  The latter is
    exactly the reference completion length for both row kinds (times the
    commentary loss weight for commentary rows -- the task-323 rehearsal
    recipe knob), which is the exposure-matching invariant asserted by
    unit/integration tests and surfaced in run metrics.
    """

    reference = row["reference"]
    ref_prompt_ids = encode(tokenizer, reference["prompt"])
    ref_completion_ids = encode(tokenizer, reference["completion"])
    reference_mass = float(len(ref_completion_ids))

    target = row.get("target")
    if not (treatment and target is not None):
        weight = commentary_weight if row.get("kind") == "commentary" else 1.0
        if weight <= 0:
            raise ValueError("commentary loss weight must be positive")
        datum = build_sft_datum_from_ids(
            ref_prompt_ids, ref_completion_ids, weight=weight
        )
        return (
            [datum],
            len(ref_prompt_ids) + len(ref_completion_ids),
            reference_mass * weight,
        )

    prompt_ids = encode(tokenizer, target["prompt"])
    encoded_actions: list[tuple[list[int], float]] = []
    unscaled_mass = 0.0
    for action in target["actions"]:
        completion_ids = encode(tokenizer, action["completion"])
        probability = float(action["target_prob"])
        if probability <= 0:
            raise ValueError("target action probability must be positive")
        encoded_actions.append((completion_ids, probability))
        unscaled_mass += probability * len(completion_ids)
    if unscaled_mass <= 0:
        raise ValueError("target action set has zero completion mass")
    scale = reference_mass / unscaled_mass
    datums = [
        build_sft_datum_from_ids(prompt_ids, completion_ids, weight=probability * scale)
        for completion_ids, probability in encoded_actions
    ]
    weighted_mass = sum(
        probability * scale * len(completion_ids)
        for completion_ids, probability in encoded_actions
    )
    if abs(weighted_mass - reference_mass) > 1e-5:
        raise AssertionError(
            f"target/reference completion mass mismatch: {weighted_mass} vs {reference_mass}"
        )
    tokens = sum(len(prompt_ids) + len(completion_ids) for completion_ids, _ in encoded_actions)
    return datums, tokens, weighted_mass


def main() -> str:
    # ``checkpoints`` reads CKPT_PREFIX at import time.  The orchestrator always
    # supplies one in the subprocess environment.  Refuse direct, un-namespaced
    # training so this experiment can never overwrite the live flat pointers.
    if not os.environ.get("CKPT_PREFIX"):
        raise SystemExit("LEGAL POLICY TRAINER: CKPT_PREFIX is required")
    arm = os.environ.get("LEGAL_POLICY_ARM", "").strip()
    if arm not in {"control", "treatment"}:
        raise SystemExit("LEGAL_POLICY_ARM must be control or treatment")
    schedule_path = os.environ["LEGAL_POLICY_SCHEDULE_PATH"]
    parent_state = os.environ["LEGAL_POLICY_PARENT_STATE"]
    status_path = os.environ["LEGAL_POLICY_TRAIN_STATUS"]
    batch_size = int(os.environ.get("LEGAL_POLICY_LOGICAL_BATCH", "32"))
    commentary_weight = float(
        os.environ.get(
            "LEGAL_POLICY_COMMENTARY_WEIGHT",
            str(cot_guard.CONTINUATION_DEFAULTS["commentary_weight"]),
        )
    )
    label = os.environ.get(
        "LEGAL_POLICY_LABEL", f"Legal-action policy improvement A/B ({arm})"
    )
    checkpoint_every = int(os.environ.get("LEGAL_POLICY_CHECKPOINT_EVERY", "10"))
    pipeline_depth = max(1, int(os.environ.get("LEGAL_POLICY_PIPELINE_DEPTH", "2")))
    step_offset = int(os.environ.get("RUN_STEP_OFFSET", "0"))
    campaign_total = int(os.environ.get("RUN_TOTAL_STEPS", "0"))
    run_id = os.environ.get("RUN_ID", "legal_policy")

    config = Config()
    rows = _load_jsonl(schedule_path)
    exposure = matched_exposure_summary(rows, arm == "treatment")
    steps = (len(rows) + batch_size - 1) // batch_size
    signature = _signature(
        arm, schedule_path, parent_state, config, batch_size, commentary_weight
    )
    prior = _load_json(status_path)
    rs = RunStatus(run_id, kind="sft", total_steps=campaign_total or steps, phase=f"train_{arm}")

    if (
        prior
        and prior.get("done")
        and prior.get("signature") == signature
        and prior.get("checkpoint_id")
    ):
        print(f"Legal-policy arm {arm} already complete: {prior['checkpoint_id']}")
        return str(prior["state_path"])

    service = make_service_client()
    resume_step = 0
    if (
        prior
        and not prior.get("done")
        and prior.get("signature") == signature
        and prior.get("state_path")
    ):
        resume_step = int(prior.get("step", 0))
        print(f"Durable resume arm {arm} at step {resume_step}: {prior['state_path']}")
        training_client = service.create_training_client_from_state(
            checkpoints.require_state_checkpoint(
                prior["state_path"], f"legal-policy arm {arm} resume state"
            )
        )
    else:
        print(f"Starting arm {arm} from frozen parent state: {parent_state}")
        training_client = service.create_training_client_from_state(
            checkpoints.require_state_checkpoint(
                parent_state, "LEGAL_POLICY_PARENT_STATE"
            )
        )
    tokenizer = training_client.get_tokenizer()
    adam = types.AdamParams(
        learning_rate=config.sft_learning_rate,
        beta1=0.9,
        beta2=0.95,
        eps=1e-8,
    )

    pending: deque = deque()
    submitted = 0
    trained = resume_step
    logical_seen = 0
    target_seen = 0
    datum_seen = 0
    token_seen = 0
    completion_mass_seen = 0.0
    started = time.time()

    def resolve_one() -> None:
        nonlocal trained, logical_seen, target_seen, datum_seen, token_seen, completion_mass_seen
        (
            step_i,
            logical_n,
            target_n,
            datum_n,
            tokens,
            completion_mass,
            fb_future,
            optim_future,
        ) = pending.popleft()
        fb_result = await_future(fb_future, "forward_backward")
        await_future(optim_future, "optim_step")
        trained = step_i + 1
        logical_seen += logical_n
        target_seen += target_n
        datum_seen += datum_n
        token_seen += tokens
        completion_mass_seen += completion_mass
        elapsed_h = max(1e-9, (time.time() - started) / 3600)
        loss = fb_result.metrics.get("loss:sum") or fb_result.metrics.get("loss")
        metrics = {
            "arm": arm,
            "loss": loss if isinstance(loss, (int, float)) else None,
            "logical_examples": logical_seen,
            "target_positions": target_seen,
            "datums": datum_seen,
            "completion_weight_mass": round(completion_mass_seen, 3),
            "logical_examples_per_hour": round(logical_seen / elapsed_h),
            "tokens_per_hour": round(token_seen / elapsed_h),
        }
        print(f"arm {arm} step {trained}/{steps} | logical={logical_n} datums={datum_n} "
              f"targets={target_n} metrics={fb_result.metrics}", flush=True)
        rs.update(step=step_offset + trained, metrics=metrics)

    def drain() -> None:
        while pending:
            resolve_one()

    treatment = arm == "treatment"
    for start in range(0, len(rows), batch_size):
        logical_batch = rows[start : start + batch_size]
        if submitted < resume_step:
            submitted += 1
            continue
        datums: list = []
        batch_tokens = 0
        batch_mass = 0.0
        batch_targets = 0
        for row in logical_batch:
            ds, tokens, mass = _logical_datums(
                tokenizer, row, treatment, commentary_weight
            )
            datums.extend(ds)
            batch_tokens += tokens
            batch_mass += mass
            batch_targets += int(treatment and row.get("target") is not None)
        fb = training_client.forward_backward(datums, loss_fn="cross_entropy")
        opt = training_client.optim_step(adam)
        pending.append(
            (
                submitted,
                len(logical_batch),
                batch_targets,
                len(datums),
                batch_tokens,
                batch_mass,
                fb,
                opt,
            )
        )
        submitted += 1
        if checkpoint_every and submitted % checkpoint_every == 0:
            drain()
            slot = "ab"[(submitted // checkpoint_every) % 2]
            state = await_future(
                training_client.save_state(
                    f"legal-policy-{arm}-resume-{slot}", overwrite=True
                ),
                "save_state(resume slot)",
            )
            _write_json(
                status_path,
                {
                    "signature": signature,
                    "state_path": state.path,
                    "step": submitted,
                    "done": False,
                },
            )
            rs.update(
                step=step_offset + submitted,
                state_path=state.path,
                phase=f"train_{arm}",
                force=True,
            )
        else:
            while len(pending) >= pipeline_depth:
                resolve_one()
    drain()

    state = await_future(
        training_client.save_state(f"legal-policy-{arm}-final", overwrite=True),
        "save_state(final)",
    )
    sampler = await_future(
        training_client.save_weights_for_sampler(
            f"legal-policy-{arm}-sampler-{uuid.uuid4().hex[:8]}"
        ),
        "save_weights_for_sampler(final)",
    )
    checkpoints.save_pointer(checkpoints.SFT, state.path)
    checkpoints.save_pointer(checkpoints.SFT_SAMPLER, sampler.path)
    checkpoint_id = checkpoints.register_checkpoint_once(
        checkpoints.SFT,
        sampler.path,
        label=label,
        # Corpus-derived: the commentary rehearsal rows are CoT-format, so a
        # blend that includes them keeps both interfaces; otherwise terse-only.
        modes=(["terse", "cot"] if exposure["commentary_examples"] else ["terse"]),
        metrics={
            "legal_policy": {
                "arm": arm,
                "parent_state": parent_state,
                "logical_examples": len(rows),
                "target_positions": exposure["target_positions"],
                "commentary_examples": exposure["commentary_examples"],
                "terse_examples": exposure["terse_examples"],
                "steps": steps,
                "logical_batch": batch_size,
                "commentary_weight": commentary_weight,
                "learning_rate": config.sft_learning_rate,
                "rank": config.lora_rank,
            }
        },
    )
    final = {
        "signature": signature,
        "state_path": state.path,
        "sampler_path": sampler.path,
        "checkpoint_id": checkpoint_id,
        "step": submitted,
        "done": True,
        "logical_examples": len(rows),
        "target_positions": exposure["target_positions"],
        "commentary_examples": exposure["commentary_examples"],
        "terse_examples": exposure["terse_examples"],
    }
    _write_json(status_path, final)
    rs.update(
        step=step_offset + submitted,
        state_path=state.path,
        sampler_path=sampler.path,
        checkpoint_id=checkpoint_id,
        phase=f"trained_{arm}",
        force=True,
    )
    # Third trainer path, same contract as sft_train/rl_train: a completed run
    # records what it consumed. The schedule is a built JSONL, so if its builder
    # declared a manifest that provenance is promoted; otherwise the row count
    # stands as an honest lower bound.
    consumption_ledger.record_training_run(
        rs.run, kind=consumption_ledger.KIND_LEGAL_POLICY,
        dataset_path=schedule_path, rows=len(rows), checkpoint_id=checkpoint_id,
        extra={"arm": arm,
               "target_positions": exposure["target_positions"],
               "commentary_examples": exposure["commentary_examples"],
               "terse_examples": exposure["terse_examples"]},
    )
    print(f"Legal-policy arm {arm} complete: {checkpoint_id}")
    return state.path


if __name__ == "__main__":
    try:
        main()
    except BaseException as exc:
        # The orchestrator shares this run id and will also record failure, but a
        # direct launch should still leave a standard, visible crash marker.
        RunStatus(
            os.environ.get("RUN_ID", "legal_policy"), kind="sft"
        ).fail(error=f"{type(exc).__name__}: {exc}")
        raise
