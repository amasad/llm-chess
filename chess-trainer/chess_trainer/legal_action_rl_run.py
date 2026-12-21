"""
legal_action_rl_run -- one bounded, policy-aligned legal-action RL probe
==============================================================================

This campaign is intentionally *not* another mode in the free-form GRPO
trainer.  The deployed terse engine scores every legal UCI completion and plays
inside that finite action set, so this probe trains inside the same action set:

1. save an immutable sampler snapshot of the current training state;
2. reach positions by sampling legal actions from that snapshot's complete
   legal-move categorical (no text generation, rescue, or random fallback);
3. score every legal action at each selected position, then draw an eight-action
   GRPO group with replacement from the normalized categorical;
4. grade those exact sampled actions by Stockfish regret, exactly re-center the
   advantages, and apply signed completion cross-entropy;
5. make one optimizer update and save a resumable state checkpoint *before*
   advancing the local step counter.

For centered advantages, the legal-set log-normalizer cancels:

    -sum_i A_i log pi(a_i)
      = -sum_i A_i [score(a_i) - logsumexp(score(all legal))]
      = -sum_i A_i score(a_i), because sum_i A_i = 0.

Tinker's completion-token ``cross_entropy`` implements the final expression.
The compatibility gate below verifies, before a training client is created,
that the installed official SDK still documents/uses signed CE weights as its
custom-gradient backend.  If that contract changes, this campaign records the
incompatibility and spends nothing on training.

The experiment is sealed at exactly four updates.  It always starts from the
same untouched mixed-format parent as the direct legal-policy distillation
experiment, mixes one same-parent rehearsal datum per RL datum (half terse,
half commentary CoT), evaluates once, registers without promotion, and refuses
any second chunk.
"""

from __future__ import annotations

import hashlib
import inspect
import json
import math
import os
import random
import statistics
import sys
import time
import uuid
from dataclasses import asdict, dataclass
from importlib.metadata import PackageNotFoundError, version

import chess
import chess.engine
from tinker import types

from chess_trainer import campaign_resume, checkpoints, chess_core, dataset_registry
from chess_trainer import stockfish_engine as sf
from chess_trainer import verdict_tables
from chess_trainer.legal_action_rl import (
    ActionDistribution,
    LegalAction,
    grpo_advantages,
    group_diagnostics,
    legal_action_distribution,
    regret_reward,
    sample_actions,
    validate_alignment,
    verify_objective_identity,
)
from chess_trainer.pointer_file import write_json_atomic
from chess_trainer.run_status import RunStatus
from chess_trainer.tinker_io import (
    await_future,
    build_sft_datum,
    build_sft_datum_from_ids,
    encode,
    make_service_client,
)


# Frozen lineage from the preceding legal-policy experiment.
PARENT_ID = "commscale_sft-bf6c5d9c"
PARENT_STATE = (
    "tinker://sample-040bcd14ea7b:train:0/"
    "weights/chess-sft-final"
)
PARENT_SAMPLER = (
    "tinker://sample-040bcd14ea7b:train:0/"
    "sampler_weights/chess-sft-sampler-1e66eaff"
)
PACK_KEY = (
    "legal_policy_pack_commscale_sft_bf6c5d9c_n360_h20_d12_s297_"
    "cfg0d5cd9f83558"
)
REHEARSAL_KEY = "rehearsal_commscale_n1000_cp40"
COMMENTARY_KEY = "commentary_cot_cp15_all"

# Sealed experiment budget.  These are constants, not environment knobs: a
# second chunk or a larger first chunk would be a different experiment.
TOTAL_STEPS = 4
POSITIONS_PER_STEP = 4
GROUP_SIZE = 8
RL_DATUMS_PER_STEP = POSITIONS_PER_STEP * GROUP_SIZE
TERSE_REHEARSAL_PER_STEP = RL_DATUMS_PER_STEP // 2
COT_REHEARSAL_PER_STEP = RL_DATUMS_PER_STEP - TERSE_REHEARSAL_PER_STEP
BEHAVIOR_TEMPERATURE = 1.0
ADVANTAGE_CLIP = 4.0
REWARD_SCALE_CP = 120.0
STOCKFISH_DEPTH = 12
LEARNING_RATE = 4e-5
SEED = 298
MAX_GROUP_ATTEMPTS_PER_STEP = 16
BENCH_GAMES_PER_ARM = 50

ART = "chess-trainer/artifacts"
ARM_FILE = f"{ART}/.arm-legal-action-rl"
STATE_PATH = f"{ART}/legal_action_rl_campaign.json"
PACK_PATH = f"{ART}/legal_policy_pack.jsonl"
PACK_META_PATH = f"{ART}/legal_policy_pack.meta.json"
REHEARSAL_PATH = f"{ART}/legal_policy_parent_rehearsal.jsonl"
COMMENTARY_PATH = f"{ART}/legal_policy_commentary.jsonl"
RESULTS_PATH = "chess-trainer/docs/research/legal_action_rl_results.json"
VERDICT_PATH = "chess-trainer/docs/research/LEGAL_ACTION_RL_VERDICT.md"
DIRECT_RESULTS_PATH = "chess-trainer/docs/research/legal_policy_results.json"
RUN_ID = "legal_action_rl"


class ObjectiveCompatibilityError(RuntimeError):
    """The installed SDK cannot prove the signed-CE objective contract."""


@dataclass
class ScoredPosition:
    """One current-policy position with its already-scored complete legal set."""

    board: chess.Board
    prompt: str
    prompt_ids: list[int]
    distribution: ActionDistribution


class _FixedStepStatus:
    """Keep evaluation progress at step 4/4 while reusing bench helpers."""

    def __init__(self, status: RunStatus):
        self.status = status

    def update(self, *args, **kwargs):
        kwargs["step"] = TOTAL_STEPS
        return self.status.update(*args, **kwargs)


def _lp_run():
    """Lazy import: Task 297's orchestration module is evaluation infrastructure."""

    from chess_trainer import legal_policy_run

    return legal_policy_run


def _read_json(path: str) -> dict | None:
    try:
        with open(path) as f:
            value = json.load(f)
    except (OSError, json.JSONDecodeError):
        return None
    return value if isinstance(value, dict) else None


def _iter_jsonl(path: str):
    with open(path) as f:
        for line in f:
            if line.strip():
                yield json.loads(line)


def _count_rows(path: str) -> int:
    if not os.path.exists(path):
        return 0
    with open(path) as f:
        return sum(bool(line.strip()) for line in f)


def _json_safe(value):
    """Recursively replace non-finite floats so every persisted file is strict JSON."""

    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, dict):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(v) for v in value]
    return value


def _write_json_strict(path: str, value: dict) -> None:
    value = _json_safe(value)
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    tmp = f"{path}.tmp"
    with open(tmp, "w") as f:
        json.dump(value, f, indent=2, sort_keys=True, allow_nan=False)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def _signature_payload() -> dict:
    return {
        "schema": 1,
        "parent_id": PARENT_ID,
        "parent_state": PARENT_STATE,
        "parent_sampler": PARENT_SAMPLER,
        "pack_key": PACK_KEY,
        "rehearsal_key": REHEARSAL_KEY,
        "commentary_key": COMMENTARY_KEY,
        "total_steps": TOTAL_STEPS,
        "positions_per_step": POSITIONS_PER_STEP,
        "group_size": GROUP_SIZE,
        "behavior_temperature": BEHAVIOR_TEMPERATURE,
        "advantage_clip": ADVANTAGE_CLIP,
        "reward_scale_cp": REWARD_SCALE_CP,
        "stockfish_depth": STOCKFISH_DEPTH,
        "learning_rate": LEARNING_RATE,
        "terse_rehearsal_per_step": TERSE_REHEARSAL_PER_STEP,
        "cot_rehearsal_per_step": COT_REHEARSAL_PER_STEP,
        "seed": SEED,
        "second_chunk_allowed": False,
    }


def _signature() -> str:
    payload = json.dumps(
        _signature_payload(), sort_keys=True, separators=(",", ":"), allow_nan=False
    ).encode()
    return hashlib.sha256(payload).hexdigest()


def _save_state(**fields) -> dict:
    state = campaign_resume.load_state(STATE_PATH)
    state.update(_json_safe(fields))
    state.setdefault("run_id", RUN_ID)
    state.setdefault("signature", _signature())
    state.setdefault("signature_params", _signature_payload())
    state.setdefault("started_at", time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))
    campaign_resume.save_state(STATE_PATH, state)
    return state


def check_launch_allowed() -> bool:
    """Consume an arm for a fresh run; resume only this one sealed campaign."""

    state = campaign_resume.load_state(STATE_PATH)
    if state:
        if state.get("signature") != _signature():
            raise SystemExit(
                "Refusing to reuse legal-action RL state with changed inputs: "
                f"{state.get('signature')!r} != {_signature()!r}"
            )
        if state.get("state") in {"done", "incompatible"}:
            if os.path.exists(ARM_FILE):
                os.remove(ARM_FILE)
            print(
                "LEGAL-ACTION RL IS SEALED: the one four-step probe already "
                f"ended with state={state.get('state')!r}. No second chunk is allowed."
            )
            return False
        # A workflow reboot leaves in_progress. A caught failure is also
        # resumable from its last durable per-step state after the cause is fixed.
        if state.get("state") in {"in_progress", "failed"}:
            if os.path.exists(ARM_FILE):
                os.remove(ARM_FILE)
            print(
                "Resuming the sealed legal-action RL probe at durable step "
                f"{int(state.get('steps_done', 0))}/{TOTAL_STEPS}; no arm needed."
            )
            return True
        raise SystemExit(f"Unknown legal-action RL campaign state: {state.get('state')!r}")

    if not os.path.exists(ARM_FILE):
        print(
            "Disarmed launcher: refusing to start paid legal-action RL.\n"
            f"To launch the one sealed probe: touch {ARM_FILE}, then restart "
            "the Legal-Action RL workflow."
        )
        return False
    os.remove(ARM_FILE)
    print(f"Arm file found and consumed: {ARM_FILE}")
    return True


def assert_tinker_signed_ce_compatible() -> dict:
    """Provider-free proof that the installed SDK supports the exact objective.

    This check runs before ``ServiceClient`` or any training client is created.
    Tinker's official custom-loss bridge computes arbitrary gradients over
    log-probabilities and sends them back through backend cross-entropy as
    ``weights = -grad``.  Therefore the official SDK itself relies on signed
    weights and documents the backend loss as ``sum(-logprobs * weights)``.
    We inspect that installed implementation and separately prove that
    ``TensorData`` preserves a negative float weight on the wire.
    """

    from tinker.lib.public_interfaces.training_client import TrainingClient

    try:
        source = inspect.getsource(TrainingClient.forward_backward_custom_async)
    except (OSError, TypeError) as exc:
        raise ObjectiveCompatibilityError(
            "Cannot inspect Tinker's installed custom-loss bridge; refusing to "
            "assume signed cross-entropy weights are supported."
        ) from exc

    required_source_evidence = (
        'loss_fn_inputs: Any = {',
        '"weights": -grad',
        "Backend CE is L = sum(-logprobs * weights)",
    )
    missing = [needle for needle in required_source_evidence if needle not in source]
    if missing:
        raise ObjectiveCompatibilityError(
            "Installed Tinker SDK no longer exposes the signed-weight CE bridge "
            f"this objective requires (missing evidence: {missing})."
        )

    datum = build_sft_datum_from_ids([101], [202, 203], weight=-0.75)
    weights = datum.loss_fn_inputs["weights"].to_numpy().tolist()
    if weights != [-0.75, -0.75]:
        raise ObjectiveCompatibilityError(
            f"Tinker TensorData did not preserve signed CE weights: {weights!r}"
        )

    toy_adv = grpo_advantages([1.0, -0.5, 0.25, -1.5]).advantages
    toy = verify_objective_identity(
        [0.3, -1.1, 2.2],
        [2, 0, 2, 1],
        toy_adv,
        on_policy=True,
        complete_legal_set=True,
        loss_is_cross_entropy=True,
    )
    try:
        sdk_version = version("tinker")
    except PackageNotFoundError:
        sdk_version = "unknown"
    return {
        "compatible": True,
        "sdk_version": sdk_version,
        "backend_contract": "cross_entropy = sum(-logprobs * weights)",
        "signed_weight_evidence": (
            "official forward_backward_custom bridge sends weights=-grad"
        ),
        "negative_tensor_roundtrip": weights,
        "toy_objective_difference": toy.difference,
        "pre_spend": True,
    }


def _pull_exact_inputs() -> None:
    for key, path in (
        (PACK_KEY, PACK_PATH),
        (REHEARSAL_KEY, REHEARSAL_PATH),
        (COMMENTARY_KEY, COMMENTARY_PATH),
    ):
        meta_path = path.replace(".jsonl", ".meta.json")
        if not os.path.exists(path):
            dataset_registry.pull(key, path, meta_path)
        entry = dataset_registry.get_entry(key)
        expected = int((entry or {}).get("rows", -1))
        actual = _count_rows(path)
        if expected < 0 or actual != expected:
            raise SystemExit(
                f"Frozen dataset {key!r} mismatch: local rows={actual}, "
                f"registry rows={expected}. Refusing stale or partial input."
            )
        print(f"frozen input {key}: {actual:,} rows -> {path}")

    pack = list(_iter_jsonl(PACK_PATH))
    if not _lp_run()._validate_pack(pack):
        raise SystemExit("Frozen legal-policy pack failed complete-set validation.")
    pack_meta = _read_json(PACK_META_PATH)
    if not pack_meta or pack_meta.get("key") != PACK_KEY:
        raise SystemExit(
            f"Frozen pack metadata does not bind to exact key {PACK_KEY!r}."
        )


def _load_frozen_results() -> dict:
    results = _read_json(DIRECT_RESULTS_PATH)
    if not results:
        raise SystemExit(f"Missing preceding experiment results: {DIRECT_RESULTS_PATH}")
    parent = results.get("parent") or {}
    if (
        parent.get("id") != PARENT_ID
        or parent.get("state") != PARENT_STATE
        or parent.get("sampler") != PARENT_SAMPLER
        or (results.get("pack_meta") or {}).get("key") != PACK_KEY
    ):
        raise SystemExit("Preceding legal-policy results do not match frozen lineage.")
    baseline = results.get("baseline") or {}
    if not all(k in baseline for k in ("ranking", "cot", "bench")):
        raise SystemExit("Preceding experiment has no complete frozen baseline.")
    return results


def _verify_frozen_lineage() -> None:
    _lp_run()._verify_parent()
    rehearsal = dataset_registry.get_entry(REHEARSAL_KEY) or {}
    rehearsal_sampler = (rehearsal.get("params") or {}).get("sampler_path")
    if rehearsal_sampler != PARENT_SAMPLER:
        raise SystemExit(
            "Rehearsal slice is not from the frozen parent sampler: "
            f"{rehearsal_sampler!r} != {PARENT_SAMPLER!r}"
        )


def _score_legal_distribution(
    sampling_client, tokenizer, board: chess.Board
) -> ScoredPosition:
    """Score every legal completion under one immutable sampler snapshot."""

    candidates = chess_core.legal_moves_sorted(board)
    if not candidates or len(candidates) != board.legal_moves.count():
        raise RuntimeError("legal move enumeration is empty or incomplete")
    prompt = chess_core.render_prompt(board)
    prompt_ids = encode(tokenizer, prompt)
    futures = []
    completions: list[str] = []
    for uci in candidates:
        completion = chess_core.render_completion(chess.Move.from_uci(uci))
        completion_ids = encode(tokenizer, completion)
        if not completion_ids:
            raise RuntimeError(f"empty completion tokenization for legal move {uci}")
        completions.append(completion)
        futures.append(
            (
                len(prompt_ids),
                sampling_client.compute_logprobs(
                    types.ModelInput.from_ints(prompt_ids + completion_ids)
                ),
            )
        )
    scores: list[float] = []
    for (start, future), uci in zip(futures, candidates):
        completion_lps = await_future(
            future, "compute_logprobs(legal-set scores)"
        )[start:]
        if not completion_lps or any(lp is None for lp in completion_lps):
            raise RuntimeError(
                f"compute_logprobs returned incomplete completion scores for {uci}"
            )
        score = float(math.fsum(float(lp) for lp in completion_lps))
        if not math.isfinite(score):
            raise RuntimeError(f"non-finite sequence score for legal move {uci}")
        scores.append(score)

    actions = [
        LegalAction(uci=uci, completion=completion, sequence_logprob=score)
        for uci, completion, score in zip(candidates, completions, scores)
    ]
    dist = legal_action_distribution(actions, temperature=BEHAVIOR_TEMPERATURE)
    if [a.uci for a in dist.actions] != candidates:
        raise AssertionError("normalized distribution changed complete legal action order")
    return ScoredPosition(
        board=board.copy(),
        prompt=prompt,
        prompt_ids=prompt_ids,
        distribution=dist,
    )


def _generate_onpolicy_positions(
    sampling_client,
    tokenizer,
    engine,
    *,
    n: int,
    rng: random.Random,
) -> list[ScoredPosition]:
    """Reach training states using only normalized legal-action sampling.

    Every model move in the trajectory is drawn from a freshly enumerated legal
    categorical.  There is no text parse, argmax substitution, or fallback. Two
    spaced positions are kept per game so a step spans multiple independent
    games without paying to replay one game per position.
    """

    out: list[ScoredPosition] = []
    games = 0
    while len(out) < n and games < max(8, n * 4):
        games += 1
        board = chess.Board()
        model_color = chess.WHITE if rng.random() < 0.5 else chess.BLACK
        next_collect = rng.randint(4, 10)
        collected_this_game = 0
        for ply in range(32):
            if board.is_game_over():
                break
            if board.turn == model_color:
                scored = _score_legal_distribution(sampling_client, tokenizer, board)
                if ply >= next_collect and collected_this_game < 2:
                    out.append(scored)
                    collected_this_game += 1
                    next_collect = ply + rng.randint(4, 8)
                    if len(out) >= n:
                        break
                trajectory_sample = sample_actions(scored.distribution, 1, rng)[0]
                move = chess.Move.from_uci(trajectory_sample.uci)
                if move not in board.legal_moves:
                    raise AssertionError(
                        "sampled trajectory action escaped enumerated legal set"
                    )
                board.push(move)
            else:
                board.push(sf.skill_move(engine, board, skill_level=0))
        # A short/terminal game simply contributes fewer positions; next game
        # supplies the remainder.
    if len(out) < n:
        raise RuntimeError(
            f"could only harvest {len(out)}/{n} legal-action on-policy positions"
        )
    return out[:n]


def _stockfish_values(engine, board: chess.Board, ucis: list[str]) -> list[float]:
    """One fixed-depth full-root search, aligned to the complete legal set."""

    infos = engine.analyse(
        board,
        chess.engine.Limit(depth=STOCKFISH_DEPTH),
        multipv=len(ucis),
        game=object(),
    )
    by_uci: dict[str, float] = {}
    for info in infos:
        pv = info.get("pv") or []
        if not pv:
            continue
        by_uci[pv[0].uci()] = float(
            info["score"].pov(board.turn).score(mate_score=sf.MATE_VALUE_CP)
        )
    missing = sorted(set(ucis) - set(by_uci))
    if missing:
        raise RuntimeError(
            f"Stockfish complete legal coverage failed ({len(by_uci)}/{len(ucis)}); "
            f"missing={missing}"
        )
    return [by_uci[uci] for uci in ucis]


def _build_group(
    current: ScoredPosition,
    parent_sampling_client,
    parent_tokenizer,
    engine,
    tokenizer,
    rng: random.Random,
) -> tuple[list, dict, bool]:
    """Sample, grade, prove, and encode one exact legal-action group."""

    dist = current.distribution
    ucis = [a.uci for a in dist.actions]
    parent = _score_legal_distribution(
        parent_sampling_client, parent_tokenizer, current.board
    ).distribution
    if [a.uci for a in parent.actions] != ucis:
        raise AssertionError("current and parent complete legal action sets differ")

    values_cp = _stockfish_values(engine, current.board, ucis)
    action_rewards = regret_reward(values_cp, scale_cp=REWARD_SCALE_CP)
    samples = sample_actions(dist, GROUP_SIZE, rng)
    validate_alignment(dist, samples)
    sampled_rewards = [action_rewards[s.action_index].reward for s in samples]
    advantages = grpo_advantages(
        sampled_rewards, clip=ADVANTAGE_CLIP, min_std=1e-8
    )

    record: dict = {
        "fen": current.board.fen(),
        "n_legal": len(ucis),
        "behavior_temperature": BEHAVIOR_TEMPERATURE,
        "behavior_probability_sum": math.fsum(dist.probabilities),
        "skipped": advantages.skipped,
        "skip_reason": advantages.reason if advantages.skipped else None,
        "samples": [],
    }
    if advantages.skipped:
        record["diagnostics"] = {
            "empirical_unique_actions": len({s.uci for s in samples}),
            "reward_spread": max(sampled_rewards) - min(sampled_rewards),
            "policy_ess": 1.0 / math.fsum(p * p for p in dist.probabilities),
            "clip_fraction": advantages.clip_fraction,
        }
        return [], _json_safe(record), False

    proof = verify_objective_identity(
        [a.sequence_logprob for a in dist.actions],
        [s.action_index for s in samples],
        advantages.advantages,
        on_policy=True,
        complete_legal_set=True,
        loss_is_cross_entropy=True,
    )
    diagnostics = group_diagnostics(
        samples,
        sampled_rewards,
        current_probabilities=dist.probabilities,
        parent_probabilities=parent.probabilities,
        parent_values_cp=values_cp,
        clip_fraction=advantages.clip_fraction,
    )

    datums = []
    for sample, advantage in zip(samples, advantages.advantages):
        move = chess.Move.from_uci(sample.uci)
        if move not in current.board.legal_moves:
            raise AssertionError("sampled training action is not legal on its board")
        # Re-encoding is deterministic; equality with the scored completion
        # string was already checked by validate_alignment.
        completion_ids = encode(tokenizer, sample.completion)
        datums.append(
            build_sft_datum_from_ids(
                current.prompt_ids, completion_ids, weight=float(advantage)
            )
        )
        reward = action_rewards[sample.action_index]
        record["samples"].append(
            {
                "action_index": sample.action_index,
                "uci": sample.uci,
                "completion": sample.completion,
                "sequence_logprob": sample.sequence_logprob,
                "behavior_probability": sample.behavior_probability,
                "behavior_logprob": math.log(sample.behavior_probability),
                "stockfish_value_cp": values_cp[sample.action_index],
                "cp_regret": reward.cp_regret,
                "reward": reward.reward,
                "advantage": advantage,
            }
        )
    if abs(math.fsum(advantages.advantages)) > 1e-9:
        raise AssertionError("encoded group advantages lost exact centering")

    record.update(
        {
            "advantages_sum": math.fsum(advantages.advantages),
            "objective": asdict(proof),
            "diagnostics": asdict(diagnostics),
        }
    )
    return datums, _json_safe(record), True


def _rehearsal_schedule() -> list[list[dict]]:
    """Four fixed 1:1 rehearsal batches, each protecting both interfaces."""

    needed_terse = TOTAL_STEPS * TERSE_REHEARSAL_PER_STEP
    needed_cot = TOTAL_STEPS * COT_REHEARSAL_PER_STEP
    terse = _lp_run()._take_rehearsal(needed_terse)
    cot = _lp_run()._take_commentary(needed_cot)
    if len(terse) != needed_terse or len(cot) != needed_cot:
        raise SystemExit(
            f"Rehearsal schedule short: terse {len(terse)}/{needed_terse}, "
            f"CoT {len(cot)}/{needed_cot}"
        )
    batches: list[list[dict]] = []
    for step in range(TOTAL_STEPS):
        tr = terse[
            step * TERSE_REHEARSAL_PER_STEP : (step + 1)
            * TERSE_REHEARSAL_PER_STEP
        ]
        co = cot[
            step * COT_REHEARSAL_PER_STEP : (step + 1) * COT_REHEARSAL_PER_STEP
        ]
        batch = [
            {"interface": "terse", **row} for row in tr
        ] + [{"interface": "cot", **row} for row in co]
        # Interleave rather than putting one interface in a contiguous block.
        batch.sort(
            key=lambda row: hashlib.sha256(
                f"{SEED}|{step}|{row['interface']}|{row['prompt']}".encode()
            ).hexdigest()
        )
        batches.append(batch)
    return batches


def _summary_metrics(step_record: dict) -> dict:
    groups = step_record["groups"]

    def mean(key):
        values = [
            g["diagnostics"].get(key)
            for g in groups
            if g.get("diagnostics", {}).get(key) is not None
        ]
        return statistics.fmean(values) if values else None

    return {
        "active_groups": step_record["active_groups"],
        "group_attempts": step_record["group_attempts"],
        "rl_datums": step_record["rl_datums"],
        "rehearsal_datums": step_record["rehearsal_datums"],
        "mean_unique_actions": mean("empirical_unique_actions"),
        "mean_reward_spread": mean("reward_spread"),
        "mean_policy_ess": mean("policy_ess"),
        "mean_clip_fraction": mean("clip_fraction"),
        "mean_kl_from_parent": mean("kl_current_vs_parent"),
        "mean_ranking_drift": mean("ranking_drift"),
    }


def _train_four_steps(
    training_client,
    parent_sampling_client,
    parent_tokenizer,
    rehearsal_batches: list[list[dict]],
    state: dict,
    status: RunStatus,
) -> tuple[str, list[dict]]:
    """Run missing updates only; checkpoint each one before advancing state."""

    tokenizer = training_client.get_tokenizer()
    steps_done = int(state.get("steps_done", 0))
    step_records = list(state.get("step_records") or [])
    if not (0 <= steps_done <= TOTAL_STEPS):
        raise RuntimeError(f"invalid resumable step frontier {steps_done}")
    if len(step_records) != steps_done:
        raise RuntimeError(
            f"step record/frontier mismatch: {len(step_records)} vs {steps_done}"
        )
    state_path = str(state.get("state_path") or PARENT_STATE)
    adam = types.AdamParams(
        learning_rate=LEARNING_RATE, beta1=0.9, beta2=0.95, eps=1e-8
    )

    with sf.open_engine() as engine:
        for step in range(steps_done, TOTAL_STEPS):
            status.update(
                step=step,
                phase=f"step_{step + 1}_snapshot",
                force=True,
            )
            # Immutable behavior snapshot. All trajectory moves, legal-set
            # scores, group samples and logged probabilities for this update
            # come from this exact state; no update is submitted until complete.
            behavior_sampler = await_future(
                training_client.save_weights_for_sampler(
                    f"legal-action-rl-behavior-step-{step + 1}-{uuid.uuid4().hex[:8]}"
                ),
                "save_weights_for_sampler(behavior snapshot)",
            )
            behavior_path = behavior_sampler.path
            sampling_client = make_service_client().create_sampling_client(
                model_path=behavior_path
            )

            rng = random.Random(SEED * 10_000 + step)
            active_datums: list = []
            groups: list[dict] = []
            attempts = 0
            while len([g for g in groups if not g["skipped"]]) < POSITIONS_PER_STEP:
                remaining = POSITIONS_PER_STEP - len(
                    [g for g in groups if not g["skipped"]]
                )
                positions = _generate_onpolicy_positions(
                    sampling_client,
                    tokenizer,
                    engine,
                    n=remaining,
                    rng=rng,
                )
                for position in positions:
                    attempts += 1
                    datums, group_record, active = _build_group(
                        position,
                        parent_sampling_client,
                        parent_tokenizer,
                        engine,
                        tokenizer,
                        rng,
                    )
                    groups.append(group_record)
                    if active:
                        active_datums.extend(datums)
                    if attempts >= MAX_GROUP_ATTEMPTS_PER_STEP:
                        break
                if attempts >= MAX_GROUP_ATTEMPTS_PER_STEP:
                    break

            active_groups = sum(not g["skipped"] for g in groups)
            if active_groups != POSITIONS_PER_STEP:
                raise RuntimeError(
                    f"step {step + 1}: only {active_groups}/{POSITIONS_PER_STEP} "
                    f"non-degenerate legal groups after {attempts} attempts; "
                    "refusing a rehearsal-only or short RL update"
                )
            if len(active_datums) != RL_DATUMS_PER_STEP:
                raise AssertionError(
                    f"RL datum count {len(active_datums)} != {RL_DATUMS_PER_STEP}"
                )

            rehearsal_rows = rehearsal_batches[step]
            rehearsal_datums = [
                build_sft_datum(
                    tokenizer, row["prompt"], row["completion"], weight=1.0
                )
                for row in rehearsal_rows
            ]
            if len(rehearsal_datums) != len(active_datums):
                raise AssertionError(
                    "heavy rehearsal must be exactly 1:1 with sampled RL datums"
                )

            all_datums = active_datums + rehearsal_datums
            # Exactly one on-policy forward/backward and optimizer update. The
            # queued optimizer executes after this CE gradient on the same client.
            status.update(
                step=step,
                phase=f"step_{step + 1}_update",
                metrics={
                    "active_groups": active_groups,
                    "rl_datums": len(active_datums),
                    "rehearsal_datums": len(rehearsal_datums),
                },
                force=True,
            )
            fb_future = training_client.forward_backward(
                all_datums, loss_fn="cross_entropy"
            )
            optim_future = training_client.optim_step(adam)
            fb_result = await_future(fb_future, "forward_backward")
            await_future(optim_future, "optim_step")

            # Save the exact post-update state (including optimizer state) before
            # the local frontier advances. A reboot resumes the first unsealed step.
            saved = await_future(
                training_client.save_state(
                    f"legal-action-rl-resume-step-{step + 1}", overwrite=True
                ),
                "save_state(resume)",
            )
            state_path = saved.path
            step_record = {
                "step": step + 1,
                "behavior_sampler": behavior_path,
                "state_path": state_path,
                "group_attempts": attempts,
                "active_groups": active_groups,
                "rl_datums": len(active_datums),
                "rehearsal_datums": len(rehearsal_datums),
                "rehearsal_interfaces": {
                    "terse": sum(r["interface"] == "terse" for r in rehearsal_rows),
                    "cot": sum(r["interface"] == "cot" for r in rehearsal_rows),
                },
                "loss_metrics": _json_safe(dict(fb_result.metrics)),
                "groups": groups,
            }
            step_records.append(step_record)
            _save_state(
                state="in_progress",
                steps_done=step + 1,
                state_path=state_path,
                step_records=step_records,
            )
            status.update(
                step=step + 1,
                state_path=state_path,
                phase=f"step_{step + 1}_sealed",
                metrics=_summary_metrics(step_record),
                force=True,
            )
            print(
                f"legal-action RL step {step + 1}/{TOTAL_STEPS} sealed | "
                f"groups={active_groups}/{attempts} RL={len(active_datums)} "
                f"rehearsal={len(rehearsal_datums)} state={state_path}",
                flush=True,
            )
    return state_path, step_records


def _register_final(
    training_client, state: dict, step_records: list[dict], default_before: str | None
) -> tuple[str, str]:
    """Export/register idempotently without touching flat pointers or default."""

    final_sampler = state.get("final_sampler")
    if not final_sampler:
        result = await_future(
            training_client.save_weights_for_sampler(
                f"legal-action-rl-final-{uuid.uuid4().hex[:8]}"
            ),
            "save_weights_for_sampler(final)",
        )
        final_sampler = result.path
        _save_state(final_sampler=final_sampler)

    checkpoint_id = state.get("checkpoint_id")
    if not checkpoint_id:
        checkpoint_id = checkpoints.register_checkpoint_once(
            "larl_rl",
            final_sampler,
            label="Legal-action RL (one sealed four-step probe)",
            modes=["terse", "cot"],
            metrics={
                "legal_action_rl": {
                    "parent_id": PARENT_ID,
                    "parent_state": PARENT_STATE,
                    "steps": TOTAL_STEPS,
                    "positions_per_step": POSITIONS_PER_STEP,
                    "group_size": GROUP_SIZE,
                    "learning_rate": LEARNING_RATE,
                    "rehearsal_ratio": "1:1 datums (half terse, half commentary CoT)",
                    "second_chunk_allowed": False,
                    "step_summaries": [_summary_metrics(r) for r in step_records],
                }
            },
        )
        _save_state(checkpoint_id=checkpoint_id)
    if checkpoints.get_default_id() != default_before:
        raise RuntimeError(
            f"serving default changed during registration: {default_before!r} -> "
            f"{checkpoints.get_default_id()!r}"
        )
    return str(final_sampler), str(checkpoint_id)


def _evaluate_once(
    final_sampler: str,
    checkpoint_id: str,
    direct_results: dict,
    status: RunStatus,
) -> dict:
    """Frozen ranking, CoT guard, and candidate 50 vs frozen parent 50."""

    state = campaign_resume.load_state(STATE_PATH)
    post = dict(state.get("post") or {})
    pack = list(_iter_jsonl(PACK_PATH))
    lp_run = _lp_run()
    fixed_status = _FixedStepStatus(status)

    if "ranking" not in post:
        status.update(step=TOTAL_STEPS, phase="frozen_ranking", force=True)
        post["ranking"] = lp_run._checkpoint_ranking(final_sampler, pack, status)
        _save_state(post=post)
    if "cot" not in post:
        status.update(step=TOTAL_STEPS, phase="cot_guard", force=True)
        cot_pack = lp_run._cot_pack(status)
        post["cot"] = lp_run._cot_metrics(final_sampler, cot_pack)
        _save_state(post=post)
    if "bench" not in post:
        status.update(step=TOTAL_STEPS, phase="always_score_bench", force=True)
        bench, _records = lp_run._bench_records(
            final_sampler,
            checkpoint_id,
            fixed_status,
            TOTAL_STEPS,
            "legal_action_rl_always_score",
        )
        post["bench"] = bench
        _save_state(post=post)
    return post


def _decision(direct_results: dict, post: dict) -> dict:
    baseline = direct_results["baseline"]
    direct = direct_results["arms"]["treatment"]
    base_bench, cand_bench = baseline["bench"], post["bench"]
    base_rank, cand_rank = baseline["ranking"], post["ranking"]
    cot_guard, cot_ok = _lp_run()._cot_guard(baseline["cot"], post["cot"])

    bench_delta = {
        "match_score": cand_bench["match_score"] - base_bench["match_score"],
        "blunder_rate": cand_bench["blunder_rate"] - base_bench["blunder_rate"],
        "severe_blunder_rate": (
            cand_bench["severe_blunder_rate"] - base_bench["severe_blunder_rate"]
        ),
    }
    ranking_delta = {
        "expected_cp_regret": (
            cand_rank["expected_cp_regret"] - base_rank["expected_cp_regret"]
        ),
        "blunder_probability": (
            cand_rank["blunder_probability"] - base_rank["blunder_probability"]
        ),
        "severe_blunder_probability": (
            cand_rank["severe_blunder_probability"]
            - base_rank["severe_blunder_probability"]
        ),
        "top_choice_agreement": (
            cand_rank["top_choice_agreement"] - base_rank["top_choice_agreement"]
        ),
    }

    game_better = (
        bench_delta["match_score"] > 0.0 and bench_delta["blunder_rate"] < 0.0
    )
    match_guard = bench_delta["match_score"] >= 0.0
    ranking_guard = (
        ranking_delta["expected_cp_regret"] <= 0.0
        and ranking_delta["blunder_probability"] <= 0.0
    )
    success = game_better and match_guard and ranking_guard and cot_ok
    category = (
        "added value beyond direct legal-action distillation"
        if success
        else "no added value beyond direct legal-action distillation"
    )
    return {
        "category": category,
        "success": success,
        "game_better": game_better,
        "match_guard_ok": match_guard,
        "ranking_guard_ok": ranking_guard,
        "cot_guard_ok": cot_ok,
        "cot_interface_guard": cot_guard,
        "candidate_minus_parent_bench": bench_delta,
        "candidate_minus_parent_ranking": ranking_delta,
        "direct_distillation_reference": {
            "checkpoint_id": direct["checkpoint_id"],
            "verdict": direct_results["verdict"]["category"],
            "bench": direct["bench"],
            "ranking": direct["ranking"],
            "cot": direct["cot"],
        },
        "decision_rule": (
            "success requires candidate match score > parent, candidate game "
            "blunder rate < parent, no match-score regression, frozen ranking "
            "expected regret and blunder probability no worse than parent, and "
            "the Task-297 CoT legal/format/regret/groundedness guard to pass"
        ),
        "second_chunk_allowed": False,
    }


def _write_verdict(results: dict) -> None:
    decision = results["verdict"]
    baseline = results["baseline"]
    post = results["candidate"]
    direct = decision["direct_distillation_reference"]
    diagnostics = results["training"]["aggregate_diagnostics"]
    lines = [
        "# Legal-action RL verdict",
        "",
        "## Question and answer",
        "",
        "This probe asked whether one mathematically aligned RL chunk adds value "
        "beyond direct legal-action distillation when both operate on the "
        "complete legal move set.",
        "",
        f"> **Verdict: {decision['category']}.**",
        "",
        "No second chunk is allowed, regardless of this result. The serving "
        "default was not changed.",
        "",
        "## Objective proved before spending",
        "",
        "- Behavior policy: temperature-1 softmax of current sequence scores over "
        "every legal UCI completion.",
        "- Groups: eight stochastic draws with replacement; the exact sampled "
        "moves, behavior probabilities, Stockfish regrets, and advantages are "
        "persisted in the result.",
        "- Loss: signed completion cross-entropy. Exact zero-sum group advantages "
        "cancel the complete legal-set log-normalizer, so its gradient is the "
        "one-step on-policy legal categorical policy gradient.",
        "- Provider gate: the installed Tinker SDK's official custom-loss bridge "
        "documents backend CE as `sum(-logprobs * weights)` and itself sends "
        "`weights=-grad`; negative TensorData weights were verified before a "
        "training client was created.",
        "",
        "## Frozen setup",
        "",
        f"- Parent `{PARENT_ID}` (untouched Task-297 parent, not its treatment).",
        f"- Frozen holdout `{PACK_KEY}` (72 positions).",
        f"- Exactly {TOTAL_STEPS} updates; {POSITIONS_PER_STEP} positions/update; "
        f"{GROUP_SIZE} sampled legal actions/position.",
        f"- Each update: {RL_DATUMS_PER_STEP} RL datums + "
        f"{RL_DATUMS_PER_STEP} same-parent rehearsal datums "
        f"({TERSE_REHEARSAL_PER_STEP} terse, {COT_REHEARSAL_PER_STEP} CoT).",
        f"- Learning rate `{LEARNING_RATE}`; Stockfish regret depth "
        f"`{STOCKFISH_DEPTH}`.",
        "",
        "## Diagnostics across the four updates",
        "",
        f"- Mean unique sampled actions/group: "
        f"{diagnostics.get('mean_unique_actions')}.",
        f"- Mean reward spread: {diagnostics.get('mean_reward_spread')}.",
        f"- Mean policy effective sample size: "
        f"{diagnostics.get('mean_policy_ess')}.",
        f"- Mean clipping fraction: {diagnostics.get('mean_clip_fraction')}.",
        f"- Mean KL from frozen parent: {diagnostics.get('mean_kl_from_parent')}.",
        f"- Mean Stockfish-ranking drift vs frozen parent: "
        f"{diagnostics.get('mean_ranking_drift')}.",
        "",
        "## Frozen ranking holdout",
        "",
        "| metric | parent | legal-action RL | delta |",
        "|---|---:|---:|---:|",
        _metric_row(
            "expected cp regret",
            baseline["ranking"],
            post["ranking"],
            "expected_cp_regret",
        ),
        _metric_row(
            "blunder probability",
            baseline["ranking"],
            post["ranking"],
            "blunder_probability",
        ),
        _metric_row(
            "severe blunder probability",
            baseline["ranking"],
            post["ranking"],
            "severe_blunder_probability",
        ),
        _metric_row(
            "top-choice agreement",
            baseline["ranking"],
            post["ranking"],
            "top_choice_agreement",
        ),
        "",
        "## 50 + 50 always-score comparison",
        "",
        f"- Frozen parent (50 games): match `{baseline['bench']['match_score']:.3f}`, "
        f"blunder `{baseline['bench']['blunder_rate']:.4f}`, severe "
        f"`{baseline['bench']['severe_blunder_rate']:.4f}`.",
        f"- Legal-action RL (50 games): match `{post['bench']['match_score']:.3f}`, "
        f"blunder `{post['bench']['blunder_rate']:.4f}`, severe "
        f"`{post['bench']['severe_blunder_rate']:.4f}`.",
        f"- Candidate − parent: `{decision['candidate_minus_parent_bench']}`.",
        "",
        "## Untouched CoT interface",
        "",
        f"- Parent greedy legal `{baseline['cot']['greedy_legal_rate']:.3f}`; "
        f"candidate `{post['cot']['greedy_legal_rate']:.3f}`.",
        f"- Guard: `{'PASS' if decision['cot_guard_ok'] else 'FAIL'}` "
        f"`{decision['cot_interface_guard']}`.",
        "",
        "## Beyond direct distillation",
        "",
        f"Task 297's direct legal-action treatment `{direct['checkpoint_id']}` "
        f"was classified **{direct['verdict']}**. This RL verdict uses the same "
        "parent, frozen ranking holdout, CoT guard, and always-score game policy, "
        "so the comparison does not stack RL on that treatment.",
        "",
        f"Decision rule: {decision['decision_rule']}.",
        "",
        "(Auto-generated when the sealed campaign completed.)",
    ]
    verdict_tables.write(VERDICT_PATH, "\n".join(lines) + "\n")


def _metric_row(label: str, parent: dict, candidate: dict, key: str) -> str:
    p, c = float(parent[key]), float(candidate[key])
    return f"| {label} | {p:.6f} | {c:.6f} | {c - p:+.6f} |"


def _aggregate_diagnostics(step_records: list[dict]) -> dict:
    summaries = [_summary_metrics(record) for record in step_records]
    keys = (
        "mean_unique_actions",
        "mean_reward_spread",
        "mean_policy_ess",
        "mean_clip_fraction",
        "mean_kl_from_parent",
        "mean_ranking_drift",
    )
    return {
        key: (
            statistics.fmean(
                float(summary[key])
                for summary in summaries
                if summary.get(key) is not None
            )
            if any(summary.get(key) is not None for summary in summaries)
            else None
        )
        for key in keys
    }


def _record_incompatibility(exc: BaseException, compatibility: dict | None) -> None:
    reason = f"{type(exc).__name__}: {exc}"
    results = {
        "task": 298,
        "state": "incompatible",
        "reason": reason,
        "compatibility": compatibility,
        "paid_training_started": False,
        "steps_run": 0,
        "second_chunk_allowed": False,
        "default_unchanged": True,
    }
    _write_json_strict(RESULTS_PATH, results)
    verdict_tables.write(
        VERDICT_PATH,
        "# Legal-action RL verdict\n\n"
        "> **Incompatible; no paid training was launched.**\n\n"
        f"{reason}\n\n"
        "The objective gate failed before creating a Tinker training client. "
        "No approximation, free-form rollout, or second chunk was attempted.\n"
    )
    _save_state(
        state="incompatible",
        incompatibility=reason,
        paid_training_started=False,
        steps_done=0,
    )


def main() -> None:
    if not check_launch_allowed():
        return

    status = RunStatus(
        RUN_ID, kind="rl", total_steps=TOTAL_STEPS, phase="objective_proof"
    )
    compatibility = None
    try:
        compatibility = assert_tinker_signed_ce_compatible()
    except ObjectiveCompatibilityError as exc:
        _record_incompatibility(exc, compatibility)
        status.fail(error=str(exc))
        print(f"LEGAL_ACTION_RL_INCOMPATIBLE: {exc}")
        return

    try:
        _verify_frozen_lineage()
        default_before = checkpoints.get_default_id()
        _pull_exact_inputs()
        direct_results = _load_frozen_results()
        rehearsal_batches = _rehearsal_schedule()
        pre_registration = {
            "objective": compatibility,
            "start": {
                "parent_id": PARENT_ID,
                "parent_state": PARENT_STATE,
                "parent_sampler": PARENT_SAMPLER,
                "stacked_on_distillation_treatment": False,
            },
            "budget": {
                "steps": TOTAL_STEPS,
                "positions_per_step": POSITIONS_PER_STEP,
                "group_size": GROUP_SIZE,
                "second_chunk_allowed": False,
            },
            "success_gate": (
                "better parent always-score match and blunder point estimates; "
                "no parent ranking or untouched-CoT regression"
            ),
            "default_before": default_before,
        }
        state = _save_state(
            state="in_progress",
            steps_done=int(
                campaign_resume.load_state(STATE_PATH).get("steps_done", 0)
            ),
            pre_registration=pre_registration,
            paid_training_started=True,
        )
        status.update(
            step=int(state.get("steps_done", 0)),
            phase="training",
            metrics={"objective_compatible": True},
            force=True,
        )

        service = make_service_client()
        steps_done = int(state.get("steps_done", 0))
        if steps_done:
            state_path = state.get("state_path")
            if not state_path:
                raise RuntimeError("resume frontier has no state checkpoint")
            print(
                f"Loading optimizer-preserving resume at step {steps_done}: "
                f"{state_path}"
            )
            training_client = service.create_training_client_from_state_with_optimizer(
                checkpoints.require_state_checkpoint(
                    state_path, "legal-action-rl resume state_path"
                )
            )
        else:
            print(f"Starting from untouched frozen parent state: {PARENT_STATE}")
            training_client = service.create_training_client_from_state(
                checkpoints.require_state_checkpoint(PARENT_STATE, "PARENT_STATE")
            )

        parent_sampling_client = service.create_sampling_client(
            model_path=PARENT_SAMPLER
        )
        parent_tokenizer = parent_sampling_client.get_tokenizer()
        final_state, step_records = _train_four_steps(
            training_client,
            parent_sampling_client,
            parent_tokenizer,
            rehearsal_batches,
            state,
            status,
        )
        if len(step_records) != TOTAL_STEPS:
            raise RuntimeError(
                f"sealed campaign ended with {len(step_records)} records, "
                f"expected exactly {TOTAL_STEPS}"
            )

        state = campaign_resume.load_state(STATE_PATH)
        final_sampler, checkpoint_id = _register_final(
            training_client, state, step_records, default_before
        )
        post = _evaluate_once(
            final_sampler, checkpoint_id, direct_results, status
        )
        decision = _decision(direct_results, post)
        default_after = checkpoints.get_default_id()
        if default_after != default_before:
            raise RuntimeError(
                f"serving default changed: {default_before!r} -> {default_after!r}"
            )

        results = {
            "task": 298,
            "state": "done",
            "parent": {
                "id": PARENT_ID,
                "state": PARENT_STATE,
                "sampler": PARENT_SAMPLER,
            },
            "inputs": {
                "pack_key": PACK_KEY,
                "rehearsal_key": REHEARSAL_KEY,
                "commentary_key": COMMENTARY_KEY,
            },
            "pre_registration": pre_registration,
            "training": {
                "final_state": final_state,
                "final_sampler": final_sampler,
                "checkpoint_id": checkpoint_id,
                "steps_run": TOTAL_STEPS,
                "step_records": step_records,
                "aggregate_diagnostics": _aggregate_diagnostics(step_records),
            },
            "baseline": direct_results["baseline"],
            "candidate": post,
            "direct_distillation": {
                "checkpoint_id": direct_results["arms"]["treatment"][
                    "checkpoint_id"
                ],
                "verdict": direct_results["verdict"]["category"],
            },
            "verdict": decision,
            "default_before": default_before,
            "default_after": default_after,
            "default_unchanged": True,
            "second_chunk_launched": False,
            "second_chunk_allowed": False,
            "results_path": RESULTS_PATH,
            "verdict_path": VERDICT_PATH,
        }
        _write_json_strict(RESULTS_PATH, results)
        _write_verdict(results)

        entry = checkpoints.get_checkpoint(checkpoint_id) or {}
        merged = dict(entry.get("metrics") or {})
        block = dict(merged.get("legal_action_rl") or {})
        block.update(
            {
                "verdict": decision["category"],
                "success": decision["success"],
                "ranking": post["ranking"],
                "cot": post["cot"],
                "always_score_bench": post["bench"],
                "aggregate_diagnostics": results["training"][
                    "aggregate_diagnostics"
                ],
                "results_path": RESULTS_PATH,
                "second_chunk_allowed": False,
            }
        )
        merged["legal_action_rl"] = block
        checkpoints.annotate_checkpoint(checkpoint_id, metrics=merged)

        _save_state(
            state="done",
            steps_done=TOTAL_STEPS,
            final_state=final_state,
            final_sampler=final_sampler,
            checkpoint_id=checkpoint_id,
            verdict=decision["category"],
            results_path=RESULTS_PATH,
            second_chunk_allowed=False,
        )
        status.finish(note=decision["category"])
        print(
            "\nLEGAL_ACTION_RL_COMPLETE\n"
            f"  checkpoint: {checkpoint_id}\n"
            f"  verdict:    {decision['category']}\n"
            f"  results:    {RESULTS_PATH}\n"
            f"  default:    {default_after} (unchanged)\n"
            "  extension:  forbidden (sealed after four steps)"
        )
    except BaseException as exc:
        _save_state(
            state="failed",
            error=f"{type(exc).__name__}: {exc}",
            steps_done=int(
                campaign_resume.load_state(STATE_PATH).get("steps_done", 0)
            ),
        )
        status.fail(error=f"{type(exc).__name__}: {exc}")
        raise


if __name__ == "__main__":
    main()