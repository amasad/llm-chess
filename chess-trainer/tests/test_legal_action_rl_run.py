from __future__ import annotations

import contextlib
import json
import math
import os
import random
from dataclasses import dataclass

import chess
import pytest

from chess_trainer import chess_core
from chess_trainer.legal_action_rl import (
    LegalAction,
    SampledAction,
    legal_action_distribution,
)
from chess_trainer import legal_action_rl_run as run


class _Tok:
    def encode(self, text, add_special_tokens=False):
        del add_special_tokens
        return [ord(c) for c in text]


class _Future:
    def __init__(self, value, event=None):
        self.value = value
        self.event = event

    def result(self):
        if self.event:
            self.event()
        return self.value


class _Sampling:
    def compute_logprobs(self, model_input):
        # Prompt and completion scores need only be finite and deterministic.
        return _Future([-0.01 - (token % 7) * 0.001 for token in model_input.to_ints()])


class _Status:
    def update(self, *args, **kwargs):
        pass

    def fail(self, *args, **kwargs):
        pass


def _scored(board=None):
    board = board or chess.Board()
    prompt = chess_core.render_prompt(board)
    actions = [
        LegalAction(
            uci=uci,
            completion=chess_core.render_completion(chess.Move.from_uci(uci)),
            sequence_logprob=-0.2 * i,
        )
        for i, uci in enumerate(chess_core.legal_moves_sorted(board))
    ]
    return run.ScoredPosition(
        board=board,
        prompt=prompt,
        prompt_ids=_Tok().encode(prompt),
        distribution=legal_action_distribution(actions),
    )


def test_complete_legal_set_is_scored_and_normalized_without_fallback():
    board = chess.Board()
    scored = run._score_legal_distribution(_Sampling(), _Tok(), board)
    expected = chess_core.legal_moves_sorted(board)
    assert [action.uci for action in scored.distribution.actions] == expected
    assert len(expected) == board.legal_moves.count() == 20
    assert math.isclose(sum(scored.distribution.probabilities), 1.0, abs_tol=1e-12)
    assert all(
        chess.Move.from_uci(action.uci) in board.legal_moves
        for action in scored.distribution.actions
    )


def test_group_keeps_duplicate_samples_bound_to_exact_actions(monkeypatch):
    current = _scored()
    distribution = current.distribution
    duplicate = distribution.actions[3]
    other = distribution.actions[7]
    samples = [
        SampledAction(
            action_index=3,
            uci=duplicate.uci,
            completion=duplicate.completion,
            sequence_logprob=duplicate.sequence_logprob,
            behavior_probability=distribution.probabilities[3],
        ),
        SampledAction(
            action_index=3,
            uci=duplicate.uci,
            completion=duplicate.completion,
            sequence_logprob=duplicate.sequence_logprob,
            behavior_probability=distribution.probabilities[3],
        ),
        SampledAction(
            action_index=7,
            uci=other.uci,
            completion=other.completion,
            sequence_logprob=other.sequence_logprob,
            behavior_probability=distribution.probabilities[7],
        ),
        SampledAction(
            action_index=3,
            uci=duplicate.uci,
            completion=duplicate.completion,
            sequence_logprob=duplicate.sequence_logprob,
            behavior_probability=distribution.probabilities[3],
        ),
        SampledAction(
            action_index=7,
            uci=other.uci,
            completion=other.completion,
            sequence_logprob=other.sequence_logprob,
            behavior_probability=distribution.probabilities[7],
        ),
        SampledAction(
            action_index=3,
            uci=duplicate.uci,
            completion=duplicate.completion,
            sequence_logprob=duplicate.sequence_logprob,
            behavior_probability=distribution.probabilities[3],
        ),
        SampledAction(
            action_index=7,
            uci=other.uci,
            completion=other.completion,
            sequence_logprob=other.sequence_logprob,
            behavior_probability=distribution.probabilities[7],
        ),
        SampledAction(
            action_index=3,
            uci=duplicate.uci,
            completion=duplicate.completion,
            sequence_logprob=duplicate.sequence_logprob,
            behavior_probability=distribution.probabilities[3],
        ),
    ]
    monkeypatch.setattr(run, "sample_actions", lambda *_args, **_kwargs: samples)
    monkeypatch.setattr(
        run, "_score_legal_distribution", lambda *_args, **_kwargs: current
    )
    values = [float(len(distribution.actions) - i) for i in range(len(distribution.actions))]
    monkeypatch.setattr(run, "_stockfish_values", lambda *_args, **_kwargs: values)

    datums, record, active = run._build_group(
        current,
        parent_sampling_client=object(),
        parent_tokenizer=_Tok(),
        engine=object(),
        tokenizer=_Tok(),
        rng=random.Random(1),
    )

    assert active
    assert len(datums) == run.GROUP_SIZE
    assert [row["action_index"] for row in record["samples"]] == [
        3,
        3,
        7,
        3,
        7,
        3,
        7,
        3,
    ]
    assert all(
        math.isclose(
            row["behavior_probability"],
            distribution.probabilities[row["action_index"]],
            abs_tol=1e-15,
        )
        for row in record["samples"]
    )
    assert math.isclose(
        sum(row["advantage"] for row in record["samples"]), 0.0, abs_tol=1e-9
    )
    assert abs(record["objective"]["difference"]) <= 1e-9


@dataclass
class _Save:
    path: str


class _Training:
    def __init__(self, events):
        self.events = events
        self.snapshots = 0
        self.saved_states = 0
        self.updates = 0

    def get_tokenizer(self):
        return _Tok()

    def save_weights_for_sampler(self, name):
        self.snapshots += 1
        step = self.snapshots
        return _Future(
            _Save(f"sampler-{step}"),
            lambda: self.events.append(("snapshot", step, name)),
        )

    def forward_backward(self, datums, loss_fn):
        self.updates += 1
        step = self.updates
        assert loss_fn == "cross_entropy"
        assert len(datums) == run.RL_DATUMS_PER_STEP * 2
        self.events.append(("forward_backward", step))
        return _Future(type("FB", (), {"metrics": {"loss": step}})())

    def optim_step(self, adam):
        del adam
        step = self.updates
        self.events.append(("optim_submit", step))
        return _Future(None, lambda: self.events.append(("optim_done", step)))

    def save_state(self, name, overwrite):
        assert overwrite
        self.saved_states += 1
        step = self.saved_states
        return _Future(
            _Save(f"state-{step}"),
            lambda: self.events.append(("remote_state", step, name)),
        )


class _Service:
    def __init__(self, events):
        self.events = events

    def create_sampling_client(self, model_path):
        self.events.append(("sampling_client", model_path))
        return object()


def _patch_four_step_world(monkeypatch, events):
    @contextlib.contextmanager
    def engine():
        yield object()

    monkeypatch.setattr(run.sf, "open_engine", engine)
    monkeypatch.setattr(
        run,
        "make_service_client",
        lambda: _Service(events),
    )

    def positions(*_args, n, **_kwargs):
        step = 1 + sum(event[0] == "generate" for event in events)
        events.append(("generate", step))
        return [_scored() for _ in range(n)]

    monkeypatch.setattr(run, "_generate_onpolicy_positions", positions)

    def group(*_args, **_kwargs):
        return [object()] * run.GROUP_SIZE, {"skipped": False, "diagnostics": {}}, True

    monkeypatch.setattr(run, "_build_group", group)
    monkeypatch.setattr(run, "build_sft_datum", lambda *_args, **_kwargs: object())

    def local_state(**fields):
        events.append(("local_state", fields["steps_done"]))
        return fields

    monkeypatch.setattr(run, "_save_state", local_state)


def _rehearsal_batches():
    return [
        [
            {
                "interface": "terse" if i < run.TERSE_REHEARSAL_PER_STEP else "cot",
                "prompt": f"p-{step}-{i}",
                "completion": " e2e4\n",
            }
            for i in range(run.RL_DATUMS_PER_STEP)
        ]
        for step in range(run.TOTAL_STEPS)
    ]


def test_training_is_exactly_four_updates_and_seals_remote_state_first(monkeypatch):
    events = []
    _patch_four_step_world(monkeypatch, events)
    training = _Training(events)

    final_state, records = run._train_four_steps(
        training,
        parent_sampling_client=object(),
        parent_tokenizer=_Tok(),
        rehearsal_batches=_rehearsal_batches(),
        state={"steps_done": 0, "step_records": [], "state_path": run.PARENT_STATE},
        status=_Status(),
    )

    assert training.updates == run.TOTAL_STEPS == 4
    assert training.saved_states == 4
    assert final_state == "state-4"
    assert len(records) == 4
    for step in range(1, 5):
        names = [event[0] for event in events]
        snapshot_at = events.index(next(e for e in events if e[:2] == ("snapshot", step)))
        generate_at = events.index(next(e for e in events if e[:2] == ("generate", step)))
        fb_at = events.index(next(e for e in events if e[:2] == ("forward_backward", step)))
        remote_at = events.index(next(e for e in events if e[:2] == ("remote_state", step)))
        local_at = events.index(next(e for e in events if e[:2] == ("local_state", step)))
        assert snapshot_at < generate_at < fb_at < remote_at < local_at
        assert names.count("forward_backward") == 4


def test_resume_starts_at_first_missing_step_and_never_extends(monkeypatch):
    events = []
    _patch_four_step_world(monkeypatch, events)
    training = _Training(events)
    prior = {
        "step": 1,
        "state_path": "state-prior",
        "group_attempts": 4,
        "active_groups": 4,
        "rl_datums": 32,
        "rehearsal_datums": 32,
        "groups": [],
    }
    final_state, records = run._train_four_steps(
        training,
        parent_sampling_client=object(),
        parent_tokenizer=_Tok(),
        rehearsal_batches=_rehearsal_batches(),
        state={
            "steps_done": 1,
            "step_records": [prior],
            "state_path": "state-prior",
        },
        status=_Status(),
    )
    assert training.updates == 3
    assert len(records) == 4
    assert final_state == "state-3"

    # A sealed frontier performs no fifth optimizer call.
    events.clear()
    sealed_training = _Training(events)
    final_state, records = run._train_four_steps(
        sealed_training,
        parent_sampling_client=object(),
        parent_tokenizer=_Tok(),
        rehearsal_batches=_rehearsal_batches(),
        state={
            "steps_done": 4,
            "step_records": [prior] * 4,
            "state_path": "sealed-state",
        },
        status=_Status(),
    )
    assert sealed_training.updates == 0
    assert final_state == "sealed-state"
    assert len(records) == 4


def test_incompatible_objective_stops_before_service_client(monkeypatch, tmp_path):
    arm = tmp_path / ".arm"
    state = tmp_path / "state.json"
    results = tmp_path / "results.json"
    verdict = tmp_path / "verdict.md"
    arm.touch()
    monkeypatch.setattr(run, "ARM_FILE", str(arm))
    monkeypatch.setattr(run, "STATE_PATH", str(state))
    monkeypatch.setattr(run, "RESULTS_PATH", str(results))
    monkeypatch.setattr(run, "VERDICT_PATH", str(verdict))
    monkeypatch.setattr(run, "RunStatus", lambda *_args, **_kwargs: _Status())
    monkeypatch.setattr(
        run,
        "assert_tinker_signed_ce_compatible",
        lambda: (_ for _ in ()).throw(
            run.ObjectiveCompatibilityError("signed weights unavailable")
        ),
    )
    service_calls = []
    monkeypatch.setattr(run, "make_service_client", lambda: service_calls.append(True))

    run.main()

    assert service_calls == []
    assert not arm.exists()
    assert json.loads(results.read_text())["paid_training_started"] is False
    assert json.loads(state.read_text())["state"] == "incompatible"


def test_registration_never_promotes_default(monkeypatch):
    events = []

    class Training:
        def save_weights_for_sampler(self, name):
            events.append(("export", name))
            return _Future(_Save("final-sampler"))

    monkeypatch.setattr(run, "_save_state", lambda **fields: fields)
    monkeypatch.setattr(
        run.checkpoints,
        "register_checkpoint_once",
        lambda *args, **kwargs: events.append(("register", args, kwargs)) or "larl-1",
    )
    monkeypatch.setattr(run.checkpoints, "get_default_id", lambda: "parent")
    monkeypatch.setattr(
        run.checkpoints,
        "set_default",
        lambda *_args, **_kwargs: pytest.fail("candidate must never be promoted"),
    )

    sampler, checkpoint_id = run._register_final(
        Training(),
        state={},
        step_records=[],
        default_before="parent",
    )
    assert sampler == "final-sampler"
    assert checkpoint_id == "larl-1"
    assert any(event[0] == "register" for event in events)