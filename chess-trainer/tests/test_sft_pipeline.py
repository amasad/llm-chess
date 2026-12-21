"""SFT pipelined training loop -- correctness of the latency-hiding plumbing.

The loop now keeps up to ``sft_pipeline_depth`` forward_backward/optim_step
pairs in flight (Tinker executes queued calls in order, so the math is
unchanged). These tests pin what MUST hold regardless of depth:

* batch contents and submission order are identical to the sequential loop,
* the pipeline actually overlaps (more than one batch in flight),
* a checkpoint is only taken with the pipeline fully drained, so the
  (state_path, step) pair never includes an unresolved batch,
* durable resume from that checkpoint fast-forwards to the exact step,
* throughput metrics (examples/hour, tokens/hour) land in the run doc.

No Tinker, no network -- a deterministic fake client records everything.
"""

from __future__ import annotations

import json

import pytest

from chess_trainer import run_status as rsm
from chess_trainer import sft_train
from chess_trainer.config import Config


# ---------------------------------------------------------------------------
# Fakes
# ---------------------------------------------------------------------------
class FakeTokenizer:
    def encode(self, text, add_special_tokens=False):
        return [ord(c) % 251 for c in text]


class _Future:
    def __init__(self, value, on_result=None):
        self._value = value
        self._on_result = on_result

    def result(self):
        if self._on_result:
            self._on_result()
        return self._value


class _FBResult:
    def __init__(self, loss):
        self.metrics = {"loss:sum": loss}


class _SaveResult:
    def __init__(self, path):
        self.path = path


class FakeTrainingClient:
    """Records every call; tracks how many batches are in flight (submitted
    forward_backward whose future has not been resolved yet)."""

    def __init__(self, crash_at_submit: int | None = None):
        self.fb_batches: list[list] = []      # datums per forward_backward call
        self.inflight = 0
        self.max_inflight = 0
        self.saves: list[tuple[str, int]] = []  # (name, fb calls submitted at save)
        self.resolved = 0
        self.crash_at_submit = crash_at_submit

    def get_tokenizer(self):
        return FakeTokenizer()

    def forward_backward(self, datums, loss_fn):
        if self.crash_at_submit is not None and len(self.fb_batches) >= self.crash_at_submit:
            raise RuntimeError("simulated crash")
        self.fb_batches.append(list(datums))
        self.inflight += 1
        self.max_inflight = max(self.max_inflight, self.inflight)

        def _resolve():
            self.inflight -= 1
            self.resolved += 1

        step_index = len(self.fb_batches) - 1
        return _Future(_FBResult(loss=float(step_index)), on_result=_resolve)

    def optim_step(self, adam):
        return _Future(object())

    def save_state(self, name, overwrite=False):
        # A save must never race in-flight batches past the recorded step.
        self.saves.append((name, len(self.fb_batches)))
        assert self.inflight == 0, "save_state issued with unresolved batches in flight"
        return _Future(_SaveResult(f"tinker://run/weights/{name}/{len(self.fb_batches)}"))

    def save_weights_for_sampler(self, name):
        return _Future(_SaveResult(f"tinker://sampler/{name}"))


# ---------------------------------------------------------------------------
# Harness
# ---------------------------------------------------------------------------
def _dataset(tmp_path, n=10):
    p = tmp_path / "data.jsonl"
    with open(p, "w") as f:
        for i in range(n):
            f.write(json.dumps({"prompt": f"position {i} :", "completion": f" move{i}"}) + "\n")
    return str(p)


def _setup(tmp_path, monkeypatch, client, *, depth=3, ckpt_every=0, batch=2):
    monkeypatch.setenv("RUN_STATUS_DIR", str(tmp_path / "runs"))
    monkeypatch.setenv("SFT_STATUS_PATH", str(tmp_path / "sft_status.json"))
    monkeypatch.setenv("RUN_ID", "sfttest")
    monkeypatch.delenv("SFT_RESUME", raising=False)
    monkeypatch.delenv("SFT_DATASET_PATH", raising=False)
    monkeypatch.setattr(sft_train, "make_training_client", lambda cfg: client)
    # No filesystem pointer/registry side effects outside tmp.
    monkeypatch.setattr(sft_train.checkpoints, "save_pointer", lambda *a, **k: None)
    monkeypatch.setattr(sft_train.checkpoints, "register_checkpoint", lambda *a, **k: "ck-id")
    cfg = Config()
    cfg.sft_batch_size = batch
    cfg.sft_epochs = 1
    cfg.sft_pipeline_depth = depth
    cfg.sft_checkpoint_every = ckpt_every
    return cfg


def _tokens(datum):
    return list(datum.loss_fn_inputs["target_tokens"].data)


def test_pipeline_matches_sequential_batches_and_overlaps(tmp_path, monkeypatch):
    ds = _dataset(tmp_path, n=12)

    seq = FakeTrainingClient()
    sft_train.main(_setup(tmp_path, monkeypatch, seq, depth=1), dataset_path=ds)
    assert seq.max_inflight == 1  # depth=1 restores the sequential behavior

    pipe = FakeTrainingClient()
    sft_train.main(_setup(tmp_path, monkeypatch, pipe, depth=3), dataset_path=ds)
    assert pipe.max_inflight > 1          # latency actually hidden
    assert pipe.max_inflight <= 3         # and bounded by the knob

    # Identical batches, identical order: pipelining changed nothing about the math.
    assert len(seq.fb_batches) == len(pipe.fb_batches) == 6
    for a, b in zip(seq.fb_batches, pipe.fb_batches):
        assert [_tokens(d) for d in a] == [_tokens(d) for d in b]


def test_throughput_metrics_in_run_doc_and_cli(tmp_path, monkeypatch, capsys):
    ds = _dataset(tmp_path, n=8)
    sft_train.main(_setup(tmp_path, monkeypatch, FakeTrainingClient(), depth=2), dataset_path=ds)
    doc = rsm.load_run("sfttest", str(tmp_path / "runs"))
    assert doc["state"] == "done"
    assert doc["metrics"]["examples_per_hour"] > 0
    assert doc["metrics"]["tokens_per_hour"] > doc["metrics"]["examples_per_hour"]

    # The CLI surfaces throughput for RUNNING runs (batch-size-comparable units).
    from chess_trainer import status as cli
    running = dict(doc, state="running", eta_hours=1.0)
    line = cli.format_run(rsm.enrich(running, []))[0]
    assert "ex/h" in line and "tok/h" in line


def test_checkpoint_drains_pipeline_and_resume_lands_on_step(tmp_path, monkeypatch):
    ds = _dataset(tmp_path, n=10)  # batch=2 -> 5 steps; ckpt at 2 and 4

    crashing = FakeTrainingClient(crash_at_submit=3)  # dies submitting step 3
    with pytest.raises(RuntimeError, match="simulated crash"):
        sft_train.main(
            _setup(tmp_path, monkeypatch, crashing, depth=3, ckpt_every=2), dataset_path=ds
        )
    # The checkpoint at step 2 was taken with exactly 2 batches submitted:
    # the pipeline never ran past the boundary before saving.
    assert crashing.saves[0][1] == 2

    status = json.loads((tmp_path / "sft_status.json").read_text())
    assert status["step"] == 2 and not status["done"]

    # Durable resume: rebuild a client from the recorded state and confirm the
    # loop fast-forwards to step 2 -- it retrains steps 2,3,4 and nothing else.
    resumed = FakeTrainingClient()
    monkeypatch.setattr(
        sft_train, "make_service_client",
        lambda: type("SC", (), {
            "create_training_client_from_state": lambda self, path: resumed
        })(),
        raising=False,
    )
    import chess_trainer.tinker_io as tio
    monkeypatch.setattr(
        tio, "make_service_client",
        lambda: type("SC", (), {
            "create_training_client_from_state": lambda self, path: resumed
        })(),
    )
    sft_train.main(_setup(tmp_path, monkeypatch, resumed, depth=3, ckpt_every=2), dataset_path=ds)
    assert len(resumed.fb_batches) == 3  # steps 2, 3, 4 only

    # And the resumed run's batches equal the tail of an uninterrupted run.
    full = FakeTrainingClient()
    sft_train.main(_setup(tmp_path, monkeypatch, full, depth=3, ckpt_every=0), dataset_path=ds)
    tail = full.fb_batches[2:]
    for a, b in zip(tail, resumed.fb_batches):
        assert [_tokens(d) for d in a] == [_tokens(d) for d in b]

    status = json.loads((tmp_path / "sft_status.json").read_text())
    assert status["done"] and status["step"] == 5
