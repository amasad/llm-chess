"""``SFT_SHUFFLE=0``: the corpus file's row order IS the training order.

The trainer reshuffles every epoch, which is right for a normal run and fatal
for an ordering experiment -- a commentary-first curriculum lives in the file
order and the shuffle erases it. These tests pin both directions: the knob
really disables the shuffle, and leaving it unset keeps the shuffled default
(so no existing run changes behaviour).

Rows are given monotonically growing prompts, so a datum's token count
identifies its row: the flattened per-batch token lengths ARE the training
order.
"""

from __future__ import annotations

import json

from chess_trainer import sft_train
from chess_trainer.config import Config


class FakeTokenizer:
    def encode(self, text, add_special_tokens=False):
        return [ord(c) % 251 for c in text]


class _Future:
    def __init__(self, value):
        self._value = value

    def result(self):
        return self._value


class _FBResult:
    def __init__(self, loss):
        self.metrics = {"loss:sum": loss}


class _SaveResult:
    def __init__(self, path):
        self.path = path


class FakeTrainingClient:
    def __init__(self):
        self.fb_batches: list[list] = []

    def get_tokenizer(self):
        return FakeTokenizer()

    def forward_backward(self, datums, loss_fn):
        self.fb_batches.append(list(datums))
        return _Future(_FBResult(loss=float(len(self.fb_batches))))

    def optim_step(self, adam):
        return _Future(object())

    def save_state(self, name, overwrite=False):
        return _Future(_SaveResult(f"tinker://run/weights/{name}"))

    def save_weights_for_sampler(self, name):
        return _Future(_SaveResult(f"tinker://sampler/{name}"))


def _dataset(tmp_path, n=24):
    """Row i is strictly longer than row i-1, so length == identity."""
    p = tmp_path / "ordered.jsonl"
    with open(p, "w") as f:
        for i in range(n):
            f.write(json.dumps({"prompt": "p" + "x" * i + " :",
                                "completion": " e2e4"}) + "\n")
    return str(p)


def _setup(tmp_path, monkeypatch, client, *, batch=2):
    monkeypatch.setenv("RUN_STATUS_DIR", str(tmp_path / "runs"))
    monkeypatch.setenv("SFT_STATUS_PATH", str(tmp_path / "sft_status.json"))
    monkeypatch.setenv("RUN_ID", "shuffletest")
    monkeypatch.delenv("SFT_RESUME", raising=False)
    monkeypatch.delenv("SFT_DATASET_PATH", raising=False)
    monkeypatch.delenv("SFT_MAX_STEPS", raising=False)
    monkeypatch.setattr(sft_train, "make_training_client", lambda cfg: client)
    monkeypatch.setattr(sft_train.checkpoints, "save_pointer", lambda *a, **k: None)
    monkeypatch.setattr(sft_train.checkpoints, "register_checkpoint",
                        lambda *a, **k: "ck-id")
    cfg = Config()
    cfg.sft_batch_size = batch
    cfg.sft_epochs = 1
    cfg.sft_pipeline_depth = 2
    cfg.sft_checkpoint_every = 0
    return cfg


def _order(client) -> list[int]:
    """Training order as row-identifying token lengths."""
    return [len(d.loss_fn_inputs["target_tokens"].data)
            for batch in client.fb_batches for d in batch]


def test_shuffle_off_trains_in_file_order(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("SFT_SHUFFLE", "0")
    client = FakeTrainingClient()
    sft_train.main(_setup(tmp_path, monkeypatch, client),
                   dataset_path=_dataset(tmp_path))
    order = _order(client)
    assert len(order) == 24
    assert order == sorted(order), "file order was not preserved"
    # And it says so, loudly enough to read back in a campaign log.
    assert "SFT_SHUFFLE=0" in capsys.readouterr().out


def test_default_still_shuffles_and_keeps_every_row(tmp_path, monkeypatch):
    ds = _dataset(tmp_path)
    ordered = FakeTrainingClient()
    monkeypatch.setenv("SFT_SHUFFLE", "0")
    sft_train.main(_setup(tmp_path, monkeypatch, ordered), dataset_path=ds)

    monkeypatch.delenv("SFT_SHUFFLE", raising=False)
    shuffled = FakeTrainingClient()
    sft_train.main(_setup(tmp_path, monkeypatch, shuffled), dataset_path=ds)

    assert _order(shuffled) != _order(ordered), "the default must keep shuffling"
    # Same rows either way -- the knob changes order, never content.
    assert sorted(_order(shuffled)) == sorted(_order(ordered))


def test_shuffle_off_warns_when_an_exposure_cap_makes_it_a_prefix(
        tmp_path, monkeypatch, capsys):
    client = FakeTrainingClient()
    cfg = _setup(tmp_path, monkeypatch, client)   # clears SFT_MAX_STEPS
    monkeypatch.setenv("SFT_SHUFFLE", "0")
    monkeypatch.setenv("SFT_MAX_STEPS", "3")
    sft_train.main(cfg, dataset_path=_dataset(tmp_path))
    out = capsys.readouterr().out
    assert "WARNING" in out and "PREFIX" in out
    order = _order(client)
    assert order == sorted(order) and len(order) == 6   # 3 steps x batch 2
