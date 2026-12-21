"""Task #385: a smaller (smoke) wide bench must not clobber a checkpoint's
bigger, more trustworthy ``metrics.wide_bench`` annotation."""

from chess_trainer import checkpoints, wide_bench


class _FakeReport:
    def __init__(self, tag):
        self.tag = tag

    def as_metrics(self):
        return {"tag": self.tag}


def _annotated_ckpt(games=50):
    ckpt_id = checkpoints.register_checkpoint("sft", "tinker://x/sampler_weights/1")
    wide_bench.annotate_wide_bench(
        ckpt_id, _FakeReport("big-greedy"), _FakeReport("big-sampled"), games, 0,
        extra={"verdict": "PASS"})
    return ckpt_id


def test_smaller_bench_diverts_to_smoke_key(monkeypatch):
    monkeypatch.delenv("WIDE_BENCH_ALLOW_SHRINK", raising=False)
    ckpt_id = _annotated_ckpt(games=50)
    wide_bench.annotate_wide_bench(
        ckpt_id, _FakeReport("tiny"), None, 2, 0)
    m = checkpoints.get_checkpoint(ckpt_id)["metrics"]
    assert m["wide_bench"]["games"] == 50
    assert m["wide_bench"]["verdict"] == "PASS"
    assert m["wide_bench"]["greedy"] == {"tag": "big-greedy"}
    assert m["wide_bench_smoke"]["games"] == 2
    assert m["wide_bench_smoke"]["greedy"] == {"tag": "tiny"}


def test_equal_or_bigger_bench_replaces(monkeypatch):
    monkeypatch.delenv("WIDE_BENCH_ALLOW_SHRINK", raising=False)
    ckpt_id = _annotated_ckpt(games=50)
    wide_bench.annotate_wide_bench(
        ckpt_id, _FakeReport("bigger"), None, 60, 0)
    m = checkpoints.get_checkpoint(ckpt_id)["metrics"]
    assert m["wide_bench"]["games"] == 60
    assert m["wide_bench"]["greedy"] == {"tag": "bigger"}
    assert "wide_bench_smoke" not in m


def test_env_override_allows_shrink(monkeypatch):
    monkeypatch.setenv("WIDE_BENCH_ALLOW_SHRINK", "1")
    ckpt_id = _annotated_ckpt(games=50)
    wide_bench.annotate_wide_bench(
        ckpt_id, _FakeReport("forced"), None, 2, 0)
    m = checkpoints.get_checkpoint(ckpt_id)["metrics"]
    assert m["wide_bench"]["games"] == 2
    assert m["wide_bench"]["greedy"] == {"tag": "forced"}
    assert "wide_bench_smoke" not in m


def test_guard_applies_per_key(monkeypatch):
    """A small rescue bench must not be blocked by a big plain annotation."""
    monkeypatch.delenv("WIDE_BENCH_ALLOW_SHRINK", raising=False)
    ckpt_id = _annotated_ckpt(games=50)
    wide_bench.annotate_wide_bench(
        ckpt_id, _FakeReport("rescue"), None, 10, 0, key="wide_bench_rescue")
    m = checkpoints.get_checkpoint(ckpt_id)["metrics"]
    assert m["wide_bench_rescue"]["games"] == 10
    assert m["wide_bench"]["games"] == 50
