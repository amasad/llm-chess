"""Unit tests for the R1-Zero campaign's pure logic (no network)."""

import importlib

import pytest


@pytest.fixture(scope="module")
def r1z():
    # The campaign module setdefaults RL/CoT env vars at import time; snapshot
    # and restore the environment so other tests (e.g. river_io thinking-strip
    # behavior keyed on RIVER_KEEP_UNCLOSED_THINK) are not polluted.
    import os
    saved = dict(os.environ)
    os.environ.setdefault("CHESS_PROVIDER", "river")
    try:
        from chess_trainer import r1zero_campaign
        yield importlib.reload(r1zero_campaign)
    finally:
        os.environ.clear()
        os.environ.update(saved)


def _bench(g, s, gmfp=20.0, smfp=30.0):
    return {
        "greedy": {"completion_rate": g, "match_score": 0.1, "games": 50},
        "sampled": {"completion_rate": s, "match_score": 0.2, "games": 50},
        "greedy_mfp": gmfp,
        "sampled_mfp": smfp,
    }


def test_improved_requires_a_real_gain(r1z):
    base = _bench(0.0, 0.10)
    ok, why = r1z._improved(_bench(0.0, 0.16), base)
    assert ok, why
    ok, why = r1z._improved(_bench(0.04, 0.10), base)
    assert ok, why


def test_flat_is_a_stop(r1z):
    base = _bench(0.10, 0.30)
    ok, why = r1z._improved(_bench(0.10, 0.30), base)
    assert not ok and "flat" in why


def test_axis_trade_is_a_stop(r1z):
    # The vote-preserving lesson: buying one axis by selling the other stops.
    base = _bench(0.10, 0.40)
    ok, why = r1z._improved(_bench(0.20, 0.30), base)
    assert not ok and "traded" in why


def test_small_giveback_within_noise_is_fine(r1z):
    base = _bench(0.10, 0.40)
    ok, _ = r1z._improved(_bench(0.20, 0.38), base)
    assert ok


def test_row_formats_markdown(r1z):
    row = r1z._row("1", 4, _bench(0.1, 0.2), "improved")
    assert row.startswith("| 1 | 4 | 10% |") and row.endswith("improved |\n")


def test_token_meter_roundtrip(r1z):
    m = r1z.TokenMeter({})
    m.add(100, 50)
    m.add(10, 5, requests=3)
    d = m.as_dict()
    assert d == {"completion_tokens": 55, "prompt_tokens": 110, "requests": 4}
    m2 = r1z.TokenMeter(d)
    assert m2.completion == 55 and m2.prompt == 110 and m2.requests == 4


def test_arm_file_gate_single_owner(tmp_path, monkeypatch):
    """The module owns the arm-file gate: refuses when absent, consumes when present.

    The workflow command must NOT also consume the arm file (double-gating would
    make the campaign unlaunchable)."""
    import os
    from chess_trainer import r1zero_campaign as rc

    arm = tmp_path / ".arm-r1zero"
    monkeypatch.setattr(rc, "ARM_FILE", str(arm))
    assert rc._check_arm_file() is False  # absent -> disarmed
    arm.write_text("")
    assert rc._check_arm_file() is True   # present -> armed
    assert not arm.exists()               # consumed exactly once
    # and the .replit workflow command must not pre-consume the arm file
    dotreplit = open(os.path.join(os.path.dirname(__file__), "..", "..", ".replit")).read()
    for line in dotreplit.splitlines():
        if "r1zero_campaign" in line:
            assert ".arm-r1zero" not in line, "workflow command must not consume the arm file"


def test_adapt_window_grows_on_saturation_shrinks_on_starvation(r1z):
    assert r1z._adapt_window(24, 0.7) == 48
    assert r1z._adapt_window(48, 0.95) == 48   # capped near bench scale
    assert r1z._adapt_window(24, 0.35) == 24   # informative zone: hold
    assert r1z._adapt_window(24, 0.05) == 12
    assert r1z._adapt_window(8, 0.0) == 8      # floored
    assert r1z._adapt_window(24, float("nan")) == 24  # no diagnostics: hold


def test_best_train_ckpt_derives_the_training_twin(r1z):
    state = {
        "best_ckpt_id": "r1z_rl-aaa",
        "train_ckpt": "river://S2/weights/r1z-train-s7",
        "chunks": [
            {"chunk": 1, "ckpt_id": "r1z_rl-aaa",
             "ckpt": "river://S1/sampler_weights/r1z-chunk1"},
            {"chunk": 2, "ckpt_id": "r1z_rl-bbb",
             "ckpt": "river://S2/sampler_weights/r1z-chunk2"},
        ],
    }
    want = f"river://S1/weights/r1z-train-s{r1z.CHUNK_STEPS - 1}"
    assert r1z._best_train_ckpt(state) == want
    # Unresolvable best chunk falls back to the sidecar's last train ckpt.
    state["best_ckpt_id"] = "unknown"
    assert r1z._best_train_ckpt(state) == "river://S2/weights/r1z-train-s7"


def test_avg_bench_pools_the_confirmation_read(r1z):
    a = _bench(0.00, 0.20, gmfp=12.0, smfp=30.0)
    b = _bench(0.04, 0.30, gmfp=14.0, smfp=32.0)
    avg = r1z._avg_bench(a, b)
    assert avg["greedy"]["completion_rate"] == 0.02
    assert avg["sampled"]["completion_rate"] == 0.25
    assert avg["greedy"]["games"] == 100 and avg["sampled"]["games"] == 100
    assert avg["greedy_mfp"] == 13.0 and avg["sampled_mfp"] == 31.0
