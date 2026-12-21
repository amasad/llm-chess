"""The rawlit campaign: supply gate, stage split, arm identity, decision rule.

The additive raw-pretraining A/B (task #522) hinges on things that fail
silently: a stage split that leaks held-out rows into training, a treat arm
that quietly resumes instead of initializing from the stage, a decision that
reads the wrong bench field. These tests pin the pure parts of
``rawlit_run`` against the pre-registration (RAWLIT_PREREG.md).
"""

import json
import math

import pytest

from chess_trainer import rawlit_run as r


# --------------------------------------------------------------------------- #
# Pre-registered constants
# --------------------------------------------------------------------------- #
def test_constants_match_the_prereg():
    assert r.GO_MIN_TOKENS == 50_000_000
    assert r.FALLBACK_BAND == pytest.approx(0.03)
    assert r.GAMES == 50 and r.ESCALATE_GAMES == 150
    assert r.HELDOUT_ROWS == 2000 and r.PPL_SAMPLE == 512
    assert r._noise_threshold(50) == pytest.approx(0.20)
    assert r._noise_threshold(150) == pytest.approx(0.11547, abs=1e-4)
    assert r.STAGE_SEED == 522
    # the pool is the two curated raw slices, nothing else
    assert r.RAW_POOL == ("rawtext_chunks_v4", "rawtext_chunks_v5")


def test_supply_gate_arithmetic():
    assert r.pool_go(50_000_000)
    assert r.pool_go(67_750_546)          # the measured v4+v5 pool
    assert not r.pool_go(49_999_999)


def test_meta_tokens_reads_the_real_meta_shapes():
    # v5 shape: params.total_tokens
    assert r._meta_tokens({"rows": 3, "params": {"total_tokens": 701166}}) \
        == 701166
    # hypothetical top-level
    assert r._meta_tokens({"tokens": 42}) == 42
    # per-row fallback
    rows = [{"tokens": 10}, {"tokens": 5}]
    assert r._meta_tokens({}, rows) == 15
    # unmeasured -> None (the gate must then hard-fail, never estimate)
    assert r._meta_tokens({"params": {}}, [{"completion": "x"}]) is None


# --------------------------------------------------------------------------- #
# Stage split: deterministic, disjoint, dedup'd
# --------------------------------------------------------------------------- #
def _rows(n, dup_every=0):
    rows = [{"prompt": "Chess text:\n", "completion": f"chunk {i}"}
            for i in range(n)]
    if dup_every:
        for i in range(0, n, dup_every):
            rows.append(dict(rows[i]))
    return rows


def test_stage_split_is_deterministic_and_disjoint():
    rows = _rows(3000, dup_every=100)     # 3000 unique + 30 dups
    s1, h1, d1 = r.split_stage_rows(rows, heldout=2000, seed=522)
    s2, h2, d2 = r.split_stage_rows(rows, heldout=2000, seed=522)
    assert (s1, h1, d1) == (s2, h2, d2), "split must be reproducible"
    assert d1 == 30
    assert len(h1) == 2000 and len(s1) == 1000
    held = {row["completion"] for row in h1}
    assert not held & {row["completion"] for row in s1}, \
        "held-out rows must never appear in the stage corpus"


def test_stage_split_seed_changes_the_split():
    rows = _rows(2500)
    _, h_a, _ = r.split_stage_rows(rows, heldout=2000, seed=522)
    _, h_b, _ = r.split_stage_rows(rows, heldout=2000, seed=523)
    assert {x["completion"] for x in h_a} != {x["completion"] for x in h_b}


def test_stage_split_refuses_a_pool_smaller_than_the_holdout():
    with pytest.raises(SystemExit):
        r.split_stage_rows(_rows(1500), heldout=2000)


def test_line_digest_is_order_independent_but_multiset_sensitive():
    assert r._line_digest(["a", "b"]) == r._line_digest(["b", "a"])
    assert r._line_digest(["a", "b"]) != r._line_digest(["a", "a"])
    assert r._line_digest(["a"]) != r._line_digest(["a", "a"])


def test_sanitize_strips_nan_for_js_readers():
    out = r._sanitize({"a": float("nan"), "b": [1.0, float("inf")], "c": 2})
    assert out == {"a": None, "b": [1.0, None], "c": 2}
    json.dumps(out, allow_nan=False)      # must not raise


# --------------------------------------------------------------------------- #
# Arm identity: the treatment differs from control ONLY by the stage init
# --------------------------------------------------------------------------- #
def test_arm_jobs_share_the_corpus_and_disable_reshuffle():
    jobs = r._jobs_phase1(steps_sft=7813, steps_stage=967)
    control, rawstage = jobs
    treat = r._job_treat(7813)
    assert control.dataset_path == treat.dataset_path == r.CORPUS_OUT, \
        "control and treat must train the byte-identical corpus file"
    assert rawstage.dataset_path == r.STAGE_OUT
    for job in (control, rawstage, treat):
        env = dict(job.env)
        assert env.get("SFT_SHUFFLE") == "0", \
            "trainer reshuffle would erase the stage boundary"
        assert env.get("MODEL_NAME") == r.BASE_MODEL
        assert "SFT_RESUME" not in env
    assert "SFT_INIT_FROM" not in dict(control.env)
    assert "SFT_INIT_FROM" not in dict(rawstage.env)
    assert dict(treat.env)["SFT_INIT_FROM"] == "rawlit_rawstage_sft"
    # the prose-only stage stays out of the explain picker and mid-run benches
    assert dict(rawstage.env)["SFT_MODES"] == "terse"
    assert dict(rawstage.env)["SFT_BENCH_EVERY"] == "0"
    assert dict(control.env)["SFT_MODES"] == "terse,cot"
    assert dict(treat.env)["SFT_MODES"] == "terse,cot"
    assert len({control.prefix, rawstage.prefix, treat.prefix}) == 3
    assert control.steps == treat.steps == 7813


# --------------------------------------------------------------------------- #
# The pre-registered decision rule
# --------------------------------------------------------------------------- #
def _arm(completion, *, fallback=0.14, argmax_match=0.25, games=50):
    return {
        "checkpoint_id": "ck", "sampler_path": "tinker://s",
        "wide_bench": {
            "games": games,
            "sampled": {"completion_rate": completion, "match_score": 0.30,
                        "blunder_rate": 0.20, "severe_blunder_rate": 0.07},
            "greedy": {"completion_rate": 0.10, "match_score": 0.20},
        },
        "wide_bench_argmax": {
            "games": 50,
            "greedy": {"match_score": argmax_match, "completion_rate": 1.0,
                       "fallback_move_rate": fallback},
        },
    }


THR = r._noise_threshold(50)


def test_win_needs_completion_beyond_band_and_intact_legality():
    arms = {r.CONTROL: _arm(0.40), r.TREAT: _arm(0.65, fallback=0.12)}
    d = r.decide(arms, THR)
    assert d["verdict"] == "OPEN" and d["winner"] == r.TREAT
    assert d["gain_sampled_completion"] == pytest.approx(0.25)
    assert d["fallback_delta"] == pytest.approx(-0.02)


def test_gain_inside_the_band_is_no_win_and_asks_for_escalation():
    arms = {r.CONTROL: _arm(0.40), r.TREAT: _arm(0.50)}
    assert r.needs_escalation(arms, THR)
    d = r.decide(arms, THR)
    assert d["verdict"] == "CLOSED" and d["winner"] is None
    # outside the band: no escalation either way
    assert not r.needs_escalation(
        {r.CONTROL: _arm(0.40), r.TREAT: _arm(0.65)}, THR)
    assert not r.needs_escalation(
        {r.CONTROL: _arm(0.65), r.TREAT: _arm(0.40)}, THR)


def test_lost_move_level_legality_vetoes_a_completion_win():
    arms = {r.CONTROL: _arm(0.40, fallback=0.14),
            r.TREAT: _arm(0.75, fallback=0.19)}   # +5pp rescue rate
    ok, notes = r.guard_ok(arms, THR)
    assert not ok and any("fallback" in n for n in notes)
    d = r.decide(arms, THR)
    assert d["verdict"] == "CLOSED", "legality regression must veto the win"


def test_lost_argmax_match_beyond_band_vetoes_the_win():
    arms = {r.CONTROL: _arm(0.40, argmax_match=0.30),
            r.TREAT: _arm(0.75, argmax_match=0.05)}
    d = r.decide(arms, THR)
    assert d["verdict"] == "CLOSED"


def test_unmeasured_primary_axis_disqualifies():
    arms = {r.CONTROL: _arm(0.40), r.TREAT: _arm(0.75)}
    del arms[r.TREAT]["wide_bench_argmax"]["greedy"]["fallback_move_rate"]
    ok, notes = r.guard_ok(arms, THR)
    assert not ok
    assert r.decide(arms, THR)["verdict"] == "CLOSED"


def test_harm_is_recorded_not_hidden():
    arms = {r.CONTROL: _arm(0.65), r.TREAT: _arm(0.30)}
    d = r.decide(arms, THR)
    assert d["verdict"] == "CLOSED"
    assert any("HARM" in n for n in d["notes"])


def test_ladder_contradiction_demotes_the_bench_win():
    arms = {r.CONTROL: _arm(0.40), r.TREAT: _arm(0.70)}
    ratings = {r.CONTROL: 1100, r.TREAT: 1000}
    d = r.decide(arms, THR, ratings)
    assert d["verdict"] == "CLOSED"
    assert not d["corroboration"]["corroborated"]
    # and with agreeing ratings the win stands
    d2 = r.decide(arms, THR, {r.CONTROL: 1000, r.TREAT: 1100})
    assert d2["verdict"] == "OPEN"


def test_verdict_text_tables_pass_the_shared_guard():
    from chess_trainer import verdict_tables
    arms = {r.CONTROL: _arm(0.40), r.TREAT: _arm(0.65)}
    for a in arms.values():
        a["cot_interface"] = {"greedy_legal_rate": 0.9, "greedy_format_rate": 0.95,
                              "grounded_claim_rate": 0.7, "mean_regret_cp": 150.0}
    arms[r.TREAT]["cot_guard"], arms[r.TREAT]["cot_guard_ok"] = {}, True
    d = r.decide(arms, THR)
    char = {"heldout_ppl": {"base": {"ppl": 9.8, "mean_nll": 2.28},
                            "rawstage": {"ppl": 4.1, "mean_nll": 1.41}},
            "terse_probe": {"base": {"legal_rate": 0.01, "format_rate": 0.02},
                            "rawstage": {"legal_rate": 0.0, "format_rate": 0.01}}}
    stage_report = {"rows": 123679, "steps": 967, "digest": "d" * 64,
                    "supply": {"keys": {"rawtext_chunks_v4":
                                        {"rows": 124368, "tokens": 67049380},
                                        "rawtext_chunks_v5":
                                        {"rows": 1311, "tokens": 701166}},
                               "total_rows": 125679,
                               "total_tokens": 67750546}}
    digest = {"file_sha256": "f" * 64, "multiset": "m" * 64, "rows": 1000000}
    text = r._verdict_text(arms, d, char, stage_report, digest, {})
    verdict_tables.check(text, "RAWLIT_VERDICT.md")   # must not raise
    assert "PRIMARY 1" in text and "PRIMARY 2" in text
    assert "descriptive only" in text


def test_math_of_the_gain_is_completion_not_match():
    arms = {r.CONTROL: _arm(0.40), r.TREAT: _arm(0.55)}
    # match_score is identical across arms by construction; completion differs
    assert r._gain(arms) == pytest.approx(0.15)
    arms[r.TREAT]["wide_bench"]["sampled"]["match_score"] = 0.9
    assert r._gain(arms) == pytest.approx(0.15), \
        "the primary axis is sampled completion, not match"


# --------------------------------------------------------------------------- #
# characterization must use the sampler API (first campaign run died on this)
# --------------------------------------------------------------------------- #
def test_mean_nll_runs_on_pure_sampling_client(monkeypatch):
    """_mean_nll must work on an object exposing ONLY compute_logprobs."""
    import math

    from chess_trainer import tinker_io
    import chess_trainer.rawlit_run as rl

    monkeypatch.setattr(
        tinker_io, "encode", lambda tok, s: [7] * (3 if s == "P" else 4))

    class _Fut:
        def result(self):
            return [-0.5] * 7  # ids(3) + toks(4) per row below

    class _Sampler:  # sampler API only: no training-client methods
        def compute_logprobs(self, mi):
            return _Fut()

    rows = [{"prompt": "P", "completion": "CCCC"}] * 3
    out = rl._mean_nll(_Sampler(), tokenizer=None, rows=rows, batch=2)
    assert out["rows"] == 3 and out["tokens"] == 12
    assert out["mean_nll"] == 0.5
    assert out["ppl"] == round(math.exp(0.5), 2)


def test_characterize_stage_builds_sampling_clients_only():
    """Regression guard: no training clients in the characterization phase."""
    import inspect

    import chess_trainer.rawlit_run as rl

    src = inspect.getsource(rl._characterize_stage)
    assert "ResilientSamplingClient" in src
    assert "create_lora_training_client" not in src
    assert "create_training_client_from_state" not in src
    # the ppl pass must ride the hung-session watchdog
    assert "run_resilient" in inspect.getsource(rl._mean_nll)
