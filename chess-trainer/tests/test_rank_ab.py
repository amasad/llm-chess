"""Rank A/B campaign (task #438): arm wiring and the verdict rule.

The expensive parts of this campaign (training three arms, benching them) are
remote and slow, so what is worth pinning down here is the logic that decides
what the campaign *means*, plus the one wiring detail a rank experiment cannot
get wrong: a rank change must never warm-start from a parent, because the
adapter shape differs.
"""

from __future__ import annotations

import importlib
import json
import os

import pytest


def _load(monkeypatch, tmp_path, **env):
    """Import rank_ab_run with a temp artifact dir and a clean environment."""
    for var in ("RANK_AB_RANKS", "RANK_AB_DATASET_KEY", "RANK_AB_ROWS",
                "RUN_ID", "SFT_BATCH_SIZE", "WIDE_BENCH_GAMES", "CKPT_PREFIX",
                "SFT_RESUME", "SFT_INIT_FROM", "RESUME_FROM_POINTER",
                "MODEL_NAME", "DATA_DIR"):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setenv("DATA_DIR", str(tmp_path))
    for k, v in env.items():
        monkeypatch.setenv(k, v)
    import chess_trainer.config as cfg
    importlib.reload(cfg)
    import chess_trainer.rank_ab_run as m
    return importlib.reload(m)


def _bench(match, completion=1.0, blunder=0.15, severe=0.05, moves=None):
    g = {"match_score": match, "completion_rate": completion,
         "blunder_rate": blunder, "severe_blunder_rate": severe}
    if moves is not None:
        g["scored_moves"] = moves
    return {"games": 50, "greedy": g}


def _arms(scores: dict[int, float], **kw):
    return {r: {"checkpoint_id": f"rk{r}_sft-test",
                "wide_bench": _bench(s - 0.1),
                "wide_bench_argmax": _bench(s, **kw)}
            for r, s in scores.items()}


CORPUS = {"key": "test_corpus", "rows": 2_000_000, "path": "x", "params": {}}


# --------------------------------------------------------------------------- #
# the wiring a rank experiment cannot get wrong
# --------------------------------------------------------------------------- #
def test_arm_env_can_never_warm_start(monkeypatch, tmp_path):
    """Every warm-start route must be stripped from the arm's environment.

    A rank change cannot be a continuation (the adapter shape differs). If a
    stray SFT_RESUME/SFT_INIT_FROM leaked in from the launching shell or a
    previous arm, sft_train would silently resume a rank-128 parent into a
    rank-32 arm's slot and the whole campaign would be meaningless.
    """
    m = _load(monkeypatch, tmp_path)
    # Simulate the worst case: the environment is full of warm-start routes.
    monkeypatch.setenv("SFT_RESUME", "1")
    monkeypatch.setenv("SFT_INIT_FROM", "commscale5_sft")
    monkeypatch.setenv("RESUME_FROM_POINTER", "commscale5_sft")
    monkeypatch.setenv("DATASET_PATH", "/somewhere/else.jsonl")

    captured: dict = {}

    def _fake_run(cmd, env=None, label=""):
        captured.update(env or {})
        # sft_train's contract: a done status file with ids.
        with open(env["SFT_STATUS_PATH"], "w") as f:
            json.dump({"done": True, "checkpoint_id": "rk32_sft-test",
                       "sampler_path": "tinker://sampler/x"}, f)
        return 0

    monkeypatch.setattr(m, "_run_watched", _fake_run)
    monkeypatch.setattr(m.checkpoints, "list_checkpoints", lambda **kw: [])
    monkeypatch.setattr(m.checkpoints, "merge_metrics", lambda *a, **kw: None)

    class _RS:
        def update(self, **kw):
            pass

    m._train_arm(32, 100, 0, 300, _RS())

    for var in ("SFT_RESUME", "SFT_INIT_FROM", "RESUME_FROM_POINTER",
                "DATASET_PATH"):
        assert var not in captured, f"{var} leaked into the arm environment"
    assert captured["LORA_RANK"] == "32"
    assert captured["CKPT_PREFIX"] == "rk32_"
    assert captured["SFT_DATASET_PATH"] == m.CORPUS_PATH


def test_arms_get_distinct_prefixes(monkeypatch, tmp_path):
    m = _load(monkeypatch, tmp_path, RANK_AB_RANKS="32,64,128")
    prefixes = [m._arm_prefix(r) for r in m.RANKS]
    assert len(set(prefixes)) == len(prefixes)
    assert m.CONTROL == 32


def test_refuses_a_single_arm(monkeypatch, tmp_path):
    with pytest.raises(SystemExit):
        _load(monkeypatch, tmp_path, RANK_AB_RANKS="128")


def test_partial_pull_is_fatal(monkeypatch, tmp_path):
    """A short pull must never silently shrink the corpus under the arms."""
    m = _load(monkeypatch, tmp_path, RANK_AB_SOURCE_ROWS="10",
              RANK_AB_ROWS="10")
    with open(m.SOURCE_PATH, "w") as f:
        f.write('{"prompt":"a","completion":"b"}\n' * 3)
    monkeypatch.setattr(m.dataset_registry, "get_entry", lambda k: {"rows": 10})
    monkeypatch.setattr(m.dataset_registry, "pull", lambda *a, **kw: True)
    with pytest.raises(SystemExit, match="partial pull"):
        m._ensure_corpus()


def test_row_budget_is_a_deterministic_prefix(monkeypatch, tmp_path):
    """Every arm must see the same first-N rows, and never the full slice."""
    m = _load(monkeypatch, tmp_path, RANK_AB_SOURCE_ROWS="10",
              RANK_AB_ROWS="4")
    with open(m.SOURCE_PATH, "w") as f:
        for i in range(10):
            f.write(json.dumps({"prompt": f"p{i}", "completion": "c"}) + "\n")
    corpus = m._ensure_corpus()

    assert m.CORPUS_PATH != m.SOURCE_PATH
    assert corpus["rows"] == 4 and corpus["source_rows"] == 10
    got = [json.loads(l)["prompt"] for l in open(m.CORPUS_PATH)]
    assert got == ["p0", "p1", "p2", "p3"]
    # Idempotent: a resumed campaign re-uses the identical prefix.
    m._ensure_corpus()
    assert [json.loads(l)["prompt"] for l in open(m.CORPUS_PATH)] == got


def test_budget_larger_than_the_slice_is_refused(monkeypatch, tmp_path):
    with pytest.raises(SystemExit, match="exceeds the registered slice"):
        _load(monkeypatch, tmp_path, RANK_AB_SOURCE_ROWS="10",
              RANK_AB_ROWS="99")


# --------------------------------------------------------------------------- #
# the verdict rule
# --------------------------------------------------------------------------- #
def test_flat_ranks_keep_the_pilots_premise(monkeypatch, tmp_path):
    """Ranks within noise *and* a plateaued control => base capacity survives.

    The plateau is load-bearing: without it the same numbers are inconclusive,
    which is what the companion test below pins down.
    """
    m = _load(monkeypatch, tmp_path, RANK_AB_RANKS="32,64,128")
    monkeypatch.setattr(m, "VERDICT_PATH", str(tmp_path / "V.md"))
    plateaued = {32: [0.10, 0.40, 0.38], 64: [0.11, 0.41, 0.39],
                 128: [0.10, 0.42, 0.38]}
    summary, decision = m._write_verdict(
        _arms({32: 0.70, 64: 0.71, 128: 0.70}), CORPUS, None, {}, plateaued)
    assert decision["winner"] is None
    assert decision["rank_matters"] is False
    text = (tmp_path / "V.md").read_text()
    assert "Rank is flat at matched data" in text
    assert "surviving explanation" in text
    assert "**No.**" in text  # rank does not become a standing knob
    assert "flat at matched data" in summary


def test_a_real_rank_gain_reprices_the_pilot(monkeypatch, tmp_path):
    m = _load(monkeypatch, tmp_path, RANK_AB_RANKS="32,64,128")
    monkeypatch.setattr(m, "VERDICT_PATH", str(tmp_path / "V.md"))
    summary, decision = m._write_verdict(
        _arms({32: 0.50, 64: 0.65, 128: 0.80}), CORPUS, None, {})
    assert decision["winner"] == 128
    assert decision["rank_matters"] is True
    text = (tmp_path / "V.md").read_text()
    assert "Rank moves strength" in text
    assert "re-prices the capacity pilot" in text
    assert "first-class knob" in text


def test_an_interior_peak_is_not_a_capacity_result(monkeypatch, tmp_path):
    """A win that does not order by rank is variance, not adapter capacity.

    More adapter cannot make a capacity-limited model *worse*, so a middle
    rank peaking while the top rank lands below the control must never be
    reported as "rank moves strength" -- that would re-price the capacity
    pilot off a single noisy draw. These are the campaign's real numbers.
    """
    m = _load(monkeypatch, tmp_path, RANK_AB_RANKS="32,64,128")
    monkeypatch.setattr(m, "VERDICT_PATH", str(tmp_path / "V.md"))
    summary, decision = m._write_verdict(
        _arms({32: 0.17, 64: 0.24, 128: 0.12}, moves=3000), CORPUS, None, {})
    assert decision["winner"] == 64            # it did clear the noise bar
    assert decision["non_monotone"] is True
    assert decision["ordering"] == "inverted"
    assert decision["rank_matters"] is False   # ... but that is not capacity
    text = (tmp_path / "V.md").read_text()
    assert "Non-monotone" in text
    assert "could not have" in text            # the more-adapter-cannot-hurt argument
    assert "**No -- not on this evidence.**" in text
    assert "NON-MONOTONE" in summary


def test_a_middle_peak_counts_even_when_the_top_rank_matches_the_control(
        monkeypatch, tmp_path):
    """Ordering, not just "is the top arm bad", decides whether rank explains it."""
    m = _load(monkeypatch, tmp_path, RANK_AB_RANKS="32,64,128")
    monkeypatch.setattr(m, "VERDICT_PATH", str(tmp_path / "V.md"))
    _, decision = m._write_verdict(
        _arms({32: 0.50, 64: 0.80, 128: 0.51}, moves=3000), CORPUS, None, {})
    assert decision["ordering"] == "interior-peak"
    assert decision["non_monotone"] is True
    assert decision["rank_matters"] is False


def test_a_ladder_that_reverses_the_bench_win_blocks_the_capacity_claim(
        monkeypatch, tmp_path):
    """Two ways of scoring the same policy must agree before we believe a gain.

    The bench scores move agreement; the ladder plays real games. A rank that
    wins one and loses the other has shown a property of the measurement, not
    of the adapter, and must not re-price the capacity pilot.
    """
    m = _load(monkeypatch, tmp_path, RANK_AB_RANKS="32,64,128")
    monkeypatch.setattr(m, "VERDICT_PATH", str(tmp_path / "V.md"))
    summary, decision = m._write_verdict(
        _arms({32: 0.50, 64: 0.62, 128: 0.80}, moves=3000), CORPUS, None,
        {32: 918, 64: 860, 128: 700})        # bench says 128, ladder says 32
    assert decision["winner"] == 128
    assert decision["ordering"] == "monotone"   # not caught by the rank axis
    assert decision["ladder_contradicts"] is True
    assert decision["rank_matters"] is False
    text = (tmp_path / "V.md").read_text()
    assert "Not corroborated" in text
    assert "**Not yet.**" in text
    assert "NOT CORROBORATED" in summary


def test_a_corroborating_ladder_leaves_a_real_gain_standing(
        monkeypatch, tmp_path):
    """The cross-check must not veto a win that both measurements agree on."""
    m = _load(monkeypatch, tmp_path, RANK_AB_RANKS="32,64,128")
    monkeypatch.setattr(m, "VERDICT_PATH", str(tmp_path / "V.md"))
    _, decision = m._write_verdict(
        _arms({32: 0.50, 64: 0.62, 128: 0.80}, moves=3000), CORPUS, None,
        {32: 900, 64: 1000, 128: 1200})
    assert decision["ladder_verdict"] == "corroborates"
    assert decision["rank_matters"] is True
    text = (tmp_path / "V.md").read_text()
    assert "Rank moves strength" in text


def test_a_two_arm_sweep_can_still_report_a_gain(monkeypatch, tmp_path):
    """Ordering needs three points; with two arms the winner *is* the top rank.

    The monotonicity gate must not silently null out a legitimate two-arm
    result just because it cannot inspect a curve.
    """
    m = _load(monkeypatch, tmp_path, RANK_AB_RANKS="32,128")
    monkeypatch.setattr(m, "VERDICT_PATH", str(tmp_path / "V.md"))
    _, decision = m._write_verdict(
        _arms({32: 0.50, 128: 0.80}, moves=3000), CORPUS, None, {})
    assert decision["ordering"] == "insufficient"
    assert decision["non_monotone"] is False
    assert decision["rank_matters"] is True


def test_the_ladder_table_keeps_the_confidence_interval(monkeypatch, tmp_path):
    """With arms this close the interval is the answer, not the point estimate."""
    m = _load(monkeypatch, tmp_path, RANK_AB_RANKS="32,64,128")
    monkeypatch.setattr(m, "VERDICT_PATH", str(tmp_path / "V.md"))
    m._write_verdict(
        _arms({32: 0.70, 64: 0.71, 128: 0.72}), CORPUS, None,
        {32: {"elo": 918, "display": "918 (95% CI 853-980)"},
         128: {"elo": 936, "display": "936 (95% CI 873-996)"}})
    text = (tmp_path / "V.md").read_text()
    assert "95% CI 853-980" in text
    assert "+18" in text            # delta against the control
    assert "Overlapping confidence intervals" in text


def test_a_lopsided_wall_clock_table_is_flagged_not_billed_as_rank(
        monkeypatch, tmp_path):
    """Restart dead time must not be published as a per-rank throughput result."""
    m = _load(monkeypatch, tmp_path, RANK_AB_RANKS="32,64,128")
    monkeypatch.setattr(m, "VERDICT_PATH", str(tmp_path / "V.md"))
    arms = _arms({32: 0.70, 64: 0.71, 128: 0.72})
    arms[32]["train_seconds_total"] = 10_800.0   # 3.0 h -- straddled a restart
    arms[64]["train_seconds_total"] = 2_880.0    # 0.8 h
    arms[128]["train_seconds_total"] = 2_880.0
    m._write_verdict(arms, CORPUS, None, {})
    text = (tmp_path / "V.md").read_text()
    assert "not a clean per-rank throughput measurement" in text


def test_a_control_never_shown_to_plateau_makes_a_flat_result_inconclusive(
        monkeypatch, tmp_path):
    """The null only means something if the smallest adapter actually saturated.

    A rank-32 control that was still improving when its rows ran out cannot
    demonstrate that rank 128 had no headroom either -- reporting that as
    "rank is flat" would hand the capacity pilot a premise the data does not
    support.
    """
    m = _load(monkeypatch, tmp_path, RANK_AB_RANKS="32,64,128")
    monkeypatch.setattr(m, "VERDICT_PATH", str(tmp_path / "V.md"))
    arms = _arms({32: 0.70, 64: 0.70, 128: 0.71})

    climbing = {32: [0.40, 0.55, 0.70], 64: [0.42, 0.56, 0.70],
                128: [0.41, 0.57, 0.71]}
    summary, decision = m._write_verdict(arms, CORPUS, None, {}, climbing)
    assert decision["rank_matters"] is False
    assert decision["underpowered"] is True
    text = (tmp_path / "V.md").read_text()
    assert "Inconclusive" in text
    assert "does **not** settle the capacity pilot's premise" in text
    assert "INCONCLUSIVE" in summary

    # Same scores, but the control plateaued -> the null is now meaningful.
    plateaued = {32: [0.40, 0.71, 0.70], 64: [0.42, 0.70, 0.70],
                 128: [0.41, 0.72, 0.71]}
    summary, decision = m._write_verdict(arms, CORPUS, None, {}, plateaued)
    assert decision["underpowered"] is False
    text = (tmp_path / "V.md").read_text()
    assert "Rank is flat at matched data" in text
    assert "surviving explanation" in text


def test_trends_are_bucketed_per_arm(monkeypatch, tmp_path):
    """Arms share one campaign run doc; bench points split by step window."""
    m = _load(monkeypatch, tmp_path, RANK_AB_RANKS="32,64,128")
    rows = [{"step": 100, "sampled": {"completion_rate": 0.1}},   # arm 0
            {"step": 900, "sampled": {"completion_rate": 0.2}},   # arm 0
            {"step": 1500, "sampled": {"completion_rate": 0.3}},  # arm 1
            {"step": 2500, "sampled": {"completion_rate": 0.4}},  # arm 2
            {"step": 9999, "sampled": {"completion_rate": 0.5}},  # clamps to last
            {"step": 3000}]                                       # no signal, skipped
    monkeypatch.setattr(m, "_arm_trends", m._arm_trends)
    import chess_trainer.run_status as rsmod
    monkeypatch.setattr(rsmod, "load_bench", lambda run, dir=None: rows)
    trends, metric = m._arm_trends(1000)
    assert trends == {32: [0.1, 0.2], 64: [0.3], 128: [0.4, 0.5]}
    assert metric == "sampled completion"


def test_a_gain_that_costs_completion_is_not_a_winner(monkeypatch, tmp_path):
    """Secondary guard: a better match score that stops finishing games loses.

    This is the failure mode the shared fallback rule exists for -- the arm
    must beat control on the primary axis *and* pass its guards, otherwise the
    verdict is "keep the control", never "next best on the ranking".
    """
    m = _load(monkeypatch, tmp_path, RANK_AB_RANKS="32,128")
    monkeypatch.setattr(m, "VERDICT_PATH", str(tmp_path / "V.md"))
    arms = _arms({32: 0.60, 128: 0.80})
    arms[128]["wide_bench_argmax"]["greedy"]["completion_rate"] = 0.40
    _, decision = m._write_verdict(arms, CORPUS, None, {})
    assert decision["winner"] is None
    assert any("guard" in n for n in decision["notes"])


def test_match_score_is_judged_per_move_not_per_game(monkeypatch, tmp_path):
    """The threshold must scale with scored moves, or nothing can ever win.

    Match score is an average over ~2k scored moves, not over 50 games. Judged
    against a per-game threshold (~0.20) a real rank effect of a few points
    would be dismissed as noise and the campaign would always report "flat" --
    a null result manufactured by the wrong denominator.
    """
    m = _load(monkeypatch, tmp_path, RANK_AB_RANKS="32,128")
    monkeypatch.setattr(m, "VERDICT_PATH", str(tmp_path / "V.md"))
    # +0.05 match score: far below the per-game threshold, far above per-move.
    arms = {32: {"checkpoint_id": "a", "wide_bench": _bench(0.60),
                 "wide_bench_argmax": _bench(0.60, moves=2000)},
            128: {"checkpoint_id": "b", "wide_bench": _bench(0.65),
                  "wide_bench_argmax": _bench(0.65, moves=2000)}}
    _, decision = m._write_verdict(arms, CORPUS, None, {})
    assert decision["winner"] == 128
    assert decision["noise_threshold"] < 0.04  # per-move difference SE

    # Same numbers with no move count recorded: falls back to per-game, and a
    # +0.05 gain is then correctly *not* claimed.
    arms[32]["wide_bench_argmax"] = _bench(0.60)
    arms[128]["wide_bench_argmax"] = _bench(0.65)
    _, decision = m._write_verdict(arms, CORPUS, None, {})
    assert decision["winner"] is None
    assert decision["noise_threshold"] > 0.10


def test_unmeasured_arm_cannot_win(monkeypatch, tmp_path):
    m = _load(monkeypatch, tmp_path, RANK_AB_RANKS="32,128")
    monkeypatch.setattr(m, "VERDICT_PATH", str(tmp_path / "V.md"))
    arms = _arms({32: 0.60, 128: 0.80})
    arms[128]["wide_bench_argmax"] = None  # bench never landed
    _, decision = m._write_verdict(arms, CORPUS, None, {})
    assert decision["winner"] is None


def test_verdict_reports_every_arm_and_the_ladder(monkeypatch, tmp_path):
    m = _load(monkeypatch, tmp_path, RANK_AB_RANKS="32,64,128")
    monkeypatch.setattr(m, "VERDICT_PATH", str(tmp_path / "V.md"))
    m._write_verdict(_arms({32: 0.70, 64: 0.71, 128: 0.72}), CORPUS, None,
                     {32: 1450, 128: 1512})
    text = (tmp_path / "V.md").read_text()
    for r in (32, 64, 128):
        assert f"rank {r}" in text
    assert "1450" in text and "1512" in text
    # The lineage leader is context, never an arm.
    assert "not comparable to these" in text


def test_verdict_embeds_the_probe_table(monkeypatch, tmp_path):
    m = _load(monkeypatch, tmp_path, RANK_AB_RANKS="32,128")
    monkeypatch.setattr(m, "VERDICT_PATH", str(tmp_path / "V.md"))
    probe = {
        "model_name": "Qwen/Qwen3-8B", "forecast_rows": 2_000_000,
        "catalog": {"Qwen/Qwen3-8B": {"max_lora_rank": 128},
                    "thinkingmachines/Inkling-Small": {"max_lora_rank": 64}},
        "throughput": {"32": {"seconds_per_step": 3.0, "examples_per_hour": 1000,
                              "tokens_per_hour": 100000, "tokens_per_row": 100.0}},
        "forecast": {"per_rank": {"32": {"train_hours": 2.0, "usd": 88.0}},
                     "price_usd_per_mtok": 0.44, "price_source": "list"},
    }
    m._write_verdict(_arms({32: 0.70, 128: 0.70}), CORPUS, probe, {})
    text = (tmp_path / "V.md").read_text()
    assert "max LoRA rank" in text
    assert "Inkling-Small" in text
    assert "$0.44 per 1M training tokens" in text


# --------------------------------------------------------------------------- #
# the probe's capability reader
# --------------------------------------------------------------------------- #
def test_max_rank_is_read_from_the_rejection(monkeypatch):
    from chess_trainer import rank_probe

    class _SC:
        def create_lora_training_client(self, base_model, rank):
            raise RuntimeError(
                "Error code: 400 - {'detail': 'lora_config.rank "
                f"{rank} exceeds max LoRA rank 64 for model {base_model}'}}")

    assert rank_probe.max_rank_for(_SC(), "some/model") == 64


def test_unrecognised_rejection_is_not_guessed(monkeypatch):
    from chess_trainer import rank_probe

    class _SC:
        def create_lora_training_client(self, base_model, rank):
            raise RuntimeError("service unavailable")

    assert rank_probe.max_rank_for(_SC(), "some/model") is None


def test_probe_doc_states_the_ceiling_finding_standalone(tmp_path):
    """The capability check must be readable before the campaign it funds ends.

    The bigger-base pilot needs the rank-ceiling finding to price its own arms;
    it should not have to wait a day for the campaign verdict to quote it.
    """
    from chess_trainer import rank_probe
    report = {
        "generated": "2026-08-04T00:00:00Z",
        "model_name": "Qwen/Qwen3-8B",
        "max_lora_rank": 128,
        "forecast_rows": 250000,
        "catalog": {"Qwen/Qwen3-8B": {"max_lora_rank": 128},
                    "thinkingmachines/Inkling-Small": {"max_lora_rank": 64}},
        "throughput": {"32": {"seconds_per_step": 3.4,
                              "examples_per_hour": 136759,
                              "tokens_per_hour": 18145141}},
        "forecast": {"per_rank": {"32": {"train_hours": 1.8, "usd": 15}},
                     "price_usd_per_mtok": 0.44, "price_source": "list"},
    }
    out = tmp_path / "probe.md"
    rank_probe.write_markdown(report, str(out))
    text = out.read_text()
    assert "caps LoRA rank at 128" in text
    assert "falls as the base model grows" in text
    assert "Inkling-Small" in text
    assert "same money" in text          # rank is free in dollars


def test_a_wedged_trainer_is_killed_and_resumed(monkeypatch, tmp_path):
    """A child that stops reporting progress is restarted, not waited on.

    Provider training futures can block forever with the process alive and no
    timeout of their own to fire, so a ~24h campaign that only retries on a
    non-zero exit would sit wedged until a human noticed.
    """
    import subprocess as sp
    m = _load(monkeypatch, tmp_path, RANK_AB_STALL_SECS="0",
              RANK_AB_MAX_STALL_RESTARTS="1")
    monkeypatch.setattr(m, "STALL_SECS", 0)
    monkeypatch.setattr(m, "MAX_STALL_RESTARTS", 1)
    monkeypatch.setattr(m, "_doc_mtime", lambda: 123.0)  # never advances

    class _Wedged:
        killed = False

        def wait(self, timeout=None):
            if timeout == 30:                    # the progress-poll wait
                raise sp.TimeoutExpired("x", 30)
            return 0                             # the post-terminate reap

        def terminate(self):
            type(self).killed = True

    class _Healthy:
        def wait(self, timeout=None):
            return 0

    spawned = []

    def _popen(cmd, env=None):
        spawned.append(cmd)
        return _Wedged() if len(spawned) == 1 else _Healthy()

    monkeypatch.setattr(m.subprocess, "Popen", _popen)
    rc = m._run_watched(["python", "-m", "trainer"], {}, "arm rank-32 trainer")

    assert rc == 0
    assert len(spawned) == 2, "wedged child should have been respawned once"
    assert _Wedged.killed, "wedged child should have been terminated"
    doc = json.loads(open(m.CAMPAIGN_PATH).read())
    assert doc["stall_restarts"] == 1, "stalls must be recorded, not silent"


def test_progress_resets_the_stall_clock(monkeypatch, tmp_path):
    """A slow-but-advancing child is never killed."""
    import subprocess as sp
    m = _load(monkeypatch, tmp_path)
    monkeypatch.setattr(m, "STALL_SECS", 0)      # would kill instantly...
    ticks = iter([1.0, 2.0, 3.0, 4.0])           # ...but the doc keeps moving
    monkeypatch.setattr(m, "_doc_mtime", lambda: next(ticks, 4.0))

    calls = {"n": 0}

    class _Slow:
        def wait(self, timeout=None):
            calls["n"] += 1
            if calls["n"] < 3:
                raise sp.TimeoutExpired("x", 30)
            return 0

        def terminate(self):                      # pragma: no cover
            raise AssertionError("a progressing child must not be killed")

    monkeypatch.setattr(m.subprocess, "Popen", lambda cmd, env=None: _Slow())
    assert m._run_watched(["python"], {}, "arm") == 0


def test_a_pinned_metric_falls_back_to_one_that_moves(monkeypatch, tmp_path):
    """A metric that never varies cannot show a plateau -- so don't use it.

    In-run points are 8 greedy + 4 sampled games, so sampled completion is
    quantised to fifths and in practice sits on one value for a whole campaign
    while the model is plainly still learning. Game length has real resolution
    at that sample size, so the trend picker must prefer it when completion is
    pinned -- otherwise the power guard reads "flat" off a metric that could
    not have moved, and the verdict inherits that mistake.
    """
    m = _load(monkeypatch, tmp_path, RANK_AB_RANKS="32,64,128")
    rows = [{"step": s,
             "sampled": {"completion_rate": 0.25},          # pinned
             "greedy": {"avg_game_plies": p, "match_score": 0.0}}
            for s, p in [(100, 0.5), (500, 8.0), (900, 10.5)]]
    import chess_trainer.run_status as rsmod
    monkeypatch.setattr(rsmod, "load_bench", lambda run, dir=None: rows)

    trends, metric = m._arm_trends(1000)
    assert metric == "greedy game length (plies)"
    assert trends[32] == [0.5, 8.0, 10.5]
    assert m._plateaued(trends[32]) is False   # still climbing, not plateaued


def test_a_flat_series_is_not_a_plateau(monkeypatch, tmp_path):
    """No movement means no information -- it must not license 'saturated'."""
    m = _load(monkeypatch, tmp_path, RANK_AB_RANKS="32,64,128")
    assert m._plateaued([0.25, 0.25, 0.25, 0.25]) is False
    assert m._plateaued([0.5, 8.0, 10.5]) is False        # high-water at end
    assert m._plateaued([0.5, 12.0, 10.5]) is True        # came off its peak
