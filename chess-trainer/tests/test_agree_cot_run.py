"""Agreement-filtered CoT lane: the pure decision machinery (task #541).

The campaign spends hours generating, training and rating; the parts that
must not be wrong at minute N+1 are exercised here on synthetic data: the
PRE-REGISTERED pilot go/no-go checks, the derived economics rates, the
adopt-or-close decision rule, recorded-game position extraction, and the
global-FEN-dedupe chunk merge.
"""

import json
import os

import pytest

from chess_trainer import agree_cot_run as m

THR = m._noise_threshold(50)  # SE of the difference at 50 games (~0.20)


# --------------------------------------------------------------------------- #
# derived rates
# --------------------------------------------------------------------------- #
def _agg(**over):
    base = {
        "positions": 1000, "argmax_scored": 900, "argmax_is_sf_best": 500,
        "argmax_cp_loss_sum": 9000, "gate_pass": 600, "gate_fail": 300,
        "agreement_kept": 300, "agreement_miss": 300, "salvage_kept": 200,
        "grounded_ok": 900, "grounded_total": 1500,
        "salvage_grounded_ok": 100, "salvage_grounded_total": 400,
        "kept_completion_tokens": 33000, "samples_drawn": 4800,
    }
    base.update(over)
    return m._derive_rates(base)


def test_derived_rates_healthy():
    agg = _agg()
    assert agg["gate_pass_rate"] == pytest.approx(600 / 900)
    assert agg["keep_rate_given_gate"] == pytest.approx(0.5)
    assert agg["yield_rows_per_position"] == pytest.approx(0.3)
    assert agg["grounded_claim_rate"] == pytest.approx(0.6)
    assert agg["mean_tokens_per_kept_row"] == pytest.approx(110.0)
    assert agg["argmax_best_rate"] == pytest.approx(500 / 900)


def test_derived_rates_zero_denominators_yield_none_not_crash():
    agg = m._derive_rates({k: 0 for k in (
        "positions", "argmax_scored", "argmax_is_sf_best",
        "argmax_cp_loss_sum", "gate_pass", "gate_fail", "agreement_kept",
        "grounded_ok", "grounded_total", "kept_completion_tokens",
        "samples_drawn", "salvage_grounded_ok", "salvage_grounded_total")})
    for key in ("gate_pass_rate", "keep_rate_given_gate",
                "yield_rows_per_position", "grounded_claim_rate",
                "mean_tokens_per_kept_row"):
        assert agg[key] is None


# --------------------------------------------------------------------------- #
# pilot go/no-go (pre-registered)
# --------------------------------------------------------------------------- #
def test_pilot_passes_on_healthy_numbers():
    checks = m._pilot_checks(_agg())
    assert m._pilot_go(checks)
    assert all(c["ok"] for c in checks)


@pytest.mark.parametrize("over, failing", [
    ({"gate_pass": 200, "gate_fail": 700, "agreement_kept": 100,
      "agreement_miss": 100}, "gate_pass_rate"),
    ({"agreement_kept": 120, "agreement_miss": 480,
      "kept_completion_tokens": 13200}, "keep_rate_given_gate"),
    ({"agreement_kept": 90, "agreement_miss": 510, "positions": 1000,
      "kept_completion_tokens": 9900}, "yield_rows_per_position"),
    ({"grounded_ok": 600, "grounded_total": 1500}, "grounded_claim_rate"),
    ({"kept_completion_tokens": 45000}, "mean_tokens_per_kept_row"),
])
def test_each_pilot_threshold_can_veto(over, failing):
    checks = m._pilot_checks(_agg(**over))
    assert not m._pilot_go(checks)
    bad = {c["check"] for c in checks if not c["ok"]}
    assert failing in bad


def test_pilot_boundary_values_pass():
    # >= / <= semantics: exactly-at-threshold must be a PASS, not a knife-edge
    # fail (thresholds are pre-registered promises, not strict bounds).
    agg = _agg(argmax_scored=1000, gate_pass=350, gate_fail=650,
               agreement_kept=100, agreement_miss=250, positions=1000,
               grounded_ok=500, grounded_total=1000,
               kept_completion_tokens=13000)
    # gate 0.35, keep|gate 100/350≈0.2857, yield 0.10, grounded 0.5, tokens 130
    checks = {c["check"]: c for c in m._pilot_checks(agg)}
    assert checks["gate_pass_rate"]["ok"]
    assert checks["yield_rows_per_position"]["ok"]
    assert checks["grounded_claim_rate"]["ok"]
    assert checks["mean_tokens_per_kept_row"]["ok"]


def test_pilot_missing_rates_fail_closed():
    checks = m._pilot_checks({"positions": 0})
    assert not m._pilot_go(checks)
    assert all(not c["ok"] for c in checks)


# --------------------------------------------------------------------------- #
# decision rule
# --------------------------------------------------------------------------- #
def _arm(sampled, argmax, grounded=0.60, guard_ok=True):
    return {
        "checkpoint_id": "ckpt", "sampler_path": "tinker://s",
        "wide_bench": {"sampled": {"match_score": sampled}},
        "wide_bench_argmax": {"greedy": {"match_score": argmax}},
        "explain_quality": {"grounded_claim_rate": grounded},
        "cot_guard": {"ok": guard_ok}, "cot_guard_ok": guard_ok,
    }


FLOOR = 0.30


def test_parity_adopts_renewability_breaks_the_tie():
    arms = {"agree": _arm(0.60, 0.30), "comm": _arm(0.62, 0.31)}
    decision, notes, guards = m._decide(
        arms, THR, {"agree": 1500, "comm": 1510}, FLOOR)
    assert decision == "adopt_agree"
    assert all(guards.values())


def test_cot_guard_failure_closes():
    arms = {"agree": _arm(0.70, 0.40, guard_ok=False), "comm": _arm(0.60, 0.30)}
    decision, _, guards = m._decide(
        arms, THR, {"agree": 1600, "comm": 1500}, FLOOR)
    assert decision == "close"
    assert not guards["cot_guard"]


def test_sampled_match_below_band_closes():
    arms = {"agree": _arm(0.60 - THR - 0.05, 0.30), "comm": _arm(0.60, 0.30)}
    decision, _, guards = m._decide(
        arms, THR, {"agree": 1500, "comm": 1500}, FLOOR)
    assert decision == "close"
    assert not guards["sampled_match"]


def test_argmax_match_below_band_closes():
    arms = {"agree": _arm(0.60, 0.30 - THR - 0.05), "comm": _arm(0.60, 0.30)}
    decision, _, guards = m._decide(
        arms, THR, {"agree": 1500, "comm": 1500}, FLOOR)
    assert decision == "close"
    assert not guards["argmax_match"]


def test_explain_grounded_floor_is_max_of_routing_floor_and_control():
    # control 0.70 => floor is 0.65 even though routing min is 0.30
    arms = {"agree": _arm(0.60, 0.30, grounded=0.60),
            "comm": _arm(0.60, 0.30, grounded=0.70)}
    decision, _, guards = m._decide(
        arms, THR, {"agree": 1500, "comm": 1500}, FLOOR)
    assert decision == "close"
    assert not guards["explain_grounded"]
    # ... and the routing floor still binds when control is weak
    arms = {"agree": _arm(0.60, 0.30, grounded=0.29),
            "comm": _arm(0.60, 0.30, grounded=0.20)}
    decision, _, guards = m._decide(
        arms, THR, {"agree": 1500, "comm": 1500}, FLOOR)
    assert decision == "close"
    assert not guards["explain_grounded"]


def test_missing_elo_fails_closed():
    arms = {"agree": _arm(0.60, 0.30), "comm": _arm(0.60, 0.30)}
    decision, notes, guards = m._decide(
        arms, THR, {"agree": None, "comm": 1500}, FLOOR)
    assert decision == "close"
    assert not guards["elo_ladder"]


def test_elo_tie_band_tolerates_small_deficit_only():
    arms = {"agree": _arm(0.60, 0.30), "comm": _arm(0.60, 0.30)}
    band = m.ELO_TIE_BAND
    ok, _, g1 = m._decide(arms, THR, {"agree": 1500 - band + 1, "comm": 1500},
                          FLOOR)
    bad, _, g2 = m._decide(arms, THR, {"agree": 1500 - band - 1, "comm": 1500},
                           FLOOR)
    assert ok == "adopt_agree" and g1["elo_ladder"]
    assert bad == "close" and not g2["elo_ladder"]


def test_registry_shaped_rating_blocks_are_read_not_failed_closed():
    # registry_elo returns the FULL rating block (dict with elo + CI), not a
    # bare number. The live campaign once mis-read this shape as "unrated"
    # and closed an adoptable lane -- the exact ratings from that run:
    arms = {"agree": _arm(0.470, 0.690), "comm": _arm(0.460, 0.730)}
    ratings = {
        "agree": {"display": "1436 (95% CI 1370-1500)", "elo": 1436,
                  "ci_low": 1370, "ci_high": 1500},
        "comm": {"display": "1386 (95% CI 1317-1452)", "elo": 1386,
                 "ci_low": 1317, "ci_high": 1452},
    }
    decision, notes, guards = m._decide(arms, THR, ratings, FLOOR)
    assert guards["elo_ladder"]
    assert decision == "adopt_agree"
    ladder_note = next(n for n in notes if n.startswith("ladder:"))
    assert "1436 (95% CI 1370-1500)" in ladder_note and "OK" in ladder_note


def test_rating_blocks_below_the_tie_band_still_close():
    arms = {"agree": _arm(0.60, 0.30), "comm": _arm(0.60, 0.30)}
    band = m.ELO_TIE_BAND
    ratings = {"agree": {"elo": 1500 - band - 1}, "comm": {"elo": 1500}}
    decision, _, guards = m._decide(arms, THR, ratings, FLOOR)
    assert decision == "close"
    assert not guards["elo_ladder"]


def test_missing_bench_metrics_fail_closed_without_crashing():
    arms = {"agree": {"checkpoint_id": "c", "cot_guard_ok": True},
            "comm": _arm(0.60, 0.30)}
    decision, _, guards = m._decide(
        arms, THR, {"agree": 1500, "comm": 1500}, FLOOR)
    assert decision == "close"
    assert not guards["sampled_match"] and not guards["argmax_match"]


def test_win_beyond_noise_still_adopts_and_notes_corroboration():
    arms = {"agree": _arm(0.85, 0.45), "comm": _arm(0.55, 0.30)}
    decision, notes, guards = m._decide(
        arms, THR, {"agree": 1600, "comm": 1500}, FLOOR)
    assert decision == "adopt_agree"
    assert any("WIN claim" in n for n in notes)


def test_classic_arm_is_reference_only():
    assert "classic" in m.REFERENCE_ARMS
    arms3 = m._arms(True)
    assert [a for a, _, _ in arms3] == ["agree", "comm", "classic"]
    arms2 = m._arms(False)
    assert [a for a, _, _ in arms2] == ["agree", "comm"]
    assert m.CONTROL_ARM == "comm"
    # distinct checkpoint prefixes per arm (registry scans key on them)
    assert len({p for _, p, _ in arms3}) == 3


# --------------------------------------------------------------------------- #
# recorded-game position extraction
# --------------------------------------------------------------------------- #
def test_recorded_positions_only_on_our_plies():
    rows = [{"moves": ["e2e4", "e7e5", "g1f3"], "our_color": "white"}]
    pos, stats = m._extract_recorded_positions(rows, per_game=8, seed=1,
                                               source="t")
    assert stats["games_used"] == 1 and stats["bad_rows"] == 0
    got = {(p["ply"], tuple(p["ucis"])) for p in pos}
    assert got == {(0, ()), (2, ("e2e4", "e7e5"))}
    import chess
    for p in pos:
        b = chess.Board()
        for u in p["ucis"]:
            b.push(chess.Move.from_uci(u))
        assert b.fen() == p["fen"]
        assert (b.turn == chess.WHITE)  # our side (white) to move


def test_recorded_positions_black_side():
    rows = [{"moves": ["e2e4", "e7e5", "g1f3"], "our_color": "black"}]
    pos, _ = m._extract_recorded_positions(rows, per_game=8, seed=1,
                                           source="t")
    assert {(p["ply"], tuple(p["ucis"])) for p in pos} == {(1, ("e2e4",))}


def test_recorded_positions_per_game_cap_and_malformed_rows():
    long_game = {"moves": ["e2e4", "e7e5", "g1f3", "b8c6", "f1b5", "a7a6",
                           "b5a4", "g8f6", "e1g1", "f8e7"],
                 "our_color": "white"}
    rows = [long_game,
            {"moves": "notalist", "our_color": "white"},
            {"moves": ["e2e4"], "our_color": "purple"},
            {"moves": ["e2e4", "zz9z"], "our_color": "black"}]
    pos, stats = m._extract_recorded_positions(rows, per_game=2, seed=7,
                                               source="t")
    # capped at 2 for the long game; the corrupt-uci game still contributes
    # its pre-corruption position (ply 1)
    assert stats["bad_rows"] == 3
    assert stats["games_used"] == 2
    assert sum(1 for p in pos if not p["ucis"] or p["ucis"][0] == "e2e4") == len(pos)
    long_count = sum(1 for p in pos if p["ply"] % 2 == 0)
    assert long_count == 2


# --------------------------------------------------------------------------- #
# chunk merge (global FEN dedupe)
# --------------------------------------------------------------------------- #
def _write_chunk(dirpath, name, fens):
    with open(os.path.join(dirpath, name), "w") as f:
        for i, fen in enumerate(fens):
            f.write(json.dumps({"prompt": "p", "completion": "c",
                                "best_move": "e2e4", "fen": fen,
                                "ply": i}) + "\n")


def test_merge_chunks_dedupes_across_chunks_and_skips_classic(tmp_path,
                                                              monkeypatch):
    chunk_dir = tmp_path / "chunks"
    chunk_dir.mkdir()
    monkeypatch.setattr(m, "CHUNK_DIR", str(chunk_dir))
    _write_chunk(chunk_dir, "agree_chunk_seed1.jsonl", ["f1", "f2"])
    _write_chunk(chunk_dir, "agree_chunk_seed2.jsonl", ["f2", "f3"])
    _write_chunk(chunk_dir, "agree_chunk_seed1.classic.jsonl", ["f9"])
    out = tmp_path / "slice.jsonl"
    n, plies = m._merge_chunks(".jsonl", str(out), None)
    assert n == 3
    fens = [json.loads(x)["fen"] for x in out.read_text().splitlines()]
    assert fens == ["f1", "f2", "f3"]   # sorted chunk order, global dedupe
    assert len(plies) == 3

    n_classic, _ = m._merge_chunks(".classic.jsonl",
                                   str(tmp_path / "classic.jsonl"), None)
    assert n_classic == 1

    n_cap, plies_cap = m._merge_chunks(".jsonl", str(out), 2)
    assert n_cap == 2 and len(plies_cap) == 2


def test_merge_chunks_missing_dir_is_empty(tmp_path, monkeypatch):
    monkeypatch.setattr(m, "CHUNK_DIR", str(tmp_path / "nope"))
    n, plies = m._merge_chunks(".jsonl", str(tmp_path / "out.jsonl"), None)
    assert n == 0 and plies == []


# --------------------------------------------------------------------------- #
# odds and ends
# --------------------------------------------------------------------------- #
def test_fmt_handles_none_and_nan():
    assert m._fmt(None) == "--"
    assert m._fmt(float("nan")) == "--"
    assert m._fmt(0.61934) == "0.619"
    assert m._fmt(1517.4, 0) == "1517"
    assert m._fmt("x") == "x"


def test_ply_coverage_shape():
    cov = m._ply_coverage([0, 10, 20, 30, 40])
    assert cov["min_ply"] == 0 and cov["max_ply"] == 40
    assert cov["frac_ply_ge_20"] == pytest.approx(0.6)
    assert m._ply_coverage([]) == {}


def test_slice_keys_and_params_stamp_the_recipe():
    assert m.AGREE_KEY.startswith("agreecot_")
    assert m.CLASSIC_KEY.startswith("agreeclassic_")
    assert m.AGREE_KEY != m.CLASSIC_KEY != m.COMM_CTL_KEY
    p = m._slice_params()
    assert "argmax" in p["filter"]
    assert p["max_cp_loss"] == m.MAX_CP_LOSS
