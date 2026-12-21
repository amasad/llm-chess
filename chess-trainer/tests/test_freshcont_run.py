"""Fresh-recipe continuation probe: the pure decision machinery (task #556).

The campaign spends ~4 days generating, training and rating; what must not be
wrong at hour N is exercised here on synthetic data: the launch gate (arm file
+ in-progress resume + done refusal), the launch-blocking pre-registration
check, the best-mid pick rule, the pre-registered generation degradation
guard, and the pre-registered PASS/FAIL decision bands.
"""

import json
import os

import pytest

from chess_trainer import freshcont_run as m


# --------------------------------------------------------------------------- #
# shard arithmetic (frozen by the prereg)
# --------------------------------------------------------------------------- #
def test_shard_math_matches_prereg():
    assert m.TOTAL == 2_000_000
    assert m.COT_ROWS == 160_000
    assert m.N_SHARDS == 4
    assert m.SHARD_ROWS == 500_000
    assert m.STEPS_PER_SHARD == 3907          # ceil(500000 / 128)
    assert m.TOTAL_STEPS == 15628
    assert m.AGREE2M_KEY == "agreecot2m_commscale5_cp15_s52000"
    assert m.SHARD_SHARE_LO < 0.08 < m.SHARD_SHARE_HI


# --------------------------------------------------------------------------- #
# best-mid pick: highest argmax match among shards 1..N-1, ties -> later
# --------------------------------------------------------------------------- #
def test_pick_best_mid_never_picks_the_final_shard():
    assert m._pick_best_mid({1: 0.10, 2: 0.20, 3: 0.30, 4: 0.99}) == 3


def test_pick_best_mid_highest_match_wins():
    assert m._pick_best_mid({1: 0.31, 2: 0.28, 3: 0.30, 4: 0.0}) == 1


def test_pick_best_mid_tie_goes_to_the_later_shard():
    assert m._pick_best_mid({1: 0.30, 2: 0.30, 3: 0.30, 4: 0.0}) == 3
    assert m._pick_best_mid({1: 0.30, 2: 0.30, 3: 0.29, 4: 0.0}) == 2


# --------------------------------------------------------------------------- #
# generation degradation guard (pre-registered)
# --------------------------------------------------------------------------- #
def _hist(*pairs):
    return [{"chunks": c, "unique_rows": r} for c, r in pairs]


def test_window_guard_quiet_on_short_history(monkeypatch):
    monkeypatch.setenv("FRESHCONT_WINDOW_CHUNKS", "200")
    m._window_guard([])                                   # no history
    m._window_guard(_hist((6, 800)))                      # one point
    m._window_guard(_hist((6, 800), (120, 15000)))        # window not spanned


def test_window_guard_quiet_on_healthy_yield(monkeypatch):
    monkeypatch.setenv("FRESHCONT_WINDOW_CHUNKS", "200")
    monkeypatch.setenv("FRESHCONT_WINDOW_MIN_YIELD", "40")
    # 240 chunks netted 30k rows -> 125/chunk, comfortably healthy.
    m._window_guard(_hist((6, 800), (246, 30800)))


def test_window_guard_trips_on_dedupe_tailings(monkeypatch):
    monkeypatch.setenv("FRESHCONT_WINDOW_CHUNKS", "200")
    monkeypatch.setenv("FRESHCONT_WINDOW_MIN_YIELD", "40")
    with pytest.raises(SystemExit, match="degradation guard"):
        # 250 chunks netted only 5000 rows -> 20/chunk < 40.
        m._window_guard(_hist((6, 140000), (256, 145000)))


def test_window_guard_uses_nearest_spanning_base(monkeypatch):
    monkeypatch.setenv("FRESHCONT_WINDOW_CHUNKS", "100")
    monkeypatch.setenv("FRESHCONT_WINDOW_MIN_YIELD", "40")
    # Early history was awful, but the NEAREST >=100-chunk window is healthy:
    # base must be (150, 20000), not (6, 100).
    m._window_guard(_hist((6, 100), (150, 20000), (256, 26000)))


# --------------------------------------------------------------------------- #
# launch gate: arm file, in-progress resume, done refusal, prereg block
# --------------------------------------------------------------------------- #
@pytest.fixture()
def _tmp_campaign(monkeypatch, tmp_path):
    monkeypatch.setattr(m, "CAMPAIGN_PATH", str(tmp_path / "campaign.json"))
    monkeypatch.setattr(m, "ARM_FILE", str(tmp_path / ".arm-freshcont"))
    monkeypatch.setattr(m, "_claim_lane", lambda: True)
    return tmp_path


def test_disarmed_fresh_launch_refuses(_tmp_campaign):
    assert m._check_launch_allowed() is False


def test_armed_fresh_launch_consumes_the_arm_file(_tmp_campaign):
    open(m.ARM_FILE, "w").close()
    assert m._check_launch_allowed() is True
    assert not os.path.exists(m.ARM_FILE)


def test_in_progress_campaign_resumes_without_arm_file(_tmp_campaign):
    m._write_json(m.CAMPAIGN_PATH, {"state": "in_progress"})
    assert m._check_launch_allowed() is True


def test_done_campaign_refuses_even_with_arm_file(_tmp_campaign):
    m._write_json(m.CAMPAIGN_PATH, {"state": "done", "decision": "FAIL"})
    open(m.ARM_FILE, "w").close()
    assert m._check_launch_allowed() is False


def test_prereg_gate_blocks_launch_without_the_document(monkeypatch, tmp_path):
    monkeypatch.setattr(m, "CAMPAIGN_PATH", str(tmp_path / "campaign.json"))
    monkeypatch.setattr(m, "PREREG_PATH", str(tmp_path / "missing.md"))
    with pytest.raises(SystemExit, match="LAUNCH-BLOCKED"):
        m._prereg_gate()


def test_prereg_gate_stamps_sha_and_flags_postlaunch_edits(monkeypatch, tmp_path):
    campaign = tmp_path / "campaign.json"
    prereg = tmp_path / "PREREG.md"
    monkeypatch.setattr(m, "CAMPAIGN_PATH", str(campaign))
    monkeypatch.setattr(m, "PREREG_PATH", str(prereg))
    prereg.write_text("bands v1\n")
    sha1 = m._prereg_gate()
    doc = json.loads(campaign.read_text())
    assert doc["prereg_sha256"] == sha1
    # A post-launch edit is recorded alongside, never overwriting the stamp.
    prereg.write_text("bands v2 (edited)\n")
    sha2 = m._prereg_gate()
    doc = json.loads(campaign.read_text())
    assert doc["prereg_sha256"] == sha1
    assert doc["prereg_sha256_current"] == sha2
    assert sha1 != sha2


# --------------------------------------------------------------------------- #
# the pre-registered decision bands
# --------------------------------------------------------------------------- #
def _elo(x, half=53):
    return {"elo": x, "ci_low": x - half, "ci_high": x + half,
            "display": f"{x:.0f} ({x - half:.0f}-{x + half:.0f})"}


def _cands(final_match, mid_match):
    return {
        "final": {"checkpoint_id": "freshcont_sft-aaaa",
                  "wide_bench_argmax": {"greedy": {"match_score": final_match}}},
        "best_mid": {"checkpoint_id": "freshcont_sft-bbbb",
                     "wide_bench_argmax": {"greedy": {"match_score": mid_match}}},
    }


def test_decide_pass_needs_band_and_corroboration():
    ratings = {"parent_control": _elo(1500), "final": _elo(1600),
               "best_mid": _elo(1540)}
    d = m._decide(ratings, _cands(0.95, 0.80), "parent-ckpt",
                  parent_argmax_match=0.72)
    assert d["child"] == "final"
    assert d["band_pass"] is True
    assert d["decision"] == "PASS"
    assert d["elo"]["delta_child_vs_parent"] == pytest.approx(100.0)


def test_decide_fail_inside_the_band():
    ratings = {"parent_control": _elo(1500), "final": _elo(1520),
               "best_mid": _elo(1490)}
    d = m._decide(ratings, _cands(0.74, 0.70), "parent-ckpt",
                  parent_argmax_match=0.72)
    assert d["band_pass"] is False
    assert d["decision"] == "FAIL"


def test_decide_fail_when_bench_axis_contradicts_the_ladder():
    # +100 Elo but the argmax bench moved BACKWARD beyond noise: the shared
    # corroboration guard must demote the win.
    ratings = {"parent_control": _elo(1500), "final": _elo(1600),
               "best_mid": _elo(1510)}
    d = m._decide(ratings, _cands(0.40, 0.35), "parent-ckpt",
                  parent_argmax_match=0.72)
    assert d["band_pass"] is True
    assert d["decision"] == "FAIL"
    assert d["corroborated"] is False


def test_decide_comparison_b_falls_back_to_prereg_constant_loudly():
    # Isolated registry -> no stale-arm ratings -> the pre-registered -63
    # constant, quoted as such.
    ratings = {"parent_control": _elo(1500), "final": _elo(1600),
               "best_mid": _elo(1540)}
    d = m._decide(ratings, _cands(0.95, 0.80), "parent-ckpt",
                  parent_argmax_match=0.72)
    cb = d["comparison_b"]
    assert cb["delta_stale"] == pytest.approx(-63.0)
    assert "pre-registered constant" in cb["note"]
    assert cb["fresh_beats_stale_by_band"] is True   # +100 >= -63 + 50
