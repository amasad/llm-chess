"""The scarce-commentary fill A/B's pre-registered decision rule.

The rule has to survive a multi-hour campaign's last five minutes, so it is
exercised here on synthetic bench numbers: interface guard first (the blend's
job is protecting the CoT interface), then sampled match beyond the noise
band, then the interface tie-break, then `repeat` on a full tie. The `fresh`
arm is a reference ceiling and can never become the default.
"""

import os

import pytest

from chess_trainer import commrep_run as c


def _arm(match, *, guard_ok=True, legal=0.9, grounded=0.8):
    return {
        "checkpoint_id": "ckpt", "sampler_path": "tinker://s", "fill": "x",
        "wide_bench": {
            "games": 50,
            "sampled": {"match_score": match, "completion_rate": 1.0,
                        "blunder_rate": 0.17, "severe_blunder_rate": 0.06},
            "greedy": {"match_score": match - 0.2, "completion_rate": 0.7,
                       "blunder_rate": 0.15, "median_forfeit_ply": 90},
        },
        "cot_interface": {"greedy_legal_rate": legal, "greedy_format_ok_rate": 0.99,
                          "sampled_legal_rate": 0.8, "grounded_claim_rate": grounded,
                          "avg_reason_chars": 240.0, "mean_regret_cp": 60.0},
        "cot_guard": {"ok": guard_ok}, "cot_guard_ok": guard_ok,
    }


THR = c._noise_threshold(50)  # ~0.20: SE of the difference (task #500)


def test_a_clear_lead_beyond_noise_wins():
    arms = {"rep4": _arm(0.65), "shrink": _arm(0.40), "fresh": _arm(0.67)}
    winner, notes = c._decide(arms, THR)
    assert winner == "repeat"
    assert any("beyond" in n for n in notes)


def test_the_reference_arm_can_never_become_the_default():
    # fresh wins outright on the bench; it is still not a candidate.
    arms = {"rep4": _arm(0.40), "shrink": _arm(0.41), "fresh": _arm(0.95)}
    winner, _ = c._decide(arms, THR)
    assert winner in ("repeat", "shrink")


def test_a_broken_cot_interface_disqualifies_an_arm():
    arms = {"rep4": _arm(0.70, guard_ok=False), "shrink": _arm(0.40),
            "fresh": _arm(0.60)}
    winner, notes = c._decide(arms, THR)
    assert winner == "shrink"
    assert any("DISQUALIFIED" in n for n in notes)


def test_a_tie_falls_back_to_the_cot_interface():
    arms = {"rep4": _arm(0.50, legal=0.70), "shrink": _arm(0.52, legal=0.90),
            "fresh": _arm(0.55)}
    winner, notes = c._decide(arms, THR)
    assert winner == "shrink"
    assert any("tie-break on greedy CoT legal rate" in n for n in notes)


def test_a_full_tie_defaults_to_repeat():
    arms = {"rep4": _arm(0.50), "shrink": _arm(0.52), "fresh": _arm(0.55)}
    winner, notes = c._decide(arms, THR)
    assert winner == "repeat"
    assert any("full tie" in n for n in notes)


def test_verdict_doc_renders_with_real_shaped_metrics(tmp_path, monkeypatch):
    monkeypatch.setattr(c, "VERDICT_PATH", str(tmp_path / "verdict.md"))
    monkeypatch.setenv("WIDE_BENCH_GAMES", "50")
    arms = {"rep4": _arm(0.60), "shrink": _arm(0.40), "fresh": _arm(0.62)}
    report = {"shortfall_factor": 4.0, "terse_cot_rows_stripped": 32000}
    parent = arms["rep4"]["cot_interface"]
    winner, notes = c._decide(arms, THR)
    c._write_verdict(report, arms, parent, winner, notes)
    text = (tmp_path / "verdict.md").read_text()
    assert "`repeat`" in text
    assert "sampled match score" in text and "grounded claim rate" in text
    assert "Cost of scarcity" in text
    # Missing metrics must render as "--", never crash the last step of a
    # multi-hour campaign.
    arms["shrink"]["wide_bench"]["sampled"].pop("match_score")
    arms["fresh"]["cot_interface"] = {}
    c._write_verdict(report, arms, parent, winner, notes)
    assert "--" in (tmp_path / "verdict.md").read_text()


def test_campaign_geometry_is_a_real_shortfall():
    assert c.BUDGET > c.SUPPLY
    assert c.BUDGET == round(c.FRACTION * c.TOTAL)
    assert {a for a, _, _, _ in c.ARMS} >= {"rep4", "shrink", "fresh"}
    assert c.REFERENCE_ARMS == {"fresh"}
    # Every arm has its own checkpoint namespace.
    prefixes = [p for _, p, _, _ in c.ARMS]
    assert len(set(prefixes)) == len(prefixes)


@pytest.mark.parametrize("missing", ["wide_bench", "cot_interface"])
def test_decide_survives_missing_bench_sections(missing):
    arms = {"rep4": _arm(0.50), "shrink": _arm(0.52), "fresh": _arm(0.55)}
    arms["rep4"][missing] = {}
    winner, _ = c._decide(arms, THR)
    assert winner in ("repeat", "shrink")


def test_module_does_not_inherit_a_stray_fill_default():
    # Arms pass fill explicitly; an ambient COT_FILL must not decide a corpus.
    assert "COT_FILL" not in os.environ
