"""The fresh-base commentary-placement campaign: gate, rule, escalation.

Task #479 asks whether commentary-FIRST is a better *starting* curriculum than
the interleaved production default. Three things have to survive the last five
minutes of a multi-hour campaign, so they are exercised here on synthetic
numbers -- no provider, no corpus:

* the **digest gate** in the corpus builder (a substituted row must abort the
  campaign before any GPU time is spent),
* the **pre-registered decision rule** (sampled completion primary, band = 2x
  the pooled two-proportion SE of the DIFFERENCE, match score secondary), and
* the **escalation trigger**, which may fire only for the leader, only when
  move-level legality separates the same way, and never as
  "keep playing games until it separates".
"""

from __future__ import annotations

import json
import os

import pytest


@pytest.fixture(scope="module", autouse=True)
def _restore_env():
    """The module sets campaign env defaults at import; don't leak them."""
    before = dict(os.environ)
    yield
    os.environ.clear()
    os.environ.update(before)


from chess_trainer import cotorder_fresh_run as c   # noqa: E402
from chess_trainer import cot_placement as place    # noqa: E402
from chess_trainer import prodmix_run as pm         # noqa: E402


# --------------------------------------------------------------------------- #
# Synthetic bench numbers
# --------------------------------------------------------------------------- #
def _arm(completion, *, match=0.05, scored=4000, games=50, argmax=None):
    """One arm's bench block. ``scored`` moves + the implied forfeits give the
    move-level legality rate the escalation trigger reads."""
    return {
        "checkpoint_id": f"ck{completion}", "sampler_path": "tinker://s",
        "wide_bench": {
            "games": games,
            "sampled": {"completion_rate": completion, "match_score": match,
                        "games": games, "scored_moves": scored,
                        "blunder_rate": 0.3},
            "greedy": {"completion_rate": completion / 2, "match_score": 0.0,
                       "games": games, "scored_moves": scored // 2},
        },
        "wide_bench_argmax": {
            "games": games,
            "greedy": {"match_score": match if argmax is None else argmax,
                       "completion_rate": completion},
        },
        "cot_interface": {"greedy_legal_rate": 0.4, "grounded_claim_rate": 0.5},
    }


def _arms(inter, staged, front, **kw):
    return {"inter": _arm(inter, **kw), "staged": _arm(staged, **kw),
            "front": _arm(front, **kw)}


# --------------------------------------------------------------------------- #
# The band
# --------------------------------------------------------------------------- #
def test_band_is_the_difference_band_not_a_single_arm_band():
    # 50 games/arm at p~0.5: 2 x pooled SE of the difference ~ 0.20, which is
    # twice the naive single-arm 2SE (0.14). Getting this wrong is how a coin
    # flip becomes a "win".
    assert c._pooled_band(0.5, 50, 0.5, 50) == pytest.approx(0.20, abs=0.01)
    # Thousands of moves make the legality band an order of magnitude tighter.
    assert c._pooled_band(0.95, 4000, 0.93, 4000) < 0.02
    assert c._pooled_band(None, 50, 0.5, 50) is None


def test_move_level_legality_is_derived_from_scored_moves_and_forfeits():
    arms = _arms(0.5, 0.5, 0.5, scored=1000, games=50)
    rate, n = c._legality(arms, "inter")
    assert n == 1000 + 25          # 50 games, half forfeited
    assert rate == pytest.approx(1000 / 1025)
    assert c._legality({"x": {}}, "x") == (None, 0)


# --------------------------------------------------------------------------- #
# The decision rule
# --------------------------------------------------------------------------- #
def test_a_big_completion_win_opens_placement():
    d = c._decide(_arms(0.30, 0.60, 0.32))
    assert d["verdict"] == "OPEN"
    assert d["arms"]["staged"]["outcome"] == "beats"
    assert d["arms"]["front"]["outcome"] == "inside_band"


def test_small_margins_inside_the_band_are_a_match():
    d = c._decide(_arms(0.50, 0.54, 0.46))
    assert d["verdict"] == "MATCH"
    assert {r["outcome"] for r in d["arms"].values()} == {"inside_band"}
    assert "not a lever" in d["summary"]


def test_both_orderings_below_the_band_is_a_regression():
    d = c._decide(_arms(0.80, 0.30, 0.28))
    assert d["verdict"] == "REGRESSION"
    assert all(r["outcome"] == "regression" for r in d["arms"].values())


def test_one_arm_inside_the_band_and_one_below_it_is_still_a_regression():
    # The real shape of this campaign: staged ties the control, front loses.
    # Rule 2 fires on "AN ordering arm" below its band, and rule 3 (MATCH)
    # requires EVERY arm inside the band -- so aggregating this as MATCH would
    # publish "no ordering separates" over a run where one clearly did.
    d = c._decide(_arms(0.55, 0.55, 0.20))
    assert d["arms"]["staged"]["outcome"] == "inside_band"
    assert d["arms"]["front"]["outcome"] == "regression"
    assert d["verdict"] == "REGRESSION"
    # Both halves of the mixed result survive into the headline.
    assert "front" in d["summary"] and "staged" in d["summary"]
    assert "WORSE" in d["summary"] and "inside the band" in d["summary"]


def test_a_win_and_a_regression_together_still_open_placement():
    # Rule 1 is published first, so a genuine win decides the campaign -- but
    # the losing ordering may not vanish from the summary.
    d = c._decide(_arms(0.45, 0.85, 0.10))
    assert d["verdict"] == "OPEN"
    assert d["arms"]["staged"]["outcome"] == "beats"
    assert d["arms"]["front"]["outcome"] == "regression"
    assert "BELOW its band" in d["summary"]


def test_a_completion_win_that_loses_the_match_secondary_does_not_open():
    arms = _arms(0.30, 0.70, 0.30)
    arms["inter"]["wide_bench"]["sampled"]["match_score"] = 0.60
    arms["staged"]["wide_bench"]["sampled"]["match_score"] = 0.10
    d = c._decide(arms)
    assert d["arms"]["staged"]["outcome"] == "beats_but_match_regression"
    assert d["verdict"] == "MATCH"
    assert any("sampled match" in n for n in d["notes"])


def test_an_unmeasured_arm_is_reported_not_guessed():
    arms = _arms(0.50, 0.50, 0.50)
    arms["staged"]["wide_bench"]["sampled"]["completion_rate"] = None
    d = c._decide(arms)
    assert d["arms"]["staged"]["outcome"] == "unmeasured"
    assert d["verdict"] == "MATCH"


# --------------------------------------------------------------------------- #
# The escalation trigger
# --------------------------------------------------------------------------- #
def test_escalation_fires_only_when_legality_agrees_with_the_leader():
    arms = _arms(0.50, 0.56, 0.48)
    # staged played far more legal moves before forfeiting: same direction as
    # its (inside-the-band) completion margin, and beyond the tight move band.
    arms["staged"]["wide_bench"]["sampled"]["scored_moves"] = 6000
    arms["inter"]["wide_bench"]["sampled"]["scored_moves"] = 1000
    assert c._escalation_target(c._decide(arms)) == "staged"


def test_no_escalation_when_legality_is_inside_its_own_band():
    arms = _arms(0.50, 0.54, 0.48)     # legality identical across arms
    assert c._escalation_target(c._decide(arms)) is None


def test_no_escalation_when_the_two_primaries_disagree():
    arms = _arms(0.50, 0.56, 0.48)
    arms["staged"]["wide_bench"]["sampled"]["scored_moves"] = 1500  # worse
    assert c._escalation_target(c._decide(arms)) is None


def test_escalation_never_fires_for_an_arm_that_already_decided():
    # A clear winner is not "inside the band", so there is nothing to escalate.
    assert c._escalation_target(c._decide(_arms(0.30, 0.60, 0.32))) is None


def test_escalation_can_be_turned_off(monkeypatch):
    arms = _arms(0.50, 0.56, 0.48)
    arms["staged"]["wide_bench"]["sampled"]["scored_moves"] = 6000
    monkeypatch.setattr(c, "ESCALATE", False)
    assert c._escalation_target(c._decide(arms)) is None


# --------------------------------------------------------------------------- #
# The digest gate, wired into the corpus builder
# --------------------------------------------------------------------------- #
class _RS:
    def update(self, **kw):
        pass


@pytest.fixture
def tiny_campaign(tmp_path, monkeypatch):
    """A 100-row campaign whose inputs never touch the network."""
    art = tmp_path / "artifacts"
    art.mkdir()
    cache = art / "general_cache.jsonl"
    with open(cache, "w") as f:
        for i in range(200):
            f.write(json.dumps({"prompt": f"FEN {i} :", "completion": " e2e4"}) + "\n")

    monkeypatch.setattr(c, "ART", str(art))
    monkeypatch.setattr(c, "TOTAL", 100)
    monkeypatch.setattr(c, "N_TERSE", 92)
    monkeypatch.setattr(c, "N_COT", 8)
    monkeypatch.setattr(c, "SEGMENTS", 10)
    monkeypatch.setattr(c, "CAMPAIGN_PATH", str(art / "campaign.json"))
    monkeypatch.setattr(pm, "CAMPAIGN_PATH", str(art / "campaign.json"))
    monkeypatch.setattr(pm, "GEN_OFFSET", 0)
    monkeypatch.setattr(pm, "_general_cache_path", lambda need: str(cache))
    monkeypatch.setattr(c, "_arm_paths", lambda arm: {
        "prefix": f"cf{arm}_",
        "corpus": str(art / f"{arm}.jsonl"),
        "stage_a": str(art / f"{arm}_a.jsonl"),
        "stage_b": str(art / f"{arm}_b.jsonl"),
        "status": str(art / f"{arm}_status.json"),
        "status_a": str(art / f"{arm}_a_status.json"),
        "run_id": f"t_{arm}", "run_id_a": f"t_{arm}_a"})

    def _pull(key, out_path):
        with open(out_path, "w") as f:
            for i in range(20):
                f.write(json.dumps({
                    "prompt": f"FEN c{i} :",
                    "completion": f"<think>plan {i}</think><move>e2e4</move>"}) + "\n")
        return 20
    monkeypatch.setattr(c.cot_blend, "pull_cot_slice", _pull)
    return art


def test_builder_writes_three_orderings_of_one_multiset(tiny_campaign):
    report = c._build_corpora(_RS())
    assert report["total_rows"] == 100 and report["cot_rows"] == 8
    assert len(set(report["arm_digests"].values())) == 1
    assert report["cot_fill"] == "unique" and report["endgame_rows"] == 0
    # Placement really happened, read back off the written files.
    assert report["density"]["staged"]["per_segment_cot_share"][0] == 0.8
    assert report["density"]["front"]["first_segment_share"] > \
        report["density"]["front"]["last_segment_share"]
    staged_a = place.read_rows(str(tiny_campaign / "staged_a.jsonl"))
    staged_b = place.read_rows(str(tiny_campaign / "staged_b.jsonl"))
    assert len(staged_a) == 8 and all(place.is_cot_row(r) for r in staged_a)
    assert len(staged_b) == 92 and not any(place.is_cot_row(r) for r in staged_b)
    assert place.multiset_digest(staged_a + staged_b) == report["multiset_digest"]


def test_a_substituted_row_aborts_the_campaign_before_any_training(
        tiny_campaign, monkeypatch):
    real = place.order_rows

    def sabotage(terse, cot, placement, **kw):
        rows = real(terse, cot, placement, **kw)
        if placement == "front":       # same count, different multiset
            rows[5] = rows[4]
        return rows
    monkeypatch.setattr(c.place, "order_rows", sabotage)

    with pytest.raises(SystemExit, match="DIGEST GATE FAILED"):
        c._build_corpora(_RS())


def test_a_short_cot_slice_is_refused_rather_than_repeated(
        tiny_campaign, monkeypatch):
    monkeypatch.setattr(c.cot_blend, "pull_cot_slice",
                        lambda key, out: open(out, "w").close() or 3)
    with pytest.raises(SystemExit, match="budget"):
        c._build_corpora(_RS())
