"""The status view must show a parallel campaign's LANES (task #465).

Once a campaign fans its arms out, the campaign's own run doc stops being the
interesting one: it sits in a scheduler loop while three sibling docs do the
work. Flat, that reads as "dead" (the campaign's own step never moves) or
"half-running" (only whichever arm sorted first is visible). These tests pin
the folding rules -- and the one rule that matters most: a lane is never
hidden just because it could not be attributed to a campaign.
"""

from __future__ import annotations

import json
import os

from chess_trainer import run_status, status


def _doc(run, *, state="running", campaign="", lane="", step=5, total=10,
         updated=1000.0, **extra):
    d = {"schema": run_status.SCHEMA, "run": run, "state": state, "step": step,
         "total_steps": total, "updated_ts": updated, "age_secs": 30.0,
         "kind": "sft", "phase": "train", "metrics": {}, **extra}
    if campaign:
        d["campaign"] = campaign
    if lane:
        d["lane"] = lane
    return d


class Args:
    def __init__(self, **kw):
        self.run = kw.get("run")
        self.dir = kw.get("dir")
        self.json = kw.get("json", False)
        self.all = kw.get("all", False)
        self.verbose = kw.get("verbose", False)


def _write(tmp_path, docs):
    for d in docs:
        with open(os.path.join(tmp_path, f"{run_status._slug(d['run'])}.json"),
                  "w") as f:
            json.dump(d, f)
    return str(tmp_path)


# --------------------------------------------------------------------------- #
# Folding
# --------------------------------------------------------------------------- #
def test_lanes_fold_under_their_campaign():
    docs = [_doc("cotdose"),
            _doc("cotdose_cot08", campaign="cotdose", lane="train:cot08"),
            _doc("cotdose_cot16", campaign="cotdose", lane="train:cot16")]
    top, lanes = status.split_lanes(docs)
    assert [d["run"] for d in top] == ["cotdose"]
    assert [d["lane"] for d in lanes["cotdose"]] == ["train:cot08",
                                                     "train:cot16"]


def test_an_orphan_lane_is_never_hidden():
    """No campaign doc -> the lane stays a top-level run. Showing a run twice
    is a nuisance; hiding a running one is a bug."""
    docs = [_doc("stray", campaign="ghost_campaign", lane="train:x")]
    top, lanes = status.split_lanes(docs)
    assert [d["run"] for d in top] == ["stray"]
    assert lanes == {}


def test_a_campaign_doc_tagged_with_its_own_name_does_not_fold_into_itself():
    docs = [_doc("cotdose", campaign="cotdose")]
    top, lanes = status.split_lanes(docs)
    assert [d["run"] for d in top] == ["cotdose"]
    assert lanes == {}


# --------------------------------------------------------------------------- #
# Rendering
# --------------------------------------------------------------------------- #
def test_every_live_lane_is_listed_with_its_state():
    lanes = [_doc("c_a", campaign="c", lane="train:a"),
             _doc("c_b", campaign="c", lane="bench:b", state="done", step=10),
             _doc("c_c", campaign="c", lane="rate:c", state="failed",
                  error="ladder blew up")]
    out = "\n".join(status.format_run(_doc("c"), lanes=lanes))
    assert "lanes: 1 running, 1 done, 1 failed/stale (of 3)" in out
    for lane in ("train:a", "bench:b", "rate:c"):
        assert lane in out
    assert "ladder blew up" in out


def test_a_stale_lane_is_marked_not_reported_as_running():
    lane = _doc("c_a", campaign="c", lane="train:a", age_secs=99999.0)
    lane["stale"] = True
    out = "\n".join(status.format_run(_doc("c"), lanes=[lane]))
    assert "STALE?" in out
    assert "1 failed/stale" in out


def test_a_campaign_parked_in_its_scheduler_still_sorts_as_active(tmp_path):
    """The campaign's own doc may be idle while its arms work -- it must not
    drop into the truncated 'recent history' tail."""
    d = _write(tmp_path, [
        _doc("camp", state="waiting", updated=1.0),
        _doc("camp_a", campaign="camp", lane="train:a", updated=2.0),
    ] + [_doc(f"old{i}", state="done", updated=100.0 + i) for i in range(6)])
    out = status.render(Args(dir=d))
    assert "camp" in out
    assert "train:a" in out


def test_asking_for_a_campaign_by_name_shows_its_lanes(tmp_path):
    d = _write(tmp_path, [_doc("camp"),
                          _doc("camp_a", campaign="camp", lane="train:a")])
    out = status.render(Args(dir=d, run="camp"))
    assert "train:a" in out


def test_asking_for_a_lane_by_name_still_works(tmp_path):
    d = _write(tmp_path, [_doc("camp"),
                          _doc("camp_a", campaign="camp", lane="train:a")])
    out = status.render(Args(dir=d, run="camp_a"))
    assert "camp_a" in out and "No run named" not in out


def test_plain_runs_render_exactly_as_before(tmp_path):
    d = _write(tmp_path, [_doc("solo")])
    out = status.render(Args(dir=d))
    assert "solo" in out
    assert "lanes:" not in out


# --------------------------------------------------------------------------- #
# The tag itself
# --------------------------------------------------------------------------- #
def test_run_status_picks_up_the_campaign_tag_from_the_environment(monkeypatch,
                                                                   tmp_path):
    monkeypatch.setenv("RUN_STATUS_DIR", str(tmp_path))
    monkeypatch.setenv("RUN_CAMPAIGN", "cotdose")
    monkeypatch.setenv("RUN_LANE", "train:cot08")
    rs = run_status.RunStatus(run="cotdose_cot08", kind="sft")
    rs.update(step=1, force=True)
    doc = run_status.load_run("cotdose_cot08", str(tmp_path))
    assert doc["campaign"] == "cotdose"
    assert doc["lane"] == "train:cot08"
