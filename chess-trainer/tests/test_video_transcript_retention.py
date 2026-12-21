"""Transcript retention + license-agnostic harvest flow (no network).

Guards the Aug 2026 license switch: harvest keeps every fetched transcript
whole (any license, tagged per video), game-unmatched videos become
``transcript_only`` supply, kept transcripts are reused for free alignment
retries, and rawtext_pipeline mines whole transcripts before span fallback.
"""
import json
import os

import pytest

from chess_trainer import commentary_cot_video as v
from chess_trainer import rawtext_pipeline as rp


PROSE = ("The knight comes to a wonderful outpost and White simply improves "
         "the position move by move until the endgame is completely winning. ")


@pytest.fixture
def video_env(tmp_path, monkeypatch):
    d = tmp_path / "video_harvest"
    d.mkdir()
    monkeypatch.setattr(v, "DIR", str(d))
    monkeypatch.setattr(v, "PROCESSED_LOG", str(d / "videos_processed.jsonl"))
    monkeypatch.setattr(v, "TRANSCRIPTS_LOG", str(d / "transcripts.jsonl"))
    monkeypatch.setattr(v, "STATS_PATH", str(d / "harvest_stats.json"))
    monkeypatch.setattr(v.dataset_registry, "pull_log", lambda *a, **k: False)
    monkeypatch.setattr(v.dataset_registry, "push_log", lambda *a, **k: None)
    monkeypatch.setattr(v, "REQUIRE_CC", False)
    monkeypatch.setattr(v, "TRANSCRIPTS_ALL", True)
    monkeypatch.setattr(v, "SEED_CHANNELS", ())
    monkeypatch.setattr(v, "MAX_VIDEOS", 50)
    return d


def _write_jsonl(path, recs):
    with open(path, "w") as f:
        for r in recs:
            f.write(json.dumps(r) + "\n")


def test_harvest_retains_all_licenses_and_reuses_kept(video_env, monkeypatch):
    d = video_env
    # prior state: V2 was no_game_match (transcript kept by backfill),
    # V3 aligned long ago, V4 was not_cc under the old CC-only gate
    _write_jsonl(v.PROCESSED_LOG, [
        {"video": "V2", "title": "Carlsen vs Nepo analysis",
         "channel": "c2", "status": "no_game_match", "rows": []},
        {"video": "V3", "title": "done", "channel": "c3",
         "status": "aligned", "rows": [{"comment": "x"}]},
        {"video": "V4", "title": "old not cc", "channel": "c4",
         "status": "not_cc", "rows": []},
    ])
    _write_jsonl(v.TRANSCRIPTS_LOG, [
        {"video": "V2", "title": "Carlsen vs Nepo analysis", "channel": "c2",
         "license": "cc-by", "text": PROSE * 10},
    ])

    fetched: list[str] = []

    def fake_search(q):
        return [("V1", "gotham recap something", "GothamChess"),
                ("V2", "Carlsen vs Nepo analysis", "c2"),
                ("V3", "done", "c3"),
                ("V4", "old not cc", "c4")]

    monkeypatch.setattr(v, "search_videos", fake_search)
    monkeypatch.setattr(v, "channel_videos", lambda url: [])
    monkeypatch.setattr(v, "video_page", lambda vid: (False, None))

    def fake_fetch(vid):
        fetched.append(vid)
        return [(PROSE * 8, 0.0)], "ok"

    monkeypatch.setattr(v, "fetch_transcript", fake_fetch)
    # index knows the V2 game so its title now matches (legal Ruy line)
    ruy = ["e2e4", "e7e5", "g1f3", "b8c6", "f1b5", "a7a6", "b5a4", "g8f6",
           "e1g1", "f8e7", "f1e1", "b7b5", "a4b3", "d7d6", "c2c3", "e8g8",
           "h2h3", "c6a5", "b3c2", "c7c5"]
    idx = {"carlsen|nepo": [{"ucis": ruy, "event": "WCh"}]}

    v.harvest(idx)

    # V2 (kept) and V3 (terminal) must not be re-fetched
    assert sorted(fetched) == ["V1", "V4"]

    done = v._load_processed()
    assert done["V1"]["status"] == "transcript_only"
    assert done["V1"]["license"] == "standard"
    # V2: free alignment pass off the kept transcript (garbage tokens ->
    # align_failed), license taken from the kept record
    assert done["V2"]["status"] == "align_failed"
    assert done["V2"]["license"] == "cc-by"
    assert done["V4"]["status"] == "transcript_only"

    kept = v._load_transcripts()
    assert set(kept) == {"V1", "V2", "V4"}
    assert kept["V1"]["license"] == "standard"


def test_rawtext_prefers_whole_transcript_over_spans(tmp_path, monkeypatch):
    art = tmp_path / "artifacts"
    (art / "video_harvest").mkdir(parents=True)
    monkeypatch.setattr(rp, "ART", str(art))
    monkeypatch.setattr(rp.dataset_registry, "pull_log", lambda *a, **k: False)
    _write_jsonl(art / "video_harvest" / "transcripts.jsonl", [
        {"video": "A", "license": "standard", "text": PROSE * 10},
    ])
    _write_jsonl(art / "video_harvest" / "videos_processed.jsonl", [
        {"video": "A", "rows": [{"comment": "span that must NOT be yielded "
                                            "since the whole text exists"}]},
        {"video": "B", "rows": [{"comment": "the bishop pair gives a lasting "
                                            "advantage in this endgame"}]},
    ])
    docs = dict(rp.iter_video_docs())
    assert set(docs) == {"A", "B"}
    assert "span that must NOT" not in docs["A"]
    assert len(docs["A"]) > 500  # whole transcript, not spans
