"""Controlled before/after for the games-index growth.

The video lane's dominant failure was ``no_game_match``: a video whose title
names two players we cannot find a game for is dropped before its transcript
is ever aligned. That failure is a property of the *index*, not of the video,
so growing the index should retire a measurable share of them.

This module measures exactly that, read-only and offline: take the videos that
the log already recorded as ``no_game_match`` / ``transcript_only`` under the
small index, re-run *only* the title-matching step against the current index,
and report how many now resolve to at least one candidate game. No network
calls, no writes to the harvest logs -- it is safe to run while a harvest is in
flight.

Run: ``PYTHONPATH=chess-trainer python -m chess_trainer.commentary_index_ab``
"""
from __future__ import annotations

import json
import os
import time

from chess_trainer import commentary_cot_video as V
from chess_trainer.commentary_games_index import GamesIndex

OUT_PATH = f"{V.ART}/video_harvest/index_ab.json"
BASELINE_PATH = f"{V.ART}/video_harvest/prerun_baseline.json"
# Aligning every rematched video is quadratic-ish and the live harvest is
# already doing it for real; a bounded sample is enough to show the rows are
# there rather than merely that the titles match.
ALIGN_SAMPLE = int(os.environ.get("INDEX_AB_ALIGN_SAMPLE", "60"))


def main() -> None:
    done = V._load_processed()
    transcripts = V._load_transcripts()
    idx = GamesIndex()
    surnames = idx.surnames()
    print(f"[ab] index: {idx.n_games:,} games, {len(idx):,} pairs, "
          f"{len(surnames):,} surnames")
    print(f"[ab] processed log: {len(done):,} videos, "
          f"{len(transcripts):,} retained transcripts")

    unmatched = [r for r in done.values()
                 if r.get("status") in ("no_game_match", "transcript_only")]
    print(f"[ab] previously unmatched: {len(unmatched):,}")

    now_matched = []
    still_unmatched = 0
    for r in unmatched:
        keys = V.match_title(r.get("title", ""), idx, surnames)
        if keys:
            now_matched.append((r, keys))
        else:
            still_unmatched += 1

    n_un = max(len(unmatched), 1)
    print(f"[ab] now resolve to >=1 candidate game: {len(now_matched):,} "
          f"({len(now_matched) / n_un:.1%})")
    print(f"[ab] still unmatched:                  {still_unmatched:,} "
          f"({still_unmatched / n_un:.1%})")

    # Why do the leftovers still fail? ``match_title`` needs TWO index
    # surnames in the title and a game for that pair. Splitting the leftovers
    # by how many surnames their title contains separates "the index is still
    # missing this game" (2+ surnames, no pair) from "this title never named a
    # game at all" (0-1 surnames) -- only the first is fixable by harvesting
    # more games, and the split decides whether that is worth doing.
    import re as _re
    hits_hist: dict[str, int] = {"0": 0, "1": 0, "2+_pair_missing": 0}
    for r in unmatched:
        keys = V.match_title(r.get("title", ""), idx, surnames)
        if keys:
            continue
        words = set(_re.findall(r"[a-z]+", r.get("title", "").lower()))
        n = len(words & surnames)
        hits_hist["0" if n == 0 else "1" if n == 1 else "2+_pair_missing"] += 1
    print("[ab] why the leftovers still fail (surnames found in title):")
    for k in ("0", "1", "2+_pair_missing"):
        v = hits_hist[k]
        print(f"      {k:<18} {v:>5,}  {v / max(still_unmatched, 1):6.1%}")

    # How many of the rematched ones can actually be aligned right now?
    with_text = [(r, k) for r, k in now_matched if r["video"] in transcripts]
    sample = with_text[:ALIGN_SAMPLE] if ALIGN_SAMPLE > 0 else with_text
    aligned = rows_total = 0
    t0 = time.time()
    for r, keys in sample:
        toks = V.tokenize([(transcripts[r["video"]].get("text", ""), 0.0)])
        best = (0, None)
        for key in keys:
            for g in idx[key]:
                m = V.align(g["ucis"], toks)
                if len(m) > best[0]:
                    best = (len(m), (g, m))
        if best[0] >= V.MIN_ALIGNED and best[1]:
            g, m = best[1]
            rows = V.extract_rows(g["ucis"], toks, m)
            aligned += 1
            rows_total += len(rows)
    n_s = max(len(sample), 1)
    print(f"[ab] align sample: {len(sample):,} rematched videos with a "
          f"retained transcript -> {aligned:,} aligned ({aligned / n_s:.1%}), "
          f"{rows_total:,} rows ({time.time() - t0:.0f}s)")

    baseline = {}
    if os.path.exists(BASELINE_PATH):
        try:
            baseline = json.load(open(BASELINE_PATH))
        except (json.JSONDecodeError, OSError):
            baseline = {}

    out = {
        "measured_at": time.time(),
        "note": ("title-match step re-run against the grown index for the "
                 "videos the small index dropped; read-only"),
        "index_games_after": idx.n_games,
        "index_pairs_after": len(idx),
        "index_surnames_after": len(surnames),
        "index_games_before": baseline.get("index_games_before"),
        "baseline_statuses": baseline.get("statuses"),
        "baseline_no_game_match_rate": baseline.get("no_game_match_rate"),
        "previously_unmatched": len(unmatched),
        "now_matched": len(now_matched),
        "still_unmatched": still_unmatched,
        "rematch_rate": round(len(now_matched) / n_un, 4),
        "align_sample": len(sample),
        "align_sample_aligned": aligned,
        "align_sample_rows": rows_total,
        "align_sample_rate": round(aligned / n_s, 4),
        "rematched_with_transcript": len(with_text),
        "leftover_surname_hits": hits_hist,
    }
    os.makedirs(os.path.dirname(OUT_PATH), exist_ok=True)
    json.dump(out, open(OUT_PATH, "w"), indent=2)
    print(f"[ab] wrote {OUT_PATH}")
    idx.close()


if __name__ == "__main__":
    main()
