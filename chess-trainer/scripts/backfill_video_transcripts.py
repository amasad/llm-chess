"""Chunked transcript backfill: retain whole transcripts outside a full harvest.

Covers two supplies the harvester itself will keep going forward:
1. Videos already in the processed log whose transcript was thrown away
   before retention existed -- ``aligned``/``align_failed`` (fetched once,
   discarded) and, since the license switch, ``no_game_match`` (never
   fetched because the game-title gate ran first).
2. The big standard-license channels (``commentary_cot_video.SEED_CHANNELS``,
   GothamChess etc.) -- enumerated directly, transcript fetched, retained
   with a per-video license tag. Project decision Aug 2026: non-commercial /
   educational, mixed licensing approved, datasets not for redistribution.

Resumable and chunk-friendly: already-retained ids are skipped via the
transcripts log; fetch misses are cached locally so re-runs don't hammer the
same no-transcript videos; the same 15-consecutive-blocks abort as the
harvester. License lookup (watch page) happens only after a transcript is
actually obtained, so blocked/missing videos cost one request, not two.

Run: PYTHONPATH=chess-trainer python chess-trainer/scripts/backfill_video_transcripts.py
"""
import json
import os
import socket
from concurrent.futures import ThreadPoolExecutor
from concurrent.futures import TimeoutError as FutTimeout

from chess_trainer import commentary_cot_video as v
from chess_trainer import dataset_registry

MISS_CACHE = f"{v.DIR}/backfill_misses.json"

# The transcript library issues requests without a timeout; a single dead
# TCP connection can hang the whole run forever (watchdog lesson: never
# block on a raw network call). Belt: default socket timeout. Braces: run
# each fetch on a worker thread and abandon it if it exceeds FETCH_TIMEOUT.
socket.setdefaulttimeout(45)
FETCH_TIMEOUT = 240  # legit worst case: block backoff 90s + firecrawl 120s

_pool = ThreadPoolExecutor(max_workers=1)


def fetch_with_watchdog(vid: str):
    global _pool
    fut = _pool.submit(v.fetch_transcript, vid)
    try:
        return fut.result(FETCH_TIMEOUT)
    except FutTimeout:
        print(f"  watchdog: fetch for {vid} hung >{FETCH_TIMEOUT}s -- "
              "abandoning thread, moving on (stays retryable)")
        _pool = ThreadPoolExecutor(max_workers=1)  # leak the stuck worker
        return None, "hung"


def _load_misses() -> dict[str, str]:
    if os.path.exists(MISS_CACHE):
        try:
            with open(MISS_CACHE) as f:
                return json.load(f)
        except (OSError, json.JSONDecodeError):
            return {}
    return {}


def _save_misses(m: dict[str, str]) -> None:
    with open(MISS_CACHE, "w") as f:
        json.dump(m, f, indent=1)


def main() -> None:
    os.makedirs(v.DIR, exist_ok=True)
    dataset_registry.pull_log(v.PROCESSED_NAME, v.PROCESSED_LOG)
    dataset_registry.pull_log(v.TRANSCRIPTS_NAME, v.TRANSCRIPTS_LOG)
    done = v._load_processed()
    kept = v._load_transcript_ids()
    misses = _load_misses()

    # supply 1: processed-log videos without a retained transcript
    todo: list[tuple[str, str, str]] = []
    for vid, r in done.items():
        if r.get("status") in ("aligned", "align_failed", "no_game_match") \
                and vid not in kept and vid not in misses:
            todo.append((vid, r.get("title", ""), r.get("channel", "")))
    n_backlog = len(todo)

    # supply 2: big-channel seeds (skip anything known from supply 1)
    seen = {t[0] for t in todo}
    for chan_url in v.SEED_CHANNELS:
        for vid, title, _ in v.channel_videos(chan_url):
            if vid not in kept and vid not in misses and vid not in seen:
                seen.add(vid)
                todo.append((vid, title, chan_url))
    print(f"[backfill] {len(todo)} videos to fetch "
          f"({n_backlog} processed-log backlog, "
          f"{len(todo) - n_backlog} channel seeds; "
          f"{len(kept)} already retained, {len(misses)} cached misses)")

    n_ok = n_miss = blocked_streak = 0
    with open(v.TRANSCRIPTS_LOG, "a") as tlog:
        for i, (vid, title, chan) in enumerate(todo, 1):
            snippets, status = fetch_with_watchdog(vid)
            if not snippets:
                n_miss += 1
                if status in ("blocked", "hung"):
                    blocked_streak += 1
                    print(f"  [{i}/{len(todo)}] {vid}: {status}")
                    if blocked_streak >= 15:
                        print("[backfill] 15 consecutive blocks -- IP cut "
                              "off, stopping early (retryable next run).")
                        break
                else:
                    blocked_streak = 0
                    misses[vid] = status  # authoritative miss: don't retry
                    _save_misses(misses)
                    print(f"  [{i}/{len(todo)}] {vid}: {status}")
                continue
            blocked_streak = 0
            text = v._transcript_text(snippets)
            if not text:
                misses[vid] = "empty"
                _save_misses(misses)
                n_miss += 1
                continue
            cc, _ = v.video_page(vid)  # license tag only, post-success
            tlog.write(json.dumps({
                "video": vid, "title": title, "channel": chan,
                "license": "cc-by" if cc else "standard",
                "text": text}) + "\n")
            tlog.flush()
            n_ok += 1
            print(f"  [{i}/{len(todo)}] {vid}: kept {len(text):,} chars "
                  f"({'cc-by' if cc else 'standard'})")
            if n_ok % 25 == 0:
                dataset_registry.push_log(v.TRANSCRIPTS_NAME, v.TRANSCRIPTS_LOG)
    if n_ok:
        dataset_registry.push_log(v.TRANSCRIPTS_NAME, v.TRANSCRIPTS_LOG)
    print(f"[backfill] done: {n_ok} retained, {n_miss} missed")


if __name__ == "__main__":
    main()
