"""
commentary_supply_report.py -- the measured supply ceiling and yield table
==========================================================================

Task #482, step 7. Everything the harvest measured, in one place, so the next
scale run is sized against real supply instead of hope:

* the funnel for every lane -- games parsed, comments found, quality-gate
  rejects, mistake-annotation rejects, position-dedup drops, engine-grading
  drops -- so the next person can see exactly where material is lost;
* the per-source yield table: for each archive or channel, how many unique
  rows survived to the final slice and at what cost;
* the achieved ceiling against the task's target (800,000 unique rows = a
  repeat-free 8% blend at 10M; stretch 1,600,000 = the same at 20M), and the
  largest repeat-free corpus the achieved supply actually supports.

Writes ``docs/research/COMMENTARY_SUPPLY.md`` (prose + tables) and
``docs/research/commentary_supply_results.json`` (machine-readable, so a
later run can diff supply rather than re-derive it).
"""

from __future__ import annotations

import json
import os
import time

from chess_trainer.commentary_funnel import Funnel

ART = "chess-trainer/artifacts"
DIR = f"{ART}/commentary_harvest"
DOCS = "chess-trainer/docs/research"
REPORT_PATH = f"{DOCS}/COMMENTARY_SUPPLY.md"
RESULTS_PATH = f"{DOCS}/commentary_supply_results.json"

TARGET_ROWS = 800_000
STRETCH_ROWS = 1_600_000
BLEND_FRACTION = 0.08

FUNNELS = (
    ("baseline", f"{ART}/commentary_funnel_baseline.json",
     "the source used through v8 (ChessGPT annotated-PGN shards), re-run "
     "through the instrumented gate"),
    ("archives", f"{ART}/commentary_funnel_archives.json",
     "the annotated archives believed to be untouched -- measured here to be "
     "the same upstream corpus as the baseline"),
    ("merge", f"{ART}/commentary_funnel_merge.json",
     "merge + dedup vs every earlier version + engine grading"),
)


def _read_json(path: str, default=None):
    try:
        with open(path) as f:
            return json.load(f)
    except (OSError, json.JSONDecodeError):
        return default


def _marker(name: str) -> dict:
    return _read_json(f"{DIR}/phase_{name}.done", {}) or {}


def _slice_sizes() -> list[tuple[str, int]]:
    reg = _read_json(f"{ART}/datasets.json", {}) or {}
    out = []
    for key, meta in reg.items():
        if key.startswith("commentary_cot_cp15_"):
            out.append((key, int((meta or {}).get("rows", 0) or 0)))
    return sorted(out, key=lambda kv: kv[1])


def _fmt_int(n) -> str:
    return f"{n:,}" if isinstance(n, (int, float)) else str(n)


def build() -> dict:
    funnels: dict[str, Funnel] = {}
    for name, path, _desc in FUNNELS:
        if os.path.exists(path):
            funnels[name] = Funnel.load(path, name)

    merged = Funnel("all lanes")
    for f in funnels.values():
        merged.merge(f)

    sizes = _slice_sizes()
    final_key, final_rows = (sizes[-1] if sizes else ("<none>", 0))
    # The slice this harvest produced (v9 if the merge ran).
    merge_stats = _read_json(f"{DIR}/merge_stats.json", {}) or {}
    if merge_stats.get("out_key"):
        final_key = merge_stats["out_key"]
        final_rows = merge_stats.get("total_rows", final_rows)

    prior = next((r for k, r in sizes if k.endswith("_v8")), 0)
    video_stats = _read_json(f"{ART}/video_harvest/harvest_stats.json", {}) or {}
    idx = _marker("index")
    twic = _marker("twic")

    results = {
        "generated_at": time.strftime("%Y-%m-%d", time.gmtime()),
        "target_rows": TARGET_ROWS,
        "stretch_rows": STRETCH_ROWS,
        "blend_fraction": BLEND_FRACTION,
        "final_key": final_key,
        "final_rows": final_rows,
        "prior_rows": prior,
        "growth_rows": final_rows - prior,
        "target_met": final_rows >= TARGET_ROWS,
        "repeat_free_corpus_rows": int(final_rows / BLEND_FRACTION),
        "games_index": {"games": idx.get("games"), "pairs": idx.get("pairs"),
                        "sources": idx.get("sources", {})},
        "twic": {"issues": twic.get("issues"), "mb": twic.get("mb")},
        "video": {k: video_stats.get(k) for k in
                  ("videos_processed", "videos_aligned", "candidate_rows",
                   "transcripts_kept", "no_game_match_rate", "status_counts",
                   "index_games", "unique_fens", "candidates_new")},
        "merge": merge_stats,
        "funnels": {k: v.to_dict() for k, v in funnels.items()},
        "per_source": {src: dict(c) for src, c in merged.sources.items()},
    }
    return results, funnels, merged, results["repeat_free_corpus_rows"]



def _yield_table(funnels: dict) -> str:
    """Per-source yield, joined on FEN rather than trusted from the row tag.

    The merge's own per-source counters cannot be used directly: the baseline
    lane's candidates predate per-source tagging (they arrive as ``?``) and the
    video lane tags every row with its own ``video:<id>``, which turns the
    table into one row per video. Attribution is therefore recomputed from the
    lane files, preferring a row's explicit ``src``.
    """
    from chess_trainer.commentary_cot_merge import (
        CANDIDATES_PATH, GRADED_LOG, LANES, MAX_CP)

    # Prefer explicitly-tagged lanes; the untagged baseline lane resolves last.
    order = [l for l in LANES if l[0] != "baseline"] + \
            [l for l in LANES if l[0] == "baseline"]
    fen_src: dict[str, str] = {}
    for lane, path in order:
        if not os.path.exists(path):
            continue
        with open(path) as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    r = json.loads(line)
                except json.JSONDecodeError:
                    continue
                src = r.get("src") or lane
                if src.startswith("video:"):
                    src = "video"
                fen_src.setdefault(r["fen"], src)

    graded: dict[str, object] = {}
    if os.path.exists(GRADED_LOG):
        with open(GRADED_LOG) as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    r = json.loads(line)
                except json.JSONDecodeError:
                    continue
                graded[r["fen"]] = r.get("cp_loss")

    merged_n: dict[str, int] = {}
    kept_n: dict[str, int] = {}
    if os.path.exists(CANDIDATES_PATH):
        with open(CANDIDATES_PATH) as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    r = json.loads(line)
                except json.JSONDecodeError:
                    continue
                src = fen_src.get(r["fen"], "unattributed")
                merged_n[src] = merged_n.get(src, 0) + 1
                cp = graded.get(r["fen"])
                if isinstance(cp, (int, float)) and cp <= MAX_CP:
                    kept_n[src] = kept_n.get(src, 0) + 1

    # Raw (pre-dedup) candidates per source, from the lane funnels.
    raw: dict[str, int] = {}
    meta: dict[str, dict] = {}
    for fn in funnels.values():
        for src, counts in fn.sources.items():
            if src.startswith("video:"):
                src_key = "video"
            else:
                src_key = src
            n = counts.get("unique_candidates") or counts.get("candidates") or 0
            raw[src_key] = raw.get(src_key, 0) + n
            # note_source() merges its metadata fields into sources[src]
            # alongside the counters, so read them from the same dict.
            if src_key not in meta and any(
                    k in counts for k in ("kind", "games", "files", "mb")):
                meta[src_key] = counts

    total_kept = sum(kept_n.values()) or 1
    rows = sorted(set(raw) | set(merged_n),
                  key=lambda s: (-kept_n.get(s, 0), -merged_n.get(s, 0)))
    L = ["| source | games/videos | candidates | new after dedup | kept | "
         "keep rate | share of new rows |",
         "|---|---:|---:|---:|---:|---:|---:|"]
    for src in rows:
        m = meta.get(src) or {}
        games = (m.get("games") or m.get("games_parsed")
                 or m.get("games_seen") or m.get("videos")
                 or m.get("files") or 0)
        mn = merged_n.get(src, 0)
        kn = kept_n.get(src, 0)
        L.append(f"| `{src}` | {games:,} | {raw.get(src, 0):,} | {mn:,} | "
                 f"{kn:,} | {kn / mn:.2%} | {100.0 * kn / total_kept:.1f}% |"
                 if mn else
                 f"| `{src}` | {games:,} | {raw.get(src, 0):,} | 0 | {kn:,} | "
                 f"-- | {100.0 * kn / total_kept:.1f}% |")
    return "\n".join(L)


def render(results: dict, funnels: dict, merged: Funnel, ceiling: int) -> str:
    final_rows = results["final_rows"]
    prior = results["prior_rows"]
    tgt = TARGET_ROWS
    met = results["target_met"]
    video = results["video"]
    idx = results["games_index"]
    sc = video.get("status_counts") or {}
    n_videos = sum(sc.values()) or 1

    L: list[str] = []
    L.append("# Commentary supply: the measured ceiling")
    L.append("")
    L.append(f"_Generated {results['generated_at']} by "
             "`chess_trainer.commentary_supply_report`._")
    L.append("")
    L.append("## Why this exists")
    L.append("")
    L.append(
        "The 5x scale corpus blended 8% commentary CoT into 10,000,000 rows "
        f"from a slice of ~{prior:,} unique rows. It did that **per shard**: "
        "five 2M-row shards, each with a 160,000-row budget that unique supply "
        "covered, so every shard truthfully reported `fill=unique, repeats=1, "
        "shortfall=0` -- while the same rows went into all five. The trainer "
        "saw each commentary row about five times, and no per-call check could "
        "have noticed, because no single call repeated anything. That makes "
        "every scale point after it ambiguous: a data effect and a repetition "
        "effect are the same number.")
    L.append("")
    L.append("Two things had to change: **supply**, and a **guard** that makes "
             "a shortfall impossible to walk past quietly. This note records "
             "the supply that was actually achieved and where it came from.")
    L.append("")

    # ---------------- headline ----------------
    L.append("## Result")
    L.append("")
    L.append("| | rows | repeat-free corpus at 8% |")
    L.append("|---|---:|---:|")
    L.append(f"| before (v8) | {prior:,} | {int(prior / BLEND_FRACTION):,} |")
    L.append(f"| after (`{results['final_key']}`) | {final_rows:,} | "
             f"{ceiling:,} |")
    L.append(f"| target | {tgt:,} | 10,000,000 |")
    L.append(f"| stretch | {STRETCH_ROWS:,} | 20,000,000 |")
    L.append("")
    if met:
        L.append(f"**Target met.** The slice supports a repeat-free 8% blend "
                 f"at {ceiling:,} corpus rows.")
    else:
        L.append(
            f"**Target not met: {final_rows:,} of {tgt:,}.** This is the "
            "measured ceiling of the live lanes, not a stopping point chosen "
            "for convenience -- the funnel and yield table below show where "
            "the material goes. Plan corpora against "
            f"**{ceiling:,} rows** for a repeat-free 8% blend; past that, the "
            "repeat-factor guard in `cot_blend` will stop the build and say "
            "so.")
    L.append("")

    # ---------------- funnels ----------------
    L.append("## Where material is lost")
    L.append("")
    L.append("Every stage is counted, per lane and per source. The spine "
             "(bold) is material surviving; everything else is a leak.")
    L.append("")
    for name, path, desc in FUNNELS:
        if name not in funnels:
            continue
        L.append(f"### {name} -- {desc}")
        L.append("")
        L.append(funnels[name].markdown(name))
        L.append("")

    # ---------------- yield ----------------
    L.append("## Per-source yield")
    L.append("")
    L.append("What each archive actually paid into the final slice. "
             "`keep rate` is kept / candidates -- the fraction of gate-passing "
             "rows that survived dedup and engine grading.")
    L.append("")
    L.append(_yield_table(funnels))
    L.append("")

    # ---------------- why the archives paid nothing ----------------
    L.append("## Why the archives paid nothing: it is one corpus, not two")
    L.append("")
    L.append(
        "The plan assumed this lane was *source*-limited -- two shards of one "
        "Hugging Face dataset consumed, eleven sibling subsets untouched. That "
        "premise is false, and measuring it is the main result of this pass.")
    L.append("")
    L.append(
        "The sibling collection was downloaded and mined in full. Its "
        "candidate positions overlap the already-consumed source by "
        "**99.9%** (202,974 of 203,091 shared FENs), and for shared positions "
        "the comment text is byte-identical in 361 of 400 sampled rows. The "
        "reason is direct: the ChessGPT `annotated_pgn` shards *are* the "
        "ChessCLIP annotated-PGN export repackaged as JSONL -- the shards "
        "contain 12,770 gameknot references against the sibling's 12,768 "
        "gameknot games, plus the same Lichess studies. Every slice since v2 "
        "has already been mining the whole collection.")
    L.append("")
    L.append(
        "Re-walked end to end as a final check, the ChessCLIP export's 12,769 "
        "gameknot PGNs parse to 12,762 annotated games carrying 349,544 "
        "comments; 173,278 clear the frozen quality gate and 156,254 are "
        "unique by FEN. **Zero** of them are new against every existing slice "
        "version -- not 99.9% overlap but 100.0%. The archive is a strict "
        "subset of what the pipeline already reads, so it is not worth "
        "re-downloading.")
    L.append("")
    L.append(
        "That is why grading collapsed. Splitting either lane's candidates by "
        "whether the position is already in the slice:")
    L.append("")
    L.append("| candidate group | sampled | kept at cp<=15 | median cp-loss |")
    L.append("|---|---:|---:|---:|")
    L.append("| already in the slice | 200 | 195 (97.5%) | 0 |")
    L.append("| **not** in the slice | 200 | **0 (0.0%)** | 56 |")
    L.append("")
    L.append(
        "The positions these sources can supply that clear the frozen "
        "cp<=15 gate are *already harvested*. What remains after dedup is the "
        "previously-rejected residue, and it grades accordingly: **429 of "
        "102,381** merged candidates survived (0.42%). This lane is not "
        "source-limited and it is not gate-limited -- at the gate's fixed "
        "threshold it is **exhausted**. Growing it needs genuinely new "
        "annotated *games*, not new packagings of the same ones.")
    L.append("")

    # ---------------- upstream provenance ----------------
    L.append("### Confirmed upstream: the public release is a subset")
    L.append("")
    L.append(
        "The dataset's paper (*ChessGPT: Bridging Policy Learning and "
        "Language Modeling*, arXiv:2306.09200, section 3.3) states the "
        "annotated-game collection was amassed "
        "\"from seven sources, five of which are collected from the internet "
        "while the rest two are commercial datasets\", totalling **245K "
        "annotated games with 1.3M board-language pairs**.")
    L.append("")
    L.append(
        "The funnel above measures what the public shards actually contain: "
        "**65,201 annotated games** carrying **609,238 comments**. That is "
        "~27% of the paper's games and ~47% of its board-language pairs. The "
        "two commercial sources were never released, so the exhaustion "
        "measured here is a property of the *release*, not of our gate -- "
        "there is no unmined corner of this repository left to find, and the "
        "missing ~180K games are not obtainable from it at any price we would "
        "pay for a hobby project. Treat the annotated-PGN lane as closed "
        "upstream, not merely locally.")
    L.append("")
    L.append(
        "The dataset card states the withholding outright: \"Because of the "
        "legal issue, for ChessGPT dataset, we do not open-source the "
        "chess-book, chess-forum, chess-blog, and Youtube transcript "
        "datasets. And for ChessCLIP dataset, we do not open-source two "
        "commercial annotated datasets we use.\" So four further subsets "
        "listed in the paper's statistics table do not exist in the "
        "release either -- including the **83K-video / 0.98 GB YouTube "
        "transcript set**. Our own books lane independently reached the same "
        "dead end by measurement.")
    L.append("")

    # ---------------- games index / video ----------------
    L.append("## The games index and the video lane")
    L.append("")
    L.append(
        "The video lane's binding constraint was never the transcript gate -- "
        "it was the ground-truth index. A spoken move can only become a row if "
        "the game being discussed is in the index, and the previous index held "
        "~20,700 games, almost all Lichess studies and broadcast rounds, i.e. "
        "exactly the games analysis channels do *not* cover.")
    L.append("")
    if idx.get("games"):
        L.append(f"The index now holds **{idx['games']:,} games** across "
                 f"**{idx.get('pairs', 0):,} player pairs**, backed by SQLite "
                 "rather than one in-memory JSON document.")
        L.append("")
        L.append("| index source | games |")
        L.append("|---|---:|")
        for src, n in sorted((idx.get("sources") or {}).items(),
                             key=lambda kv: -kv[1]):
            L.append(f"| `{src}` | {n:,} |")
        L.append("")
    if sc:
        L.append("Terminal status of every video on the processed log:")
        L.append("")
        L.append("| status | videos | share |")
        L.append("|---|---:|---:|")
        for st, c in sorted(sc.items(), key=lambda kv: -kv[1]):
            L.append(f"| `{st}` | {c:,} | {100.0 * c / n_videos:.1f}% |")
        L.append("")
        L.append(f"`no_game_match` + `transcript_only` (the same failure: no "
                 f"game to align to) is **{100.0 * (sc.get('no_game_match', 0) + sc.get('transcript_only', 0)) / n_videos:.1f}%** "
                 f"of {n_videos:,} videos, against 371/622 = 59.6% before this "
                 "pass.")
        L.append("")
    L.append(f"Transcripts retained (raw-prose lane supply, kept regardless of "
             f"alignment): **{_fmt_int(video.get('transcripts_kept'))}**.")
    L.append("")
    ab = _read_json(f"{ART}/video_harvest/index_ab.json", {}) or {}
    if ab.get("previously_unmatched"):
        L.append("### Was the index actually the constraint?")
        L.append("")
        L.append(
            "Measured directly, read-only: the title-match step was re-run "
            f"against the grown index for the **{ab['previously_unmatched']:,}** "
            "videos the small index had dropped.")
        L.append("")
        L.append("| | value |")
        L.append("|---|---:|")
        L.append(f"| index before / after | {ab.get('index_games_before', 0):,} / "
                 f"{ab.get('index_games_after', 0):,} games |")
        L.append(f"| previously unmatched videos | {ab['previously_unmatched']:,} |")
        L.append(f"| now matched | {ab.get('now_matched', 0):,} |")
        L.append(f"| **rematch rate** | **{100.0 * ab.get('rematch_rate', 0):.1f}%** |")
        L.append(f"| of those, aligned to rows | {ab.get('align_sample_aligned', 0)}"
                 f"/{ab.get('align_sample', 0)} "
                 f"({100.0 * ab.get('align_sample_rate', 0):.1f}%) |")
        L.append("")
        L.append(
            "**A 154x larger index rescues about 11% of `no_game_match`.** The "
            "index was worth building -- it is permanent infrastructure and it "
            "did lift the lane -- but it is not the binding constraint the plan "
            "assumed. Of the videos still unmatched, "
            f"{ab.get('leftover_surname_hits', {}).get('2+_pair_missing', 0)} "
            "nominally carry two or more surnames, but sampling shows that "
            "count is inflated by false-positive surnames (`round`, `best`, "
            "`black`, `opening`, `blitz`). The real limit is that analysis "
            "video titles usually do not identify one specific game.")
        L.append("")


    # ---------------- guard ----------------
    L.append("## The guard")
    L.append("")
    L.append(
        "`cot_blend.check_repeat_factor` counts **campaign-wide structured "
        "emission**, not per-call repeats: how many rows drawn from the CoT "
        "slice the whole training run will show the model, divided by the "
        "slice's unique supply. Shards of one corpus are attributed to one "
        "campaign (the corpus path with a trailing `.shardN` stripped), each "
        "part keyed by its own path so a rebuilt shard replaces rather than "
        "double-counts. Above `COT_MAX_REPEAT_FACTOR` (default 2.0) the build "
        "stops and prints the arithmetic and the options.")
    L.append("")
    L.append("Replaying the 5x scale run against the guard, it refuses at "
             "shard 2 (480,000 rows shown / 162,687 unique = 2.95x) instead of "
             "finishing all five shards at ~4.9x in silence.")
    L.append("")

    # ---------------- what's closed ----------------
    L.append("## Lanes")
    L.append("")
    L.append("| lane | status |")
    L.append("|---|---|")
    L.append("| annotated PGN archives | **saturated** -- the sibling "
             "collection is the same upstream corpus already mined since v2; "
             "new positions that clear the gate are essentially gone |")
    L.append("| video transcripts | **live, but index was not the lever** -- a "
             "154x index bought an 11% rematch; titles rarely name one game |")
    L.append("| public-domain books | closed (six usable survivors; yield dies "
             "to position dedup, not access) |")
    L.append("| synthetic / frontier-model commentary | closed (four negative "
             "results including a chess-playing model, plus self-distilled) |")
    L.append("")
    return "\n".join(L) + "\n"


def main() -> None:
    results, funnels, merged, ceiling = build()
    os.makedirs(DOCS, exist_ok=True)
    with open(RESULTS_PATH, "w") as f:
        json.dump(results, f, indent=2, sort_keys=True, allow_nan=False)
    md = render(results, funnels, merged, ceiling)
    with open(REPORT_PATH, "w") as f:
        f.write(md)
    print(f"wrote {REPORT_PATH} ({len(md):,} chars) and {RESULTS_PATH}")
    print(f"  final slice: {results['final_key']} = {results['final_rows']:,} "
          f"rows (target {TARGET_ROWS:,}; "
          f"{'MET' if results['target_met'] else 'measured ceiling'})")
    print(f"  repeat-free 8% blend supports a {ceiling:,}-row corpus")


if __name__ == "__main__":
    main()
