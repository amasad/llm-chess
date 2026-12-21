# Commentary supply: the measured ceiling

_Generated 2026-08-08 by `chess_trainer.commentary_supply_report`._

## Why this exists

The 5x scale corpus blended 8% commentary CoT into 10,000,000 rows from a slice of ~162,889 unique rows. It did that **per shard**: five 2M-row shards, each with a 160,000-row budget that unique supply covered, so every shard truthfully reported `fill=unique, repeats=1, shortfall=0` -- while the same rows went into all five. The trainer saw each commentary row about five times, and no per-call check could have noticed, because no single call repeated anything. That makes every scale point after it ambiguous: a data effect and a repetition effect are the same number.

Two things had to change: **supply**, and a **guard** that makes a shortfall impossible to walk past quietly. This note records the supply that was actually achieved and where it came from.

## Result

| | rows | repeat-free corpus at 8% |
|---|---:|---:|
| before (v8) | 162,889 | 2,036,112 |
| after (`commentary_cot_cp15_v9`) | 163,318 | 2,041,475 |
| target | 800,000 | 10,000,000 |
| stretch | 1,600,000 | 20,000,000 |

**Target not met: 163,318 of 800,000.** This is the measured ceiling of the live lanes, not a stopping point chosen for convenience -- the funnel and yield table below show where the material goes. Plan corpora against **2,041,475 rows** for a repeat-free 8% blend; past that, the repeat-factor guard in `cot_blend` will stop the build and say so.

## Where material is lost

Every stage is counted, per lane and per source. The spine (bold) is material surviving; everything else is a leak.

### baseline -- the source used through v8 (ChessGPT annotated-PGN shards), re-run through the instrumented gate

### Funnel -- baseline

| stage | count | survival |
|---|---:|---:|
| **docs_seen** | 87,912 |  |
| **games_seen** | 87,912 | 100.0% |
| games_variant | 1,250 | -1.4% |
| games_illegal | 8 | -0.0% |
| **games_parsed** | 86,654 | 98.6% |
| **games_annotated** | 65,201 | 75.2% |
| **moves_seen** | 4,101,945 | 6291.2% |
| **comments_seen** | 609,238 | 14.9% |
| reject_nag | 94,402 | -15.5% |
| reject_length | 175,500 | -28.8% |
| reject_nonascii | 978 | -0.2% |
| reject_chatter | 1,470 | -0.2% |
| reject_no_position_ref | 87,491 | -14.4% |
| **candidates** | 249,397 | 40.9% |
| dedup_within_run | 46,391 | -18.6% |
| **unique_candidates** | 203,006 | 81.4% |

### archives -- the annotated archives believed to be untouched -- measured here to be the same upstream corpus as the baseline

### Funnel -- archives

| stage | count | survival |
|---|---:|---:|
| **games_seen** | 87,913 |  |
| games_variant | 1,250 | -1.4% |
| games_illegal | 8 | -0.0% |
| **games_parsed** | 86,655 | 98.6% |
| **games_annotated** | 65,282 | 75.3% |
| **moves_seen** | 4,108,107 | 6292.9% |
| **comments_seen** | 609,780 | 14.8% |
| reject_nag | 94,442 | -15.5% |
| reject_length | 175,640 | -28.8% |
| reject_nonascii | 1,140 | -0.2% |
| reject_chatter | 1,470 | -0.2% |
| reject_no_position_ref | 87,541 | -14.4% |
| **candidates** | 249,547 | 40.9% |
| dedup_within_run | 46,447 | -18.6% |
| **unique_candidates** | 203,091 | 81.4% |

### merge -- merge + dedup vs every earlier version + engine grading

### Funnel -- merge

| stage | count | survival |
|---|---:|---:|
| dedup_within_run | 203,374 |  |
| **unique_candidates** | 102,381 |  |
| **kept** | 429 | 0.4% |
| dedup_vs_prior_versions | 102,824 | -23968.3% |
| grade_cp_reject | 101,951 | -23764.8% |
| grade_unscorable | 1 | -0.2% |
| lane_candidates | 408,579 | -95239.9% |

## Per-source yield

What each archive actually paid into the final slice. `keep rate` is kept / candidates -- the fraction of gate-passing rows that survived dedup and engine grading.

| source | games/videos | candidates | new after dedup | kept | keep rate | share of new rows |
|---|---:|---:|---:|---:|---:|---:|
| `lichess_crawl` | 0 | 878 | 878 | 361 | 41.12% | 84.1% |
| `chessclip_lichess_studies` | 0 | 34,430 | 11,405 | 67 | 0.59% | 15.6% |
| `chessclip_gameknot` | 0 | 156,255 | 84,680 | 1 | 0.00% | 0.2% |
| `chessclip_pgnlib` | 0 | 7,802 | 3,283 | 0 | 0.00% | 0.0% |
| `chessclip_pathtochessmastery` | 0 | 4,695 | 1,951 | 0 | 0.00% | 0.0% |
| `video` | 0 | 173 | 173 | 0 | 0.00% | 0.0% |
| `baseline` | 0 | 101,239 | 11 | 0 | 0.00% | 0.0% |
| `?` | 0 | 0 | 0 | 0 | -- | 0.0% |
| `chessgpt_annotated` | 0 | 203,006 | 0 | 0 | -- | 0.0% |

## Why the archives paid nothing: it is one corpus, not two

The plan assumed this lane was *source*-limited -- two shards of one Hugging Face dataset consumed, eleven sibling subsets untouched. That premise is false, and measuring it is the main result of this pass.

The sibling collection was downloaded and mined in full. Its candidate positions overlap the already-consumed source by **99.9%** (202,974 of 203,091 shared FENs), and for shared positions the comment text is byte-identical in 361 of 400 sampled rows. The reason is direct: the ChessGPT `annotated_pgn` shards *are* the ChessCLIP annotated-PGN export repackaged as JSONL -- the shards contain 12,770 gameknot references against the sibling's 12,768 gameknot games, plus the same Lichess studies. Every slice since v2 has already been mining the whole collection.

Re-walked end to end as a final check, the ChessCLIP export's 12,769 gameknot PGNs parse to 12,762 annotated games carrying 349,544 comments; 173,278 clear the frozen quality gate and 156,254 are unique by FEN. **Zero** of them are new against every existing slice version -- not 99.9% overlap but 100.0%. The archive is a strict subset of what the pipeline already reads, so it is not worth re-downloading.

That is why grading collapsed. Splitting either lane's candidates by whether the position is already in the slice:

| candidate group | sampled | kept at cp<=15 | median cp-loss |
|---|---:|---:|---:|
| already in the slice | 200 | 195 (97.5%) | 0 |
| **not** in the slice | 200 | **0 (0.0%)** | 56 |

The positions these sources can supply that clear the frozen cp<=15 gate are *already harvested*. What remains after dedup is the previously-rejected residue, and it grades accordingly: **429 of 102,381** merged candidates survived (0.42%). This lane is not source-limited and it is not gate-limited -- at the gate's fixed threshold it is **exhausted**. Growing it needs genuinely new annotated *games*, not new packagings of the same ones.

### Confirmed upstream: the public release is a subset

The dataset's paper (*ChessGPT: Bridging Policy Learning and Language Modeling*, arXiv:2306.09200, section 3.3) states the annotated-game collection was amassed "from seven sources, five of which are collected from the internet while the rest two are commercial datasets", totalling **245K annotated games with 1.3M board-language pairs**.

The funnel above measures what the public shards actually contain: **65,201 annotated games** carrying **609,238 comments**. That is ~27% of the paper's games and ~47% of its board-language pairs. The two commercial sources were never released, so the exhaustion measured here is a property of the *release*, not of our gate -- there is no unmined corner of this repository left to find, and the missing ~180K games are not obtainable from it at any price we would pay for a hobby project. Treat the annotated-PGN lane as closed upstream, not merely locally.

The dataset card states the withholding outright: "Because of the legal issue, for ChessGPT dataset, we do not open-source the chess-book, chess-forum, chess-blog, and Youtube transcript datasets. And for ChessCLIP dataset, we do not open-source two commercial annotated datasets we use." So four further subsets listed in the paper's statistics table do not exist in the release either -- including the **83K-video / 0.98 GB YouTube transcript set**. Our own books lane independently reached the same dead end by measurement.

## The games index and the video lane

The video lane's binding constraint was never the transcript gate -- it was the ground-truth index. A spoken move can only become a row if the game being discussed is in the index, and the previous index held ~20,700 games, almost all Lichess studies and broadcast rounds, i.e. exactly the games analysis channels do *not* cover.

The index now holds **3,193,561 games** across **2,338,459 player pairs**, backed by SQLite rather than one in-memory JSON document.

| index source | games |
|---|---:|
| `twic` | 3,196,494 |
| `chessgpt_annotated` | 22,433 |
| `chessclip_lichess_studies` | 18,320 |
| `chessclip_gameknot` | 5,657 |
| `chessclip_pgnlib` | 2,714 |
| `lichess_broadcast` | 230 |
| `lichess_crawl` | 159 |
| `chessclip_pathtochessmastery` | 123 |

Terminal status of every video on the processed log:

| status | videos | share |
|---|---:|---:|
| `no_game_match` | 383 | 49.4% |
| `align_failed` | 140 | 18.1% |
| `no_transcript` | 131 | 16.9% |
| `aligned` | 66 | 8.5% |
| `transcript_only` | 54 | 7.0% |
| `transcript_blocked` | 1 | 0.1% |

`no_game_match` + `transcript_only` (the same failure: no game to align to) is **56.4%** of 775 videos, against 371/622 = 59.6% before this pass.

Transcripts retained (raw-prose lane supply, kept regardless of alignment): **754**.

### Was the index actually the constraint?

Measured directly, read-only: the title-match step was re-run against the grown index for the **449** videos the small index had dropped.

| | value |
|---|---:|
| index before / after | 20,700 / 3,193,561 games |
| previously unmatched videos | 449 |
| now matched | 50 |
| **rematch rate** | **11.1%** |
| of those, aligned to rows | 13/29 (44.8%) |

**A 154x larger index rescues about 11% of `no_game_match`.** The index was worth building -- it is permanent infrastructure and it did lift the lane -- but it is not the binding constraint the plan assumed. Of the videos still unmatched, 251 nominally carry two or more surnames, but sampling shows that count is inflated by false-positive surnames (`round`, `best`, `black`, `opening`, `blitz`). The real limit is that analysis video titles usually do not identify one specific game.


## Never pay for the same grading twice

The v9 merge spent ~25 minutes of Stockfish time on 102,381 positions and kept 429 (0.42%). Nearly all of those rejects had been graded and rejected before -- but the merge only deduped against the *kept* rows inside registered slices, so every previously-rejected position was re-bought at full price.

The merge now consults the **union of every prior graded log** (all `log:commentary_cot_graded_*` mirrors, rejects included -- currently ~102,858 distinct FENs) before scheduling anything for Stockfish. Positions with a recorded `cp_loss` are reused directly under the same frozen gate; only genuinely never-scored positions are graded. The funnel counts the skips as `prior_graded_kept` / `prior_graded_rejected`, so both the money saved and the "is this source actually new?" question are readable straight off the report: a source whose candidates land almost entirely in `prior_graded_rejected` is the exhausted residue, at zero grading cost to find out.

## The guard

`cot_blend.check_repeat_factor` counts **campaign-wide structured emission**, not per-call repeats: how many rows drawn from the CoT slice the whole training run will show the model, divided by the slice's unique supply. Shards of one corpus are attributed to one campaign (the corpus path with a trailing `.shardN` stripped), each part keyed by its own path so a rebuilt shard replaces rather than double-counts. Above `COT_MAX_REPEAT_FACTOR` (default 2.0) the build stops and prints the arithmetic and the options.

Replaying the 5x scale run against the guard, it refuses at shard 2 (480,000 rows shown / 162,687 unique = 2.95x) instead of finishing all five shards at ~4.9x in silence.

## Lanes

| lane | status |
|---|---|
| annotated PGN archives | **saturated** -- the sibling collection is the same upstream corpus already mined since v2; new positions that clear the gate are essentially gone |
| video transcripts | **live, but index was not the lever** -- a 154x index bought an 11% rematch; titles rarely name one game |
| public-domain books | closed (six usable survivors; yield dies to position dedup, not access) |
| synthetic / frontier-model commentary | closed (four negative results including a chess-playing model, plus self-distilled) |
