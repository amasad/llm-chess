# Unstructured commentary supply: the raw lane becomes the primary source

**Outcome: the raw slice grew 3.29x to 67.05M tokens, lifting the repeat-free
8% blend ceiling from a 2.04M-row corpus to a 4.64M-row corpus. Zero API
spend, 4.2 minutes of build time.** The curated prose sources are now measured
dry; the remaining headroom was inspected and deliberately rejected on quality.

## Why this exists

`COMMENTARY_SUPPLY.md` measured the *structured* commentary lane dry at 163,318
unique rows, which caps a repeat-free 8% blend at a 2.04M-row corpus. The
structured lane is not merely exhausted, it is largely *already consumed*: the
champion lineage has seen ~98% of it. That once made a genuinely fresh CoT
slice the scale lane's one untested escape hatch; the preregistered
[`FRESHCONT` experiment](FRESHCONT_VERDICT.md) has now tested it and failed,
so fresh commentary supply no longer reopens refresh-style continuation as a
strength mechanism.

`RAWTEXT_VERDICT.md` had already established the enabling result: raw prose
regularises terse strength as well as structured rows (MATCH), which is why
`COT_FILL=raw` is the default overflow. So the supply question moves entirely
to the unstructured lane, where alignment, the games index, the NAG filter and
the Stockfish gate -- every stage that destroys yield in the structured
pipeline -- simply do not apply.

## Where the supply turned out to be

Not in a crawl. The same HuggingFace repository the annotated-PGN shards come
from (`Waterhorse/chess_data`) carries several subsets of human chess *prose*
that no version of this lane had ever touched. They cost one download each.

| source | MB | documents | rows | tokens | new vs v3 | mine time | tokens/MB |
|---|---:|---:|---:|---:|---:|---:|---:|
| video (transcripts) | — | 754 | 7,435 | 4,495,255 | 0 | 8s | — |
| pgn (annotated comments) | — | 35,786 | 29,933 | 15,877,015 | 0 | 52s | — |
| web_stackexchange | 30.3 | 8,269 | 10,277 | 5,456,188 | 10,277 | 18s | 180,072 |
| web_wikipedia | 40.4 | 11,048 | 14,246 | 7,703,372 | 14,246 | 24s | 190,678 |
| web_chessable | 7.0 | 19,869 | 15,786 | 8,573,454 | 15,786 | 32s | 1,224,779 |
| web_reddit | 286.8 | 67,302 | 46,691 | 24,944,096 | 46,691 | 113s | 86,974 |
| **total (`rawtext_chunks_v4`)** | **364.5** | **142,828** | **124,368** | **67,049,380** | **87,000** | **4.2 min** | |

`web_chessable` is the standout on yield per byte -- 1.22M tokens/MB, 14x
Reddit -- because it is dense forum prose with no markup. Reddit is the volume
source and is the reason the total cleared 67M.

**The lane is measured dry, not budget-stopped.** The build was given a
72,000,000-token budget and returned 67,049,380: Reddit, mined last, ran out
with 29.9M of budget still unspent. That is the difference between a ceiling
and a cap -- `rawtext_chunks_v3` looked like a 20.4M ceiling but was simply
everything its two sources held.

## What was rejected, and why

Roughly 10.5 GB of the repository was left on the table **after reading
samples**, not skipped unexamined:

| subset | size | verdict |
|---|---:|---|
| `redpajama`, `c4`, `oscar`, `pile` | 10.5 GB | chess-*filtered* general web crawl with a high false-positive rate. A 3-document sample held one chess blog post, one review of *The Queen's Gambit*, and one Ukrainian tax story containing no chess at all. |
| `chess_modeling` | 941 MB | templated "given this FEN and this UCI move, what is the SAN" drills. Synthetic, and not commentary. |
| `pro_player` | 366 MB | raw PGN movetext from pgnmentor -- which is what the terse slice already is. |
| `ccrl`, `lichess_db_37`, `chess_puzzle` | — | game records, no prose. |

The raw lane earns its place as an English chess-*knowledge* prior. Admitting
general web text would dilute the one property it is for, and would confound
any future comparison against v1-v3. The bulk crawls remain available if a
future scale step needs volume badly enough to pay that price, and a keyword or
classifier re-filter would be the precondition.

## What this buys

Ceiling is `(unique_cot_rows + raw_tokens / 322.8) / 0.08`, where 322.8 is the
blend's own measured mean tokens per structured CoT row.

| supply | repeat-free 8% ceiling |
|---|---:|
| structured only (`commentary_cot_cp15_v9`) | 2,041,475-row corpus |
| structured + `rawtext_chunks_v3` | 2,830,364-row corpus |
| **structured + `rawtext_chunks_v4`** | **4,637,873-row corpus** |

Coverage of the 8% budget by target corpus size:

| corpus | 8% budget | shortfall after structured | raw tokens needed | covered |
|---|---:|---:|---:|---:|
| 2M | 160,000 | 0 | 0 | 100% |
| 3M | 240,000 | 76,682 | 24,752,950 | 100% |
| 4M | 320,000 | 156,682 | 50,576,950 | 100% |
| 5M | 400,000 | 236,682 | 76,400,950 | 88% |

A 5M-row corpus remains 9.4M tokens short. Every production corpus built to
date is 2M rows, which the structured slice alone already covers.

## Verified end to end

Blending a 3M-row corpus (240,000-row budget) against the real slices:

```
fill_strategy: raw          unique_cot_rows: 163,318
shortfall_rows: 76,682      repeats: 1
raw_key: rawtext_chunks_v4  raw_overflow_rows: 45,811
raw_target_tokens: 24,750,151   raw_overflow_tokens: 24,750,412
```

`repeats: 1` is the whole point -- this is the corpus size at which the 5x
scale run silently repeated its commentary rows five times over.

## What did not change

The structured slice (`commentary_cot_cp15_v9`), the 8% dose, the commentary's
position in the corpus, and the quality gate's thresholds are all untouched.
Only supply moved, so v4 stays comparable to every earlier slice.

## Reproducing

```bash
RAWTEXT_VERSION=v4 RAWTEXT_TOKEN_BUDGET=72000000 \
  PYTHONPATH=chess-trainer python -m chess_trainer.rawtext_pipeline
```

Sources, mining order and per-source accounting live in
`chess_trainer/rawtext_pipeline.py` (`WEB_SUBSETS`, `SOURCE_ORDER`). Every
build reports rows, tokens, documents, bytes, wall time and a freshness count
against the prior version (`RAWTEXT_PRIOR`), so the yield table above
regenerates itself.


## v5: the books-only delta (rawlit campaign)

The raw-pretraining campaign (task #522, `RAWLIT_PREREG.md`) needed every
unanchored token the curated lanes can produce, which finally gave the 14
public-domain books a home: unanchored next-token rows need no FEN alignment,
so the dedup that killed the *structured* books lane does not apply.

```
RAWTEXT_VERSION=v5 RAWTEXT_SOURCES=books RAWTEXT_PRIOR=rawtext_chunks_v4 \
  RAWTEXT_TOKEN_BUDGET=0 PYTHONPATH=chess-trainer \
  python -m chess_trainer.rawtext_pipeline
```

Yield: **1,311 chunks / 701,166 tokens** from the 14-book inventory (0.9 min,
0 duplicates vs v4 -- books were never in v4's sources). Small, as the OCR
lane predicted: these books are thin once boilerplate and diagrams are gone.
The rawlit stage corpus is v4 + v5 minus a 2,000-chunk held-out slice; the
supply GO/NO-GO arithmetic lives in `RAWLIT_PREREG.md`.
## Consumption ledger

Raw prose is the only commentary lane with unused rows left, so what has been
*trained on* matters as much as what has been mined. Two runs have consumed
from it:

| run | pool | rows | loss tokens | how it is reproducible |
|---|---|---:|---:|---|
| raw-vs-structured A/B | `rawtext_chunks_v1` | 19,134 | 10,127,043 | seeded shuffle (seed 434) to a recorded token target; `raw_freshness.ab_consumed()` replays it and hard-fails unless it reproduces the counts in `rawtext_results.json` |
| fresh-only 2M continuation | `rawtext_chunks_v4` | 94,901 | 51,155,919 | `raw_freshness.fresh_rows("rawtext_chunks_v4", [ab_consumed()])` -- the run took the entire fresh remainder, in pool order |

The versions are cumulative supersets, so "fresh" is never a property of a
file: of the A/B's 19,134 rows only 18,237 survive into v4 under the pipeline's
own row key, because 897 were re-chunked. A key-only filter therefore hands
back text the model has already seen. Exclusion is done at **source-document**
level (the `docs` provenance every row carries), which drops a further 11,230
v4 rows and leaves 94,901 genuinely unused ones:

```
pgn 776 | video 7,125 | web_chessable 15,786 | web_reddit 46,691
web_stackexchange 10,277 | web_wikipedia 14,246
```

**The lane is now spent at v4.** A future run either mines a v5 or accepts
repeats. Both consumed sets above are reproducible from code plus recorded
numbers, so a v5 build can exclude them without a stored row list.
