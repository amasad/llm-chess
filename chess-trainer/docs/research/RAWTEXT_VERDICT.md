# Raw text vs structured commentary as the blend slice (task #434)

**Outcome: MATCH.** **Raw text becomes the overflow source.** Structured commentary stays the default while it is free, but wherever the blend budget outgrows unique supply, raw chunks replace repeat-fill: the repetition ceiling (`COMMREP_VERDICT.md`) stops binding, because raw supply from the same sources is effectively unlimited.

## What was tested

The ~8% CoT slice is a terse-strength regulariser, not an interface anyone asked for. This campaign asks whether its value is the *structure* (move-aligned, NAG/cp-gated, FEN-grounded rows) or the chess *text*, by swapping the slice for raw prose chunks mined from the SAME sources -- no alignment, no gates, no FENs.

- Parent: `commscale5_sft` (`commscale5_sft-3e25da17`), continued from state; 1 epoch, rank 128, batch 128, same shuffle seed (434), arms trained serially.
- Shared terse base: 368,000 rows from `egsweep_eg30_dataset_s400000` with its own CoT rows removed -- **identical rows in both arms**.
- Slice budget matched on **total tokens**: 10,184,307.

## Slice budget (rows differ, tokens match)

| | ctl: commentary-CoT | raw: prose chunks |
|---|---:|---:|
| rows | 32,000 | 19,134 |
| total tokens | 10,184,307 | 10,184,445 |
| loss-bearing tokens | 1,502,863 | 10,127,043 |
| mean tokens/row | 318 | 532 |

A CoT row spends ~85% of its tokens on the repeated board prompt, which is masked out of the loss; at equal total tokens the raw arm therefore sees 6.74x the loss-bearing tokens. The asymmetry favours the raw arm, which is why a LOSE verdict is strong and a BEAT verdict has to be read with it in mind.

Raw slice composition (selected chunks):

| source | chunks | tokens |
|---|---:|---:|
| pgn | 18,236 | 9,698,081 |
| books | 856 | 458,557 |
| video | 42 | 27,807 |

## Wide bench (50+50 games per arm)

| metric | ctl (commentary-CoT) | raw (prose chunks) |
|---|---:|---:|
| sampled match score (PRIMARY) | 0.52 | 0.59 |
| sampled completion | 98% | 94% |
| sampled blunder rate | 17% | 18% |
| sampled severe blunders | 6% | 7% |
| greedy match score | 0.34 | 0.43 |
| greedy completion | 68% | 82% |
| greedy median forfeit ply | 58 | 71 |

## Always-score argmax bench (50 games per arm; the shipped policy)

| metric | ctl (commentary-CoT) | raw (prose chunks) |
|---|---:|---:|
| match score | 0.68 | 0.66 |
| completion | 100% | 100% |
| blunder rate | 19% | 18% |
| severe blunders | 6% | 5% |

Move-quality numbers are survival-confounded: read match and blunder rates next to completion rate and forfeit ply, never alone.

## CoT interface (frozen pack) -- diagnostic, NOT a gate

| metric | ctl (commentary-CoT) | raw (prose chunks) |
|---|---:|---:|
| greedy legal rate | 92% | 0% |
| greedy format ok | 92% | 0% |
| grounded claim rate | 97% | 63% |
| avg reason chars | 368 | 3985 |

The raw arm trains zero CoT rows, so this is the price of dropping the structured slice from a corpus: the explain mode the app ships is routed by exactly these numbers (`explain-quality-routing`).

## Decision

- sampled match (primary): raw - ctl = +0.070 (noise band +-0.14).
- argmax match (shipped policy): raw - ctl = -0.020 (noise band +-0.14).
- sampled completion (survival): raw - ctl = -0.040 (noise band +-0.14).
- every axis inside the noise band -> MATCH.

Noise band: ~2 SE over 50 games = +-0.14 on rates and match score.

## Supply economics

| source | raw chunks | raw tokens |
|---|---:|---:|
| pgn | 29,933 | 15,877,015 |
| books | 1,311 | 701,166 |
| video | 63 | 41,836 |
| **total** | **31,307** | **16,620,017** |

Structured supply from the same sources, for comparison:

| slice | rows |
|---|---:|
| `commentary_cot_cp15_v5` | 162,687 |
| `commentary_cot_cp15_v7` | 162,883 |
| `commentary_cot_cp15_v8` | 162,889 |

The structured corpus is finite and expensive (every row needs a position replay, a NAG/critique filter, a Stockfish grade and a FEN dedup, and a whole book survives as a few thousand rows); the raw corpus above was mined from the same cached sources in about a minute with no engine at all, and is not close to exhausted -- unmatched transcripts and books that fail alignment still count.

## Interactions

- **Commentary blending (`cot-blend-standard`, `COMMREP_VERDICT.md`)** -- the repeat-fill ceiling only binds because structured supply is scarce. Raw overflow removes that ceiling.
- **OCR / alignment lane (`pd-books-ocr`)** -- book yield dies to FEN dedup, not OCR access. Raw text is a cheap top-up, but alignment still carries the default.
- **Explain mode** -- any corpus without the structured slice gives up the CoT interface; see the diagnostic table above before dropping it from production corpora.

## Reproduce

```bash
touch chess-trainer/artifacts/.arm-rawtext   # then restart the launcher
```

Results JSON: `docs/research/rawtext_results.json`. Slice builder: `chess_trainer/rawtext_pipeline.py` (registry key `rawtext_chunks_v1`).

## Promotion gate for the first shortfall-triggered corpus (Aug 2026)

This A/B swapped the FULL slice; the now-default overflow fill
(`COT_FILL=raw` in `chess_trainer/cot_blend.py`) instead produces a
structured+raw **mixture** inside one blend, which no training A/B has
validated. Until one has: a checkpoint whose recorded corpus report shows
`fill_strategy: "raw"` with `raw_overflow_rows > 0` cannot become the served
default. `checkpoints.set_default` fails closed (`RawOverflowGateError`)
until a wide bench (>= 50 games, always-score policy) has been run, compared
against the parent lineage, and recorded:

```bash
python -m chess_trainer.raw_overflow_bench <checkpoint_id> \
    --games 50 --match 0.31 --always-score \
    --parent-id <parent_ckpt> --parent-match 0.29
```

A match drop beyond the paired-bench noise band (+/-0.14) refuses to record a
pass — per the pre-registered fallback, rebuild that corpus with
`COT_FILL=repeat` instead of promoting (`--accept-regression --note "..."` is
the audited override). Corpora whose raw fill never triggered (0 overflow
rows) are unaffected. Once the first gated checkpoint passes cleanly, record
the outcome here and consider retiring the gate.
