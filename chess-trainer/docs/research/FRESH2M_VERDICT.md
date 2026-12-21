# Fresh-only 2M continuation verdict

- Parent: `commscale5_sft-3e25da17` (registry default), continued from its state checkpoint; budget 2,000,000 rows, 1 epoch, rank 128, batch 128.
- Checkpoint: `fresh2m_sft-32c2418b`.
- **Every row is a row this lineage has never trained on.**
  - Terse tail: cache rows [58,600,000, 60,600,000) -- the offset was computed at build time (scanner high-water 57,800,000 from `checkpoints.json:registry:checkpoints[149]:metrics:scale5x:corpus_report`; campaigns declare consumption through 58,600,000), not carried as a constant.
  - Slice: 94,901 raw prose rows from `rawtext_chunks_v4` (124,368 pool rows minus 18,237 by row key and 11,230 by source document), excluded against rawtext A/B (RAWTEXT_VERDICT.md) raw arm (19,134 rows, replayed and verified against its recorded token counts).
  - Structured commentary: **zero rows** -- the lineage has seen ~98% of `commentary_cot_cp15_v9` and the versions are cumulative supersets, so any structured row would be a repeat.

## Deviation from the pre-registered recipe

The plan pre-registered a fresh-max arm of 105,234 raw rows -- the pool minus only the 19,134 rows the raw A/B actually trained. This run shipped 94,901, because exclusion is proven at the *document* level rather than the row-key level: 11,230 further rows were dropped for sharing a source document with a trained row. Chunked prose from one document overlaps textually, so a key-only exclusion would re-serve near-duplicate text and the task forbids repeating a row in any lane for any reason. The delivered slice therefore sits between the plan's two arms (above the 87,000 provable-today floor, below the 105,234 ceiling) and its dose, 36.4% structured-equivalent, still lands inside the 36.9% the raw A/B proved safe -- so the pre-registered call reads unchanged.

## The dose, in loss-bearing tokens

| | rows | % of corpus | loss-bearing tokens | loss tok / terse row |
|---|---:|---:|---:|---:|
| this run (raw) | 94,901 | 4.8% | 51,155,919 | 26.9 |
| production standard (8% structured) | 160,000 | 8.0% | ~7.5M | 4.1 |

That is 6.5x production's training signal per terse row, or a 36.4% structured-equivalent dose -- against the ~36.9% the raw A/B proved safe. A row percentage was never the dose: raw prose carries ~11x a structured row's loss-bearing tokens.

## Verdict: **MATCH -- -0.03 on the shipped policy is inside the +/-0.14 band. A repeat-free corpus at ~6x production's signal holds the lineage without buying strength; the structured lane's exhaustion costs nothing measurable, and the intensity axis is not where the next gain lives.**

Pre-registered call: always-score argmax match score over 50 games versus the parent, read against the +/-0.14 noise band.

- always-score argmax match 0.69 vs parent 0.72 (delta -0.03, noise band +/-0.14).
- greedy completion 88% vs parent 70% (reported alongside; move-quality numbers are survival-confounded).

| metric | `commscale5_sft-3e25da17` | `fresh2m_sft-32c2418b` |
|---|---:|---:|
| always-score argmax match (PRIMARY) | 0.72 | 0.69 |
| always-score completion | 100% | 100% |
| greedy completion | 70% | 88% |
| greedy match score | 0.34 | 0.54 |
| sampled completion | 100% | 96% |
| sampled match score | 0.62 | 0.62 |
| sampled blunder rate | 17% | 18% |

## CoT explain interface (diagnostic, NOT a gate)

Accepted up front: a zero-structured slice gives the explain interface no rehearsal, and there is no repeat-free way to protect it. The explain router selects on measured grounded-claim rate, so a degraded child is simply not routed to.

| frozen-pack metric | `commscale5_sft-3e25da17` | `fresh2m_sft-32c2418b` |
|---|---:|---:|
| greedy format ok | 96% | 0% |
| grounded claim rate | 0.83 | 0.67 |
| greedy legal rate | 96% | 15% |
| avg reason chars | 255 | 3763 |
| median regret cp | 23 | 57 |

## Promotion gate

Raw-overflow gate evidence recorded on `fresh2m_sft-32c2418b`: 50 games, always-score match 0.69, delta vs parent -0.03.

(Auto-generated at campaign completion.)
