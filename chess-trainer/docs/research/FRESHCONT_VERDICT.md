# FRESHCONT verdict -- does continued training still pay? (2M all-fresh)

**Decision: FAIL** (2026-08-13)

FAIL -- the scale-lane closure caveat is resolved CLOSED: even with every slice fresh, continuing this lineage does not clear the pre-registered band. Refresh-style continuation training (including engine-refresh rebuilds) is recorded DEAD; future strength work needs a different mechanism, not more of the same data.

Pre-registered in `FRESHCONT_PREREG.md` (sha256 `f3dc84ac0bb95e8a..` stamped at launch; bands frozen before training).

## Instrument

- serving policy: `shipped argmax-legal on every move (always-score) + opening variance + finishing guards (mate, draw/soft1/race)`
- ladder: levels `sfmix-20,sfmix-10,1320,1500,1700,1900,2100,2300`, 50 games/rung; parent re-rated as an in-campaign control lane (registry default's annotation untouched)
- benches: 50-game wide benches; argmax screens on every shard final; noise threshold (match, cross-arm) 0.200

## Corpus (every slice fresh)

| slice | rows | source | freshness |
| --- | --- | --- | --- |
| terse | 1,840,000 | general cache [60,760,000, 62,760,000) | beyond every recorded consumer (scanner+declared+ledger, live-guarded) |
| agreement CoT | 160,000 | `agreecot2m_commscale5_cp15_s52000` | generated from the shipped checkpoint (seed base 52000); sealed #541 slice (12,800 rows) seeded the merge, FEN-deduped, zero repeats/fill |

## Trajectory (argmax screens)

| shard | rows through | argmax match | note |
| --- | --- | --- | --- |
| 1 | 500,000 | 0.64 | -- |
| 2 | 1,000,000 | 0.68 | -- |
| 3 | 1,500,000 | 0.75 | best mid-trajectory |
| 4 | 2,000,000 | 0.68 | final |

## Ratings (one instrument, one campaign)

| arm | Elo | vs parent control |
| --- | --- | --- |
| parent control (commscale5_sft-3e25da17) | 1492 (95% CI 1440-1543) | -- |
| final (freshcont_sft-5656f341) | 1474 (95% CI 1422-1525) | -18 |
| best_mid (freshcont_sft-f3cc0207) | 1472 (95% CI 1420-1523) | -20 |

## Decision detail

- Comparison A (continuation viability): best child `final` at -18.0 Elo vs parent control; pre-registered band >= +50 -> band FAIL; corroboration NOT upheld (clean)
- Comparison B (fill-at-scale, delta-based): fresh-fill delta -18.0 vs stale-fill delta -63.0 (each vs its own same-instrument parent rating; registry: best stale arm sft-7ccf5882 1460 vs champion (historical) 1523); fresh beats stale by >= 50: NO

## CoT-interface guard (gates promotion, never the Elo verdict)

| arm | guard | grounded (parent 0.83) | detail |
| --- | --- | --- | --- |
| final | FAIL | 0.99 | {"legal_rate_drop": -0.005, "format_rate_drop": 0.0, "cp_regret_worse": 98.465, "grounded_rate_drop": -0.168622, "paired |
| best_mid | ok | 0.89 | {"legal_rate_drop": -0.03, "format_rate_drop": -0.03, "cp_regret_worse": -3.99, "grounded_rate_drop": -0.067614, "paired |

## Consequence

FAIL -- the scale-lane closure caveat is resolved CLOSED: even with every slice fresh, continuing this lineage does not clear the pre-registered band. Refresh-style continuation training (including engine-refresh rebuilds) is recorded DEAD; future strength work needs a different mechanism, not more of the same data.

Closure updates completed: `SCALE5X_VERDICT.md` now records that its fresh-slice
exception was tested and failed, and the scale-lane closure notes record
refresh-style retraining as dead.

## Post-registration deviation

The agreement-CoT generation cap was raised from 1,600 to 2,100 chunks after
the original cap stopped generation at 136,983 of 160,000 required unique rows.
This was a capacity correction, not a decision-rule change: successive
approximately 200-chunk windows declined gradually from 81.4 to 71.9 unique
rows/chunk, the trailing window remained around 72 rows/chunk (well above the
pre-registered 40-row degradation floor), and the target, freshness rules,
serving policy, ladder configuration, and PASS/FAIL bands stayed frozen.
Generation reached 160,000 unique rows in 1,930 chunks, leaving 170 chunks of
headroom. The deviation was recorded in the campaign document before the
intentional re-arm.
