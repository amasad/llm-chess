# Native 270M frozen evaluation report

Core report hash: `0c16d789b75dec8f31cd51aa18526eaa6ad780a8b3475e5bcd65f4423cc5b9b9`

Paired comparison against a COMMON Stockfish 17 opponent under matched frozen openings/colors. Candidate and incumbent do not play direct games against each other.

## Bounded verdict

- Screen gate passed: **True** (32/32 complete pairs).
- Confirmation complete: **True**
- Primary paired score delta: **0.781250** (candidate minus incumbent).
- Cluster-bootstrap percentile 95% lower endpoint: **0.720703**.
- Frozen statistical criterion passed: **True**.
- With complete phases, bounded cost, and empty captured inventory, final recommendation: **True**.

This is a bounded result for the frozen opening distribution against the common Stockfish opponent. It is not direct candidate-versus-incumbent play, an Elo estimate, or a general chess-strength claim.

## Screen gate (not strength evidence)

| Arm | W | D | L | Illegal | Score rate |
|---|---:|---:|---:|---:|---:|
| Candidate | 32 | 0 | 0 | 0 | 100.000% |
| Incumbent | 5 | 3 | 24 | 0 | 20.312% |

Gate paired delta: 0.796875; the predeclared screen rule required all 32 pairs, no illegal/adapter/history failure, and delta > -0.20. Passing only permitted confirmation.

## Confirmation results

| Arm | W | D | L | Illegal | Score rate |
|---|---:|---:|---:|---:|---:|
| Candidate | 256 | 0 | 0 | 0 | 100.000% |
| Incumbent | 51 | 10 | 195 | 0 | 21.875% |

The candidate scored 100.000%; the incumbent scored 21.875%; their within-scenario paired difference was 0.781250. Results are from each arm playing the same frozen opening/color scenarios against separate fresh instances of the common Stockfish 17 opponent.

## Uncertainty and scope

Inference is limited to 16 frozen conventional opening clusters. Both colors and eight repetitions remain within their opening cluster and are not independent openings.
The predeclared paired cluster bootstrap first retains each scenario's candidate-minus-incumbent score, groups all two colors and eight repetitions within each opening, then resamples the 16 opening-cluster means with replacement. It used 10,000 draws and fixed seed 0. The reported 0.720703 is the 2.5th-percentile lower endpoint of the percentile 95% interval; repetitions are not treated as independent openings.

## Timing

| Arm | Mean end-to-end game seconds | End-to-end seconds/model move | Model moves |
|---|---:|---:|---:|
| Candidate | 16.003 | 0.445247 | 9201 |
| Incumbent | 320.575 | 5.681743 | 14444 |

These per-game figures include policy inference, the common Stockfish opponent, and orchestration; they are end-to-end throughput, not native inference latency.
The frozen plan's **CPU** compatibility smoke observed 5.588172 seconds warm mean on exactly 2 fixtures. This is CPU timing, not the A10 run.
The authorization-pinned **A10 GPU** preflight loaded in 9.099799 seconds and observed 0.08565261 seconds warm mean on exactly 2 fixtures.
CPU/GPU policy choices matched on those fixtures: **True**. Strict numerical parity at atol=1e-5, rtol=1e-5 passed: **False**. Thus the approved GPU path was policy-equivalent on the fixtures but not bit-identical to CPU.
Both CPU and GPU preflight timings use exactly two compatibility fixtures. Neither is a full-game latency measurement or strength evidence.
The ledger's 1390568.300 seconds is aggregate incumbent provider-call latency and is not run wall time.

## Cost and cleanup

| Component | USD |
|---|---:|
| Incumbent provider charged | $22.404670 |
| Incumbent provider outstanding reserve | $0.010547 |
| External reserve | $35.48 |
| Conservative bounded total | **$57.895217** |
| Authorization cap | $100.00 |

The conservative total is within the authorization cap. It combines charged incumbent usage with outstanding and external reserves; it is **not an invoice** or a claim that reserved amounts were spent.
Externally captured termination inventory was empty: **True** (0 instances).
Operation start from the durable ledger: `1788657632.336752` Unix seconds; independent empty inventory check: `2026-09-06T07:21:43Z`. Elapsed through that check: **21670.663 seconds** (6.020 hours), within the approved 432000-second (120-hour) boundary: **True**.
