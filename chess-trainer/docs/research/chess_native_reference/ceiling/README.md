# Completed native 270M ceiling evaluation

**2026-09-07 — execution complete; ceiling unresolved outside the calibrated panel.**

This is the current summary. `plan.md` and `plan.frozen.json` preserve the earlier
disarmed proposal; `execution_authorization.json` records the subsequent approval.
No further approval or paid work is pending for this completed experiment.

## Result

All **704 engine-only calibration games and 512 candidate games** completed.
The external DeepMind Searchless Chess 270M reference scored **458 wins,
30 draws and 24 losses**. No incumbent confirmation was repeated.

| Stockfish UCI setting | Calibrated internal coordinate* | Candidate W / D / L | Observed score |
|---|---:|---:|---:|
| 1700 | 1823 | 64 / 0 / 0 | 100.0% |
| 1900 | 1900 | 63 / 1 / 0 | 99.2% |
| 2000 | 1999 | 64 / 0 / 0 | 100.0% |
| 2100 | 2026 | 62 / 1 / 1 | 97.7% |
| 2300 | 2145 | 64 / 0 / 0 | 100.0% |
| 2500 | 2361 | 61 / 2 / 1 | 96.9% |
| 2700 | 2642 | 50 / 10 / 4 | 85.9% |
| 2900 | 2923 | 30 / 16 / 18 | 59.4% |

*Point calibration anchored conventionally at internal 1900, not human ratings
or a confidence lower bound. Score = (wins + half draws) / games.
Each rung has 32 fresh frozen openings, played in both colors. At the strongest
rung, White scored 18/10/4 and Black 12/6/14.

**The result is not a finite Elo estimate.** The candidate fit lies above the
highest calibrated opponent. The frozen analysis returns
`candidate_outside_panel`, with rating and 95% interval unavailable and the
formal 2000-target classification unresolved. It does not extrapolate past the
panel. This is a completed measurement with an unresolved ceiling, not an
incomplete run or a claim of 3000 human Elo.

The preregistered uncertainty procedure uses joint opening-family clusters,
10,000 draws and seed 588000, rather than independent-game intervals. The
outside-panel gate prevents a candidate rating interval and joint calibration
interval from being published. Prespecified descriptive family diagnostics
remain in `execution_results.json`; sparse/degenerate families explicitly have
unavailable intervals. No post-hoc rung intervals, extra games, changed sample,
or alternative rating fit were substituted to obtain a positive verdict.

## Evidence and boundaries

- A separate offline replay implementation, `independent_replay.py`, checked
  all **122,207 post-opening plies** across all 1,216 games, every move's legality,
  opening and per-ply FEN continuity, final outcome, color accounting and receipt
  SHA/size. It imports neither the collector nor the report implementation.
- Candidate: **502 automatic terminal games, 10 planned cap draws**.
  Calibration: **695 terminal games, 9 cap draws**. Caps are exactly 300
  post-opening plies; automatic outcomes use `claim_draw=False`.
- All **24,384 native move records** carry the complete root/history input.
  Native actor plies and opponent engine plies are distinct. Source audit and
  the per-ply diagnostic boundary support that Stockfish selected only opponent
  moves, never candidate moves.
- The original comparison archive's 256 candidate wins and incumbent 51/10/195
  labels recount correctly, but its model-move-only transcripts cannot be
  independently replayed. They remain preserved and uncorroborated; this fresh
  candidate-only evidence does not retroactively validate those histories.
- Exact native source commit:
  `90ae0e6b121673fc3079aaeffa047580bb600c0a`; checkpoint `270M/6400000`;
  upstream archive SHA-256:
  `96adba9d943fdf5189e3d8cfb15a84ae1a3904b9453d1e8f64e4b1a32decff27`.
- The exact SHA-pinned Stockfish 17 binary used Threads 1, Hash 16,
  `UCI_LimitStrength`, 0.05 seconds/move and fresh processes. Engine, native
  policy, inputs, package/CUDA/driver identity and complete histories are bound
  by the execution manifest and immutable bundle.
- The approved A10 passed **64 CPU fixtures and two GPU replays per fixture**,
  with zero behavioral failures. Strict CPU/GPU numerical agreement at
  `atol=rtol=1e-5` **did not pass**, as anticipated. The frozen acceptance rule
  required matching native action semantics, selection/tie behavior and GPU
  replay consistency, not identical floating-point values.

## Time, cost and cleanup

- Candidate wall time: **2h 3m 9s** (11:38:11–13:41:20 UTC), approximately
  **249 games/hour** including opponent play, networking and evidence sealing.
- Native move latency, synchronized on the device: **151 ms mean,
  161 ms median, 235 ms p95**, across 24,384 moves. Native inference summed to
  3,682.58 seconds; this is not whole-game wall time.
- At the live **$1.29/host-hour** quote, conservative retained accounting is
  **2.55 host-hours / $3.2895**, including the failed startup host and rounding.
  These are runtime-based cost allowances, not a reconciled provider invoice;
  storage/transfer charges are not separately itemized.
- Both provisioned hosts were independently verified absent, with the last
  teardown at **13:43:06 UTC**. A separate final provider inventory check also
  returned **zero instances**. The never-submitted launch intent is preserved
  with zero charged hours. No unresolved host liability remains.
- The approved limits were $25 and 12 cumulative paid-host hours. No extra
  candidate calls or host launch is authorized by this result.

Startup repairs did not change model policy, games or analysis. The first
11 calibration games were adopted byte-for-byte after a canonical en-passant
serialization-check repair. The SSH-readiness repair and exact Python installer
catalog supplement are documented separately, with original bytes and receipts.

## Immutable evidence

- Machine result: `execution_results.json` and `execution_results.receipt.json`.
- Execution bundle: `execution_archive.json`, **9,557,791 bytes**, SHA-256
  `310c80e7f172a0c0cf68990d3e889afb7f703fc6dd19d7a518f49265104ebae3`.
- Paid manifest SHA-256:
  `cefcc24c599b4e2925e57160b27919c731c7b0647f93d7166d5a80f710891e50`.
- The supplemental report/replay archive receipt is `report_archive.json`.
  It adds this readable summary and the independent replay without replacing
  the original sealed analysis or execution bundle.

This remains **external chess-specialized DeepMind weights**, not an improved
general-purpose Qwen model or weights trained by this project. There was no
training, serving-default change, production deployment or automatic promotion.