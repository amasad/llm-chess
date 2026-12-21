# Chess-native ceiling protocol (review draft)

## Status and hard gates

This is a **protocol ready for review, not a runnable engine plan**. No approval
exists for this protocol: current authority is **$0**, and every authorization
flag is false. Do not install dependencies, change runtimes, use the network,
provision a model or host, launch Stockfish, run inference, or play a game.

Execution remains blocked even if funding is offered. The independent archive
audit could not corroborate the prior result because all 576 records contain
only model moves and no complete opponent transcript, final FEN, or independently
checkable terminal evidence. The gate opens only if complete original
authenticated transcripts are recovered and pass independent replay, **or** the
user explicitly approves fresh candidate-only corroboration with full immutable
transcripts. The incumbent must not be rerun.

## Frozen experiment

The candidate is the pinned DeepMind Searchless Chess 270M checkpoint. It plays
the exact SHA-pinned Stockfish 17 binary at eight stronger `UCI_Elo` settings:
1700, 1900, 2000, 2100, 2300, 2500, 2700, and 2900. Every engine uses
`UCI_LimitStrength`, 0.05 seconds/move, Threads=1, Hash=16, and a fresh process
per game. These labels are provisional engine settings, not human Elo.

`openings.json` freezes two disjoint sets. Candidate games use 32 fresh,
manually curated standard-board histories, each with the candidate as both
colors: 64 games/rung and 512 total. Calibration uses a separate 32 fresh legal
histories, both colors at each edge. No engine selected any opening. Offline
validation must replay all 64 histories and prove no duplicate history or final
FEN across partitions or against the prior 16 starts.

Engine-only calibration covers seven adjacent edges and four skip edges
(1700–2000, 1900–2100, 2100–2500, 2500–2900), 64 games each: 704 games. The
1900 anchor is a conventional **internal** coordinate and is not independently
human-calibrated. The calibrated rung panel must contain supported rungs below
and above internal 2000; the candidate interval need not cross 2000.

## Replay, policy, and evidence

Replay `root_fen` plus every UCI history move, verify legality at each ply, and
require exact six-field `final_fen`. Preserve complete history and repetition
state. Sort legal actions by ascending global upstream action ID; compute
128-bucket expected return, apply the pinned repetition override, and choose the
first argmax. Promotions and underpromotions remain distinct. Every game archive
must contain both players' moves, every pre/post FEN, final FEN, clocks, result,
termination reason, diagnostics, and identities. Automatic adjudication is
exactly `is_game_over(claim_draw=False)`. Claimable repetition does not end a
game automatically; its native 0.5 value override remains distinct. Never
reconstruct omitted opponent moves.

The 64 parity fixtures cover both colors, normal openings, castling, en passant,
promotion/underpromotion, check, repetition, and clocks; only fixture roots may
be nonstandard. Run two GPU replays and one CPU call per fixture (128 GPU + 64
CPU). Strict 1e-5 numerical parity is known to fail, so the gate is instead 100%
chosen-move agreement plus deterministic replay, action ordering, tie-break,
and override agreement. Any failure means no rating.

## Analysis and precision

Perform one analysis only: 10,000 bootstrap draws, seed 588000, with no peeking
or adaptive reruns. Cluster by opening and family, carry all colors and rungs
together, and propagate calibration uncertainty jointly. Family dependence
limits inference to this curated distribution. Do not use iid Wilson intervals
or pseudocount saturated-Elo estimates. Each draw applies one family resample
jointly to calibration and candidate rows, fits the binomial logistic engine
graph anchored at internal 1900, then fits the candidate node against calibrated
rungs. Degenerate, saturated, disconnected, non-finite, or unbracketed draws
make Elo unavailable; all wins at 2900 has no finite upper ceiling. A bounded
within-panel 95% interval must be at most 200 Elo wide. A lower endpoint at
least 2000 clears the target; an upper endpoint below 2000 fails; overlap is
unresolved.

## Backend, budget, and integration

The proposed backend is an A10, pending **new** approval; CPU substitution is
forbidden. Pin the package, CUDA and driver fingerprint in the original
`270m_gpu_preflight.json`; its empty image field is not an image digest.
Historical measurements are 0.08565261 s/position on two A10
fixtures and 0.445247 s/model move for full games including opponent overhead.
The historical A10 quote was $1.29/hour, not a current quote. The request is
$25 all-in and at most 12 cumulative paid-host hours across all hosts, including
prior/replacement liability and setup/teardown. A $15.48 host reserve leaves
$9.52 contingency; this never permits spend above $25.

At most 76,800 candidate positions are allowed. Parity is 128 GPU and 64 CPU
calls. Calibration permits at most 211,200 engine plies, or 2.934 hours of
nominal think time; CPU parity is forecast near six minutes. All forecasts are
conditional, not hard bounds. Throughput cutoffs must reserve teardown time and
must not promise completion.

Calibration must complete on local CPU before paid GPU provisioning. The
maximum candidate workload projects to about 9.50 hours at the historical
full-game rate; with 2.933 nominal engine think-hours this is about 12.43 hours
before overhead, but calibration is **outside paid-host exposure**. Neither
forecast guarantees completion. Stop local calibration after 6 hours; stop
new candidate calls at 10 cumulative paid hours, reserve 2 hours for termination
and inventory verification, and bound the whole operation to 18 hours. Candidate
RPCs time out at 30 seconds, without automatic retries. Partial work is
`INCOMPLETE`, not a selectively scored ladder.

Stockfish 0.05 seconds is a think target, not a wall deadline. Require a current
all-in quote no higher than the proposed $1.29/hour and price all extra charges
before approval. Autonomous host termination and an independent controller
must be checked before inference. Failed teardown retains unresolved liability,
blocks replacements and raises an incident; the $25 operational ceiling is
not a provider-guaranteed maximum bill.

Approved execution would still require a new logging/archival wrapper; do not
reuse the old runner or registry writer wholesale. Reuse `frozen_eval` budget
ownership/status semantics, cumulative exposure accounting, and unresolved
reservations. Require immutable per-game archives and an independent,
authenticated termination inventory.

Reuse only `elo_ladder.elo_opponent` and its 400-point logistic convention:
its standard-start loop, iid CI, fallback and registry annotation are not this
native experiment. Existing weak-rung calibrations are reference, not stronger
rung measurements. The nonstandard-root parity fixtures must exercise the
native board adapter directly; the old standard-root TCP protocol cannot
consume them unchanged. Freeze any new wrapper and updated pins in a separate
execution authorization before launch.

Resume requires an experiment-local arm file (currently absent), a single
process/boot-aware lease, heartbeat, matching plan/input/runtime/approval hashes,
atomic outstanding reservations and per-ply durability. Publish an immutable
game before recording completion. Never replay sealed games or reset prior
host exposure. An interrupted game cannot be silently replaced; preserve it
and mark the primary run incomplete unless an exact authorized resume is possible.

The final report must include rung/color W/D/L, automatic endings versus caps,
independent transcript replay, family-aware uncertainty and calibration
uncertainty, a scoped internal rating or explicit unresolved result, and
synchronized model-only latency (mean/p50/p95) separate from game throughput.
Report actual/estimated/reserved spending separately and independently verify
teardown. No training, serving-default change, deployment or promotion.