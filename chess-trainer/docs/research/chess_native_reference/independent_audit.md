# Independent audit of the native 270M reference

## Decision: stop at the evidence gate

**The reported all-win result cannot be independently corroborated from the
retained game records. No strength ceiling or Elo has been measured here.**
This is an auditability failure, not evidence that the model lost, cheated, or
that the archived counts are false. The original report, authorization, game
records and archive remain unchanged. Do not use this audit as permission to
run another experiment or promote the candidate.

The immutable archive was retrieved from its existing storage key and checked
against `execution_archive.json`: SHA-256
`0290ebbe4bceed2f91982fa97fd976a86949c3749552cf2bd86269e057dc4791`,
853,129 bytes, **39/39 members verified**. Its nested authorized input archive
also passed all **19/19 member hashes** and the preserved plan-file hash.
This audit did not call the original report function, models, Stockfish, a
paid inference provider, or a provisioning endpoint.

## What the independent checks establish

The standalone `chess_trainer.chess_native_archive_audit` reads the original
progress records directly. It validates the legal opening transitions, exact
scenario/arm/color coverage, stored move syntax, model-versus-total ply
accounting, and first-move legality when the model moves first. It then recounts
the recorded outcome labels:

| Phase / arm | Games | Reported W/D/L | White W/D/L | Black W/D/L |
|---|---:|---|---|---|
| Screen candidate | 32 | 32/0/0 | 16/0/0 | 16/0/0 |
| Screen incumbent | 32 | 5/3/24 | 2/1/13 | 3/2/11 |
| Confirmation candidate | 256 | 256/0/0 | 128/0/0 | 128/0/0 |
| Confirmation incumbent | 256 | 51/10/195 | 27/3/98 | 24/7/97 |

There were no arithmetic or scenario-identity discrepancies. All 16 initial
histories replay legally. There are **288 independently checkable first model
moves** across both phases/arms; all are legal. Later moves cannot be legally
replayed without intervening opponent moves.

## Critical missing evidence

Every one of the **576** retained games lacks a complete transcript, final FEN
and termination reason. The hash-pinned `provider_parity_bench.py` in
`execution_inputs/inputs.tar.gz`, lines 287–300, explicitly defines `move_uci`
as **model moves only**. Lines 349–377 append candidate/incumbent moves but
push the opponent move without retaining it. `board.push()` itself is not a
legality check on that opponent branch.

In confirmation, the candidate records retain 9,201 of 18,274 total plies;
the incumbent records retain 14,444 of 28,956. The missing replies cannot be
recovered by rerunning a randomised, time-controlled Stockfish opponent.
They must not be guessed or synthesized.

The frozen code uses `board.is_game_over()` / `board.outcome()` with the
python-chess default `claim_draw=False`. Automatic endings count; claimable
threefold/50-move positions alone are not terminal. A separate native
repetition-value override is a selection rule, not a draw adjudication.
The color-to-result conversion in `_finish_result` is correct by inspection.

Four confirmation incumbent draws (one screen incumbent draw) reach exactly
the 300-ply cap. These are **cap-compatible**, not verified cap adjudications:
a terminal draw can also happen on the last allowed ply. The other six
confirmation draws are terminal according to the code contract, but their
actual board/outcome cannot be verified. All candidate wins are terminal
according to the code contract (the cap only returns draws); their final
positions and winner cannot be independently checked.

## Candidate versus Stockfish boundary

This section uses the **archived sources**, not merely their active successors.

* The native adapter encodes an absolute-orientation 77-token FEN and orders
  legal actions by global upstream action ID. It computes expected return
  over 128 bucket midpoints, applies the history-sensitive repetition override,
  then takes the first argmax. No search or opponent score participates.
* The archived `chess_native_270m_gpu.py`, lines 266–325, loads that native
  policy and reconstructs the full history, checks the supplied FEN, and calls
  `policy(board).uci()`. There is **no Stockfish/UCI path in the candidate
  service**; the sole subprocess use is GPU fingerprinting via `nvidia-smi`.
* The archived service attestation binds the 270M step-6,400,000 checkpoint,
  upstream source, service hash and CUDA backend. The archived runner checks
  this attestation before creating provider bindings (lines 997–1037).
* The runner supplies the TCP native policy on candidate turns and separately
  opens `open_frozen_opponent` for the opposite turns (lines 797–834).

Thus source and identity-attestation evidence support **native model selection,
not Stockfish-selected candidate moves**. This is not a claim of hardware
attestation or syscall surveillance; no per-turn candidate provenance or UCI
transcript was retained. It also does not repair the missing game outcomes.

## Exact opponent and native identity

The frozen opponent factory (`chess_native_reference_plan.py`, lines 205–255)
hash-checks and opens a fresh Stockfish process per game:

* Stockfish 17 executable:
  `/nix/store/l4y0zjkvmnbqwz8grmb34d280n599i75-stockfish-17/bin/stockfish`
* SHA-256: `c6e9c394649d11d8ce72789b423d9d8768f4ad1473f334283c1d4de329a31603`
* `Threads=1`, `Hash=16`, `UCI_LimitStrength=true`, `UCI_Elo=1500`
* `Limit(time=0.05)` for each opponent move, not a game clock.
* No seed control for Stockfish's limit-strength randomness. Numpy/random
  scenario seeds concern the incumbent only.

These are verified source/configuration bindings; no per-game UCI replies
were archived to independently attest execution of each opponent move.

The candidate is external **DeepMind Searchless Chess 270M action-value
weights**, archive SHA-256
`96adba9d943fdf5189e3d8cfb15a84ae1a3904b9453d1e8f64e4b1a32decff27`,
checkpoint `270M/6400000`, with all 30 members pinned in
`upstream_manifest.json`. It is not Qwen, not newly trained project weights,
and not evidence of improving a general-purpose model.

## Numerical compatibility, cost and timing

The original two-fixture CPU/GPU move choices agree, but strict numerical
parity (`atol=rtol=1e-5`) fails. The original authorization explicitly accepted
that A10 backend; **it does not approve this extension**. A broader, frozen
policy-consistency gate remains unrun and must precede any new rating.

Historical observations only:

* A10 warm native inference: **0.08565261 s/position**, two fixtures;
  load 9.099799 s. CPU warm: **5.588171891 s/position**, two fixtures.
* Candidate whole-game mean: **16.003 s**; **0.445247 s per model move**
  includes Stockfish, transport and orchestration, not native inference alone.
* Original incumbent token-accounted charge **$22.404670**, unresolved
  reservation **$0.010547**, external exposure reserve **$35.48**.
  **$57.895217 is a conservative bound, not a reconciled invoice.**
* Original independent inventory evidence says no instances at
  `2026-09-06T07:21:43Z`; no fresh provider inventory was requested here.

No provisioning or inference expenditure was incurred by this offline audit;
existing storage was read. No infrastructure, running workflows, training,
serving defaults, production deployment or promotion were changed.

## Reproduce without model calls

After downloading the exact archive to a local file:

```sh
PYTHONPATH=chess-trainer python -m chess_trainer.chess_native_archive_audit \
  --archive /path/to/0290ebbe4bceed2f91982fa97fd976a86949c3749552cf2bd86269e057dc4791.tar.gz \
  --manifest chess-trainer/docs/research/chess_native_reference/execution_archive.json
```

The machine-readable result is `independent_audit.json`. Successful CLI exit
means the audit ran; **`independently_corroborated: false` remains a hard
evidence block**. Hash/structure corruption raises an error instead.

## Next decision

The disarmed stronger-ladder protocol is in `ceiling/plan.md`. Complete original
authenticated transcripts, if they exist elsewhere, could close this audit
gap without inference. Otherwise the old result remains uncorroborated;
only explicitly approved **fresh candidate-only corroboration with complete
transcripts** can establish strength. There is no need to repay for the
incumbent comparison. Funding alone must not silently waive this evidence gate.