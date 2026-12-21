# Chess-native reference: compatibility passed; strength blocked

Date: 2026-09-05. Experiment A from the [strategic audit](STRATEGIC_AUDIT_2026_09.md).

## Current verdict

**We do not know whether the DeepMind 270M reference beats our engine.** Both
approved, supervised, CPU-only native compatibility smokes passed at $0. Neither
smoke scored the static pack, called the incumbent, launched a game, measured an
Elo, or produced a strength or promotion verdict. The answer to “does it beat
our engine?” is therefore **not run / unknown**.

This is an external chess-specialized Searchless Chess transformer, trained by
DeepMind and licensed CC-BY-4.0 for weights. It is not our Qwen3-8B serving
model, has not changed our serving checkpoint, and has not created training
data or started training.

## Provenance and verified assets

- Upstream: <https://github.com/google-deepmind/searchless_chess>, commit
  `90ae0e6b121673fc3079aaeffa047580bb600c0a`; source pins, checkpoint
  inventories, and licenses are in
  upstream_manifest.json (not bundled),
  [UPSTREAM_NOTICE](chess_native_reference/UPSTREAM_NOTICE), and
  [UPSTREAM_LICENSE](chess_native_reference/UPSTREAM_LICENSE).
- 9M checkpoint: `9M/6400000`, ordinary `params` rather than EMA, archive
  SHA-256 `e7a62f07c14819ec77433f108d3490599cdf097a49afe64f1be3973d19c34eed`.
- 270M checkpoint: `270M/6400000`, independently reviewed archive SHA-256
  `96adba9d943fdf5189e3d8cfb15a84ae1a3904b9453d1e8f64e4b1a32decff27`;
  all 30 extracted members are pinned. The exact checkpoint was extracted and
  verified locally. Its unpacked weight inventory is 2,010,848,588 bytes.
- The tracked whole `datasets.json` registry storage-backs the exact 1,000-row
  `r1z2_evalpack_v2` body, which was locally verified at SHA-256
  `3c7760e10702ee53d06961bac738b1ed30937780693c6384e0accdef5815d0ad`;
  metadata SHA-256
  `2701af7e46b07dc23b77b96c0916d985ab735235eb5588cb58324faa11311070`.
  The body and metadata are intentionally gitignored cache artifacts: they need
  not survive locally, and a clean checkout must pull them through
  `dataset_registry` and match both hashes before scoring. They are locally
  verified but **not scored**.

The asset verifier fails closed for modified, missing, extra, unsafe/symlinked,
or hash-mismatched source and checkpoint members. The cache remains disposable;
the manifest, not an untracked extracted directory, is the provenance record.

## Inference contract

The experiment-local adapter is `chess_trainer/chess_native_reference.py`. It
uses the untouched hash-verified upstream restore/model code with
`use_ema_params=False`, batch size one, and the exact 1,968-action vocabulary.
Each legal action is a separate 79-token row (77 FEN tokens, global action ID,
dummy return); legal actions are ordered by ascending **global upstream action
ID**, never lexical UCI.

It decodes 128 output buckets as midpoint expectations, keeps mover-view values
without a Black sign flip, honors the full-history repetition override, and
chooses first argmax. Temperature is `None`, not zero. Invalid output is a hard
failure: there is no random-move, Stockfish, or checkpoint fallback.

## Completed compatibility results

The supervised runner limits affinity to CPUs `[0, 1]` before native imports,
uses a 900-second wall deadline, and terminates then kills its process group on
timeout. The pinned working runtime is Python 3.12.12, NumPy 2.4.6,
python-chess 1.11.2, JAX/JAXlib 0.4.38, Haiku 0.0.14, Orbax 0.11.2, Chex
0.1.88, Optax 0.2.4, Grain 0.2.18, Apache Beam 2.76.0, Jaxtyping 0.3.11,
and SciPy 1.18.1; the pinned preflight has no missing modules.

| Model | Result | Fixtures | Load | Warm position time | Raw result |
|---|---|---:|---:|---:|---|
| 9M | Passed; compatibility only | 9 | 8.048425783 s | 0.233093532 s mean | tracked compact summary (not bundled) |
| 270M | Passed; compatibility/timing only | 2 | 35.732886804 s | 5.588171891 s mean; 5.559009313–5.617334469 s | compact retained summary (not bundled) |

The compact summaries pin each untracked raw-output file, retain every fixture
FEN/history/chosen move/legal-action count, and hash the full numeric arrays.
The 270M raw output is
`artifacts/chess_native_reference/270m_native_smoke.json` (162,404 bytes,
SHA-256 `56fc687b6c90a5ac6fc01d1fd4308d79e869b67369d60aa4291c980acac199b9`).
These fixtures are diagnostic, not representative strength benchmarks.

Two earlier setup attempts failed before a model result: Apache Beam was
missing, then modern JAX API compatibility required discovery. They are runtime
setup facts, not negative model results.

## Resource disposition and why strength remains blocked

At the observed 270M warm mean of 5.588171891 seconds per position, the 1,000
storage-pinned static positions would take about **1.55 CPU-hours** before
verification/storage overhead. This is a timing extrapolation only; static
scoring has not run.

The frozen 32-pair screen is likely many CPU-hours depending on realized plies.
The 512-game confirmation is tens of CPU-hours minimum for candidate native
calls alone, and additionally needs incumbent paid calls. The all-in paid
ceiling remains **$0**; provider/incumbent calls, games, strength scoring,
promotion, and deployment are unapproved and **not run**.

The Stockfish executable's UCI handshake is now validated: it identified as
Stockfish 17, accepted `Threads=1` and `Hash=16`, and exited cleanly. No move,
probe, or game was made during that handshake. Thus it removes only the identity
blocker, not the game/strength authorization block.

## Frozen eventual comparison (not authorized)

evaluation_plan.json (not bundled) binds the
candidate, incumbent `commscale5_sft-3e25da17`, policy snapshots, exact
openings/histories/colors/seeds, file hashes, and a $0 ceiling. It specifies a
32-pair disaster screen and then one 256-pair confirmation (512 arm games),
using fresh Stockfish UCI-Elo-1500 processes at 0.05 seconds, one thread and
16 MB hash. UCI limit-strength randomness is not seedable.

The primary proposed endpoint is within-scenario candidate-minus-incumbent game
score, with a 16-opening-cluster bootstrap and a predeclared mean gain threshold
of 0.03. The 16 conventional openings support inference only for that frozen
opening distribution. The existing Elo ladder is separate corroboration and is
never pooled into this result.

Our incumbent’s historical internal Elo of 1523 (95% CI 1470–1576) is context,
not a newly measured control. Published DeepMind/Lichess/tournament ratings use
different opponents and instruments; no published external rating is assigned
to our ladder, and no reference rating has been earned here.