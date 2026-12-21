# Native DeepMind distributions → Qwen: feasibility and purchase decision

**2026-09-12 · Research design only · Recommendation: REJECT the presently
available managed-interface pilot on cost/serving grounds.**

No training, teacher inference, provider probes, provisioning, weight downloads,
installs, workflow changes, cloud changes, or serving/default changes were made.
Public documentation retrieval and bounded local CPU checks were the only new
measurements. **No budget is approved.** The independent LR/schedule pricing work
(#591) remains higher priority; nothing here changes its files, choices, parent,
budget, or execution. This report does not propose an LR sweep.

## 1. Decision in brief

The exact native teacher has an accessible **128-bin action-value distribution**.
That is not a 128-action policy, scalar ChessBench label, hidden activation, or
W/D/L triple. Transfer of these distributions has **not** been tested by the
previous value or legal-policy experiments.

One technically expressible interface exists without replacing the Qwen base or
adding a trainable head: represent the bins by **128 existing single vocabulary
tokens**, obtain their exact teacher-forced log-probabilities, normalize over
those tokens, and optimize conditional forward KL using Tinker's custom loss.
Both arms can restore the champion's full training state and keep its rank-128
adapter. No Qwen self-hosting, new parameters, new head initialization, adapter
merge, or optimizer reset is intended.

The price of that compatibility is material:

* Tinker exposes log-probabilities of supplied target tokens, **not an arbitrary
  128-logit output tensor**. The available implementation needs 128 sequence
  presentations per candidate. Its training client can batch those presentations.
* At the archived mean of 25 legal candidates, this means **3,200 sequences per
  model move**, versus about 25 for the shipped scorer. The selected forward-only
  training-client path batches them into at least four requests at the SDK's
  1,024-example cap (byte limits may require more). This is **not** an inevitable
  3,200 network requests. Prefix reuse, forward billing and latency remain unknown.
* The illustrative complete comparison below is **about $18,000–$190,000 including
  contingency**, predominantly game evaluation, not training. This is an
  extrapolation, not a quote or measured experiment throughput. The uncached
  assumptions are explicit in §8.
* Remote state availability, custom-loss runtime readiness/billing, distribution
  export certification, and a genuinely frozen independent corpus are still
  blockers. No favorable local arithmetic resolves those blockers.

**Reject this implementation as a purchase, not the scientific hypothesis.**
Do not pay merely to reconfirm the known sequence-presentation multiplier. Reconsider only if
an independently verified interface can expose/train/serve all bins at materially
lower cost while preserving the controls, or if the user explicitly accepts the
cost and changed serving policy. Such a change requires a revised preregistration;
it is not permission to substitute a self-hosted value head here.

Excluded throughout: hidden-layer alignment, specialist replacement, runtime
teacher correction, search with the teacher, automatic promotion, and using a
different DeepMind checkpoint or EMA weights.

## 2. Verified identities and limits

Paths in this report are relative to `chess-trainer/`, except the installed SDK
and tokenizer paths explicitly marked workspace-relative.

### Champion

`artifacts/checkpoints.json`, `artifacts/runs/commscale5_sft.json`, and the frozen
`docs/research/chess_native_reference/repository_snapshot.json` agree on:

| Property | Pinned identity |
|---|---|
| Checkpoint | `commscale5_sft-3e25da17` |
| Base / adapter | `Qwen/Qwen3-8B`, LoRA rank 128 |
| Full training state | `tinker://sample-6e8185402d17:train:0/weights/chess-sft-final` |
| Sampler | `tinker://sample-6e8185402d17:train:0/sampler_weights/chess-sft-sampler-e73ece06` |
| Interfaces | terse and CoT |
| State receipt | completed step 15,625; 2M-row continuation; rank 128; 8% commentary |

An offline recursive lookup matched **all frozen identity fields**, not just the
display name, and matched the sampler to the completed run receipt. The snapshot's
whole-registry hash and canonical-entry hash are historical: mutable metrics can
change without changing weight identity. Do not mistake the historical full-entry
hash for a current weight-file hash.

**Not verified now:** remote restorability, provider base revision, exact moment
tensors, rank/trainable-module readback, or current account capability. The state
URI identifies the intended adapter-plus-optimizer restore; it is not evidence
that a paid restore would succeed today. Require two isolated restores of that
exact state; weights-only loading is not an acceptable silent fallback.

See `QWEN_REMAINING_OPTIMIZATION.md:17–45` for the distinction between historical
code reconstruction and authenticated optimizer receipts. Its reconstructed Adam
configuration is not a measured optimal configuration.

### Native teacher

| Property | Verified existing pin |
|---|---|
| Source | `google-deepmind/searchless_chess` |
| Source commit | `90ae0e6b121673fc3079aaeffa047580bb600c0a` |
| Checkpoint | **`270M/6400000`, ordinary parameters** |
| Archive SHA-256 | `96adba9d943fdf5189e3d8cfb15a84ae1a3904b9453d1e8f64e4b1a32decff27` |
| Checkpoint tree SHA-256 | `2794f8d2bdcca6a662ec9ba79be8d4fc62a597f4eceebfbaa3d515647bfb259c` |
| Architecture | 16 layers, embedding 1024, 8 heads, 128 outputs |
| Retained archive resource description | 30 unpacked members; 2,010,848,588 bytes |

The upstream manifest's bytes match the ceiling pin. The reviewed native loader
explicitly calls `load_parameters(... step=6_400_000, use_ema_params=False)`
(`chess_native_270m_gpu.py:143–165`). Both source and checkpoint trees must be
verified again before loading on any later rented host. No weights were fetched
or executed for this report.

The completed ceiling experiment is strong evidence for the **external model**,
not evidence of Qwen transfer: 512 candidate games, 458/30/24, but an unbracketed
fit outside its calibrated panel. There is no finite corroborated Elo estimate
to import. Its replayable histories and teardown evidence remain unchanged.

### Earlier experiments are not this experiment

* `docs/appendix-b-value-and-harness.md:60–138`: 26 A–Z text buckets learned from
  Stockfish-labeled ChessBench scalar values. At 60k and 1M pairs, match score
  stayed 0.00; hybrid reranking was neutral at its tested size. Neither used the
  native teacher's 128-component predictions.
* `LEGAL_POLICY_VERDICT.md`: Stockfish-improved soft probabilities **over legal
  actions**, not distributions over value bins for each action. Treatment reduced
  static expected regret (1013.2 → 966.9cp), but its 50-game treatment-minus-control
  match interval was `+0.070 [-0.070, +0.220]` and the CoT guard failed.
* These results justify caution and strong interface/game gates. They neither
  refute nor positively predict native full-distribution transfer.

## 3. Teacher labeling contract

Verified in `chess_trainer/chess_native_reference.py:32–176` and the pinned GPU
loader, rather than inferred from the paper:

1. **Input:** valid standard-chess, nonterminal root; preserve initial FEN,
   complete UCI history, and current FEN. Replay history and require exact FEN
   equality. Reject Chess960, invalid boards, nonrepresentable counters, and
   terminal/no-decision roots; never silently normalize clocks to `0 1`.
2. **Preprocessing:** absolute board orientation; 77 FEN tokens, side first,
   expanded board, compact castling string right-padded, en-passant square,
   halfmove/fullmove counters. No color reflection. A row is those 77 tokens,
   the action ID, and a dummy return token: length 79.
3. **Actions:** all legal actions, bijective UCI ↔ the exact 1,968-action upstream
   vocabulary, including promotions/underpromotions. Ascending global action ID
   is the canonical order; lexical UCI order is not the teacher's tie rule.
   No teacher-selected top-K or omission of bad legal moves.
4. **Output:** predictor shape `(A, 79, 128)`; take `[:, -1, :]`.
   These are already normalized **log probabilities**, not raw unnormalized
   logits. They suffice: any additive logit constant cancels in softmax.
5. **Support:** edges `i/128`, centers `v_i=(i+0.5)/128`, `i=0..127`;
   endpoint centers are `1/256` and `255/256`. The expected value is
   `sum_i exp(logq_i)*v_i`.
6. **Perspective:** root's current mover **for both colors**. Do not invert
   Black, feed successor FENs instead of action-conditioned roots, or perform
   a second `1-value` flip after the action.
7. **Temperature:** fixed `T_teacher=T_student=1`. Normalize the saved log vector
   in float64 after validating shape and original normalization (existing
   `atol=rtol=2e-5`). No entropy tuning, post-hoc temperature, tail truncation,
   top-k renormalization, expectation-only archive, or 26→128 interpolation.
8. **Numerics:** reject NaN/+inf, empty/all-minus-inf rows, corrupt shape, and
   materially unnormalized rows. Exact zero-probability bins may be represented
   by `-inf`, with `0 log 0 = 0`; never epsilon-smooth targets to change the task.
   Store finite probabilities in a binary float64 tensor and use a finite JSON
   metadata format. Preserve full precision outputs before any storage reduction.

**Terminal/saturation semantics.** Terminal roots have no action targets and do
not consume the 1,150 training-root quota. For a legal action whose successor is
terminal, retain the native root-action distribution unchanged in both arms:
do not manufacture a hard 0/0.5/1 label in just one arm. Record successor outcome
as an audit field. Play ends using the frozen game's outcome rule.

The native policy separately clamps successor fivefold/claimable-threefold
repetition scores to 0.5 using full history. Preserve **raw** predictions for
training; apply the identical repetition override to both Qwen value scorers at
serving. An override is rule-based policy logic, not a modified teacher target.
No extra mate or Stockfish target blending is introduced.

Near-certain teacher predictions remain near-certain: soft KL naturally tends
toward hard-label CE as entropy vanishes. No artificial desaturation, clipping
to broaden distributions, or importance upweighting of disagreement positions.
Report entropy/margin strata and the number of genuinely soft rows before
spending on training; if nearly all rows are effectively one-hot, the contrast
has little information to isolate.

**Export blocker.** `ReferencePolicy.analyse` retains `ActionScores.log_probs`,
so labeling is feasible inside the native process. The existing loopback service
(`chess_native_270m_gpu.py:287–334`) exports only a selected move and diagnostics,
not that matrix. A new experiment-only offline batch exporter is required; do
not alter/restart the old service. It must archive every legal action and bin.

**Numerical certification blocker.** The older GPU preflight's strict CPU/GPU
numerical check failed despite behavioral agreement. The completed ceiling
accepted behavioral parity over 64 fixtures plus two GPU replays each; that does
not certify distribution tails. Later labeling must pin one runtime and GPU,
check deterministic repeated full vectors, and publish full-vector CPU/GPU
differences. Proposed acceptance on that pinned GPU: repeated-vector max absolute
probability difference ≤`1e-6`, no action-map/perspective errors, normalization
within the existing tolerance. Cross-device discrepancies must be disclosed;
do not average devices or claim the CPU and GPU distributions are identical.
Failure is a stop, not permission to swap ordinary/EMA parameters.

**Licensing.** The pinned upstream manifest and vendored `UPSTREAM_NOTICE` state
Apache-2.0 for code and CC-BY-4.0 for weights. Preserve the Apache license/notices;
attribute DeepMind, source commit and exact weights, link CC-BY-4.0, and identify
labeling/distillation modifications in any released corpus/checkpoint metadata.
Qwen3-8B's own model/license and each position/commentary source need their own
release review. Teacher-weight permission does not license unrelated PGNs or
commentary, nor settle all legal questions about releasing derived predictions.
No data/checkpoint redistribution is authorized by this report.

## 4. The ONE Qwen interface selected for pricing

### 4.1 Virtual 128-class readout through existing LM vocabulary

Use the first 128 lexicographically sorted two-uppercase-letter strings `AA..ZZ`
whose encoding under the pinned tokenizer is exactly one token. This is an
arbitrary fixed codebook, **not** an assertion that English letters know values.
Local inspection found 552 eligible strings; the selected 128 begin `AA, AB, AC`
and end `FE, FF, FG`. Each class has a distinct existing ID, no special token.

Workspace-local tokenizer:
`.cache/huggingface/hub/models--Qwen--Qwen3-8B/snapshots/b968826d9c46dd6066d109eabc6255188de91218/tokenizer.json`

* File SHA-256: `aeb13307a71acd8fe81861d94ad54ab689df773318809eed3cbe794b4492dae4`
* Codebook SHA-256: `2696deca4a0860ce1433a1d086d0e321cc92c233281a7ad92ed629e16c72c75a`
* Hash encoding: UTF-8 `json.dumps([(label,[id]),...], separators=(',',':'))`.
* **Do not substitute numeric labels 0–127:** the local tokenizer produces ten
  one-token, ninety two-token, and twenty-eight three-token numeric labels.

This cached tokenizer is a **proposed** execution pin, not proof of the remote
champion's historical tokenizer. Remote tokenizer identity/readback must agree
before any update. A mismatch blocks, rather than silently regenerating labels.

Fixed value prompt, with literal newlines and no chat template:

```text
Evaluate this legal action for the side to move. Return the learned 128-bin value code; low bins mean loss, high bins mean win.
FEN: {full six-field FEN}
Candidate move (UCI): {legal UCI}
Value code:
```

Encode this prompt independently and append exactly one codebook token ID.
Do not retokenize concatenated text, add a leading space to the label, append
EOS/newline, or score prompt tokens. This matches the explicit-ID Tinker
boundary contract. The opening-position fixture is 89 tokens including label;
§8 budgets 128–192, not 89 for every position.

This value prompt intentionally uses root FEN only. History is retained outside
the model for rule handling and evidence, not accidentally lost through a
stackless board copy. The champion's original terse scorer continues to receive
its original history-bearing prompt in all unchanged-policy evaluations.

### 4.2 Supported operations, not assumed heads

Installed Tinker SDK **0.22.7**, workspace-relative
`.pythonlibs/lib/python3.12/site-packages/tinker/lib/public_interfaces/training_client.py`:

* `forward_backward_custom`, lines 393–512, accepts only input type `"logprobs"`.
  It first runs `forward`, creates local differentiable logprob tensors, computes
  the callback gradient, then runs a second `forward_backward` with signed
  cross-entropy weights. This is **two forwards and one backward**, not direct
  hidden-state/full-vocabulary access.
* Lines 481–489 explicitly set `weights=-dLoss/dlogprob`.
* Lines 514–547 accept only target tokens/weights in a Datum. Grouping metadata
  stays in the caller, not invented provider tensor fields.
* `TrainingClient.forward`, lines 180–249, accepts a **list** of datums and returns
  per-target logprobs without an optimizer update. Chunk limits at lines 46–47
  are 1,024 datums / 5,000,000 estimated bytes. This is a feasible batched
  inference path for the same vocabulary representation, not a new output head.
* Lines 443–444 require local PyTorch. **Torch is absent here.** No installation
  was performed. The supported SDK path is source-verified, not runtime-tested.

Restore through `create_training_client_from_state`, as used by `sft_train.py`,
not fresh `create_lora_training_client` or sampler-only loading. Train only the
restored rank-128 adapter parameters; inherited embeddings/LM head are not newly
initialized. Both arms inherit the same existing vocabulary bias. Provider
module selection and optimizer restore readback remain preflight requirements.

Fireworks ordinary SFT, River's current project interface, and a custom
hidden-state head are **not alternative arms**. None is authenticated here to
provide the required identical champion state/moments and exact custom objective.

### 4.3 Exact loss and grouping

For root `s`, legal action `a`, class `i`, let `ell_sai` be the model's
teacher-forced logprob of the code token under the shared candidate prompt:

```text
p_sai = softmax_i(ell_sai)                    # conditional on the 128 codes
q_sai = softmax_i(native_logq_sai)             # T = 1, full native distribution
h_sai = 1[i = first_argmax_j(q_saj)]           # ONE information-reduced control
KL(q || p) = sum_i q_i * (log q_i - log p_i)
d CE(q,p) / d ell_i = p_i - q_i
```

Treatment uses **forward KL, teacher → student**, summed over the 128 classes.
The control uses the exact same expression with `h` (hard modal value bucket,
ties to lower bucket index). Hard labels isolate distribution richness from
teacher identity while keeping categorical loss, support and parameterization
identical. It deliberately discards uncertainty and can change the expectation;
that information loss is the treatment axis, not a teacher-quality contrast.
There is no second expected-value control.

Loss per value root is the mean across **all its legal actions**, not a flat
mean across the corpus's actions. Give each root weight 1; high-mobility roots
must not receive extra learning weight merely for having more candidates.
Sum over bins, **do not divide by 128**. Mean over root slots in each update.

For commentary roots use ordinary completion CE averaged over that row's
loss-bearing tokens, weight 1. Prompt/padding masks are zero. In value datums
only the single class-token logprob enters the scalar loss. Commentary order,
weights, targets and masks are identical in both arms.

Implement the whole root-normalized scalar objective in the SDK callback.
For a value token its signed backend CE weight is `q_i-p_i`, including the
root/action/batch normalization. Merely making 128 copies with CE weights `q_i`
would instead train **full-vocabulary** CE, adding code-mass pressure; that is
not the specified conditional KL. Do not use detached softmax or omit its
normalization gradient. Both arms send all 128 labels through the same custom
path, even though hard-label training could be made cheaper.

If request limits require splitting a logical update, normalize globally, retain
all 128 labels for a candidate in the custom calculation, accumulate gradients
across microbatches at fixed weights, and issue exactly one optimizer step.
No optimizer update may intervene between custom forward and backward.
No stochastic dropout mismatch is assumed away: require provider confirmation
or empirical gradient/replay parity. API limits and billing for this two-pass
path are currently unmeasured.

Use stable float32/64 logsumexp; zero target terms contribute zero. Do not clamp
student logprobs into a flat-gradient region. Under highly peaked `q`, `p-q`
remains finite; if the target becomes effectively hard, report that and stop
claiming a rich-distribution contrast. No advantage clipping or RL objective.

### 4.4 Serving is part of the experiment

The trained readout is **used**: for every legal move obtain all 128 class
logprobs, compute `V_Q(s,a)=sum_i p_sai*v_i`, apply the native repetition override,
then choose the maximum with upstream action-ID tie breaking.

**Selected evaluation/serving transport:** a separately restored, read-only
`TrainingClient.forward` client per frozen child state, with zero CE weights,
batched across actions/classes; never `optim_step` on these evaluator clients.
Retain the one-token target index from each shifted Datum. This avoids requiring
one sampler request per class. Such clients are not GPU-self-hosted Qwen, but
they are training-pool clients, **not the existing production SamplingClient**.
Lifecycle, idle/resource charges, cold-start time, read-only guarantees and
forward-versus-sampler numerical parity require later authentication. Their
evaluation usage must not contend with the higher-priority LR experiment.

The existing `SamplingClient.compute_logprobs` transport could compute the same
mathematical values but does send one request per class and internally requests
one generated token. It is **not selected for the pilot value scorer**. Its cost
and latency implications are disclosed in §8, not used to pretend batching is
unavailable. There is no silent transport switch on timeouts.

This is a **Qwen vocabulary-value policy**, not a hidden-state value head and
not the unchanged shipped UCI sequence-logprob scorer. It is a separate policy
class. Both trained arms use exactly this policy, with no runtime teacher,
Stockfish candidate ranking, shortlist, random fallback, search, ensemble,
opening softmax, or the champion's logprob-margin finishing guard. Those margin
thresholds cannot be transplanted onto [0,1] values.

The unchanged champion is evaluated under its own frozen shipped policy.
This unavoidable policy difference means a treatment/champion result alone
cannot isolate distillation; **treatment/control superiority is indispensable**.
Report completion as guaranteed by legal enumeration, not learned legality.
Missing/invalid bin scores or exhausted latency budgets are errors/forfeits,
never silent substitution by the champion.

Also evaluate both child checkpoints under the **unchanged shipped scorer**,
using `engine_policy.shipped_config` and `evaluate.score_legal_moves` without
score reinterpretation. This measures whether the general Qwen move interface
improved, rather than only its new value readout. If that test fails, the report
may describe a value-policy result, but may not claim improvement to the shipped
engine or approve scaling under this design.

## 5. Preregistered comparison and exposure

This is one proposed comparison, not an armed campaign:

| Control held fixed | Declaration |
|---|---|
| Parent | exact champion full state above, including moments/step |
| Treatment / control | full 128-bin `q` / modal-bin one-hot `h`, from the same stored vectors |
| Base, adapter, tokenizer, head | same Qwen3-8B/rank128/tokenizer/codebook; no new head/reset |
| Optimizer | Adam; LR `2e-4`, beta1 `0.9`, beta2 `0.95`, epsilon `1e-8`; constant, no warmup/decay |
| Optimizer provenance | preserve moments/global step; freeze provider weight-decay behavior before execution, currently not authenticated |
| Schedule independence | historical constant recipe used only as a common nuisance setting; no tuning or importing a winning arm from the independent LR experiment |
| Training budget | one epoch, 1,250 logical root slots: 1,150 distinct value roots + 100 commentary rows (8% slots) |
| Ordering | source-game-hash split first; fixed seed `593001`; identical serialized order, interleaved commentary, no reshuffle |
| Update | 10 logical root slots; 125 optimizer steps; same action groups and microbatch boundaries |
| Readouts | initial, step 60 and final step 125; only final endpoint eligible, never best-loss/best-bench cherry-picking |
| Repetition | no repeated value roots; commentary exposure recorded, not falsely labeled fresh |
| Stopping | paired stops; no finishing the cheaper control after aborting treatment or vice versa |

The 8% commentary prescription follows the shared continuation defaults
(`cot_guard.CONTINUATION_DEFAULTS`) but is **8% logical slots, not 8% physical
tokens or 8% inference cost**. Value expansion repeats prompt computation 128
times per action. Publish unique roots, candidate pairs, logical loss mass,
physical prompt/target tokens, custom forward/backward tokens, and commentary
tokens separately. This small exposure is a learnability pilot, not a
pretraining-scale claim.

Do not independently retune loss scales or LR until both arms look good.
Changing commentary fraction, codebook, loss normalization, provider, parent
moments, or batch size after seeing results invalidates this contrast.

## 6. Frozen inputs, independence, and current data blocker

**Frozen now:** teacher/source/adapter identities, available historical instrument
bytes (§10), codebook definition/hash, target/loss specification, split algorithm,
sample sizes, inference policies, endpoint and stopping rules. Historical native
bundles are reference evidence, not newly independent training/test datasets.

**Not frozen and NOT claimed available:** a provenance-complete representative
training corpus, new independent holdouts, commentary replay slice and fresh
opening families with full-file hashes. The old frozen `execution_inputs`
archive contains instruments/manifests, not the promised 1,000-position dataset
bytes; a dataset registry pointer does not solve this. No giant corpus pull or
invented SHA substitutes for missing bytes. **This is a blocking prerequisite
to pilot approval, not an omitted paid step to improvise during execution.**

The later freeze must produce a single content-addressed input bundle with:

* **1,150 training value roots**, 100 commentary rows, **512 validation roots**
  from distinct source games, **512 final sealed roots** from disjoint games.
  A 32-root subset of training, never a holdout, is reserved for learnability
  inspection. Use a representative game-source sample, not selected champion
  failures, teacher wins, or only tactical puzzles.
* Define phase strata by the existing shared phase rule; preserve the source
  population's phase/mobility/color proportions within integer rounding and
  report them. Include checks, castling, en passant, promotions and nonterminal
  late endings in a separate mechanics fixture set, not by biasing the headline
  representative sample toward those cases.
* Split **by source game before taking positions**; one headline holdout root per
  source game. Canonical board key uses placement, mover, castling and legal
  en-passant semantics, ignoring move counters for duplicate detection only.
  Preserve original counters in actual prompts. Reject cross-split canonical
  board duplicates/transpositions; never claim that different histories or
  counters alone make a position independent.
* Compare against known champion-lineage consumed windows, prior distillation
  packs, commentary FENs, public eval packs, and the consumption ledger. Keep
  source-game IDs, raw-source revision/SHA, position offsets and overlap reports.
  Missing historical game IDs mean **unknown prior exposure**, not zero overlap.
  If novel-to-champion exposure cannot be established, do not call this a
  fresh-data effect; no relaxation without an amended approval packet.
* Every root retains initial FEN, full UCI history, exact current FEN, legal
  action IDs, all teacher log/probability values, target derivation, source
  license, and ordinary-parameter/runtime fingerprint.
* Each train/validation/final/commentary/opening file gets byte count, row count,
  whole-file SHA-256 and immutable object key. Hash the label tensor separately,
  plus action/code mappings, tokenizer, masks, batch order, instruments, package
  locks, opponent binary/config and analysis. Seal final split access until both
  candidate checkpoint identities are fixed.
* Record consumption at **successful training updates**, not labeling/build
  time, through `consumption_ledger.py`: unique source units plus actual
  physical repeats and logical doses; do not count duplicate resumes as fresh
  examples. Shared root exposures across arms are separate compute, not twice
  the unique data supply.

The future opening lists must be generated/frozen once, exclude earlier
campaign families used for selection, and split disjointly across diagnostic,
broad, ladder and final sets. Reusing the completed native ceiling's openings
would not meet the independent-final requirement.

## 7. Gates: learning, games, same-instrument Elo, final replication

All following numbers are **proposed fixed samples**, not completed tests.
No small static effect licenses a larger training budget.

### Gate 0: zero-update readiness and economic stop

Before any training: provenance/licensing/input freeze; remote identity and
moment restoration; tokenizer/codebook equivalence; teacher full-vector exporter
and replay; custom-loss correctness; sampler/state parity; explicit token billing
and request limits. Require measurement of cost and p95 latency at production
candidate counts, including queuing and save/resume overhead. Proposed deployment
utility limits: value-policy p95 move latency **≤10 seconds and ≤2× unchanged
champion p95**, billed cost per move **≤2× champion**, no fallback.

The present 128-sequence expansion is expected to fail cost utility under the
explicit token-accounting scenarios, even with an 80% cached-prefill discount.
Batching removes much of the network overhead; it does not establish a billable
token deduplication discount or measured latency. Do not run a paid preflight merely to override
this rejection. If a user separately elects to test readiness, see the
strictly proposed, unapproved subcap in §8.

### Gate 1: small learnability and safety screen

* At step 60 and 125 inspect the 32 training roots plus all 512 validation roots.
  Track conditional KL to full teacher, top-action agreement, expected-value
  error, teacher regret and action-margin/entropy strata. Compare both arms to
  their **identical initial virtual readout**, not to an unrelated base model.
* Treatment must reduce training KL by at least 20%, validation KL by at least
  10%, and validation expected teacher-value regret by ≥0.01 against its initial
  readout. Treatment-minus-control validation regret must have a negative upper
  97.5% bound. These are screening thresholds, not Elo or proof of human strength.
* At initial, step 60 and step 125 run **60 value-policy games per arm** (30
  opening/color pairs at each look). Evaluate the unchanged champion once on the
  final diagnostic set (60 games). Two consecutive decreases in an arm's
  value-policy match score across its three looks stop **both** arms. This is
  a futility rule, not selection of the initial/midpoint checkpoint for promotion.
* Run the shared CoT guard for parent/control/treatment on 256 frozen prompts at
  step 60 and 125, with parent results reused only if byte-identical protocol.
  Include greedy format/legal checks and claims at the actual explanation
  serving temperature. Require parent metrics to be present; absent child
  metrics or no jointly legal regret comparisons fail, not “not applicable.”

At step 125 the hard learnability, game-trend and CoT gates all must pass before
any broader games. Training loss or teacher agreement alone can never advance.
Static label entropy diagnostics can reject an uninformative contrast before
training; they cannot choose a favorable subset after scores arrive.

### Gate 2: broad practical-policy and unchanged-shipped-policy confirmation

Primary broad bench: **400 games each** for champion, hard control and full
treatment (200 opening/color pairs), matched across policies. Cover a broad
frozen starting-position/opening population rather than teacher-selected
failures. Stockfish is opponent/adjudicator only, never a candidate selector.
Use Stockfish Skill Level 0, 0.05 seconds/move, Threads 1, Hash 16 and a fresh
engine process per game for diagnostic/broad games. All games end on automatic
outcome (`claim_draw=False`) or a draw at 300 post-opening plies. Apply identical
caps/timeouts across arms. Stockfish's internal strength randomness is not
seed-controllable: opening/color pairing does not claim identical opponent moves.

Required treatment-minus-control **and** treatment-minus-champion:

* match score point gain **≥0.05** and lower simultaneous confidence bound >0;
* severe-blunder rate (≥300cp on model-played moves) upper difference bound ≤+0.02;
* no increased protocol/timeout forfeits, and latency/cost utility gates pass.

For a literal improvement of the shipped Qwen engine, additionally run
**400 games per child under the original shipped scorer**, paired to the same
400 champion games. Require the full child to clear the same +0.05 point and
positive lower-bound gates against both hard child and unchanged champion.
A failure blocks scaling under this proposal, even if the value readout won.
This secondary preservation/transfer instrument is not another training arm.

Run the CoT guard again on endpoint identity, using the frozen protocol. Preserve
unassisted terse legality as a separate diagnostic, not harness completion.

### Gates 3 and 4: ladder and independent final confirmation

For each gate, run **768 games per policy**: champion + hard-value control +
full-value treatment. Six frozen calibrated internal rungs, **64 opening
families per rung, each played both colors**. Gates 3 and 4 use disjoint fresh
opening families; Gate 4 also opens the 512-root sealed final static set and
256 fresh CoT prompts. Checkpoints, policies, thresholds and sample size are
locked before Gate 3; no retuning or new training before Gate 4.

Use **one common extension of the original shipped-engine ladder instrument**
for all three policies and both confirmations: preserve its Stockfish 17 binary,
weak-rung mixing, node/time settings, guards appropriate to each declared policy,
and exact `elo_calibration.json` bytes for all three policies and both stages.
The six rungs are **`sfmix-20,sfmix-10,1320,1500,1700,1900`**. The first two use
Skill 0 / 16 nodes with 20% / 10% seeded random-legal opponent moves, calibrated
to internal 962 / 1087 in the pinned file; the others use UCI_LimitStrength at
the stated UCI_Elo and 0.05 seconds/move. Threads 1, Hash 16, fresh process and
the same 300-ply cap apply. Disable ladder early stopping for these fixed panels;
an approved safety/budget stop instead marks the stage incomplete.
Materialize every resolved setting in the execution manifest before approval.
Do not switch to
the native teacher's high-rating ceiling panel for the treatment. If the
candidate/control/champion is unbracketed or calibration unavailable, return
**unresolved**, not a favorable extrapolated Elo or an automatic panel extension.

**Harness blocker:** the current `elo_ladder.py` starts games from `chess.Board()`
and saves rung aggregates; it does not accept these frozen opening/history
families or emit all per-family records needed for paired clustered analysis.
An experiment-only adapter/recorder and independent analyzer must be built and
verified before this panel is purchasable. Reuse the pinned opponent function,
rating convention and calibration, but do **not** run the stock CLI and relabel
its aggregate output as this design. Freeze the extension's whole-file hashes
after verification. “Same instrument” means the identical extended instrument
for champion/control/treatment, not a claim that the current CLI already provides
this protocol. No historical champion rating substitutes for fresh matched games.

Minimum useful improvement at **each** ladder stage:

* treatment Elo point estimate **≥+50 internal Elo against champion AND control**;
* simultaneous lower confidence bounds on both differences >0;
* broad-game, severe-harm, CoT and latency/cost gates remain passed.

Final stage must independently satisfy the gates; do not rescue it by pooling
earlier favorable samples. A final failure means “not independently confirmed.”
These are internal instrument Elo units, not human/Lichess/FIDE ratings.
Even a pass requires a separate explicit adoption decision; never alter default.

### Uncertainty and stopping

Use 10,000 seeded bootstrap draws (`593002`) of whole source games for static
metrics, opening/color **pairs** for games, and whole opening families jointly
across policies/rungs for ladder differences. Moves, candidate actions, bins,
claims and paired colors are not independent trials. Rate estimates retain
their ratio-of-summed-counts definitions inside each resample.

Publish two-sided **97.5% intervals for each of the two primary comparisons**
(Bonferroni family-wise ≥95% for champion/control comparisons), plus point
effects, counts and ordinary descriptive 95% intervals. Ladder fitting must
propagate the pinned calibration uncertainty where source records permit; if
only point calibration is available, label intervals conditional and block a
claim of fully calibrated +50 Elo superiority until that gap is resolved.
Never construct Wilson intervals using “number of clusters” as trial count.
Degenerate/sparse clusters produce unavailable uncertainty, not perfect certainty.

The samples can resolve a large effect, not guarantee 80% power for a +50 Elo
effect. Illustratively +50 Elo near equal strength is about +0.071 score;
at 384 independent pairs a maximally variable paired score difference in
[-1,1] has SE up to 0.051, so a modest real gain can remain inconclusive.
No “not significant = equal” interpretation and no optional sample extension.
Require a preregistered power simulation from admissible archived pair variances
before purchasing the full panel; otherwise accept a conservative rejection
screen, not a guaranteed discovery experiment.

Stop immediately for provenance drift, invalid/missing labels, failed CoT guard,
identity/mapping errors, unresolved spend, cap/deadline breach, failed game gate,
or two consecutive scheduled game declines. Preserve completed evidence and
classify the reason. No extra epochs, larger corpus, altered target,
loss-selected checkpoint, “one more rung,” or hidden fallback.

## 8. Price and time: complete costs, not training alone

### Public rates and measured facts

Public sources retrieved 2026-09-12, without credentials/model requests:

* [Tinker official Models & Pricing](https://tinker-docs.thinkingmachines.ai/tinker/models):
  `Qwen/Qwen3-8B` **$0.195/M prefill**, **$0.039/M cached prefill**,
  **$0.60/M sampled output**, **$0.44/M training**; checkpoint storage
  **$0.10/GB-month**. The page publishes machine-readable `models.json`.
  Search snippets showing older $0.13/$0.40 prices are not used.
* [Lambda official pricing](https://lambda.ai/pricing): single A10 **$1.29/hour**,
  before applicable tax. This matches the prior native run's historical quote,
  but does not establish capacity or reserve an instance.
* Native ceiling receipt: 24,384 native moves, **151ms mean / 235ms p95**,
  3,682.58s synchronized inference; 512 games in 2h03m09s (~249 games/hour);
  total retained liability allowance $3.2895/2.55 host-hours, **not a reconciled
  invoice**. This measured teacher is not a Qwen-distillation throughput test.
* Champion final run heartbeat reports 55.5M tokens/hour, but is a point heartbeat
  from ordinary SFT, not sustained throughput of a custom two-pass grouped loss.
  Historical ordinary SFT figures cannot be substituted for this measurement.
* Archived champion scorer: 214,270 calls / 8,568 moves ≈25 candidates/move.
  The new value scorer's throughput, cache hit rate, batch limits and latency
  are **unmeasured**.

### Arithmetic and assumptions

Let `A` be mean legal candidates, `P` prompt+label tokens, `M` model moves/game.
Use illustrative low `(A=25,P=128,M=40)` and high `(40,192,80)` scenarios.
These are sensitivity cases, **not guaranteed upper bounds**; legal sets can
exceed 40 and games can reach 150 model moves. Before launch, actual token
counts and per-request worst-case reservations must prove the approved cap.

```text
value tokens / game = M * A * 128 * P
value scoring $ / game = tokens / 1e6 * R_forward      # no cache discount
value training tokens / arm = 1150 * A * 128 * P
training $ / arm = tokens / 1e6 * (0.44 + 0.195)
```

For batched evaluation, `R_forward` is **unverified**: price a prefill-equivalent
scenario at $0.195/M and a training-rate scenario at $0.44/M until the provider's
actual forward-only billing is authenticated. Request batching alone is not a
per-token discount. The training formula assumes the custom initial forward costs prefill plus the normal
forward/backward training rate. **Billing classification is unverified.**
If both passes bill at training rate, replace 0.635 by 0.88 (about 39% higher).
Count prompt tokens despite zero loss masks. Commentary, retries and checks add
to this arithmetic; do not charge only the single target token.

Training per arm: **471M–1,130M token presentations per pass**, ~**$299–$718**
under the first billing assumption, up to ~$995 at double-training billing.
Both arms have identical physical work, including all 128 control codes.
No “control is free because its target is hard” discount.

At $0.195/M, value games cost **$3.195–$15.335 each** without caching; at $0.44/M
they cost **$7.209–$34.603 each**. Both value arms play:
`3×60 + 400 + 768 + 768 = 2,116 games/arm`, **4,232 games total**.
Champion plays `60+400+768+768=1,996`; unchanged-scorer children add 800 games.
Total planned games across all instruments: **7,028**. Parent's initial
virtual-value readout is counted twice intentionally to preserve matched
physical-arm accounting, even if byte-identical records could later be reused.

| Cost component | Illustrative USD range | Basis / remaining uncertainty |
|---|---:|---|
| Native teacher labeling | $3–$11 | 2–8 A10 host-hours including JIT/setup and transfer; 2,174 train/validation/final roots plus 32 fixtures = 2,206. Extrapolated from native moves, not measured batched export. |
| Treatment training | $300–$1,050 | custom two-pass billing range, commentary and checkpoint allowance |
| Hard-control training | $300–$1,050 | exactly matched work, same allowance |
| Both value arms: initial/mid/final diagnostic games | $1,150–$5,521 | 360 games × scenario cost |
| Both value arms: broad confirmation | $2,556–$12,269 | 800 games |
| Both value arms: first ladder | $4,907–$23,555 | 1,536 games |
| Both value arms: independent final ladder | $4,907–$23,555 | another 1,536 games, not “reuse the best result” |
| Unchanged champion evaluation | $50–$640 | 1,996 games, A=25–40, P=128–512, M=40–80, $0.195/M |
| Both children under unchanged shipped scorer | $20–$260 | 800 games, same scenario envelope |
| Static full-bin initial/mid/final + sealed checks | $420–$1,010 | 6×512 + 2×512 = 4,096 root passes; plus train diagnostics/rounding |
| CoT/terse preservation, opponent CPU, analysis | $20–$200 | sampled output tokens, adjudication, replay; no frontier grader assumed |
| Setup, dependency preparation, storage/transfer/relay | $5–$50 | allowance, not provider quote; includes label tensors and manifests |
| Serving/export and cleanup | $5–$50 | restored read-only evaluation clients, sampler parity/load reads and deletion verification; no full-weight export/deployment |
| Sampler generated-output charges on unchanged-policy games | $2–$6 | 2.8M–8.95M scoring requests × one generated token × $0.60/M; plus rounding |
| Forward-only billing sensitivity, value games + static | $0–$83,000 | incremental cost if $0.44/M rather than $0.195/M; not double-counted training |
| **Subtotal** | **about $14,700–$152,300** | excludes human engineering time and applicable tax |
| **All-in planning range** | **about $18,000–$190,000** | ~20% contingency, rounded; includes both arms and all three baselines/policies |

The value-game rows above use $0.195/M and the final sensitivity row adds the
higher forward-only scenario. If the sampler transport were substituted, its
542M–1.733B value-scoring requests would additionally generate up to that many
tokens: **$325–$1,040** at $0.60/M, plus static scoring output and retries.
That path is not selected and cannot silently replace the batched evaluator.
Production champion/unchanged-scorer children still use the sampler, so their
generated-token cost is explicitly included.

The native label tensors alone need about `2206*A*128*8` bytes:
**56–90MB** at these candidate averages before metadata; use a ≤1GB label/evidence
reserve. Checkpoint storage is a separate measured-size obligation: proposed
≤50GB, ≤30 days is ≤$5 at the current Tinker rate. Do not assume provider state
blobs fit that limit; read back sizes or stop. Replayable game/scoring evidence
can be much larger than labels; archive per-move class vectors and prompts once,
not 128 copies of every prompt. Propose ≤20GB evidence, with an explicit storage
and egress quote required. Allowances do not authenticate an unknown egress fee.

Human implementation/review time is **not quoted as free work**: expect roughly
4–8 engineer-days for exporter, exact grouped objective, serving adapter,
freezing, ledger integration, the missing paired-opening ladder recorder/analyzer,
and independent replay; labor price is unspecified.
No giant Qwen weight export or new endpoint is needed in this selected route.
If later required, this budget is invalid and must be repriced.

### Time and proposed caps — NONE APPROVED

* Teacher: 2–8 paid-host hours proposed; no idle host while Qwen trains/evaluates.
* Training: at a **hypothetical**, unmeasured effective 5–50M token presentations/h
  per forward, both arms' two passes imply roughly **38–905 hours**, before
  barriers/rehearsal. This broad extrapolation is deliberately not the historical
  SFT speed; provider contention and grouping can dominate.
* Value evaluation entails **542M–1.733B sequence presentations** across 4,232
  games, or **69.3B–332.8B forward tokens**. The selected SDK batches up to 1,024
  datums, so approximately 0.53M–1.70M fully packed chunk requests would suffice
  absent byte limits/per-move fragmentation (roughly 0.68M–1.70M when batching
  each move separately in these scenarios). Extra byte-limit chunks are possible.
  At **hypothetical** 50–500M forward tokens/h, evaluation alone is **139–6,657
  hours** (about 6–277 days). This is unmeasured, not a request-throughput forecast;
  batching could make it much faster than sampler scoring. Opponent play,
  native labeling and evidence sealing add time. Only a later measured forward
  throughput can close the deadline gate.
* Proposed hypothetical full-pilot envelope: **$190,000 and 30 elapsed days**,
  whichever limit is reached first, with all downstream costs reserved before
  starting. If measured worst-case projection fails either, do not begin one arm.
  This envelope is an explicit illustration of why the purchase is rejected,
  not a budget request silently accepted on the user's behalf.
* If explicitly requested despite rejection, a **separate capped readiness
  preflight** could be proposed at **$50, two A10 host-hours and six elapsed
  hours**, at most 32 teacher roots, 32 matched logical training slots/arm and
  16 full-candidate move timings/arm, including save/resume. It cannot create
  games, launch the main corpus, or roll spend into a pilot without new approval.
  It must stop without training if identity or runtime readiness fails.
* Any later pilot authorization must allocate separate ceilings for training,
  diagnostic, broad, first-ladder and final-ladder stages from the all-in envelope.
  Passing a stage cannot spend another stage's reserve or imply automatic scale.

Even full 80% prefill caching would only reduce the dominant value-game cost to
roughly $2,700–$13,000; it does not certify availability, training discounts or
acceptable per-move latency. Caching is upside sensitivity, not the budget base.

## 9. Exact resume, spend liability, evidence and teardown

If ever separately approved, implement these before a paid launch:

* A single approval manifest binds parent state, sampler, target tensor, corpus,
  tokenizer/codebook, provider/SDK/runtime, optimizer behavior, policy and all
  analysis hashes, stage ceilings, deadlines and maximum outstanding requests.
  Any mismatch prevents resume; no mutable aliases or newest-checkpoint lookup.
* A single-writer owner lease records PID and boot ID. Durable state contains
  adapter **and moments**, optimizer/global step, logical row/action order,
  microbatch cursor, RNG, consumed tokens and commentary cursor. Drain complete
  updates before checkpointing; never resume a half-applied optimizer update by
  guessing whether it committed.
* Save full state at bounded wall-clock intervals and each stage boundary.
  Persist immutable shard receipts then atomically advance pointers. A lost
  acknowledgment is reconciled before reissuing paid work. Model clients/futures
  use existing watchdog and timeout semantics; never leave a hung future able
  to spend outside the ledger.
* Extend the existing paid evaluation ledger, not a counter reset on process
  restart: reserve worst-case charge **before** submission, track committed
  and outstanding requests, unresolved retries, native host-hours, storage
  liability, taxes/egress assumptions and all prior experiment spend.
  Limit concurrency by remaining reserve, not just throughput.
* Immutable per-game evidence records initial FEN, opening family, both colors,
  **both sides' moves**, per-ply FEN, candidate list/action IDs, full Qwen bin
  vector and selected action, override/fallback diagnostics, model/policy hashes,
  provider usage, final FEN, termination rule and W/D/L. Hashes and counts without
  a replayable transcript do not corroborate results.
* Independent replay must check legal-set completeness, selected argmax/ties,
  history continuity, normalization, perspective, terminal adjudication,
  color/opening membership, and every record's receipt. Recompute final statistics
  from those receipts with a separately reviewed analyzer.
* Use the existing run-status and arm/lease discipline only in a later authorized
  execution task; this report creates **no launcher/workflow or arm file**.
  Block launch during higher-priority LR work rather than competing for the
  same Qwen base's training capacity.
* Native rental must have fail-closed on-host watchdog **and provider termination**.
  OS shutdown is not teardown. Preserve termination response and independently
  verify the exact host absent and no experiment-owned instances/volumes/endpoints
  remain. Account for a failed startup host until independently closed.
* Seal required evidence first; delete only experiment-owned scratch/export blobs
  and losing checkpoints after the stated retention period and separate deletion
  authorization. Preserve champion/native source assets and unrelated resources.
  Close Tinker training/sampling clients, inspect residual state storage and
  reconcile charges. If any liability is unknown, final status is
  `cleanup_unverified`, not “$0 remaining.”

## 10. Offline verification receipt and evidence index

Bounded single-process CPU check, no network/model clients: ~0.58 seconds for
synthetic mathematics/tokenizer/mechanics, plus local identity/hash reads.

* Verified 128 distinct one-token class IDs; numeric-label failure and codebook
  hash reported above. Verified opening prompt token count.
* For random 128-bin vectors, central finite differences against `p-q`:
  max error **1.36e-10** (soft), **6.02e-11** (hard); sum of gradients ≈0,
  additive-shift invariance, and a small gradient step reduces both losses.
* Stable normalization tested with synthetic logits spanning [-10000,10000].
  Uniform expectation is exactly 0.5 to numerical tolerance.
* Local native action rows matched all legal moves and global-ID ordering for
  opening, underpromotion, castling and en-passant fixtures (20/9/26/7 actions).
  Black-to-move preprocessing accepted; terminal root rejected.
* Champion snapshot identity fields matched registry and completed run receipt.
  No local check is represented as a teacher prediction, successful remote
  gradient, distribution certification, measured Qwen throughput, or strength.

For reproducibility, the synthetic loss check uses NumPy `default_rng(593)`,
two `normal(size=128)` draws for student and teacher, stable logsoftmax, and
central differences at epsilon `1e-5` on every coordinate. Check both softmax
teacher and first-argmax one-hot targets. Require max error <`1e-8`.
This does **not** test the absent torch/provider implementation.

### Whole-file pins checked locally

| File | SHA-256 |
|---|---|
| `docs/research/chess_native_reference/upstream_manifest.json` | `b2005dfba870d9134d0c63f13a4a661dd63d6959c3387d7aa1056716e12b5797` |
| `docs/research/chess_native_reference/repository_snapshot.json` | `07839c03f5ac4a733f088df0f348c6200ba64743fdee196eb15fb63bf6724361` |
| `artifacts/runs/commscale5_sft.json` | `28884763c40f43429a4e06f8e20538e08a04b4849b2f3aa8496e3056d00a776e` |
| `chess_trainer/chess_native_reference.py` | `76586801d83464d9fd71d864519ad027002b63f3a5a08abe6947837a16e7e7bc` |
| `chess_trainer/chess_native_270m_gpu.py` | `5fec5842fb1f83a76a95d120c3d165306961e0211579c04580d5a32ab83a2db0` |
| `chess_trainer/engine_policy.py` | `b8fae089475d47a5afd57e01dfba7281bce2458346fb5e4c0c6ee93451623785` |
| `chess_trainer/evaluate.py` | `4610b9d12b7ee0b123b0ea97b6f108e105dc402dd5e9297e541748a300676bd4` |
| `chess_trainer/cot_guard.py` | `313f105c60032f90feb45823273a9ad9b8cf32ef4946f4fdef4674fcecaf07c4` |
| `chess_trainer/elo_ladder.py` | `82ead6115def67a4c1422fb6874f012f0e7fb8c1a721264e6e3323a77fa1ee50` |
| `artifacts/elo_calibration.json` | `186eed4b7ea979ff45e8787f00484b6f584bc3538a5032fd083acc133bd947ed` |
| `docs/research/chess_native_reference/ceiling/execution_manifest.json` | `cefcc24c599b4e2925e57160b27919c731c7b0647f93d7166d5a80f710891e50` |

The frozen ceiling pins agree with the native/instrument hashes above. Source
citations additionally include `tinker_io.py` (shifted datums/masks),
`sft_train.py` (state restoration), `legal_policy_train.py` (prior weighting),
`legal_action_rl_run.py:292–331` (signed-weight API evidence), `cot_guard.py:32–134`
(actual thresholds and jointly-legal regret), `value_data_pipeline.py`
(old A–Z target representation), and the full
`chess_native_reference/ceiling/README.md` (completed evidence/cost/teardown).

**CoT hard limits carried into every gate:** legal and format drops ≤5pp,
jointly-legal regret worsening ≤25cp, groundedness drop ≤10pp; missing child
measurements fail. Additionally require the corresponding paired uncertainty
upper bounds to remain within those margins for final preservation. Claims
cluster by originating prompt/game, never as independent Bernoulli trials.

## 11. Final recommendation

**Do not authorize this pilot through the currently priced 128-sequence-per-candidate
interface.** Batched forward scoring is available in the SDK, and is the selected
transport; its production viability, billing and throughput remain unverified.
The design is expressible, preserves a fair full-versus-hard target contrast,
and uses its learned readout in actual moves, but it has unclosed runtime/data
gates and an unfavorable recurring serving/evaluation cost.

This is not a universal rejection of native distribution distillation, not a
reopening of the closed scalar-value/soft-action-policy experiments, and not a
proposal to replace Qwen with DeepMind. Keep the LR/schedule work independent
and first. A later materially cheaper, authenticated 128-bin interface could
warrant a newly priced capped preflight; no current result authorizes one.