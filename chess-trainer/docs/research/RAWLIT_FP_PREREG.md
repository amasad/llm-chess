# RAWLIT-FP pre-registration -- full-parameter raw pretraining stage (task #548)

Fixed BEFORE any campaign training. Escalation of task #522 (`RAWLIT_PREREG.md`
/ `RAWLIT_VERDICT.md`): the rank-128 LoRA capacity cap was flagged pre-hoc as
the likely binding constraint; the owner recorded the LoRA result as SUCCESS
(lane OPEN) and directed a full-parameter re-run. This campaign removes the
rank cap on BOTH arms, so capacity itself is never a confound.

## Question

Does the additive raw chess-literature pretraining stage help the terse 1M SFT
**at full parameters**, i.e. beyond what a rank-128 adapter could store? And --
the capacity question -- was the adapter cap the reason #522's +0.100 fell
short of its +0.115 band?

## Compute + data (all identical, all pinned)

- Hardware/trainer: rented Lambda Cloud GPU box(es) via `chess_trainer.lambda_lab`
  (TTL mandatory, self-terminate on box). All three trainings run the SAME
  trainer script (`chess-trainer/gpu_box/train_fp.py`), same parallelism
  config, same GPU type. Target box: `gpu_8x_a100_80gb_sxm4` (FSDP);
  smokes may use smaller boxes but the campaign arms must share one box type.
- Base: `Qwen/Qwen3-8B` from HF hub, bf16.
- Stage corpus: `rawlit_stage_s123679` (object-storage key; digest
  `cf339f809e79...`, 123,679 rows, seed-522 shuffle, 2,000 held-out rows in
  `rawlit_stage_heldout_s2000`). Byte-identical to #522's stage corpus.
- Terse corpus: `rawlit_dataset_s1000000` -- the BYTE-IDENTICAL 1M-row file
  both #522 arms trained (sha256 `7a76b3a3abd888674e26db842ceba03563bf74835
  3f0189e9994db8b43386e03`, multiset `51421d61c1f5...`). The sha256 is
  re-asserted on the box immediately before EACH arm trains; mismatch aborts.
- Data order: file order, trainer shuffle OFF, for every arm (same as #522).

## Arms (campaign `rawlitfp`)

| arm | init | trains on |
|---|---|---|
| `fp_control` | fresh base | 1M terse corpus |
| `fp_rawstage` | fresh base | stage corpus (prose only) |
| `fp_treat` | `fp_rawstage` final weights | the SAME 1M terse corpus file |

Recipe (all arms): full-parameter bf16, FSDP full-shard + gradient
checkpointing, global batch 128 rows, constant LR **2e-5** (the established
~10x-below-LoRA full-param rate; no warmup/decay -- a schedule would confound
the stage boundary), 1 epoch, max sequence 2048 tokens (truncate), loss on
completion tokens only.

**Declared design difference vs #522:** the treatment warm start carries
**weights only** -- no optimizer moments. #522's Tinker continuation carried
Adam state (declared confound there); persisting ~64GB of full-param optimizer
state across rentals is not worth the transfer risk. Weights-only is the
cleaner test of "what the stage stored"; recorded here so the two campaigns
are never read as identical designs.

## Bench path (pre-registered before any training spend)

Final weights of `fp_control` and `fp_treat` are uploaded **from the box** to
Fireworks as custom base models (`scripts/fw_upload_model.py` flow), deployed,
and pinned as `fireworks://model#deployment` registry pointers. Benches run
from the workspace through the existing harness (`CHESS_PROVIDER=fireworks`,
`wide_bench`, always-score argmax bench) -- the same code path the retired
Fireworks serving lane used. The stage checkpoint is NEVER uploaded or
game-benched: its characterization (held-out ppl vs fresh base on the frozen
512-chunk subsample, seed 522 semantics identical to #522; plus the 200-position
terse probe) runs on-box, descriptively only.

Rejected alternative: on-box vLLM serving -- would need the GPU rented for the
whole multi-hour bench and a new provider seam; Fireworks reuses dormant,
already-parity-gated plumbing and frees the box the moment training ends.

## Decision rule (fixed)

Benches: 150-game sampled wide bench + 50-game always-score argmax bench per
SFT arm (going straight to the 150-game band; #522 already spent the 50-game
escalation step and landed inside its band -- re-running that dance buys
nothing).

`fp_treat` OPENS the full-param raw-pretraining lever iff, vs `fp_control`:

1. Sampled completion gain > `ab_stats.cross_arm_threshold(150)` (= +0.115);
2. argmax `fallback_move_rate` not worse by > 3pp;
3. argmax greedy match does not lose beyond the band (shipped-policy guard,
   `verdict_fallback.pick_guarded_winner`);
4. corroboration (`verdict_fallback.corroborate`) does not reverse it.

Anything else CLOSES the lever at this budget. Secondary axes (sampled match,
greedy completion/match, blunder rates, forfeit ply) reported with bands, never
gating. **Capacity verdict (the task's actual question):** reported
descriptively by placing the fp arms next to #522's LoRA arms -- different
trainer/hardware, so cross-campaign deltas are context, never gating. If
task #547's wider re-bench lands before our benches run, its tighter band
refines threshold (1) (recorded in the results doc if so); we do not block on it.

## Dollar cap (hard, pre-registered)

**Total Lambda spend cap: $450** (amended from $400 BEFORE any campaign
training, after the smoke measured real throughput -- see RAWLIT_FP_OPSLOG.md;
the original figure was set with no throughput data). Sub-budgets: kill-switch
drill <= $1; smokes + resume-proof <= $50; campaign trainings <= $360;
contingency ~$40. Forecast
check after the first arm's first checkpoint interval: if the extrapolated
campaign total exceeds the cap, STOP, terminate, and record a budget NO-GO.
Fireworks side: 2 model uploads + scale-to-zero deployments (~$10-30 inference
for ~400 games) -- outside the Lambda cap, inside normal bench spend.

## Ops (standard contract + box specifics)

- Every rental via `lambda_lab` (TTL <= 24h, dry-run default, on-box fail-closed
  self-terminate). After any session `status` must show $0/hr.
- Kill-switch drill (one-time, BEFORE long rentals): cheapest box, 0.25h TTL,
  self-terminate observed firing with zero workspace involvement; recorded in
  `RAWLIT_FP_RESULTS` notes + drill checklist below.
- Checkpoints: the box writes full bf16 weights + a data-cursor sidecar every
  interval (<= ~45 min of compute); the workspace relay
  (`gpu_box/relay_pull.sh` under a workflow) mirrors each interval to Object
  Storage so a TTL self-terminate never loses more than one interval.
  Resume-across-rentals (fresh box, pull weights+cursor, continue in file
  order) must be PROVEN in the smoke before the campaign trains.
- Smoke (pre-campaign, on the campaign box type): a few hundred steps ->
  checkpoint -> relay push -> terminate -> fresh box -> resume -> export ->
  Fireworks upload -> a mini bench through the real harness. Every phase the
  campaign will touch fires once cheaply first (#522's only crash was its one
  never-exercised phase).
- Registry: arms append checkpoint entries; nothing touches the serving
  `default`. Verdict publishes through `verdict_tables` + `verdict_fallback`
  guards into `RAWLIT_FP_VERDICT.md` and cross-references `RAWLIT_VERDICT.md`.

## Addendum -- task #563: is the cross-era gap capacity or instrument?

Fixed BEFORE any #563 benching (appended 2026-08-11). The rawlit-FP verdict
left a non-gating cross-era gap: `fp_control` (full-param, Fireworks bench
path) read 52.7% sampled completion / 0.300 argmax match, while the #522
LoRA-era control `rawlit_control_sft-0654a180` on the byte-identical 1M corpus
read 32.3% / 0.21 on the Tinker bench path. Cross-trainer AND cross-serving
instrument; completion has moved +52pp from decoding alone before
(greedy-gap memory), so the delta proves nothing yet.

### Evidence ladder (stop at the first step that resolves it)

**Step 1 (~$20, inference only).** Merge the banked LoRA control's sampler
(`tinker://...sampler_weights/chess-sft-sampler-d1f74ccb`) to full bf16 via
the existing all-linear export flow (`scripts/prep_fw_engine.py`, provenance
manifest + `provider_parity` audit vs the Tinker source), upload to Fireworks
as `rawlit-control-lora-merged`, deploy, and re-bench through the IDENTICAL
path/config `fp_control` used: 150-game sampled `wide_bench` + 50-game
`wide_bench_argmax`, `CHESS_PROVIDER=fireworks`, via `bench_lanes` with the
same envs as `scripts/rawlitfp_verdict.py`.

Pre-registered read (primary axis: sampled completion; band =
`ab_stats.cross_arm_threshold(150)` = 0.115 around the Tinker-era 0.323):

- **>= 43.8%** (0.323 + 0.115): the cross-era gap was the instrument
  (serving/decoding path), NOT full-param capacity -- publish CLOSED in
  RAWLIT_FP_VERDICT.md's capacity section; the $300 GPU A/B does NOT run.
- **< 43.8%**: instrument exonerated at this band; the capacity question
  stays open -> step 2 is authorized.
- Secondary, never gating: argmax match (band `cross_arm_threshold(50)` =
  0.20 swamps the 0.30-vs-0.21 delta -- reported only), fallback rate,
  blunder rates.
- Parity-audit outcome is recorded but does not gate the read: `degraded`
  parity would itself BE evidence that the instrument moves results.

Spend cap step 1: <= $25 Fireworks inference (upload free, scale-to-zero
deployment deleted after benches). No Lambda spend.

**Step 2 (~$300, only if step 1 exonerates the instrument).** Within-campaign
A/B on ONE rented 8xA100 box (lambda_lab, TTL <= 24h, hard cap $330 incl.
contingency; kill-switch drill already passed 2026-08-09): same
`gpu_box/train_fp.py` trainer, same 1M corpus digest (`7a76b3a3...`,
re-asserted on box), LoRA-128 arm vs full-param arm, both endpoints uploaded
and benched through the same Fireworks path. Winner rule: same primary axis +
guards as the main prereg (sampled completion band 0.115, argmax fallback
<= +3pp, argmax match not below band, corroboration).

*Amendment (recorded 2026-08-11, BEFORE any step-2 training; after step 1
read EXONERATED at 28.7% < 43.8%):*

- **The full-param arm is the already-trained `fp_control`** (same trainer
  script, same box type, same corpus digest re-asserted on box, same bench
  path/config, benched 2026-08-10 at 52.7%/0.300). Retraining an identical
  full-param arm would spend ~$160 to re-draw the same numbers; the only
  uncontrolled difference is run date. Revised step-2 spend: ONE LoRA-128
  training (~7h) -- Lambda hard cap **$200** (train <= $170, contingency $30).
- **LoRA-128 arm recipe** (mirrors the #522 Tinker convention at matched
  data): `train_fp.py --lora-rank 128`, adapters on every linear projection
  incl. `lm_head` (Tinker trains the unembed too), lora_alpha = 128
  (scale 1.0), dropout 0, base frozen, **LR 2e-4** (the established ~10x
  full-param rate; same constant-LR/no-schedule rule), everything else
  identical to fp_control (global batch 128, micro 16, max-len 2048, file
  order, shuffle off, 1 epoch, bf16 compute). Final adapter merged to full
  bf16 ON the box, uploaded and benched through the identical Fireworks
  path.
- *Hardware note (recorded pre-launch):* Lambda has ZERO 8xA100-80GB
  capacity at launch time (2026-08-11); the LoRA arm runs on
  `gpu_2x_h100_sxm5` (2x H100 80GB, $8.38/hr, est. ~12h ~= $110). The
  optimizer-step math is world-size-invariant (same global batch 128, file
  order, drop_last; accum adjusts 4 vs 1), so the arm remains comparable;
  hardware differences affect wall clock only. TTL 20h (worst case $168 <
  cap $200).
- Read: `fp_lora128` vs `fp_control` on the prereg rule above. If fp_control
  wins beyond the band, full-weight capacity is REAL at matched data; if
  within the band (or LoRA wins), the cross-era gap was residual
  instrument/provenance differences and the scaled GPU run is NOT justified
  by this evidence.

**Step 3.** Ladder-rate the step-2 winner (only match predicts Elo; the
corroboration rule requires bench + ladder agreement) before any verdict
stronger than "bench-only".

## Kill-switch drill checklist (repeatable)

1. `lambda_lab launch --type <cheapest> --ttl-hours 0.25 --purpose killswitch-drill --yes`
2. ssh in; confirm `lambda-selfterm` systemd unit active and its log shows
   `armed: name=<instance> deadline_epoch=<t>`.
3. Do nothing. After the deadline, `lambda_lab status` from the workspace must
   show the instance gone ($0/hr) without any terminate call from here.
4. Record instance id, timestamps, and observed termination lag.
