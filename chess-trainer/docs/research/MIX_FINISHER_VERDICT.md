# Mix finisher verdict — vote13 + the promotion call (task #244)

**Question.** The mix-family checkpoints score sampled match 0.43–0.47 on the
50-game wide bench vs the shipped engine's 0.11. Does the strongest mix
checkpoint, taken through the standard one-chunk outcome-reward RL finisher,
beat the shipped default end-to-end — and should it become the new default?

## Setup

* **Champion (confirmed at execution time):** `mixf_sft-b6b6e54f` — strongest
  mix-family checkpoint by sampled wide-bench match score (0.47; mixf2 also
  0.47 but lower completion, mixf3 0.43). Its 50+50 wide bench was already on
  record and served as the base: greedy 42% / match 0.12, sampled 92% / match
  0.47.
* **Finisher:** the standard vote-preserving recipe (vote8's rig byte-for-byte
  — ONE 4-step ~50/50 heavy-blend chunk, `RL_OUTCOME_REWARD=1` w=0.5 @ 8
  plies, boundary gating, rehearsal anchor rebuilt from the champion's own
  sampler), run as `VOTE_ATTEMPT=13`. Result checkpoint: `vote13_rl-70d59c16`.
* **Dual-format guard:** the champion is a terse+CoT checkpoint and RL ran
  under the terse prompt only, so the CoT interface was benched before and
  after (native_eval `mix_cot` arm).

## Results

### 50+50 wide bench (vs Stockfish skill 0)

| checkpoint | policy | completion | match | mfp | blunder / severe |
|---|---|---|---|---|---|
| shipped `rl-03569907` (=vote11 merge) | greedy | 48% | 0.11 | 74.5 | 18.7% / 5.9%* |
| shipped `rl-03569907` | sampled | 78% | 0.11 | 93 | 21.9% / 7.2%* |
| base `mixf_sft-b6b6e54f` | greedy | 42% | 0.12 | 54 | 16.2% / 4.9% |
| base `mixf_sft-b6b6e54f` | sampled | **92%** | **0.47** | 92 | 17.5% / 5.5% |
| finisher `vote13_rl-70d59c16` | greedy | 46% | 0.18 | 84 | 18.1% / 5.6% |
| finisher `vote13_rl-70d59c16` | sampled | 86% | 0.35 | 91 | 18.1% / 6.4% |

\* shipped blunder rates measured on the identical-weights `vote11_rl-da33bc09`
(the shipped Fireworks merge's Tinker twin).

**The finisher is a NEGATIVE result on this lineage.** It nudged greedy within
noise (42→46%, match 0.12→0.18) but gave back the axis that makes the mix
lineage special: sampled completion 92→86% and sampled match **0.47→0.35**.
The 20+20 gate (60%/95%) again misled on both axes. This is the first strong
SFT base where the outcome-reward chunk *lost* more than it bought — the mix
champion apparently already expresses the survival the finisher usually
surfaces (sampled mfp 92 vs the 30M base's 73 pre-finisher).

### CoT-interface floor (dual-format hazard)

| | base mixf_sft | after vote13 RL |
|---|---|---|
| legal rate | 95% | 95% |
| avg cp loss | 100.5 | 100.5 |
| reason chars | 421 | 426 |
| grounded claims | 94.6% | 91.3% |
| CoT completion | 0% | 0% |

No cross-interface interference this time (contrast: task #215's CoT-prompt RL
collapsed terse 83→17% in 4 steps). The heavy rehearsal anchor built from the
dual-format checkpoint's own sampler appears to protect the untouched
interface — but per-move only; CoT full-game completion stays structurally 0%.

### Elo ladder (shipped vote policy, 50 games/rung)

| checkpoint | Elo (95% CI) |
|---|---|
| shipped `rl-03569907` (as vote11) | 1139 (1084–1192) |
| **`mixf_sft-b6b6e54f`** | **1217 (1164–1270)** |
| `vote13_rl-70d59c16` | 1251 (1198–1304) |

Under the best-of-8 vote policy the mix champion is **+78 Elo** over the live
engine (CIs barely overlap), and the finisher checkpoint measures +112 —
statistically tied with its own base (overlapping CIs, +34 within noise). The
vote policy masks the sampled-axis regression the wide bench exposed: voting
over 8 samples recovers what single-sample play lost.

## Recommendation

**Promote `mixf_sft-b6b6e54f` (the SFT base, NOT the vote13 finisher) to
default** once its Fireworks full-weight merge/deploy exists:

* Its wide-bench sampled axis (92% / 0.47) is the strongest engine ever
  measured here, ~4x the shipped match score, with lower blunder rates.
* +78 Elo over the shipped engine under the vote policy (vote13: +112, but
  statistically tied with its own base).
* The finisher regressed the single-sample axis (sampled 92→86%, 0.47→0.35)
  while the ladder shows no gain beyond noise; `vote13_rl-70d59c16` stays
  registered-but-unpromoted, like every negative finisher result. If a later
  decision optimizes purely for the vote/Elo axis, vote13 is an acceptable
  alternative — but it buys nothing the base doesn't already have.

Promotion itself stays a separate explicit decision (registry `default` is
pinned; trainers never touch it). Practical prerequisite: the live server runs
`CHESS_PROVIDER=fireworks`, so promotion needs the vote8-style full-weight
merge + dedicated deployment of `mixf_sft-b6b6e54f` first.

## Promotion record (2026-07-29)

Executed: `mixf_sft-b6b6e54f` was merged to full bf16 weights
(`scripts/prep_fw_engine.py`, generalized from the vote11 pipeline), uploaded
to Fireworks as custom base `sample-86d2441a0da0`, and given a dedicated
scale-to-zero deployment. Registered as **`mixf_fw-381e94c3`**
(`fireworks://accounts/example-account/models/sample-86d2441a0da0#accounts/example-account/deployments/sample-3200a9c45f81`).

Provider-copy bench (50+50 wide bench, Fireworks provider): greedy 52% / match 0.27,
sampled **92% / match 0.31**, blunder 21%/7% sampled, zero fallback moves.
Sampled completion matches the Tinker twin exactly (92%). Match-score parity,
however, is **not established**: sampled score fell 0.47→0.31 while greedy
moved in the opposite direction (0.12→0.27). With only 50 games per arm these
swings are plausibly noise, but the bench cannot distinguish noise from a real
provider-copy regression. The Fireworks copy still clearly beats the previous
live engine's 48%/0.11 · 78%/0.11 on both policies, so promotion remains the
decision; a larger paired parity bench would be needed to claim exact
match-score reproduction.

**Decision: `mixf_fw-381e94c3` promoted to registry default** (explicit
`set_default`; the previous default `rl-03569907` stays registered). The live
server was restarted and confirmed serving moves from the new engine.

## Retroactive provider-parity audit (2026-07-29)

The original provider-copy bench above mixed ordinary greedy/sampled games and
could not prove that the full-weight Fireworks export preserved the Tinker
sampler's move ranking. A new deterministic, fail-closed provider-copy gate now
tests the exact serving stacks before any future Fireworks promotion.

The frozen `provider-parity-v1` suite replayed 32 unique positions (830 legal
moves) spanning opening, middlegame, endgame, tactical, quiet, winning, losing,
and source near-tie strata. For every position, both providers teacher-forced
the exact same rendered prompt and every legal move completion. The audit
recorded raw and centered score vectors, full rankings, top margins, Spearman
correlation, chosen moves, and fixed-depth Stockfish regret/blunder outcomes.

### Deterministic result: **DEGRADED**

| paired metric | result | pre-registered requirement |
|---|---:|---:|
| complete positions | 32 / 32 | all |
| top-move agreement | **100%** | ≥99% |
| agreement outside source near-ties | **100%** | 100% |
| mean Spearman rank correlation | **0.99823** | ≥0.995 |
| centered max absolute score error | **0.21913** | ≤0.05 |
| centered pooled RMSE | **0.05064** | ≤0.01 |
| paired mean Stockfish-regret change | **0 cp** | upper bound ≤10 cp |
| paired blunder-probability change | **0.00** | upper bound ≤0.05 |

The two stacks chose the same move on all 32 positions, so this suite found no
played-move or Stockfish-quality regression. However, the legal-action score
vectors exceeded both pre-registered numerical drift tolerances by a wide
margin. That is substantive provider-score drift, so the audit verdict is
**`degraded`**, not equivalent.

The historical export's ~48 GB merge scratch was deleted before provenance
capture existed. Its retroactive manifest therefore names the exact Tinker
sampler, Fireworks model, deployment, pointer, and LM-head remap but explicitly
marks the missing base revision, tensor inventories, and artifact hashes as
unknown (`input_manifest_complete: false`); no values were fabricated. That
incompleteness alone would prevent an equivalence verdict, but it does not mask
the directly measured score drift.

Evidence:

* suite hash:
  `6900c142b7978677673be6fbd7519f059a079b0204b7b614b44ae1ce64176f35`
* audit:
  `artifacts/provider_parity/mixf_fw-381e94c3.json`
* export provenance:
  `artifacts/fireworks_exports/sample-86d2441a0da0.provenance.json`

### Matched always-score game corroboration

A separate restart-proof game bench then ran the shipped **always-score** policy
on both providers with the same 12 opening histories, model colors, opponent
seeds, and 200-ply cap (24 games total):

| matched metric | result |
|---|---:|
| game-result agreement | **12 / 12 (100%)** |
| full model-move-sequence agreement | **8 / 12 (66.7%)** |
| move-sequence disagreements | `op01`, `op07`, `op08`, `op12` |
| mean absolute game-length difference | 2.67 plies |
| source / target fallback moves | 0 / 0 |

The same-policy games avoid the earlier greedy-vs-sampled comparison error and
show that the providers can select different moves in live play even though
this small matched set reached the same result every time. This is corroboration
for the deterministic score-drift finding, not weight proof and not a separate
promotion verdict. The report explicitly carries `corroboration_only: true`,
`is_weight_proof: false`, `parity_pass: null`, and `promotes: false`:
`artifacts/provider_parity_bench/mixf_fw-381e94c3.json`.

### Promotion/default decision

The failed audit was attached to both the source and target registry entries.
An explicit `set_default("mixf_fw-381e94c3")` retry now raises the provider
parity gate error (`passed` is false) before any registry write. Missing,
mismatched, stale, incomplete, tampered, or failed evidence likewise blocks
future Fireworks promotion under the registry lock.

Per this task's safety rule, the retroactive failure **did not silently roll
back the already-live default**: `mixf_fw-381e94c3` remains pinned until an
explicit rollback decision. A future copy can become default only after a
complete export manifest and a fresh, source- and deployment-bound
`equivalent` audit; final promotion remains a separate explicit action.

**Standard-finisher rule update:** the one-chunk outcome-reward finisher is no
longer unconditional for every strong SFT base. Check the base's sampled
median forfeit ply first: if survival is already expressed (sampled mfp ≳90 /
completion ≳90%), the finisher has nothing to surface and trades match score
away. It remains the right stage for bases that under-express survival
(10M: +10/+10, 30M: +22/+22).
