# Ensembling different-lineage checkpoints — verdict

Task #440. Pre-registration: `ENSEMBLE_DESIGN.md` (floors fixed before the
probe ran). Raw evidence: `ensemble_probe_results.json` + the per-(position,
member) score cache in `artifacts/runs/ensemble_probe.jsonl` (re-aggregation
is free; `python -m chess_trainer.ensemble_probe` resumes and recomputes).

## The call: CLOSED AT STAGE 0 — no ladder A/B was spent

Against the task's three-outcome framing this is a **MATCH-shaped close**: no
pre-registered combination shows an offline gain over the strongest single
member (`commscale5_sft-3e25da17`) that survives its own noise, so the lane
stops at the cheap stage. The ensemble does **not** ship; the flag-gated
serving path stays in the tree, default-off, for any future roster that earns
a re-open.

Both pre-registered rules over every member subset (14 combinations), gated
exactly as written in `ENSEMBLE_DESIGN.md` §4:

| gate | floor | best combination | result |
|---|---|---|---|
| 1 — decorrelation | mean pairwise top-1 disagreement ≥ 0.20 | 0.339 | **PASS** |
| 2a — changed-decision split | better/worse ≥ 1.5 | 1.67 (20/12, `eg30+abv` zmean) | **PASS** |
| 2b — paired regret delta | mean ≤ −10cp and CI high < 0 | −8.6cp, CI [−33.6, **+17.0**] on that combo | **FAIL** |
| 3 — best-move rate non-inferior | ≥ anchor's 0.351 | 0.372 | PASS |

No subset × rule passes 2a **and** 2b at once (mechanical scan over all 14).
The two halves of gate 2 pull apart in the most instructive way possible:

* The combo with the best *split* (`eg30+abv` zmean, 20 better / 12 worse)
  has a mean delta indistinguishable from zero (CI spans ±17cp).
* The combos with CI-clean *means* (`eg30+vote14` rankmean: −17.0cp,
  CI [−38.0, −0.2]) improve **15** changed decisions and worsen **16**, with a
  changed-decision *median* of **+1cp** — the entire mean gain is a few
  huge-regret rescues in already-lost positions, while the typical overruled
  move gets slightly worse. That is exactly the static-pack mean artifact the
  pre-registration was written to catch: the two-ply search lane
  (`SEARCH_TWO_PLY_VERDICT.md`) rode a mean like that through every offline
  gate and bought 0 Elo in games. This lane does not get to make the same
  mistake twice.

## The finding that outlives the lane: our lineages are NOT cosmetically different

The task flagged the negative result worth having: "if lineages that we
believe are meaningfully different turn out to agree everywhere, then our
composition changes have been cosmetic." **They do not agree everywhere. The
composition changes are real.**

Over 191 guarded multi-candidate positions (9 of the pack's 200 are forced
moves; candidate lists matched across members on every position):

| pair | top-1 disagreement | score Spearman |
|---|---|---|
| commscale5 \| eg30 | 0.298 | 0.906 |
| commscale5 \| abv | 0.340 | 0.851 |
| commscale5 \| vote14_rl | 0.330 | 0.870 |
| eg30 \| abv | 0.356 | 0.849 |
| eg30 \| vote14_rl | 0.356 | 0.869 |
| abv \| vote14_rl | 0.356 | 0.861 |

All four members pick the same move on only **48.7%** of positions. The
closest pair (parent and child of the same line, commscale5|eg30) still
disagrees on 30% of picks. Different corpora, parents, and objectives produce
measurably different policies — a year of composition A/Bs changed real
things.

They just don't produce **complementary** ones. When members disagree with
the anchor, the disagreement carries roughly as much error as signal: the
ensemble's overrules split ~20 better / ~16 worse everywhere, and the shared
score correlation (Spearman ~0.87) means the models agree about what is
*plausible* and differ mainly in the noisy tail of that shared ordering.
Averaging decorrelated *noise* around the same prior buys the mean nothing —
you need decorrelated *skill*, and these vintages, 140+ Elo apart and trained
on overlapping corpora with the same base model, don't have it. The per-member
table says the same thing from another angle: on this pack the anchor is not
even clearly the best member (vote14_rl matches its best-move rate; abv beats
its mean regret and blunder rate) — yet it out-rates them by 140–180 Elo on
the ladder. Static-pack rankings and game strength keep refusing to agree,
which is memory's oldest lesson in this repo.

Per-member quality on identical positions (guards applied, regret clipped at
1000cp):

| member | best-move | top-3 | mean regret | median | blunder ≥100cp |
|---|---|---|---|---|---|
| commscale5 (anchor, Elo 1523) | 0.351 | 0.623 | 84.9 | 14 | 0.178 |
| eg30 (Elo 1383) | 0.330 | 0.581 | 81.8 | 14 | 0.199 |
| abv (unrated) | 0.335 | 0.597 | 75.6 | 14 | 0.147 |
| vote14_rl (Elo 1346) | 0.366 | 0.623 | 82.6 | 11 | 0.178 |

## Cost, for the record

Had it shipped, the ensemble is a structural **4× calls and tokens per move**
(members × legal set; wall-clock ~1× thanks to concurrent scoring). The ladder
A/B — ~2×(40–60 min)×rungs of games at that price — is precisely the spend the
Stage-0 floor existed to protect, and it was not spent.

## What stays in the tree

* `chess_trainer/ensemble.py` — flag-gated (`ENGINE_ENSEMBLE=1`, default off)
  multi-checkpoint scoring: per-member z-mean/rank-mean normalisation,
  concurrent resilient member clients, whole-fallback to the anchor on any
  member failure/timeout/mismatch. Guards run after combination, unchanged
  (`evaluate.constrained_terse_argmax`), the policy label carries the roster
  (`elo_ladder`, `search` label coupling), `/health` reports the config.
* `chess_trainer/ensemble_probe.py` — the resumable Stage-0 instrument, gates
  pinned in `GATES`.
* `tests/test_ensemble.py` — 22 tests, including mate-guard-survives-ensemble
  and whole-fallback semantics.

## Re-open conditions (any one, not vibes)

1. A second member within ~50 ladder Elo of the shipped default from a
   genuinely disjoint data lineage — decorrelated *skill*, not noise.
2. ~~A labelled pack ≥1000 positions (the 191-position CI spans ±17cp; a 5×
   pack halves it) showing some combination passing gate 2 as written.~~
   **Spent — see the appendix below.** The 1000-position pack exists
   (`r1z2_evalpack_v2`, task #459) and the rerun shows the opposite: with the
   CI halved, no combination comes close to gate 2. This condition is answered,
   not open.
3. A member from a different *base model* (the four probed share one), where
   score decorrelation has an actual source beyond SFT sampling noise.

The BEAT-only deliverable — distilling ensemble picks into training rows —
was correctly never triggered.

## Appendix (task #459): the Stage-0 rerun on the 1000-position wide pack

The frozen pack grew 5× (`r1z2_evalpack_v2`: the v1 pack verbatim as a prefix
plus 800 new stratified positions, every legal move labelled at the same
depth 12; strata 353 midgame / 280 tactics / 210 endgame / 123 defensive / 34
on-policy holdout). The probe's per-(position, member) cache is keyed by FEN,
so the v1 scores were reused and only the 800 new positions were scored. Rerun:
`ENSEMBLE_PROBE_PACK=v2 python -m chess_trainer.ensemble_probe`; raw numbers in
`ensemble_probe_results_v2.json`.

**The resolution upgrade did exactly what it was built to do, and the answer
is a clean no.** On 960 usable positions (40 skipped: forced moves), the
tightest combination CI is now ±7.4cp — half of v1's ±17.9 — and instead of a
−8.6cp mean hovering ambiguously near the −10cp floor, the best combination
(same `eg30+vote14`-family zmean) shows:

| gate | floor | v1 (191 pos) | v2 (960 pos) | result |
|---|---|---|---|---|
| 1 — decorrelation | ≥ 0.20 | 0.339 | 0.358 | PASS (again) |
| 2a — better/worse split | ≥ 1.5 | 1.67 | **1.33** (101/76) | **FAIL** |
| 2b — paired regret delta | ≤ −10cp, CI high < 0 | −8.6, CI [−33.6, +17.0] | **−2.0, CI [−10.2, +6.0]** | **FAIL** |
| 3 — best-move non-inferior | ≥ anchor | pass | 0.355 vs 0.348 | PASS |

No subset × rule passes 2a and 2b (mechanical scan over all 14, as before).
The changed-decision median is 0cp on the headline combo; with 190 changed
decisions (vs 32 on v1) the split settles at ~1.3, well under the 1.5 floor
that looked reachable on the small pack. The v1 "near-miss" was resolution
noise, not a signal the pack was too small to confirm: **more data moved the
estimate toward zero, not past the gate**. Stage-0 close stands, now with a
CI tight enough that ±10cp effects can no longer hide. Every future
serving-side lane should probe against the v2 pack (opt-in:
`ENSEMBLE_PROBE_PACK=v2`, `frozen_eval.build_pack_v2()`); published v1 numbers
remain untouched.
