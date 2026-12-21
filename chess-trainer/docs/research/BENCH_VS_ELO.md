# Do our benches actually predict ladder Elo?

**Status: answered, and the answer changes how we gate experiments.**

Every composition decision for months has been gated on a wide bench — argmax
match score, blunder rate, completion rate. The number we actually care about
is the [Elo ladder](../04-eval.md) rating. Those two had never been regressed
against each other; the only paired table that existed anywhere was three rows
hand-written into [`MIX_ALWAYS_SCORE_REBENCH.md`](MIX_ALWAYS_SCORE_REBENCH.md).

This is the instrument check. It costs no training and no new data: it reads
only what past runs already wrote.

```bash
PYTHONPATH=chess-trainer python -m chess_trainer.bench_elo_fit          # print
PYTHONPATH=chess-trainer python -m chess_trainer.bench_elo_fit --write  # refresh this doc
PYTHONPATH=chess-trainer python -m chess_trainer.bench_elo_fit --json   # machine-readable
```

`--write` regenerates the data block at the bottom of this file plus
[`bench_vs_elo.json`](bench_vs_elo.json) beside it. Everything below the
`generated:bench-vs-elo` marker is machine-written — edit the prose, not the
table.

---

## The short answer

1. **Match score predicts the ladder almost perfectly** — under an exact policy
   match, r = +0.96 (p = 0.003), ρ = +0.99 (p = 0.006), and **zero ordering
   inversions in 14 comparable pairs**. Every checkpoint that benched better
   also rated better.

2. **Blunder rate does not predict the ladder at all** — r = −0.41 (p = 0.44),
   ρ = −0.26. It gets the ordering *wrong* in 40% of pairs, and three of those
   inversions are larger than the two ratings' combined noise. Severe blunder
   rate is worse still: r = −0.11 (p = 0.83), 47% of pairs inverted.

3. **Completion rate is dead as a gate.** Under the shipped always-score policy
   it is 1.0 by construction for every checkpoint — no variance, nothing to
   correlate. It still means something on the *unassisted* arms, and nowhere
   else.

4. **The 50-game bench cannot resolve the deltas we have been deciding on.**
   Its own noise floor is **0.28 match points ≈ 170 Elo**. The 300-game ladder
   resolves **106 Elo**. At current sample sizes the ladder is the *more*
   sensitive instrument, not the expensive confirmation of a cheap one.

## The catch, stated plainly

`match_score` is **not** "argmax agreement with Stockfish's best move". It is
the **W/D/L score** (win = 1, draw = 0.5) the checkpoint earns across the bench
games against Stockfish skill 0 — see `completion_benchmark.py`. It is a
game-outcome score, which makes it a one-rung mini-ladder rather than an
independent instrument.

So the honest reading is not "our benches predict Elo". It is:

> The one bench number that predicts ladder Elo is the one that is already a
> miniature version of the ladder. Every genuinely independent move-quality
> metric we gate on — blunder rate, severe blunder rate — fails to predict it.

That is the answer to the worry that motivated this task. Full-legal-set
distillation sharpened holdout *ranking* and did nothing in games; the same
pattern shows here at the metric level. Move-quality scalars measured off-policy
are not evidence about strength. **Playing games is.**

## What that costs us, and what it buys

**The cost framing was backwards.** The bench was treated as the cheap screen
and the ladder as the expensive confirmation. But one bench arm is 50 games and
one ladder run is 300 games against calibrated opponents, at broadly comparable
cost per game. The ladder is ~6× the games and correspondingly ~1.6× the
resolution. There is no regime where a 50-game bench arm settles a question the
ladder would leave open.

**The conversion.** 602 Elo per 1.00 match point (95% CI 360–844), i.e.
**+0.01 match ≈ +6 Elo**, with 22 Elo of residual scatter the bench cannot
explain. Use it to pre-power an A/B *before* running it:

- A bench delta below **0.28** at 50+50 games is not a real difference. Full
  stop — regardless of how it reads.
- To resolve **0.10** match points you need **~386 games per arm**; for 0.15,
  ~172; for 0.20, ~97.
- This is why the CoT-as-regularizer A/B had to go to 150+150 before it settled:
  its +0.16 delta is almost exactly the 150-game resolution limit. That call was
  correctly sized. Most others were not.

## The disagreements worth knowing by name

- **`commscale5` guards vs hang** — the hang arm wins the bench by 0.03 and
  loses **78 Elo** (z = 2.05). A 0.03 delta is an order of magnitude below the
  bench's 0.28 floor, so the bench never had the resolution to make that call;
  the ladder did. This is the retroactive justification for the standing rule
  that serving arms are tie-broken on the ladder, never on the bench.
- **`rl-03569907`** — the *best* blunder rate in the exact panel (16.8%) and the
  *worst* rating (1234). It beats `commscale_sft-bf6c5d9c` on blunder rate and
  loses to it by 141 Elo. If blunder rate were a gate, it would have won.
- **`eg30_sft-ccbf713a`** — the best plain-greedy match in the proxy panel
  (0.49) yet 50 Elo below `commscale5` (0.34). The gap is inside ladder noise
  (z = 1.33), but it is exactly the artifact that mismatched-policy pairs
  produce, which is why they are flagged rather than pooled.
- **`rl-fc3dca2a`** — carried a wide-bench annotation byte-identical to
  `vote8_rl-c2055fdf`'s (down to `avg_game_plies` 68.3 / 97.0) with no run
  artifact of its own, while the two rate 135 Elo apart. It is a copied
  annotation from the Tinker twin, not a measurement of the Fireworks merge.
  Excluded automatically, and a reminder that **a registry annotation is not
  evidence a bench was run**. Removing it moved the vote panel from r = +0.81 to
  r = +0.88.

## The gate, from now on

- **Primary gate: `match_score` on the arm that matches the shipped policy**
  (`wide_bench_argmax` greedy half for terse always-score checkpoints). Compare
  only same-policy numbers, and only when the delta clears 0.28 at 50 games, or
  raise the game count until it does.
- **Blunder rate and severe blunder rate are diagnostics, not gates.** They
  describe the shape of the mistakes; they carry no information about strength.
  Keep reporting them, stop deciding on them.
- **Completion rate gates nothing under always-score.** Keep it for unassisted
  arms.
- **`fallback_move_rate` is a useful secondary** (ρ = −0.94, p = 0.018): it
  measures how often the harness had to rescue the model's own answer. Its
  Pearson (−0.74) leans on one high-leverage point, so trust the rank.
- **Standing rule: a promoted checkpoint carries both numbers** — a wide bench
  *and* a ladder rating, under the policy it will actually ship with. The
  registry already arms an Elo run on promotion (`checkpoints.set_default`);
  this doc is the reason not to skip it.

## How the join works

A rating and a bench are only comparable when the same policy played both. Both
vocabularies drifted: the ladder stores a free-text policy label, the bench
stores which arm it ran, and the `+ finishing guards (...)` suffix only exists
on labels written after the guard work landed. So neither string can be matched
literally — both sides reduce to a canonical `(family, guards)` pair, where a
missing suffix canonicalises to *no guards* (they did not exist yet, so that is
correct rather than unknown).

Three grades come out, reported separately and never pooled:

| grade | meaning |
|---|---|
| **exact** | the bench arm and the rated policy are the same policy |
| **approx** | same decoding, different last-resort fallback — the sampled bench half forfeits when every sample is illegal, the vote ladder plays a random legal move |
| **proxy** | outright policy mismatch, kept only because it is the configuration most A/Bs were actually gated on: plain `wide_bench` against an always-score rating. Flagged everywhere it appears |

Where the registry and a run log disagree, the run log wins: the registry keeps
only the newest rating per annotation key, so ratings measured under superseded
policies survive only in `artifacts/runs/elo_*.bench.jsonl`. Most of the paired
set lives there, not in the registry.

**Small-sample caveat.** The exact-policy panel is n = 6 and the guard panel is
n = 3. Every p-value here is a deterministic permutation test (seed 20260804,
20k iterations), which is honest about the sample size but cannot rescue it. The
correlations are strong enough to act on and far too thin to treat as calibrated
constants; the conversion interval (360–844) is the width to respect. Pairs
where the two orderings disagree carry most of the information at this size,
which is why they are named individually above and in the generated block.

---

<!-- generated:bench-vs-elo -->

_Generated by `PYTHONPATH=chess-trainer python -m chess_trainer.bench_elo_fit --write`. Do not edit this block by hand._

### Always-score argmax (exact policy match)  (n=6)

| Checkpoint | Bench arm | Match | Blunder | Severe | Fallback | Completion | Elo (95% CI) | Flags |
|---|---|---|---|---|---|---|---|---|
| `rl-03569907` | wide_bench_argmax/greedy | 0.41 | 16.8% | 5.8% | 13.3% | 100.0% | 1234 (1181–1287) |  |
| `vote13_rl-70d59c16` | wide_bench_argmax/greedy | 0.50 | 19.1% | 5.7% | 1.8% | 100.0% | 1291 (1239–1344) |  |
| `mixf_sft-b6b6e54f` | wide_bench_argmax/greedy | 0.50 | 17.0% | 4.8% | 3.0% | 100.0% | 1296 (1243–1348) |  |
| `vote14_rl-fbf46f59` | wide_bench_argmax/greedy | 0.51 | 17.5% | 5.1% | 1.5% | 100.0% | 1346 (1293–1398) |  |
| `commscale_sft-bf6c5d9c` | wide_bench_argmax/greedy | 0.64 | 17.3% | 5.9% | 1.4% | 100.0% | 1375 (1323–1427) |  |
| `commscale5_sft-3e25da17` | wide_bench_argmax/greedy | 0.72 | 15.9% | 5.3% | 0.9% | 100.0% | 1433 (1381–1485) |  |

| Bench metric | n | Pearson r (p) | Spearman ρ (p) | Elo per +0.01 | R² | Ordering inversions |
|---|---|---|---|---|---|---|
| match_score | 6 | 0.96 (0.003) | 0.99 (0.006) | +6.0 | 0.92 | 0/14 (0.0%) |
| completion_rate | 6 | – | – | – | – | no variance |
| blunder_rate | 6 | -0.41 (0.439) | -0.26 (0.654) | -27.7 | 0.17 | 6/15 (40.0%) |
| severe_blunder_rate | 6 | -0.11 (0.830) | -0.09 (0.917) | -18.8 | 0.01 | 7/15 (46.7%) |
| fallback_move_rate | 6 | -0.74 (0.059) | -0.94 (0.018) | -10.9 | 0.55 | 1/15 (6.7%) |

**Ordering disagreements that clear the ladder's own noise** (z is the Elo gap in units of the two ratings' combined standard error):

- `blunder_rate`: **rl-03569907** is better on the bench (by 0.0049) but **commscale_sft-bf6c5d9c** is better on the ladder (by 141 Elo, z=3.7).
- `blunder_rate`: **rl-03569907** is better on the bench (by 0.0072) but **vote14_rl-fbf46f59** is better on the ladder (by 112 Elo, z=2.9).
- `blunder_rate`: **mixf_sft-b6b6e54f** is better on the bench (by 0.0026) but **commscale_sft-bf6c5d9c** is better on the ladder (by 79 Elo, z=2.1).
- `severe_blunder_rate`: **rl-03569907** is better on the bench (by 0.0010) but **commscale_sft-bf6c5d9c** is better on the ladder (by 141 Elo, z=3.7).
- `severe_blunder_rate`: **mixf_sft-b6b6e54f** is better on the bench (by 0.0052) but **commscale5_sft-3e25da17** is better on the ladder (by 137 Elo, z=3.6).
- `severe_blunder_rate`: **vote14_rl-fbf46f59** is better on the bench (by 0.0028) but **commscale5_sft-3e25da17** is better on the ladder (by 87 Elo, z=2.3).
- `severe_blunder_rate`: **vote13_rl-70d59c16** is better on the bench (by 0.0022) but **commscale_sft-bf6c5d9c** is better on the ladder (by 84 Elo, z=2.2).
- `severe_blunder_rate`: **mixf_sft-b6b6e54f** is better on the bench (by 0.0106) but **commscale_sft-bf6c5d9c** is better on the ladder (by 79 Elo, z=2.1).

### Guard arms (exact pairs, mixed guard sets -- contrasts only)  (n=3)

| Checkpoint | Bench arm | Match | Blunder | Severe | Fallback | Completion | Elo (95% CI) | Flags |
|---|---|---|---|---|---|---|---|---|
| `convrl_rl-ad076a14` | wide_bench_argmax_guards/greedy | 0.74 | 16.9% | 5.2% | 1.1% | 100.0% | 1327 (1213–1431) | below floor |
| `commscale5_sft-3e25da17` | wide_bench_argmax_hang/greedy | 0.78 | 17.2% | 4.5% | 1.5% | 100.0% | 1445 (1393–1498) |  |
| `commscale5_sft-3e25da17` | wide_bench_argmax_guards/greedy | 0.75 | 15.8% | 4.9% | 1.1% | 100.0% | 1523 (1470–1576) |  |

_Every pair here is an exact policy match, but the panel mixes guard sets, so a correlation across it would be meaningless. The contrasts are the evidence:_

- `convrl_rl-ad076a14 [wide_bench_argmax_guards]` (match 0.74, Elo 1327) vs `commscale5_sft-3e25da17 [wide_bench_argmax_hang]` (match 0.78, Elo 1445) — different weights *and* different guard arms — not a clean contrast; bench and ladder agree (Elo gap z=1.9).
- `convrl_rl-ad076a14 [wide_bench_argmax_guards]` (match 0.74, Elo 1327) vs `commscale5_sft-3e25da17 [wide_bench_argmax_guards]` (match 0.75, Elo 1523) — same guard arm, different weights; bench and ladder agree (Elo gap z=3.2).
- `commscale5_sft-3e25da17 [wide_bench_argmax_hang]` (match 0.78, Elo 1445) vs `commscale5_sft-3e25da17 [wide_bench_argmax_guards]` (match 0.75, Elo 1523) — same weights, different guard arm; bench and ladder **disagree** (Elo gap z=2.0).

### Vote policy (approximate: fallback differs)  (n=8)

| Checkpoint | Bench arm | Match | Blunder | Severe | Fallback | Completion | Elo (95% CI) | Flags |
|---|---|---|---|---|---|---|---|---|
| `scale10m_sft-2e7157aa` | wide_bench/sampled | 0.04 | - | - | - | 66.0% | 988 (864–1092) | below floor |
| `vote8_rl-c2055fdf` | wide_bench/sampled | 0.08 | - | - | - | 76.0% | 1068 (966–1156) | below floor |
| `scale30m_sft-1a6511f0` | wide_bench/sampled | 0.05 | - | - | - | 56.0% | 1100 (1045–1155) |  |
| `rl-03569907` | wide_bench/sampled | 0.11 | - | - | - | 78.0% | 1105 (1050–1159) |  |
| `scale30m_sft-9af9e813` | wide_bench/sampled | 0.16 | - | - | - | 68.0% | 1105 (1050–1159) |  |
| `vote11_rl-da33bc09` | wide_bench/sampled | 0.21 | 21.9% | 7.2% | - | 68.0% | 1139 (1084–1192) |  |
| `mixf_sft-b6b6e54f` | wide_bench/sampled | 0.47 | 17.5% | 5.5% | 0.0% | 92.0% | 1217 (1164–1270) |  |
| `vote13_rl-70d59c16` | wide_bench/sampled | 0.35 | 18.1% | 6.4% | 0.0% | 86.0% | 1251 (1198–1304) |  |

| Bench metric | n | Pearson r (p) | Spearman ρ (p) | Elo per +0.01 | R² | Ordering inversions |
|---|---|---|---|---|---|---|
| match_score | 8 | 0.88 (0.004) | 0.95 (0.001) | +4.7 | 0.78 | 2/27 (7.4%) |
| completion_rate | 8 | 0.68 (0.063) | 0.69 (0.062) | +4.8 | 0.46 | 6/26 (23.1%) |
| blunder_rate | 3 | -0.91 (0.335) | -0.50 (1.000) | -22.3 | 0.83 | 1/3 (33.3%) |
| severe_blunder_rate | 3 | -0.66 (0.666) | -0.50 (1.000) | -46.2 | 0.43 | 1/3 (33.3%) |
| fallback_move_rate | 2 | – | – | – | – | no variance |

### Plain-bench GREEDY half vs always-score rating (POLICY MISMATCH)  (n=7)

| Checkpoint | Bench arm | Match | Blunder | Severe | Fallback | Completion | Elo (95% CI) | Flags |
|---|---|---|---|---|---|---|---|---|
| `rl-03569907` | wide_bench/greedy | 0.11 | - | - | - | 48.0% | 1234 (1181–1287) | mismatched policy |
| `vote13_rl-70d59c16` | wide_bench/greedy | 0.18 | 18.1% | 5.5% | 0.0% | 46.0% | 1291 (1239–1344) | mismatched policy |
| `mixf_sft-b6b6e54f` | wide_bench/greedy | 0.12 | 16.2% | 4.9% | 0.0% | 42.0% | 1296 (1243–1348) | mismatched policy |
| `vote14_rl-fbf46f59` | wide_bench/greedy | 0.34 | 15.2% | 5.6% | 0.0% | 64.0% | 1346 (1293–1398) | mismatched policy |
| `commscale_sft-bf6c5d9c` | wide_bench/greedy | 0.34 | 15.8% | 5.0% | 0.0% | 62.0% | 1375 (1323–1427) | mismatched policy |
| `eg30_sft-ccbf713a` | wide_bench/greedy | 0.49 | 15.8% | 4.9% | 0.0% | 88.0% | 1383 (1331–1435) | mismatched policy |
| `commscale5_sft-3e25da17` | wide_bench/greedy | 0.34 | 15.0% | 5.1% | 0.0% | 70.0% | 1433 (1381–1485) | mismatched policy |

| Bench metric | n | Pearson r (p) | Spearman ρ (p) | Elo per +0.01 | R² | Ordering inversions |
|---|---|---|---|---|---|---|
| match_score | 7 | 0.82 (0.021) | 0.85 (0.022) | +3.9 | 0.68 | 2/18 (11.1%) |
| completion_rate | 7 | 0.76 (0.039) | 0.79 (0.048) | +3.2 | 0.58 | 5/21 (23.8%) |
| blunder_rate | 6 | -0.77 (0.049) | -0.83 (0.056) | -38.1 | 0.59 | 2/15 (13.3%) |
| severe_blunder_rate | 6 | -0.31 (0.531) | -0.14 (0.804) | -51.3 | 0.09 | 7/15 (46.7%) |
| fallback_move_rate | 6 | – | – | – | – | no variance |

**Ordering disagreements that clear the ladder's own noise** (z is the Elo gap in units of the two ratings' combined standard error):

- `severe_blunder_rate`: **mixf_sft-b6b6e54f** is better on the bench (by 0.0022) but **commscale5_sft-3e25da17** is better on the ladder (by 137 Elo, z=3.6).
- `severe_blunder_rate`: **mixf_sft-b6b6e54f** is better on the bench (by 0.0002) but **eg30_sft-ccbf713a** is better on the ladder (by 87 Elo, z=2.3).
- `severe_blunder_rate`: **mixf_sft-b6b6e54f** is better on the bench (by 0.0008) but **commscale_sft-bf6c5d9c** is better on the ladder (by 79 Elo, z=2.1).

### Plain-bench SAMPLED half vs always-score rating (POLICY MISMATCH)  (n=7)

| Checkpoint | Bench arm | Match | Blunder | Severe | Fallback | Completion | Elo (95% CI) | Flags |
|---|---|---|---|---|---|---|---|---|
| `rl-03569907` | wide_bench/sampled | 0.11 | - | - | - | 78.0% | 1234 (1181–1287) | mismatched policy |
| `vote13_rl-70d59c16` | wide_bench/sampled | 0.35 | 18.1% | 6.4% | 0.0% | 86.0% | 1291 (1239–1344) | mismatched policy |
| `mixf_sft-b6b6e54f` | wide_bench/sampled | 0.47 | 17.5% | 5.5% | 0.0% | 92.0% | 1296 (1243–1348) | mismatched policy |
| `vote14_rl-fbf46f59` | wide_bench/sampled | 0.51 | 16.6% | 5.9% | 0.0% | 98.0% | 1346 (1293–1398) | mismatched policy |
| `commscale_sft-bf6c5d9c` | wide_bench/sampled | 0.52 | 18.3% | 6.6% | 0.0% | 96.0% | 1375 (1323–1427) | mismatched policy |
| `eg30_sft-ccbf713a` | wide_bench/sampled | 0.41 | 19.4% | 6.3% | 0.0% | 92.0% | 1383 (1331–1435) | mismatched policy |
| `commscale5_sft-3e25da17` | wide_bench/sampled | 0.62 | 16.7% | 5.4% | 0.0% | 100.0% | 1433 (1381–1485) | mismatched policy |

| Bench metric | n | Pearson r (p) | Spearman ρ (p) | Elo per +0.01 | R² | Ordering inversions |
|---|---|---|---|---|---|---|
| match_score | 7 | 0.85 (0.010) | 0.79 (0.048) | +3.5 | 0.72 | 3/21 (14.3%) |
| completion_rate | 7 | 0.87 (0.009) | 0.81 (0.035) | +7.7 | 0.76 | 3/20 (15.0%) |
| blunder_rate | 6 | -0.10 (0.827) | 0.09 (0.920) | -5.3 | 0.01 | 8/15 (53.3%) |
| severe_blunder_rate | 6 | -0.19 (0.716) | -0.31 (0.569) | -20.6 | 0.04 | 6/15 (40.0%) |
| fallback_move_rate | 6 | – | – | – | – | no variance |

**Ordering disagreements that clear the ladder's own noise** (z is the Elo gap in units of the two ratings' combined standard error):

- `match_score`: **mixf_sft-b6b6e54f** is better on the bench (by 0.0600) but **eg30_sft-ccbf713a** is better on the ladder (by 87 Elo, z=2.3).
- `blunder_rate`: **vote13_rl-70d59c16** is better on the bench (by 0.0121) but **eg30_sft-ccbf713a** is better on the ladder (by 92 Elo, z=2.4).
- `blunder_rate`: **mixf_sft-b6b6e54f** is better on the bench (by 0.0182) but **eg30_sft-ccbf713a** is better on the ladder (by 87 Elo, z=2.3).
- `blunder_rate`: **vote14_rl-fbf46f59** is better on the bench (by 0.0006) but **commscale5_sft-3e25da17** is better on the ladder (by 87 Elo, z=2.3).
- `blunder_rate`: **vote13_rl-70d59c16** is better on the bench (by 0.0013) but **commscale_sft-bf6c5d9c** is better on the ladder (by 84 Elo, z=2.2).
- `blunder_rate`: **mixf_sft-b6b6e54f** is better on the bench (by 0.0074) but **commscale_sft-bf6c5d9c** is better on the ladder (by 79 Elo, z=2.1).
- `severe_blunder_rate`: **mixf_sft-b6b6e54f** is better on the bench (by 0.0080) but **eg30_sft-ccbf713a** is better on the ladder (by 87 Elo, z=2.3).
- `severe_blunder_rate`: **vote13_rl-70d59c16** is better on the bench (by 0.0018) but **commscale_sft-bf6c5d9c** is better on the ladder (by 84 Elo, z=2.2).
- `severe_blunder_rate`: **mixf_sft-b6b6e54f** is better on the bench (by 0.0104) but **commscale_sft-bf6c5d9c** is better on the ladder (by 79 Elo, z=2.1).

### Conversion

- **602 Elo per 1.00 match_score** (95% CI 360–844), i.e. **6.0 Elo per +0.01 match**, or 0.0017 match points per Elo point.
- Rating noise: median rating SE 27 Elo → two ratings must differ by 106 Elo before a ladder run can call it (80% power, α=0.05).
- Bench noise: median bench SE 0.070 match points at 50 games → a bench delta under 0.28 is not itself a real difference.
- **Minimum bench delta worth a ladder run: 0.28 match points** (~40–60 min per checkpoint).
- Elo the bench cannot explain: residual SD 22 Elo.

Bench games per arm needed to resolve a given match-score delta at 80% power (α=0.05), for pre-powering an A/B:

| target delta | 0.05 | 0.10 | 0.15 | 0.20 | 0.30 |
|---|---|---|---|---|---|
| games per arm | 1543 | 386 | 172 | 97 | 43 |

### Cheapest measurements that would thicken this table

**Rated, but never benched under the policy that was rated**

- `eg30_sft-ccbf713a` — has rating 1383 (argmax), missing a same-policy wide bench (wide_bench_argmax). Cost: one 50-game bench arm.
- `rl-fc3dca2a` — has rating 933 (vote), missing a same-policy wide bench (the retired vote arm). Cost: one 50-game bench arm.
- `scale_sft-07822463` — has rating 643 (vote), missing a same-policy wide bench (the retired vote arm). Cost: one 50-game bench arm.

**Benched under the shipped policy, but never rated**

- `prodv3_sft-c803d175` — has argmax bench match 0.63, missing a ladder rating. Cost: one ladder run (~40-60 min).

**Bench-only leaders (strongest plain benches with no rating and no always-score bench)**

- `egc_sft-bdb46f4e` — has plain sampled bench match 0.56, missing an always-score bench and a rating. Cost: one bench arm + one ladder run (~40-60 min).
- `opc_sft-c1897cbd` — has plain sampled bench match 0.55, missing an always-score bench and a rating. Cost: one bench arm + one ladder run (~40-60 min).
- `abc_sft-e6c79e15` — has plain sampled bench match 0.54, missing an always-score bench and a rating. Cost: one bench arm + one ladder run (~40-60 min).
- `cmsh_sft-3a2c36f1` — has plain sampled bench match 0.52, missing an always-score bench and a rating. Cost: one bench arm + one ladder run (~40-60 min).
- `abd24_sft-3743ecdf` — has plain sampled bench match 0.52, missing an always-score bench and a rating. Cost: one bench arm + one ladder run (~40-60 min).
- `egmix_sft-56cb1ed1` — has plain sampled bench match 0.50, missing an always-score bench and a rating. Cost: one bench arm + one ladder run (~40-60 min).

### Exclusions

**bench excluded**

- `rl-fc3dca2a` — wide_bench/greedy: byte-identical to `vote8_rl-c2055fdf`'s bench (runs/widebench_vote8_rl-c2055fdf.bench.jsonl@2026-07-20T10:12:03Z) and has no run artifact of its own -- a copied annotation, not a measurement of these weights
- `rl-fc3dca2a` — wide_bench/sampled: byte-identical to `vote8_rl-c2055fdf`'s bench (runs/widebench_vote8_rl-c2055fdf.bench.jsonl@2026-07-20T10:12:03Z) and has no run artifact of its own -- a copied annotation, not a measurement of these weights

**rating superseded**

- `commscale5_sft-3e25da17` — 6-rung registry:commscale5_sft-3e25da17.metrics.elo_ladder replaced by 6-rung runs/elo_commscale5_sft-3e25da17.bench.jsonl@2026-08-02T20:13:52Z
- `commscale5_sft-3e25da17` — 6-rung registry:commscale5_sft-3e25da17.metrics.elo_ladder_hang replaced by 6-rung runs/elo_commscale5_sft-3e25da17_hang.bench.jsonl@2026-08-03T01:07:49Z
- `commscale_sft-bf6c5d9c` — 6-rung registry:commscale_sft-bf6c5d9c.metrics.elo_ladder replaced by 6-rung runs/elo_commscale_sft-bf6c5d9c.bench.jsonl@2026-07-29T00:54:48Z
- `convrl_rl-ad076a14` — 1-rung registry:convrl_rl-ad076a14.metrics.elo_ladder replaced by 1-rung runs/elo_convrl_rl-ad076a14_guards.bench.jsonl@2026-08-03T12:32:54Z
- `eg30_sft-ccbf713a` — 6-rung registry:eg30_sft-ccbf713a.metrics.elo_ladder replaced by 6-rung runs/elo_eg30_sft-ccbf713a.bench.jsonl@2026-08-03T00:16:42Z
- `mixf_sft-b6b6e54f` — 6-rung registry:mixf_sft-b6b6e54f.metrics.elo_ladder replaced by 6-rung runs/elo_mixf_sft-b6b6e54f.bench.jsonl@2026-07-28T11:42:25Z
- `rl-03569907` — 6-rung registry:rl-03569907.metrics.elo_ladder replaced by 6-rung runs/elo_rl-03569907.bench.jsonl@2026-07-28T08:59:34Z
- `scale30m_sft-1a6511f0` — 4-rung runs/elo_scale30m_sft-1a6511f0.bench.jsonl@2026-07-24T20:26:23Z kept out; 6-rung runs/elo_scale30m_sft-1a6511f0.bench.jsonl@2026-07-24T23:31:07Z is more complete
- `scale30m_sft-1a6511f0` — 6-rung registry:scale30m_sft-1a6511f0.metrics.elo_ladder replaced by 6-rung runs/elo_scale30m_sft-1a6511f0.bench.jsonl@2026-07-24T23:31:07Z
- `scale30m_sft-9af9e813` — 4-rung runs/elo_scale30m_sft-9af9e813.bench.jsonl@2026-07-24T19:16:47Z kept out; 6-rung runs/elo_scale30m_sft-9af9e813.bench.jsonl@2026-07-25T00:50:35Z is more complete
- `scale30m_sft-9af9e813` — 6-rung registry:scale30m_sft-9af9e813.metrics.elo_ladder replaced by 6-rung runs/elo_scale30m_sft-9af9e813.bench.jsonl@2026-07-25T00:50:35Z
- `scale_sft-07822463` — 4-rung registry:scale_sft-07822463.metrics.elo_ladder replaced by 4-rung runs/elo_scale_sft-07822463.bench.jsonl@2026-07-23T20:33:25Z
- `vote11_rl-da33bc09` — 6-rung registry:vote11_rl-da33bc09.metrics.elo_ladder replaced by 6-rung runs/elo_vote11_rl-da33bc09.bench.jsonl@2026-07-25T04:57:27Z
- `vote13_rl-70d59c16` — 6-rung registry:vote13_rl-70d59c16.metrics.elo_ladder replaced by 6-rung runs/elo_vote13_rl-70d59c16.bench.jsonl@2026-07-28T16:30:12Z
- `vote14_rl-fbf46f59` — 6-rung registry:vote14_rl-fbf46f59.metrics.elo_ladder replaced by 6-rung runs/elo_vote14_rl-fbf46f59.bench.jsonl@2026-07-29T08:39:25Z
- `vote8_rl-c2055fdf` — 4-rung registry:vote8_rl-c2055fdf.metrics.elo_ladder replaced by 4-rung runs/elo_vote8_rl-c2055fdf.bench.jsonl@2026-07-23T22:21:25Z

**unpaired bench**

- `ab3_sft-1c2e98f3` — wide_bench/sampled plays vote but no ladder rated that policy (never rated)
- `abc_sft-e6c79e15` — wide_bench/sampled plays vote but no ladder rated that policy (never rated)
- `abd16_sft-a2715bc9` — wide_bench/sampled plays vote but no ladder rated that policy (never rated)
- `abd24_sft-3743ecdf` — wide_bench/sampled plays vote but no ladder rated that policy (never rated)
- `abm_sft-2f132e5f` — wide_bench/sampled plays vote but no ladder rated that policy (never rated)
- `abo_sft-391afed1` — wide_bench/sampled plays vote but no ladder rated that policy (never rated)
- `abs_sft-a95710fe` — wide_bench/sampled plays vote but no ladder rated that policy (never rated)
- `abt_sft-e7053704` — wide_bench/sampled plays vote but no ladder rated that policy (never rated)
- `abv_sft-f060a9ce` — wide_bench/sampled plays vote but no ladder rated that policy (never rated)
- `blun_sft-73e72512` — wide_bench/sampled plays vote but no ladder rated that policy (never rated)
- `cmfr_sft-e0fe465d` — wide_bench/sampled plays vote but no ladder rated that policy (never rated)
- `cmr4_sft-47a902e6` — wide_bench/sampled plays vote but no ladder rated that policy (never rated)
- `cmsh_sft-3a2c36f1` — wide_bench/sampled plays vote but no ladder rated that policy (never rated)
- `commscale5_sft-3e25da17` — wide_bench/sampled plays vote but no ladder rated that policy (rated: argmax)
- `commscale_sft-bf6c5d9c` — wide_bench/sampled plays vote but no ladder rated that policy (rated: argmax)
- `eg30_sft-ccbf713a` — wide_bench/sampled plays vote but no ladder rated that policy (rated: argmax)
- `eg45_sft-d4f52aea` — wide_bench/sampled plays vote but no ladder rated that policy (never rated)
- `eg60_sft-997a269b` — wide_bench/sampled plays vote but no ladder rated that policy (never rated)
- `egc_sft-bdb46f4e` — wide_bench/sampled plays vote but no ladder rated that policy (never rated)
- `egmix_sft-56cb1ed1` — wide_bench/sampled plays vote but no ladder rated that policy (never rated)
- `fw4b_sft-50f28e87` — wide_bench/sampled plays vote but no ladder rated that policy (never rated)
- `fw4b_sft-e781c4fc` — wide_bench/sampled plays vote but no ladder rated that policy (never rated)
- `mix_sft-35d76d5f` — wide_bench/sampled plays vote but no ladder rated that policy (never rated)
- `mixe_sft-9f150c7a` — wide_bench/sampled plays vote but no ladder rated that policy (never rated)
- `mixf2_sft-ac642915` — wide_bench/sampled plays vote but no ladder rated that policy (never rated)
- `mixf3_sft-7f114281` — wide_bench/sampled plays vote but no ladder rated that policy (never rated)
- `mixf_fw-381e94c3` — wide_bench/sampled plays vote but no ladder rated that policy (never rated)
- `msc_sft-95282575` — wide_bench/sampled plays vote but no ladder rated that policy (never rated)
- `msm_sft-47abc7eb` — wide_bench/sampled plays vote but no ladder rated that policy (never rated)
- `opc_sft-c1897cbd` — wide_bench/sampled plays vote but no ladder rated that policy (never rated)
- `opo_sft-2f09e801` — wide_bench/sampled plays vote but no ladder rated that policy (never rated)
- `prodmix_sft-20e2c055` — wide_bench/sampled plays vote but no ladder rated that policy (never rated)
- `prodv3_sft-c803d175` — wide_bench/sampled plays vote but no ladder rated that policy (never rated)
- `prodv3_sft-c803d175` — wide_bench_argmax/greedy plays argmax but no ladder rated that policy (never rated)
- `r1z2_rl-02c52e9b` — wide_bench/sampled plays vote but no ladder rated that policy (never rated)
- `r1z2_rl-5afefd2b` — wide_bench/sampled plays vote but no ladder rated that policy (never rated)
- `r1z_rl-096a92c5` — wide_bench/sampled plays vote but no ladder rated that policy (never rated)
- `r1z_rl-5db6530b` — wide_bench/sampled plays vote but no ladder rated that policy (never rated)
- `r1z_rl-8911a9c2` — wide_bench/sampled plays vote but no ladder rated that policy (never rated)
- `r1z_rl-975a6c7f` — wide_bench/sampled plays vote but no ladder rated that policy (never rated)
- `r1z_rl-f2ccf372` — wide_bench/sampled plays vote but no ladder rated that policy (never rated)
- `vote10_rl-f91f5d8d` — wide_bench/sampled plays vote but no ladder rated that policy (never rated)
- `vote11_rl-da33bc09` — wide_bench_rescue/greedy plays rescue but no ladder rated that policy (rated: vote)
- `vote12_rl-aa1d5136` — wide_bench/sampled plays vote but no ladder rated that policy (never rated)
- `vote14_rl-fbf46f59` — wide_bench/sampled plays vote but no ladder rated that policy (rated: argmax)
- `vote7_rl-e2802b77` — wide_bench/sampled plays vote but no ladder rated that policy (never rated)
- `vote9_rl-f39c7cdd` — wide_bench/sampled plays vote but no ladder rated that policy (never rated)

**unpaired rating**

- `eg30_sft-ccbf713a` — rated 1383 under argmax but no same-policy wide bench exists
- `rl-fc3dca2a` — rated 933 under vote but no same-policy wide bench exists
- `scale_sft-07822463` — rated 643 under vote but no same-policy wide bench exists


<!-- /generated:bench-vs-elo -->
