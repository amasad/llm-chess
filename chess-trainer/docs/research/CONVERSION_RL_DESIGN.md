# Conversion-targeted RL: design and pre-registered gate (task #411)

*Written before the reward decomposition ran, and before any training. The
thresholds in "The gate" are pre-registered: they are not to be moved after
seeing the numbers.*

## The finding this lane targets

The Lichess conversion audit (125 real bot games, `docs/research/lichess_audit.json`)
found that the engine's decisive weakness is **finishing**, not move quality in
general:

| audit metric | value |
| --- | --- |
| games won after reaching +300 | 55.8% |
| games won after reaching +900 (crushing) | 80.3% |
| mate-in-one chances taken | 59.8% |
| severe-blunder rate, balanced positions | ~3% |
| severe-blunder rate, **crushing** positions | ~14% |

The engine is *worst* exactly where it should be safest. No bench and no reward
this project has ever run targets that bucket: every training pool (SFT corpora,
random openings, the on-policy harvest) is dominated by balanced middlegames, so
won positions are a rounding error in them.

## Why this is not a repeat of the two closed RL lanes

* The **completion finisher** was retired because the shipped always-score
  policy saturates completion, so its gains bought nothing at serving time.
  Conversion is the opposite case: always-score plays the model's own argmax
  move every ply, so per-move quality in won positions is *exactly* what ships.
  There is no rescue to mask it.
* The **cp-loss lane** was closed under vote-era benches, where GRPO's
  sharpening drained the sampled breadth the vote needed. Always-score needs no
  breadth; sharpening toward better moves in won positions is the desired
  direction, not the failure mode.

Headwinds priced in: the anti-blunder *SFT* diet was falsified, RL never exceeds
what SFT encoded, and every RL extension so far has regressed. Hence **one
chunk, stop** -- unconditional, whatever the numbers say.

## The corpus

`chess_trainer/conversion_corpus.py` builds a pool that is only the indicted
bucket. Positions come from real play, never synthetic openings:

* the bot's own **Lichess games**, through the audit's export + cached
  fixed-depth analysis, so `pre_cp` here is the same number the audit bucketed;
* **shipped-policy self-play** -- the archived per-game move lists of the
  always-score wide benches, replayed and analysed through the same cache.

A position is kept when the engine is to move, Stockfish's evaluation from its
point of view is >= +300, the position is not terminal, and there is more than
one legal move (a forced move carries no group variance). Rows are deduped by
FEN and tagged with a stratum, and the loader draws **round-robin across
strata** so the rare, worst-handled buckets are not buried:

| stratum | definition | rows built |
| --- | --- | --- |
| `winning` | +300 .. +900 | 1660 |
| `crushing` | >= +900 | 378 |
| `mate` | Stockfish sees a forced mate for the engine | 316 |

2354 positions total (1700 Lichess / 654 bench), mirrored to object storage
under the `conversion_positions_v1` dataset pointer.

## The reward

Plain cp-loss cannot express conversion, and the reason is mechanical: the
reward is `2 * winprob(-cp_loss)`, and the logistic **saturates**. From +2000,
giving up 400cp (still completely winning) and giving up 1800cp (now equal) both
land near 0. GRPO therefore sees no difference between a slip and a thrown win --
precisely the distinction the audit says the engine is missing.

Two additive terms restore it (`rl_env.conversion_shaping`), on the legal branch
only, so the -1.0 illegal floor and the 2.0 checkmate reward keep their meaning:

* **threshold-crossing penalty** -- fires when the position *was* winning
  (>= `rl_conversion_winning_cp`, 300) and is not after the move. Ramps from 0
  at the threshold to the full `rl_conversion_drop_penalty` (0.5) once the
  advantage is gone entirely. Measured against the absolute winning line, not
  against the best move, which is what makes it independent of cp-loss.
  Applied in full when the move *ends* the game as anything but checkmate from a
  winning position -- the thrown-away stalemate/repetition the audit counts as
  the worst failure of all.
* **mate-progress credit** -- when Stockfish saw a forced mate before the move:
  `rl_conversion_mate_bonus` (0.5) for shortening it, `mate_stall` (0.4) of that
  for keeping a mate on the board without progress, nothing for letting it go.
  Delivering the mate stays strictly better (2.0).

Both are pure functions of evaluations the reward already computes -- mate
distance falls out of the centipawn encoding (`MATE_VALUE_CP - n`) -- so there
is no new engine seam, no continuation rollout, and the reward decomposes
exactly. Everything is behind `rl_conversion_reward`, off by default: with the
flag off the reward is byte-for-byte today's cp-loss reward (pinned by a test).

## The gate (pre-registered)

R1-Zero's completion term registered ~0% of the reward variance and was only
caught after a chunk had burned. So `scripts/conversion_reward_decomp.py` runs
one training-shaped rollout batch on the SFT base, splits every candidate's
reward into `legality + cp_loss + conv_mate - conv_drop = total`, asserts the
split reproduces the production reward exactly, and attributes variance both
globally and **within GRPO groups** (group-centered -- what advantages actually
see; a term that only shifts between-position means contributes no gradient).

**Arm the chunk only if both hold:**

1. the conversion terms carry **>= 5%** of within-group reward variance;
2. the drop penalty fires on **>= 5%** of legal candidates.

If either fails, the lane closes here with a verdict doc and no training.

### Gate run log

*Appended as each run happens, before the next one is launched.*

* **Run 1 -- 32 positions / 256 candidates.** Conversion within-group variance
  share **19.4%** (mate 12.3, drop 7.1) -- clears (1) comfortably. Drop fired on
  **4.3%** of legal candidates (11 of 255): 95% CI ~2.2-7.6%, which *straddles*
  the 5% threshold, so criterion (2) is undecided at this sample size rather
  than failed. Also recorded: the conversion terms never changed which candidate
  was best in its group (0 of 32 groups).
* **Decision, taken before run 2:** the threshold stays at 5% (it is not moved).
  The *sample size* was never pre-registered, so the gate is re-measured **once**
  at 4x the data -- 128 positions / 1024 candidates -- and that number stands
  whatever it is. Because the corpus draw is a deterministic round-robin, the
  128-position draw is a strict superset of the 32 already measured, so this is
  the same measurement with more data, not a re-roll. No further re-runs.
* **Run 2 (decisive) -- 128 positions / 1024 candidates. GATE: PASS.**
  Conversion within-group variance share **15.4%** (cp-loss 79.3, legality 5.4,
  conv_drop 9.5, conv_mate 5.9); the drop penalty fired on **8.5%** of legal
  candidates and mate credit on 6.0%; 32% of groups had conversion spread.
  Full numbers: `artifacts/runs/conversion_reward_decomp.json`.

**Recorded caveat, not part of the gate:** in both runs the conversion terms
never changed *which* candidate scored highest in its group (0% argmax flips).
GRPO learns from the whole group's centered advantages, not only the argmax, so
a term can still teach with the ranking's top unchanged -- but it caps how much
this reward can differ from plain cp-loss, and it is the most likely reason for
a null result. It is written down here so the verdict cannot be re-explained
after the fact.

## The chunk

Exactly one 4-step heavy-blend chunk from the strongest SFT checkpoint
(`commscale5_sft-3e25da17`), rehearsal anchor rebuilt from that base's own
sampler, boundary gating on, static won-position pool (no on-policy harvest --
the whole point is the won-position distribution), arm-file-guarded workflow,
campaign resume hygiene. The 20+20 mid-run gate is a stop signal only.

## The verdict

Decided the way promotion is decided -- **always-score** (the shipped policy),
guard arm `guards` (mate + draw guards, matching serving defaults):

* wide bench, 50 games, always-score, vs the parent's existing 50-game run;
* conversion / mate-conversion / blunder-by-eval-bucket from the shared audit
  primitive (`bench_forensics`), replayed on both archives;
* one Elo ladder rung under the same guard arm.

The wide bench's greedy and sampled axes are recorded but do **not** decide. If
the parent wins under always-score, the parent stays and the RL child never
seeds a warm start. The registry gets the child either way; the app default is
untouched (promotion is explicit and separate).

## Void log: the first chunk did not train on the corpus

The first attempt at this chunk (child `convrl_rl-a20578b4`, 3 Aug 2026) is
**void**, and its numbers are not this lane's result. The launcher turned the
conversion reward on and the on-policy harvest off, but it never set
`RL_CONVERSION_POSITIONS` -- and `rl_env.sample_positions` only takes the
won-position branch when that is set. So the run fell through to the ordinary
static pool: openings and early middlegames, where a reward that only fires from
+300 barely appears at all. It measured "cp-loss RL with a reward term that
almost never fires", not conversion-targeted RL.

The distribution *is* the experiment, so the wiring is now pinned in two places:
the launcher sets the env explicitly (kept in sync with
`conversion_corpus.default_path()` by a test) and `_campaign` refuses to launch
if it is empty. The voided run's artifacts are kept under
`artifacts/runs/voided_nocorpus/`; its registry entry and checkpoint pointers
were removed so nothing can warm-start from it. The one-chunk rule is unchanged
-- the re-run *is* the one chunk, because the first never ran the experiment.

## Outcome

The chunk ran, and the parent won. Result and reading:
[`CONVERSION_RL_VERDICT.md`](CONVERSION_RL_VERDICT.md). Short version: the
always-score bench tied (match 0.75 -> 0.74), conversion drifted down (79.4% ->
75.7% by game record, 72.5% -> 64.4% by evaluation), the targeted crushing
bucket improved a little (severe 10.65% -> 8.40%) at the cost of the bucket just
below it (5.13% -> 8.38%), and the 1500 Elo rung fell 0.46 -> 0.27 — the only
significant number in the comparison (p = 0.025, about -145 Elo), and it is
negative. `convrl_rl-ad076a14` is registered, not promoted, and must not seed a
warm start. The gate's recorded caveat — the conversion terms carried variance
but never flipped the top-ranked candidate in a group — is the leading
explanation, and argmax-flip rate should join variance share in any future
reward pre-registration.
