# Two-ply search with the model as its own opponent — design & pre-registration

Task #439. **Written before the probe was run.** The floors in section 3 are the
pre-registered stopping rule; the verdict doc
([SEARCH_TWO_PLY_VERDICT.md](SEARCH_TWO_PLY_VERDICT.md)) reports them against
the measured numbers without re-deriving them.

> This document is deliberately **not** rewritten in light of the results — its
> value is that it was fixed in advance. Every measured number lives in the
> verdict doc; the only edit made after the fact is the flag-table default
> noted inline in section 4.

## 1. Why

The serving path is strictly one ply and says so in its own comments: no engine
eval, no search, no books. `constrained_terse_argmax` echo-scores every legal
move with a teacher-forced logprob call and plays the sequence-logprob argmax;
the mate guard, draw guard and opening softmax all inspect only the immediate
resulting position. Every Elo point ever won in computer chess came from
search, and this project has never run a single ply of it.

Search costs no training. For the top handful of its own candidates we push the
move, let the *same model* rate the opponent's replies, and value the candidate
by what the opponent can do to it.

**Hard constraint — the leaf value stays inside the model.** No Stockfish, no
material count, no piece-square tables at the leaf. Otherwise the claim
degenerates from "a language model searched" into "a hand-written evaluator
searched, with an LLM move generator". Stockfish appears in this task in
exactly one role: *ground truth for the offline probe*, never inside the
serving path.

## 2. What a policy-only model can and cannot give you

A policy model has no value head. There is no scalar "how good is this
position" inside it, and total logprobs are **not comparable across prompts**
(different position, different token count, different prompt). Every quantity
the search uses is therefore **within-position normalised**:

* `s_B(m)` — total completion logprob of move `m` in position `B`.
* `d(m) = max_j s_B(j) − s_B(m) ≥ 0` — the root deficit. The one-ply argmax is
  exactly `d(m) = 0`.
* `p_B(·) = softmax(s_B(·))` over the legal set.

The only model-internal signal about "what the opponent can do to me" is the
**shape of the opponent's own policy in the resulting position**. If our move
hangs a queen, the model-as-opponent prefers the capture by a wide margin; if
our move is safe, the opponent's preference is spread over several plausible
replies. That preference margin is the leaf value. It is a heuristic — which is
why it gets an offline probe with a pre-registered floor before it gets a
single game.

### The rule

For root position `P` and candidate `m`, let `R = P + m` (opponent to move) and
let the opponent's replies be ranked by the model, `r₁, r₂, …, r_n`:

```
threat(m) = s_R(r₁) − mean(s_R(r₂ … r_j))      # j = reply shortlist size
V(m)      = −d(m) − λ · threat(m)              # play argmax V
```

Both terms are nats of the same model, so `λ = 1` is the natural default and
`λ = 0` reproduces the shipped one-ply argmax exactly (the null arm is inside
the parameter space). Terminal handling: `R` checkmate ⇒ `V = +∞`; `R` a
terminal draw or `n ≤ 1` (forced reply — the opponent expressed no preference,
so there is no information) ⇒ `threat = 0`.

### Pre-listed threat variants

Fixing one functional form by taste would be a hidden researcher degree of
freedom, so the alternatives are listed *here*, before the data:

| id | threat(m) |
|---|---|
| `margin_top2` | `s(r₁) − s(r₂)` |
| `margin_topj` | `s(r₁) − mean(s(r₂…r_j))` (the default) |
| `peak` | `p(r₁)`, the softmax mass on the best reply |
| `neg_entropy` | `1 − H(p)/log n` |
| `margin_top2_check_exempt` | `margin_top2`, but `0` when `m` gives check |

The last one exists because a checking move forces a sharp reply distribution
for reasons that have nothing to do with our move being bad — the most obvious
failure mode of the whole idea.

## 3. Stage-0 probe and the pre-registered floors

Positions: the frozen eval pack `r1z2_evalpack_v1` — stratified held-out
positions with **every legal move's mover-view centipawn eval cached at depth
12**. Reply positions (after each expanded candidate) are Stockfish-labelled at
the same depth by the probe and cached.

Measured, for the pinned default checkpoint:

1. **Reply ranking.** How well the model ranks the *opponent's* options: best-
   reply agreement with Stockfish, and the mean centipawn regret of the model's
   top-ranked reply, against the chance baseline on the same positions
   (uniformly random reply).
2. **Own-move ranking**, the same statistics on the root side, so reply quality
   can be read relative to the model's ranking quality for its own moves.
3. **Threat-term signal.** Per-position rank correlation (Kendall τ over the
   sibling candidates, averaged over positions) between each pre-listed threat
   variant and the candidate's *true* regret.
4. **Offline policy simulation.** Because the pack caches ground truth for the
   root moves, the search pick and the one-ply pick can be compared directly on
   held-out positions, for every (variant, `λ`, candidate-cap `K`) combination,
   at zero extra model cost.

### Floors (pre-registered)

* **GATE 1 — the lane closes here if it fails.** The model must rank the
  opponent's replies materially better than chance, on both statistics:
  * `reply_best_rate ≥ 2 × chance_rate`, where `chance_rate` is the mean of
    `1/n_replies` over the same positions; **and**
  * `reply_regret_ratio ≤ 0.60`, where the ratio is the mean regret of the
    model's top-ranked reply divided by the mean regret of a uniformly random
    reply on the same positions.

  Failing either ⇒ the model's opponent model is noise, searching over it
  amplifies noise, and the lane is closed at Stage 0 with no wrapper, no
  ladder, and no further spend.

* **GATE 2 — reported, not a stop.** Reply-side regret ratio must be within
  `1.5×` of the root-side regret ratio for the model to be called an equally
  good judge of both sides. A miss is a caveat in the verdict, not a close: the
  task's close condition is "near chance", which is Gate 1.

* **GATE 3 — variant selection.** A threat variant is usable only if its mean
  within-position Kendall τ against true regret is `≥ 0.10` with a
  position-bootstrap 95% CI excluding 0. The variant with the highest τ is what
  the ladder arm plays. **If no variant clears it**, the default `margin_topj`
  is what the ladder arm plays anyway and the verdict is pre-committed to
  expect MATCH/LOSE — the ladder still runs, because "the model's own value
  sense is too flat to search over" is a result worth having in games, not just
  on a pack.

`λ` and `K` for the ladder arm are chosen by the offline simulation (4), from
`λ ∈ {0.25, 0.5, 1, 2, 4}` and `K ∈ {2, 3, 4, 5}`. This is selection on
held-out *positions*, validated on the independent axis of real *games* — not
a circularity, but the verdict states it plainly.

## 4. Serving wrapper

Behind `ENGINE_SEARCH=1`, off by default, in this task regardless of result.

```
ENGINE_SEARCH            0/1     master switch (default 0)
ENGINE_SEARCH_CANDIDATES 4       root candidate cap K   [default set to the
                                 Stage-0 selected value after the probe ran;
                                 it was 3 when this doc was written]
ENGINE_SEARCH_REPLIES    4       reply shortlist size j (value only)
ENGINE_SEARCH_LAMBDA     1.0     threat weight (0 == the one-ply policy)
ENGINE_SEARCH_VARIANT    margin_topj
ENGINE_SEARCH_BUDGET_S   20.0    per-move wall clock; 0 disables the clock
ENGINE_SEARCH_MAX_CALLS  400     per-move scoring-call ceiling
```

**Guard ordering.** The finishing guards run *first*, narrowing the scored
legal set, and search ranks within the kept set. The guards are a pure filter
over candidates, so filtering-then-ranking and ranking-then-filtering select
the same move — except when the top-K of the unfiltered set is entirely
guard-rejected, where filtering first is the only ordering that keeps mate
delivery and draw avoidance working. Mate-in-one therefore still short-circuits
the whole search, exactly as today.

**Fallback.** Any exception, any budget overrun, a non-terse prompt format, or
a provider without teacher-forced scoring ⇒ the plain one-ply always-score
argmax for that move. Search can lose Elo; it must never be able to stall a
game.

## 5. Ladder A/B

Same checkpoint, same rungs, both arms. The search arm carries its own policy
label (`+ 2-ply self-search(...)`) so its rating can never be merged with a
one-ply rating in the registry — policy labels gate comparability. Tokens and
seconds per move are metered for both arms and reported as a **cost multiple**:
a rating gain that costs 4× the inference is a price, not a free win.

## 6. Verdict rule

* **BEAT** — ladder Elo above the one-ply arm beyond the fit CI. Ship the flag
  (still off by default), then spec a deeper variant and a search-distillation
  data lane (search-chosen moves as training rows).
* **MATCH** — within noise. The model's own value sense is too flat to search
  over; this is a standalone result and tells the capacity pilot exactly what
  to re-measure on a bigger base.
* **LOSE** — below the one-ply arm. Close and document.
