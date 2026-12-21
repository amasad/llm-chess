# Legal-action score normalization diagnostic — preregistration

**Frozen before inspecting held-out game/source records for this audit.**

## Question and admissibility gate

Does ranking legal UCI completions by mean completion-token log probability
(`total logprob / completion token count`) improve static move quality relative
to the shipped total-completion-logprob ranking?

The comparison may run only if one retained archive supplies, for every
position: the complete ordered legal candidate list, one score per candidate,
compatible depth-labelled move outcomes, an independent whole-game/source-game
cluster identifier, the exact prompt/history and completion boundary used for
scoring, and a tokenizer repository plus immutable revision proven to be the
tokenizer used to produce those scores. Per-token logprobs may substitute for
the tokenizer/count requirement if their candidate-span alignment is explicit.
Missing fields stop the relevant analysis; they will not be reconstructed from
current defaults or guessed.

## Fixed diagnostic family

1. **Control:** maximize retained total completion logprob.
2. **Only alternative:** maximize total completion logprob divided by the exact
   number of tokens in the retained scorer's completion span. The completion is
   the trained terse completion, including its leading space and terminal
   newline. No length penalty, prompt normalization, UCI-only boundary, or
   hyperparameter sweep is allowed.

Both rules use the archive's complete candidate set and identical deterministic
first-maximum tie handling. Existing serving guards are applied only when the
archive authenticates the board history and exact guard configuration; otherwise
the result is explicitly pre-guard and not shipped-policy parity.

## Fixed estimands

On positions where the two rules choose different moves, report better, worse,
and equal depth-labelled regret counts; mean and median regret change
(`alternative - control`, so negative is better); and severe-harm counts at
`>=300 cp` additional regret and control-to-alternative crossings from `<300`
to `>=300 cp`. Also report all-position regret summaries and candidate/token
count distributions.

Uncertainty is a 2,000-replicate percentile bootstrap (seed 590) resampling
whole source games and recomputing the mean regret change. If game identity is
missing, no position-level bootstrap is substituted: whole-game uncertainty is
reported unavailable. This is a bounded static diagnostic, not evidence of
playing-strength improvement.