# Legal-action policy improvement A/B verdict (task #297)

## What this experiment asked

The shipped terse engine does not decode a move token-by-token: it teacher-forces every legal UCI completion and plays the sequence-logprob argmax. So the thing that decides its move is a *ranking over the complete legal action set*. This campaign teaches that ranking toward a KL-regularized, Stockfish-improved soft target and asks, against an equal budget of ordinary continued training:

> **Verdict: merely sharpened existing beliefs.**

## Frozen inputs (exact)

- Parent: `commscale_sft-bf6c5d9c`
  - state `tinker://sample-040bcd14ea7b:train:0/weights/chess-sft-final`
  - sampler `tinker://sample-040bcd14ea7b:train:0/sampler_weights/chess-sft-sampler-1e66eaff`
- Hard states: `mistake_mix_sft_35d76d5f_cp100_g4000`; rehearsal: `rehearsal_commscale_n1000_cp40`; commentary: `commentary_cot_cp15_all`
- Target pack `legal_policy_pack_commscale_sft_bf6c5d9c_n360_h20_d12_s297_cfg0d5cd9f83558`: 360 positions, 20% holdout, Stockfish depth 12, seed 297.
- Strata: `{'endgame|blunder': 40, 'endgame|severe': 40, 'endgame|sound': 40, 'middlegame|blunder': 40, 'middlegame|severe': 40, 'middlegame|sound': 40, 'opening|blunder': 40, 'opening|severe': 40, 'opening|sound': 40}`
- Splits: `{'holdout': 72, 'train': 288}`

## A/B exposure (identical logical schedule)

- 4096 logical rows, batch 4, both arms from the SAME frozen parent state.
- Commentary CoT rows: 328 (8%, identical in both arms).
- Treatment target slots (terse only): 1024 (overall 25.0%).
- Control `lpctl_sft-8b5da9c6` (prefix `lpctl_`); treatment `lptrt_sft-3364ba65` (prefix `lptrt_`).

## Ranking on the frozen holdout (the shipped policy's own ranking)

| metric | parent | control | treatment |
|---|---:|---:|---:|
| top-choice agreement | 12.5% | 16.7% | 16.7% |
| expected cp regret | 1013.2 | 1018.3 | 966.9 |
| blunder probability | 62.5% | 63.8% | 62.4% |
| severe blunder probability | 32.7% | 32.7% | 32.2% |

## CoT commentary interface (untouched-guard)

| metric | parent | treatment |
|---|---:|---:|
| greedy legal rate | 66.7% | 0.0% |
| mean regret cp | 196.4 | -- |
| grounded claim rate | 100.0% | -- |
- Guard result: FAIL ({'legal_rate_drop': 0.525, 'format_rate_drop': 0.566667, 'cp_regret_worse': None, 'grounded_rate_drop': None}).

## Fresh 50-game always-score bench (game-clustered 95% CIs)

- Control match score 0.310 [0.2200, 0.4000]; blunder rate 0.1952 [0.1732, 0.2208].
- Treatment match score 0.380 [0.2700, 0.4900]; blunder rate 0.1987 [0.1751, 0.2229].
- Treatment - control (clustered): match +0.070 [-0.0700, 0.2200]; blunder rate +0.0035 [-0.0301, 0.0366].

## Decision rule

A **positive** verdict ("improved shipped policy") requires all of: treatment-vs-control ranking regret AND blunder-probability improvement; a game blunder-rate reduction of at least 2pp; a match-score delta of at least -0.05; and an untouched CoT interface (legal/format no more than 5pp drop, regret no more than 25cp worse, groundedness no more than 10pp drop when defined). Uncertainty is game-clustered (a game, not a move, is the resampling unit). If the ranking merely sharpened vs the parent without a real game/interface win, the verdict is "merely sharpened existing beliefs"; otherwise "failed to beat matched continued training".

The serving default is deliberately **unchanged** either way (promotion is a separate, explicit decision). No extension, RL, or promotion follows from this campaign.

(Auto-generated at campaign completion.)
