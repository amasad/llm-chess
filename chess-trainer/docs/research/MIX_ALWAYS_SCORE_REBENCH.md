# Mix champion re-bench under the shipped always-score policy (task 277)

**Date:** 2026-07-28. **Policy measured:** the shipped engine policy since the
always-score change — echo-scored argmax-over-legals on every ply
(`ENGINE_ALWAYS_SCORE`, greedy + constrained-rescue fallback). All numbers
below are new-policy; the July 26 wide bench of the mix champion
(`widebench_mixf_sft-b6b6e54f`, plain unassisted greedy, fallback_move_rate 0.0)
is **superseded** and marked as such in its run doc.

## Results (50-game wide bench, argmax mode + Elo ladder, always-score)

| Checkpoint | Completion | Match | Blunder / severe | Elo (95% CI) |
|---|---|---|---|---|
| `mixf_sft-b6b6e54f` (mix SFT champion) | 100% | **0.50** | 17.0% / 4.8% | **1296** (1243–1348) |
| `vote13_rl-70d59c16` (RL-finished successor) | 100% | 0.50 | 19.1% / 5.7% | 1291 (1239–1344) |
| `rl-03569907` (shipped default, same argmax bench) | 100% | 0.41 | 16.8% / 5.8% | *no always-score rung yet* |

Runs: `widebench_argmax_mixf_sft-b6b6e54f`, `elo_mixf_sft-b6b6e54f`,
`widebench_argmax_vote13_rl-70d59c16`, `elo_vote13_rl-70d59c16` (all in
`chess-trainer/artifacts/runs/`, appended to the standard bench jsonl).

Within the mix lineage the SFT champion and its RL finisher are statistically
tied under the new policy (match identical, Elo CIs almost fully overlap; SFT
blunders slightly less). The old-policy verdict ("tied, base stronger") holds.

## Promotion gate (for task 274)

**Promotion compares ONLY same-policy numbers.** New-policy mix
(bench 0.50 / Elo 1296) vs new-policy default. Never compare any of the above
against pre-policy benches or the old vote-policy Elo points (mix 1217,
vote13 1251, default 1105) — the policy change alone moves both axes.

Caveat: the default `rl-03569907`'s newest ladder entry is greedy+rescue
(1061), rated *before* always-score became the shipped default. Its argmax
wide bench (match 0.41) is same-policy and valid for the bench comparison,
but an apples-to-apples Elo comparison needs an always-score ladder rung for
the default before quoting an Elo gap.
