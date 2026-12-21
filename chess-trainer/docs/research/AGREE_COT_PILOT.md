# Agreement-CoT pilot -- go/no-go (GO)

Task #541. 440 on-policy positions (124
recorded production, 316 terse rollouts) through the full
agreement worker: Stockfish multipv (depth 12, top
5), shipped always-score argmax (opening variance
pinned OFF), cp gate <= 15, 4x
2 CoT samples @ T=0.8
from parent `commscale5_sft-3e25da17`, per-trace completion cap
160 tokens.

Thresholds were REGISTERED BEFORE the pilot ran (defaults in
`agree_cot_run.py`; the reference points: the any-good-move self-distill lane
accepted ~0.75 of positions and the commentary slice grounds ~0.54, and a
structured commentary row costs ~47 loss tokens).

## Checks

| check | value | threshold | verdict | why |
| --- | --- | --- | --- | --- |
| gate_pass_rate | 0.6409 | >= 0.35 | PASS | argmax within the cp gate often enough to be worth rationalizing |
| keep_rate_given_gate | 0.9043 | >= 0.25 | PASS | an agreeing grounded trace is findable at K samples |
| yield_rows_per_position | 0.5795 | >= 0.1 | PASS | overall economics: budget reachable inside the chunk cap |
| grounded_claim_rate | 0.8958 | >= 0.5 | PASS | keeps must not poison the explain/groundedness axis (commentary ~0.54) |
| mean_tokens_per_kept_row | 35.3922 | <= 130.0 | PASS | token cost per row stays in the proven blend-intensity regime |

**Decision: GO -- generation continues to the 12,800-row slice.**

## Economics

| metric | value |
| --- | --- |
| positions drawn | 440 |
| argmax gate pass / fail | 282 / 158 |
| argmax == SF best | 0.434 |
| argmax mean cp loss (all scored) | 80.5 |
| agreement kept / missed | 255 / 27 |
| samples per kept row | 5.3 |
| mean completion tokens per kept row | 35.4 |
| salvage kept (classic pool) | 99 (overlap with agree: 83) |
| salvage grounded rate | 0.826 |
| candidate rejects illegal/no-reason/too-long/off-gate | 31 / 0 / 12 / 503 |

Generation argmax policy stamp: `{"always_score": true, "divergence": ["opening_variance: off (shipped: on)", "opening variance pinned OFF for deterministic gating (generation, not serving)"], "draw_guard": true, "draw_guard_confine": 2, "draw_guard_material": 4.0, "ensemble": false, "hang_guard": false, "label": "agree_cot generation argmax", "mate_guard": true, "opening_margin": 1.0, "opening_plies": 12, "opening_variance": false, "search": false, "shipped": false}`

*(written by `chess_trainer.agree_cot_run`; aggregated from
`chess-trainer/artifacts/cache/agree_cot_chunks/*.stats.json`)*
