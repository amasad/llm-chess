# Agreement-filtered on-policy CoT -- verdict (ADOPTED)

Task #541. Fixed-budget A/B from parent `commscale5_sft-3e25da17` (commscale5_sft):
160,000 rows/arm, ~8% CoT budget = 12,800 rows, arms differing ONLY
in the blend fill. Control re-serves the exhausted commentary slice with
declared repeats; the agreement arm serves FRESH traces that conclude exactly
the shipped policy's argmax move (cp gate <= 15 on the argmax).

**Decision rule (pre-registered in `agree_cot_run.py` before any arm ran):**
adopt iff CoT guard passes AND sampled + shipped-argmax match are within the
±0.200 noise band of control (or better) AND explain groundedness at the
serving temperature clears max(routing floor 0.60,
control − 0.05) AND ladder Elo is within 60 of
control. Parity adopts (the control's supply is finite and spent; agreement
supply is renewable). A beyond-noise WIN claim additionally needs
`verdict_fallback.corroborate`.

## Outcome

**ADOPT -- the agreement slice becomes the default CoT fill for future corpus builds (set `cot_blend.DEFAULT_COT_KEY = "agreecot_commscale5_cp15_s41000"`; regeneration recipe in this module).**

## Arms

| arm | slice | checkpoint | sampled match | argmax match | CoT guard | grounded@serve | Elo |
| --- | --- | --- | --- | --- | --- | --- | --- |
| agree | agreecot_commscale5_cp15_s41000 | agr_sft-ec8c6a57 | 0.470 | 0.690 | PASS | 0.907 | 1436 (95% CI 1370-1500) |
| comm | agreecomm_ctl_12800_s41000 | agcm_sft-119aa646 | 0.460 | 0.730 | FAIL | 0.727 | 1386 (95% CI 1317-1452) |

Parent CoT interface reference: greedy legal 0.960,
grounded 0.825 (guard thresholds in `cot_guard`).

## Guards (agree vs control)

| guard | verdict |
| --- | --- |
| cot_guard | PASS |
| sampled_match | PASS |
| argmax_match | PASS |
| explain_grounded | PASS |
| elo_ladder | PASS |

## Decision notes

- sampled match: agree 0.470 vs comm 0.460 (band ±0.200) -> OK
- shipped-argmax match: agree 0.690 vs comm 0.730 (band ±0.200) -> OK
- explain grounded @ serving temp: agree 0.9069767441860465 vs floor 0.677 (control 0.7272727272727273, routing min 0.60) -> OK
- ladder: agree 1436 (95% CI 1370-1500) vs comm 1386 (95% CI 1317-1452) (tie band 60) -> OK

## Generation economics (whole run, from chunk stats)

| metric | value |
| --- | --- |
| positions drawn | 27,815 |
| argmax gate pass rate | 0.631 |
| agreement keep rate (given gate) | 0.929 |
| yield (rows/position) | 0.586 |
| samples per kept row | 5.1 |
| mean completion tokens/kept row | 34.7 |
| grounded claim rate (keeps) | 0.849 |
| salvage rows (classic pool) | 7,337 |
| recorded-production positions used | 4,000 |

Pilot: chess-trainer/docs/research/AGREE_COT_PILOT.md (decided GO at
440 positions).

*(published by `chess_trainer.agree_cot_run` through `verdict_tables.write`)*
