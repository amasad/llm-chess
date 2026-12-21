# Shortlist-pick campaign: engine shortlists, model reasons and picks

Base `nvidia/GLM-5.2-NVFP4`, K=4 multipv depth 12, reward = regret among candidates (cached labels, zero engine at train time), harness plays only shortlist members. Design: docs/research/SHORTLIST_PICK_DESIGN.md.

| row | pack top-1 | mean regret | blunder-pick | off-list | bench match | verdict |
|---|---|---|---|---|---|---|
<!-- slp-baselines -->
| random-pick floor | 25% | 574cp | 20% | -- | 0.28 | free baseline |
| always-top-1 ceiling | 100% | 0cp | 0% | -- | 1.0 | free baseline |
| untrained base | 33% | 289cp | 15% | 3% | 0.5 | incomplete baseline (8/50) |
<!-- slp-budget-stop -->

**Initial budget stop (superseded by reviewed continuation).** The original
3M-token box refused optimizer step 1: forecast 1,316,864 tokens exceeded the
634,406 launch cap. The user then explicitly approved a separately bounded
continuation; the final trained result is below.
<!-- slp-chunk-1-slp_rl-c6b902c9 -->
| chunk 1 (16 steps) | 30% | 324cp | 14% | 0% | -- | not improved (ordered gate) | gate1 ok (off-list 0.0% vs 2.5%); gate2 NO (regret 324 vs 289cp, blunder 14.5% vs 14.9%) | game gate not run: frozen-pack prerequisite failed |
<!-- slp-final-pack-stop -->

**Final verdict — STOP.** STOP after chunk 1: not improved (ordered gate) | gate1 ok (off-list 0.0% vs 2.5%); gate2 NO (regret 324 vs 289cp, blunder 14.5% vs 14.9%) | game gate not run: frozen-pack prerequisite failed; checkpoint=slp_rl-c6b902c9; tokens=3,273,957. The remaining model-game benches were not run because the ordered frozen-pack prerequisite failed; game results cannot rescue worse picks.
