# Egmix verdict (production continuation with the ~8% CoT blend + ~30% endgame recipe)

- Parent: `commscale5_sft`; budget 2,000,000 fresh rows, 1 epoch, rank 128, batch 128.
- Endgame recipe: 600,000 fresh Syzygy rows (30% pre-blend, 27.6% post-blend; slice `egmix_endgame_slice_seed3000_s600000`) -- the EGSWEEP-proven ~30% default (docs/research/EGSWEEP_VERDICT.md).
- Blend: 160,000 CoT rows (8.0%) from `commentary_cot_cp15_v5` (the cot_blend standard).
- Checkpoint: `egmix_sft-56cb1ed1`; gate: 50+50-game wide bench vs the pure-terse equivalent (`commscale5_sft-3e25da17`, same budget/lineage depth-1).

## Verdict: **REGRESSION -- greedy completion 66% vs baseline 70%, greedy match 0.31 vs 0.34: the endgame recipe did not hold on the primary axis; investigate before adopting this checkpoint.**

| metric | baseline | egmix |
|---|---:|---:|
| greedy completion | 70% | 66% |
| greedy match score | 0.34 | 0.31 |
| sampled completion | 100% | 98% |
| sampled match score | 0.62 | 0.50 |
| sampled blunder rate | 17% | 17% |
| sampled severe blunders | 5% | 5% |

Corpus-build standard: `chess_trainer/cot_blend.py` (default ~8% CoT, explicit COT_FRACTION=0 to opt out) -- wired into `scale_run.py` so future lanes cannot silently regress to pure terse.

(Auto-generated at campaign completion.)
## Reading

- The ~30% sweep win (62% -> 88% greedy completion at small fixed budget, task #371)
  did NOT transfer to a 2M-row continuation of an already endgame-rich lineage:
  every gated axis regressed while blunder rates stayed flat.
- Composition value appears to depend on the parent lineage's prior endgame
  exposure; do not treat 30% as a universal constant. Before re-running at
  scale, sweep the fraction ON the production parent at small budget.
- Mid-run mini-benches (8+4 games) oscillated 38-100% greedy and were useless
  as a gate; only the final 50+50 wide bench is authoritative.
- `egmix_sft-56cb1ed1` is registered (sampler weights available) but NOT
  promoted; the registry default remains `commscale5_sft-3e25da17`.

Note: this file was regenerated from the campaign doc (`egmix_campaign.json`),
`egmix_sft_status.json`, and the monitored wide-bench report after a task-merge
clobbered the auto-written copy.

(Auto-generated at campaign completion; regenerated 2026-08-03.)
