# FW4B verdict (full-weight Qwen3-4B SFT on Fireworks vs the rank-capped LoRA leader)

- Corpus: 2,000,000 rows (matched data: the exact commscale5 slice, offset 36,920,000), 160,000 CoT rows (8.0%) from `commentary_cot_cp15_v5`.
- Training: full-parameter (`loraRank: 0`) on catalog `qwen3-4b`, lr 2e-05, batch 128, 1 epoch as 2 independent prefix jobs (500,000, 2,000,000 rows; smaller prefixes = mid-epoch points; full-param outputs are not re-tunable so chaining is impossible).
- Baseline: `commscale5_sft-3e25da17` (Tinker LoRA rank-128 on Qwen3-8B, same corpus).
- Gate: 50+50-game wide bench.

## Verdict: **RANK CAP NOT THE BINDING CONSTRAINT -- best fw4b arm (fw4b final (2/2)) sampled match 0.00 < LoRA leader 0.62 at matched data (caveat: 4.4B full-param vs 8B LoRA-128 -- base size differs, so this bounds the 4B full-weight option, not full-weight per se).**

| metric | baseline (LoRA) | fw4b final (2/2) | fw4b mid (1/2) |
|---|---|---|---|
| greedy completion | 70% | 4% | 0% |
| greedy match score | 0.34 | 0.00 | 0.00 |
| greedy blunder rate | 15% | 29% | 21% |
| sampled completion | 100% | 20% | 10% |
| sampled match score | 0.62 | 0.00 | 0.00 |
| sampled blunder rate | 17% | 43% | 44% |
| sampled severe blunders | 5% | 18% | 16% |

Mid-epoch chunk models (unbenched ones can be deployed/benched later; see fw4b_campaign.json `chunks`):

- chunk 1/2: `accounts/example-account/models/sample-de2aa5ec3728`
- chunk 2/2: `accounts/example-account/models/sample-95588cc397a7`

(Auto-generated at campaign completion.)
