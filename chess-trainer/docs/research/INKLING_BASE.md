# Inkling 2 Mini Base — prompt-only chess screen

[Release](https://thinkingmachines.ai/news/inkling-2-mini-base/) · [Weights and tokenizer](https://huggingface.co/thinkingmachines/Inkling-2-Mini-Base/tree/b733a3f3232b24bf3f8015d80ca16705d972d40a) · [Rates](https://thinkingmachines.ai/tinker/pricing/)

Tinker listed `thinkingmachines/Inkling-2-Mini-Base` as sampleable and trainable. This was the raw base, not the free chat model. No fine-tuning, reasoning template, move search, logprob reranking, retries for illegal answers, or rescue. The tokenizer revision pins local text encoding, not provider-side weights.

The existing `qwen38_native/pack.json` contains 120 unique FENs (40 per phase), with depth-12 Stockfish labels for every candidate, viewed by the mover. No game histories. This is a diagnostic set, not evidence of pretraining disjointness or a game rating. Each position gets one greedy and one temperature-0.7 continuation per format, capped at 12 tokens, seed 1234 + zero-based record index. The two UCI prompts use opening examples, with or without deterministically shuffled legal moves. The PGN prompt starts a game fragment at the supplied FEN and expects canonical SAN. Only the first word before EOS counts. PGN annotations or noncanonical checks can fail this strict test.

From workspace root, `PYTHONPATH=chess-trainer python -m chess_trainer.inkling_probe` regrades the committed raw completions offline. The `--sample` option requires a hash-verified tokenizer.json, incurs charges and refuses to overwrite existing evidence. Use an external timeout for new sampling. The cached results do not require downloading a tokenizer.

All counts below use the full 120 positions; invalid responses cannot earn credit. “Close” includes ties for best and any move within 50 centipawns. Blunders lose at least 100 centipawns and only apply to legal moves. Uniform random expectations average over the complete legal set at each position.

| Prompt | Temperature | Legal | Best | Close | Blunders |
|---|---:|---:|---:|---:|---:|
| UCI | 0 |39|4|20|14|
| UCI | 0.7 |30|2|13|12|
| Listed UCI | 0 |120|8|34|74|
| Listed UCI | 0.7 |116|7|34|68|
| PGN | 0 |31|6|19|8|
| PGN | 0.7 |26|1|12|11|
| Random legal (expected) | — |120|5.55|31.35|69.45|

Greedy listed UCI picked the first shuffled option 40 times (uniform expectation at most 5.55, since every position has at least one best move). This suggests order sensitivity; vary order within position to confirm. It blundered on 35/40 middlegames. Unlisted greedy UCI was legal on 20/40 openings, 7/40 middlegames and 12/40 endgames. Low legality is prompt-specific: decoded outputs and EOS handling were checked, including all 720 prompt hashes and output token sequences. No strong move-quality advantage over random demonstrated with the list. No claim about full-game strength or comparison to trained Qwen.

237,202 input and 7,158 output tokens: approximately $0.0392 before cache discounts. Raw JSONL SHA256: `4d1db57065709b756bdd3f9b1451113aac301ee3ea45d4fc22c21e58dc97fda2`.

## Decision

Consider a small supervised LoRA learning-curve experiment only. First compare the untuned model using the same full-history prompt and legal candidate scoring intended for games. Preflight tokenizer, scoring, training rank and actual token costs. Use 50k fresh examples excluding evaluation positions, with the standard 8% grounded explanation blend if fresh supply permits; stop if unavailable. Check at 5k, 20k and 50k, tracking raw legality and move quality separately. Require better near-best rate and fewer blunders on a new held-out set, then matched games against the base and Qwen before scaling. At $0.75/M, a compact FEN + UCI row (~60 tokens here) implies ~$2.25 for 50k rows; history, explanations, storage and evaluations cost extra. No training or promotion authorized by this screen.
