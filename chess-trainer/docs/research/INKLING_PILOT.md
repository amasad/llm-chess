# Inkling pilot: does chess supervision transfer to a raw generalist?

The prompt-only screen is in INKLING_BASE.md. This experiment changes the
instrument: the original project prompt includes a complete move history,
not a three-shot prompt or a shuffled list. Never subtract scores across packs.

## Protocol

* Input: [Lichess standard rated, November 2026](https://database.lichess.org/standard/lichess_db_standard_rated_2026-11.pgn.zst), CC0, bytes 0–41943039. See `inkling_data` for hash and deterministic sampling. One prefix per selected source game; no player metadata. Reject repeated positions ignoring move counters and all original prompt-screen positions. Fresh means new to this training lineage and data lane, not provably absent from pretraining.
* Hold out the first 120 positions before allocating training data. Stockfish 17 scores every legal move at **60k total nodes per position**, not depth 12. MultiPV splits that budget: these noisy labels measure agreement with a teacher, not game strength. Training uses 6k nodes per position, one PV for terse and two for explanation examples. Grounded synthetic explanations are not human commentary.
* Train a rank-16 LoRA adapter (seed 42), 96 rows per batch except the last in each stage, 0.0002 learning rate, one pass. Exactly 8% explanation rows at each cutoff. Train only completion tokens; charge the full input. Track optimizer and sampler checkpoints separately with 2-day and 7-day expirations. No promotion. Use `PYTHONPATH=chess-trainer python -m chess_trainer.status --run inkling50k` for status.
* Evaluate at 5k, 20k, and 50k. Count legal first words at T=0 and 0.7 (10-token cap). Independently choose the highest **sum** of log probabilities over each legal UCI completion (including leading space and newline). No candidate list in the prompt. No fallback, guard or search. Counts: best includes ties, close means loss ≤50cp, blunder ≥100cp. Stop after two successive declines in close count. The 120-position set is for selection; it is not a blind confirmation set.
* Require both more close moves and fewer blunders than base to advance. Among eligible checkpoints choose the largest close-minus-blunder count. Play 10 opening pairs (20 games each opponent), reversing colors, against the untuned base and pinned Qwen. Use the same legal ranking policy on both sides. Record every move, claim available draws, and report games still open at 120 plies separately (not draws). Do not infer ladder Elo from these games.
* Token reservations in `inkling_spend.json` are [list-price](https://thinkingmachines.ai/tinker/pricing/) microdollars before caching, not invoices. Reserve before submission, keep interrupted reservations, double the allowance for transport uncertainty, and stop above $84 doubled token exposure. Reserve the rest of the $100 for checkpoint storage and margin. The earlier $0.04 screen is included. The cap is not a spending target.

## Results — 14 December 2026

Counts out of 120. The first two columns measure unaided generation; the last three use legal-set scoring. Blank base responses were real (120 greedy newlines), not counted as legal. Qwen is `commscale5_sft-3e25da17`, a much more extensively trained comparator, not a matched training budget.

| Model | Greedy legal | Sampled legal | Best | Close | Blunders |
|---|---:|---:|---:|---:|---:|
| Inkling Base |0|0|15|29|77|
| 5k |74|58|15|31|73|
| 20k |83|67|23|36|70|
| 50k |94|77|25|45|64|
| 100k |97|85|26|43|62|
| Qwen |117|117|45|78|28|

| Inkling | Opponent | Wins | Draws | Losses | Unfinished |
|---|---|---:|---:|---:|---:|
| 50k | Base |0|20|0|0|
| 50k | Qwen |0|5|15|0|
| 100k | Base |2|18|0|0|
| 100k | Qwen |0|3|17|0|

Audit: `PYTHONPATH=chess-trainer python -m chess_trainer.inkling_report` recomputes counts and replays all games offline. The initial Qwen match loop recomputed whose turn it was inside a batch. Two games acquired one extra move each after a claimable draw. The untrimmed records are preserved in `inkling_qwen_untrimmed.json`; the scored records stop at the first claim, and turn assignments now freeze before either player moves. No games were discarded.

At 50k the estimated close-rate gain over base was +13.3 pp (paired position bootstrap 95% interval +3.3 to +23.3, exploratory, no checkpoint selection adjustment). All draws vs base were repetitions. Stockfish 17 at 100k nodes on the **first occurrence** of each repeated board found Inkling at least +300cp in 16/20, including 11 forced mates. That diagnostic motivated exactly one extension, not a claim those games were won. The second 50k used the next games, deduplicated against the first 50k and holdout, same 8% synthetic blend, resumed optimizer. Close rate vs 50k changed by −1.7 pp (−9.2 to +5.8). Fourteen of the 18 repetitions vs base still started at +300cp or better, eight with forced mate. Against Qwen every repetition began with Inkling behind. More of this recipe did not demonstrate improved playing strength. Stop, do not promote. Test conversion on a disjoint set before buying further general SFT. These results do not establish a ceiling for Inkling.

Total 27,870,793 training tokens, 806,516 explanation loss tokens (8.77 per terse row). Token reservations $27.16 ($20.90 training, $6.26 evaluation including prompt screen). Five 2.216 GB optimizer states at 2 days, two 0.739 GB samplers at 7 days, two 0.739 GB samplers extended to 90 days (~$0.56 storage at $0.10/GB/month). Estimated provider total ~$27.72, not an invoice. Verified both 50k and 100k sampler expirations on 14 March 2027 UTC. Training states expire 16 December 2026 UTC. No live changes.
