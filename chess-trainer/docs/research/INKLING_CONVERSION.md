# Conversion experiment — preregistered comparison

Question: did an enriched supervised continuation teach Inkling to finish, and how does that compare to the existing draw guard alone? No changes to the app or default. The original Inkling spend ledger remains in effect ($42 raw token reservation ceiling, doubled plus storage margin under $100, including the pilot).

* Parent: Inkling 100k. Standard and conversion each restore the **same** optimizer state and train 10,000 fresh examples in one pass at the original LR, rank and batch. Both have 800 synthetic explanations, shuffled in the same slots. Ordinary examples use Stockfish 17 at 6,000 nodes. Replace 4,000 ordinary terse rows with winning moves, including teacher corrections on earlier model repetitions (60,000 nodes for those). Match the replaced controls by history length and require total token counts within 3%. Distinct examples across arms. Corrections require a winning teacher evaluation and a move different from the model's; this does not prove the original move was inferior. Source: first 20 MiB compressed of Lichess October 2026 rated standard PGN, plus prior model games for corrections only. One prefix per human game. Deduplicate positions ignoring counters against both November training shards, earlier position packs, and both new arms.
* Fresh diagnostic: 80 winning positions split equally between forced mates and other wins (≥300cp), balanced by color. Stockfish 60k nodes shared across legal moves; count moves retaining ≥300cp and preserving a forced mate on the mate subset. Keep the old 120-position pack solely as a regression check.
* Primary outcome: actual wins within **32 plies** against the raw base from the first eight starts in each of four strata (32 games per arm). Full histories, no Stockfish play, no adjudication of open games. Compare parent, parent plus just `draw_guard_keep`, ordinary continuation and enriched continuation. All four use the app's settled terminal rule, not prospective claims. Reuse identical parent prefixes until a guard intervention. Verify terminal results from transcripts. Report paired wins and losses against the corresponding control. The two main comparisons are conversion vs standard and guard vs parent. This is a diagnostic, not an Elo rating; do not promote or scale on noisy gaps.

## Results, 14 December 2026

No evidence the enriched 10k continuation fixed conversion. Stop this recipe. The guard prevents repetitions but has not established a reliable increase in wins. Neither result justifies replacing the current engine.

| Arm | Wins | Repetition | Losses | Open | Retained +300/80 on first move | Preserved mate/40 |
|---|---:|---:|---:|---:|---:|---:|
| Parent 100k |4|17|1|10|49|14|
| Parent + draw guard |6|3|1|22|49|14|
| Standard +10k |1|23|2|6|49|10|
| Conversion +10k |1|24|1|6|45|13|

The two continuations won exactly the same one start. The guard gained two wins and lost none relative to parent (two-sided exact paired p=0.50). Standard used 2,908,855 tokens (2,403 winning, 167 forced mates); enriched 2,947,769 (5,307 winning, 434 mates, 112 prior-game corrections). General 120-pack near-best: 45 standard vs 52 enriched (paired difference +5.8pp, bootstrap 95% interval −2.5 to +15.0); greedy legality 102 vs 92. The instruments measure different things.

**Exploratory extension:** continued every open game to 64 plies, verified unchanged first 32 plies. No additional wins. Repetitions were respectively 27, 5, 29, 30; losses 1, 1, 2, 1. Only guard had open games (20); changed 103 moves in 24 games. At final boards Stockfish 17 (100k nodes, full history, mover perspective converted to Inkling) scored 18 of 20 at +300cp or better including 14 forced mates, two below −300cp. These are not counted as wins. This isolates a mate-delivery problem that repetition avoidance alone did not solve. Not tested here: separate mate-in-one guard, combining guards with the trained children, or play against stronger defenders.

Offline verification from root: `PYTHONPATH=chess-trainer python -m chess_trainer.inkling_conversion_audit`; prefix with `INKCONV_EXTEND=1` for the 64-ply follow-up. Inputs and unguarded scores are in `inkconv_*`; the guarded first move reuses the parent scores. Cumulative token reservations $36.765; estimated total provider storage ~$0.74 including previous checkpoints. Combined estimate ~$37.50 ($9.78 incremental). Both new sampler expirations verified January 13, 2027 UTC. No remaining jobs.
