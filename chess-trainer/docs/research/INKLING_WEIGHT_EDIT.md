# Reversible weight-space intervention — Inkling 100k

Question: does the strongest learned output component in the shared loop attention adapters specifically drive repetition? This is a structural hypothesis, **not** an identified representation. No gradient steps or serving changes. Tinker does not expose intermediate activations here. We can instead intervene algebraically on the attention adapter output: for each physical layer 6–17, replace B by (I−uuᵀ)B, u the leading left singular vector of BA. This subtracts one rank-one term at each of three passes; base attention and experts remain intact. The random control uses an independent isotropic unit vector instead of u in the subtracted term, holding right direction and Frobenius norm fixed per matrix. The unchanged export/import must match all rankings on the first 16 general positions with max absolute score drift ≤0.1. All copies temporary, no checkpoint promotion.

Diagnostic: parent 100k repetition transcripts, one last repeating decision per game, matched to earliest occurrence of the same first four FEN fields. Histories and counters differ. Label nonrepeating alternatives ≥300 cp using Stockfish 17, 140k nodes MultiPV, late history. Of 27 games, 24 have such an alternative. Primary measure: number switching to such a move relative to unchanged and random. Check earlier occurrences to distinguish general churn, and 40 ordinary positions plus 24 other forced mates for collateral damage. Do not promote on these data. Only advance to independent confirmation if projection gains at least 4 more good late choices than both controls, improves late relative to early, loses at most 2 near-best ordinary moves and at most 1 mate preservation vs parent. These screening thresholds are not significance tests.

## Result: reject this projection, not weight editing in general

The unchanged 100k export reimport matched all 489 aggregate completion scores on 16 boards exactly (0 argmax changes). The original LoRA rank-16 adapter, SHA-256 `3a7942aff9bdaf88dae6621177314d5c2a9723aa854c92b5277b0acaab037752`, is backed up separately in App Storage with its config. The public [base](https://huggingface.co/thinkingmachines/Inkling-2-Mini-Base) uses quantized expert weights. Rather than merge and requantize trained expert changes, all three arms used Tinker's hosted base. Temporary imports expire December 16, 2026 UTC. This is a direct intervention on the effective adapter contribution, not activation probing or a whole-network reconstruction. The dominant component accounted for 28.5–47.3% of each affected adapter product's squared Frobenius norm, not that fraction of the base model.

| Diagnostic | Unchanged | Projection | Random |
|---|---:|---:|---:|
| Non-repeating winning alternative at late occurrence /24 |0|1|1|
| Same alternative set at early occurrence /24 |0|0|1|
| Preserved forced mate /24 |9|6|8|
| Ordinary near-best /40 |13|12|13|

All 27 original late picks reproduced. The 24 decision cases are selected failures, not a population rate. Early and late FENs differ in counters as well as move history; this isn't an isolated history intervention. One changed decision is not evidence a game loop was resolved. No independent confirmation or live rollout: both superiority and mate-preservation criteria failed. No claim about Elo, hidden representations, or the 12 shared layers as a whole. Run `PYTHONPATH=chess-trainer python -m chess_trainer.inkling_edit_report` for offline counts.

### Separate prompt check (original sampler)

On the 29 archived mate-in-1/2/3 positions, explicitly giving the correct mate distance before the UCI answer line changed shortest-mate first choices from 0/6, 2/17, 3/6 to 0/6, 5/17, 2/6. Any forced mate preserved: 11/29 vs 10/29. Labels are the original 60k-node Stockfish results. These cases overlap the earlier diagnostic; no independent inference. This checks action ranking given a cue, **not** whether the network represents mate internally. The six mate-in-one examples are too few for a general conclusion.

Cumulative list-price token reservations $37.535 including prior experiments. Estimated checkpoint storage ~$0.75 including prior checkpoints; total ~$38.29, not an invoice. No GPU rental. SDK 0.43.0 required for external upload; only adapter_model.safetensors is requested on this base.
