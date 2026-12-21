# Does Inkling remember the king, and does it use that information?

**Summary.** The reconstructed model retained the direction of a king move, but our strongest check probe often followed coordinate alignment rather than legal attacks. On 160 independent pairs, changing the output row for `+` fixed two choices and broke three. We rejected the edit. This was an isolated experiment; neither the hosted model nor the playing engine was changed.

## Preflight design (before collecting hidden states)

Isolate the **100K** adapter and the public [Inkling 2 Mini Base](https://huggingface.co/thinkingmachines/Inkling-2-Mini-Base/tree/b733a3f3232b24bf3f8015d80ca16705d972d40a) on a temporary host. No optimization, no promotion. Verify all input bytes. The released weights use mixed NVFP4/MXFP8 expert quantization. Compare log probabilities of `+` and `#` against the archived hosted scores, including the harder comparison of the interaction between the two boards and two moves. For a useful approximate reproduction require Pearson r ≥ .90 for each symbol and ≥90% agreement on which move has higher `+` probability. Require ≥90% match on the sign of the paired `+` interaction to attribute weak effects to the hosted model. If that fails, explicitly limit the results to the local reconstruction. Exact score parity is required before any production claims.

Use all 160 previously measured king swaps, 4 prompts each. The original two aggregate output results are already known. No suffixes, later moves or termination markers; use only the final candidate token's state. First 80 games for fitting, next 80 for held-out analysis. Preserve both boards and both candidate moves from each source game in one split. Revalidate all legal moves and labels. The public model reuses layers 6 through 17 three times. Each pass restarts from layer 5; separate learned gates receive messages from the previous pass. Read after 5, after each pass at 17 and after the final norm. All other layers are exploratory.

1. **Positive control:** can a linear probe recover whether the king moved left/right or up/down between the two boards from the candidate-end state? Fit on differences averaged over the two moves. Also test the candidate's own destination as a recency control. These facts are explicitly present in the text.
2. **Main test:** for each game take the difference between the sum of the two checking states and the sum of the other two. This cancels any effect that only adds a king feature or only adds a move feature. Use a linear ridge direction fitted on the first 80 such vectors to predict which combination checks in the other 80. Also evaluate whether it ranks correctly on **both boards** separately. Don't conflate a margin shift with a reversed decision. Score each game once. Use a two-sided exact sign test with Bonferroni correction for the five boundaries; other checkpoints are exploratory. Include random-sign controls.
3. **Causal follow-up:** if there's a reproducible feature, test a localized edit against a sham; otherwise test whether the recurrent passes matter by bypassing cross-pass messages on the isolated copy. Never infer game strength from a notation score. Require independent data before treating any exploratory target as confirmed.

Budget: $38.607528 token reservations already charged to the experiment's ledger, doubled for transport risk, $15 reserved for storage. A single A100 at $1.99/hour for 90 minutes would add at most $2.985 at the quoted price and TTL, $95.21 combined conservative allocation. No second host or training. Use price-checked launch, mandatory self-termination, and explicit API teardown. Authorization is the original cumulative $100, not $100 more.

Fixed probe: normalize each hidden vector by its RMS, form the four-cell interaction `d = h00 − h01 − h10 + h11`, fit `w = Dᵀ(DDᵀ + λI)⁻¹1` on games 0–79 only where λ is the mean training diagonal (no hyperparameter search). Count `d·w > 0`. For coordinate controls predict the sign of the difference, using non-tied pairs only, fitting rank and file separately. For each coordinate compare both contexts averaged (e.g. average over both moves before subtracting king states). Randomize the sign of each training interaction for a 2,000-draw null, seed 842. A correct reversal requires that the probe favor different candidates on the two boards and both picks give check. Testing more layers does not expand the five preselected tests. Additional measurements of the raw relation are diagnostic.

### What the instrument actually computes

Use the text prefill equations in the Hugging Face [Inkling 2 Loop implementation](https://github.com/huggingface/transformers/blob/v5.24.0/src/transformers/models/inkling2_loop/modeling_inkling2_loop.py), [weight mapping](https://github.com/huggingface/transformers/blob/v5.24.0/src/transformers/conversion_mapping.py) and [expert decoding reference](https://github.com/huggingface/transformers/blob/v5.24.0/src/transformers/core_model_loading.py). The worker is a separate short-context implementation, not the hosted inference stack. It checks all SHA-256 digests, reads safetensors without executing checkpoint code, expands all 128 experts per layer, applies **all** 434 chess adapter factors at α/r = 2, and rounds merged weights to bfloat16. The normal output head uses 200,058 nonpadding rows. The data saved are the 2,304-dimensional post-layer block residuals at each candidate's last token, and the final normalized output input. These are not all the information available to later layers, which can also attend back to earlier tokens and blocks. The raw archive uses float16 storage for bfloat16 states; the output probabilities are measured in the original forward pass, not reconstructed from the archive.

640 candidate prefixes, 155,602 real tokens. A 16-prefix smoke check before the full run gave correlations .969 (`#`) and .980 (`+`), one disagreement in eight rankings. For 73/160 games the two alternative king moves have different token counts. The per-game contrast cancels a *purely additive* positional bias, **not** a nonlinear interaction with tokenization. Therefore also inspect the 87 equal-length pairs separately; do not use their results to choose a layer. The list of moves and their exact tokenization are fixed before measuring any hidden states. Rooks (71) and queens (57) dominate; this is not a uniform sample of geometry.

**Coordinate shortcut check.** Just matching letters or digits (one point for each shared file or rank between the destination and the king) already gives a positive interaction in 53/80 held-out games and a negative one in 18, with 9 ties. This is computable without a model or a board. Report performance separately on positive and nonpositive interactions for this simple shortcut. It is particularly useful to ask if a decoder works when alignment is misleading, e.g. a knight check never lands on the king's file or rank. This is exploratory, not an additional significance test.

### Replaying without buying inference

From the workspace root, `PYTHONPATH=chess-trainer OPENBLAS_NUM_THREADS=1 python -m chess_trainer.inkling_pass_audit pull` retrieves missing captures from private App Storage, verifies each digest and recomputes the probe fits with NumPy. Omit `pull` if the captures are present. The small evidence manifest contains every output score as well as the worker hashes. The result includes all held-out two-board margins for the five predeclared boundaries. No weights or credentials are needed for this analysis. Regenerating inputs, in contrast, uses the exact original tokenizer via `PYTHONPATH=chess-trainer python chess-trainer/gpu_box/inkling_inputs.py`.

### Reading the code

`gpu_box/inkling_inputs.py` pins model and prompt hashes, `inkling_fetch.py` checks the public files, `inkling_weights.py` reconstructs the weights, `inkling_layers.py` is the instrumented forward pass. `inkling_trace.py` conducts a bounded replay on an already provisioned worker; `inkling_pack.py` compresses the measurements. `chess_trainer/inkling_pass_run.py` is an explicitly armed, single-host relay and cannot launch or extend an instance. It never runs as part of the chess app. The short GPU job reads a frozen, hash-checked token array rather than raw PGNs or chess labels, and each inference ends on the candidate stem. All supervised probe fitting is done locally after collection.

## How close is the reproduction?

All 640 prompts. The worker passed the approximate gate but **failed the sign gate**. Treat everything about intervening inside the network as local to this reconstruction; it is not the deployed engine or a numerical clone of the Tinker sampler.

| Marker | Log probability correlation | RMS error (nats) | Candidate winner matches | Interaction sign matches |
|---|---:|---:|---:|---:|
| `+` | .987 | .190 | 307/320 | 121/160 |
| `#` | .980 | .498 | 292/320 | 102/160 |

The `+` signal moves in the correct direction 93 times on the local reconstruction and 94 on Tinker. But 39 individual pairs disagree on direction. A near-identical aggregate hides this. On the local copy `+` ranks both boards correctly only 3 times, both incorrectly 3 times, and keeps the same move 154 times. The tiny shifts are sensitive to the execution environment. Potential causes include merged BF16 rounding, expert quantization and kernel differences; this experiment does not isolate one of them.

## First set: does the model still carry the coordinates?

These are game-level **direction** counts, not exact squares and not wins. Column and row come from looking for the sign of the corresponding change, excluding ties. Each game contributes two boards to the stricter reversal metric.

| Boundary | King file /56 | King rank /58 | Check interaction /80 | Shortcut helps /53 | Shortcut misleads /18 | Both boards right /80 | Both wrong /80 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Before loop |44|55|57|53|2|15|1|
| Pass 1 |36|52|64|51|5|12|1|
| Pass 2 |40|50|57|47|6|14|2|
| Pass 3 |44|52|63|47|10|11|0|
| Final norm |53|44|61|45|9|4|2|

All five contrast counts beat a fair sign test after correction (all adjusted p<.001) and exceeded the 97.5th percentile of the random-sign controls. The equal-length subset gave 35, 42, 39, 39 and 39 of 50. On pass 1, the strongest preselected contrast, **32/32 rooks**, 26/32 queens, 5/12 knights and 1/4 bishops. The tremendous result for rooks alone is compatible with letter and digit matching. A model can retain both coordinates without actually applying the movement rule. An apparent gain on the 18 contrary examples in the last pass is a hypothesis, not evidence for a mechanism yet. The decoder does not lose all coordinate information in deeper layers.

## Independent test, frozen before measuring August prompts

Use the first 8 MiB of [August 2026 Lichess](https://database.lichess.org/standard/lichess_db_standard_rated_2026-08.pgn.zst) (CC0), disjoint from September. Four strata, **40 games each**: R+ (rook, alignment helpful), N− (knight, harmful), Q+ and Q− (queen, helpful and harmful respectively). Exclude exact board keys from the September swap and mate tests and the project-specific pilot, continuation and validation packs. One example per source game, no suffix labels. 640 new prefixes. No choice based on model scores. This is intentionally not a representative population. Evaluate the five original probes frozen from the first 80 September games. The main question: does the first-pass signal follow chess or matching letters/digits when the piece is held fixed (Q+ vs Q−)? Compare pass 3, final norm and native `+` scores in the same strata.

**Intervention.** Only change the `+` row of the effective output projection on this local copy. Use the raw final hidden state (2,304 entries) for every prefix. Fit two directions on all September positions, never August. One uses the 320 individual checking-minus-nonchecking differences as targets +1. The other projects the linear matching cue out of those differences before fitting, and out of the resulting direction: the nuisance vector is the least-squares relationship between the count of matching characters and the state difference. Ridge parameter = mean training Gram diagonal. Center each direction orthogonal to the mean September activation to avoid a global shift. Add to the original row with amplitude fixed so that the RMS change of the September raw logit difference is one nat; use a random direction (seed 30418) with the same norm as the corrected edit and the same centering as a sham. Test both an actual matrix edit and a no-op. Freeze all four rows before the GPU sees August. Preserve the rest of the vocabulary and recompute the full softmax. Verify that each modified row agrees with the corresponding analytical prediction up to numerical precision. This is a diagnostic, not a candidate for deployment. Require the corrected edit to beat the original and sham on **both** board accuracy and correct reversals, and beat chance on the misleading games before considering it useful. No tuning amplitudes on this test.

### Held-out hosted reference

As a check against attributing small local effects to the hosted network, the same 640 frozen August prompts were also scored with the original 100K Tinker sampler ($0.022531 uncached token reservation, no edits). With `+`, 85/160 interactions pointed in the correct direction, but 150 pairs kept the same choice and only 5 changed correctly, exactly offset by 5 changing incorrectly (160/320 boards). On the 80 misleading pairs there were **zero** correct reversals and 3 incorrect ones. `#` picked correctly on 162/320 boards overall. See `inkling_cross_hosted` for the full counts.

Concrete trap, August case 26: `2r4r/p4kpp/4Qn2/8/8/8/PPP2PPP/2K1R3 b - - 3 21`. After `Kf8`, `Qd6+` checks diagonally while `Qf5` does not: Black's knight on f6 blocks the file. After `Kg6`, `Qf5+` checks diagonally and `Qd6` does not: the same knight blocks the rank. The coordinate shortcut gets **both** positions wrong. The PGN prompts include full histories but neither the suffix on the candidate nor the future move. This tests check recognition; a checking move is not necessarily the best move.

For the example above the hosted engine assigned 79.5% vs 68.7% probability to `+` after `Qd6` vs `Qf5` on the first board; 78.0% vs 68.1% on the second. It stuck with `Qd6`. These probabilities do not sum to 100% because they condition on different candidate moves.

**Confirmation replay:** run `PYTHONPATH=chess-trainer OPENBLAS_NUM_THREADS=1 python -m chess_trainer.inkling_crossed pull` for the balanced analysis and `PYTHONPATH=chess-trainer python -m chess_trainer.inkling_cross_hosted` for the archived hosted scores. Neither command rents a GPU or calls Tinker. `pull` fetches a missing private capture once; omit it for an entirely local rerun. To audit tokenization or rederive the weight deltas, use `inkling_crossed tokenize` and `inkling_crossed freeze` with the same Python environment and frozen tokenizer. The evidence contains the exact deltas and reference row, so a different numerical library need not produce byte-identical ridge solutions. The GPU worker checks the actual serialized delta file against the frozen SHA-256. Replaying the **analysis** independently fits them again within round-off. Deriving a row is supervised regression on the discovery activations, not training the transformer or a gradient update. The new set was not used to choose a weight, layer or scale.

## Independent results: a strong shortcut, not a check detector

Each entry is a **signed contrast**, not a correct reversal. No August position entered a fit. Each of the first four columns has 40 games. The `+` or `−` beside a piece here means whether coordinate matching helps or misleads, *not* whether that move gave check.

| Frozen probe | R+ | N− | Q+ | Q− | Helpful /80 | Misleading /80 | Both boards right /160 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Before loop |39|9|38|3|77|12|14|
| Pass 1 |39|7|32|9|71|16|16|
| Pass 2 |36|12|33|13|69|25|14|
| Pass 3 |36|14|32|13|68|27|12|
| Final norm |31|16|30|17|61|33|9|

**Holding the attacking piece fixed matters.** Pass 1 got the queen contrast right in 32/40 helpful cases versus 9/40 misleading ones (two-sided Fisher exact p≈4.3×10⁻⁷). Even before recurrence it was 38 versus 3. Restricting to identical king-token counts, the first pass was 22/26 versus 4/15; token length alone does not explain the split. These are selected scenarios and the types of tactics differ; we are measuring the readout's dependence on a cue, not proving the network literally compares letters. A probe fitted to a skewed set can itself learn the skew. These counts do not establish that no other direction encodes legal attacks.

By pass 3 the separately fitted coordinate probes determine the direction of the change in king file on **109/124** and rank on **103/113** non-ties in August. The proposed check direction is still **below chance** (27/80) on misleading positions. The misleading count improves over pass 1 but the helpful one drops. None of the five overall counts clears a five-test corrected fair-coin comparison on the balanced set. The strongest evidence here is for *coordinate information* and for a *shortcut in a particular readout*, not for losing the king's location or for a general check feature. We did not change the number of passes: the repeatable coordinate signal justified the predeclared edit branch, not the fallback bypass experiment. This comparison alone is not a causal effect of additional passes.

### Did removing the shortcut from an output weight help?

No. On each of the 640 August candidate states, the worker edited the actual BF16 `+` output row, rescored the entire vocabulary and restored the original. The independent linear calculation predicted corrected log probabilities to 0.00135 nats RMS. That agreement validates the calculation, not the candidate choices.

| Local output row | Both right /160 | Both wrong | Individual boards right /320 | Right margin shift /160 | Both right on misleading /80 |
|---|---:|---:|---:|---:|---:|
| No edit |4|5|159|88|1|
| Plain |4|6|158|95|0|
| Matching direction removed |3|5|158|92|0|
| Matched-norm random edit |1|6|155|87|0|

The corrected row changed 2,293 of 2,304 entries, 39.2% of that row's norm. Only **5/320** individual winners flipped. The median unedited raw `+` logit was 63.5, where the derivative of `30 tanh(z/30)` is only .056. Median absolute log probability change was .0375 nats for the corrected edit. Saturation attenuates this intervention but is not a sufficient explanation: ranking the uncompressed FP32 dot products alone still gives only 159/320 for the correction. The new local rankings matched the hosted `+` ordering on 305/320 boards, yet only 109/160 interaction signs agreed. Again do not transfer a small local effect to the hosted model.

### Two exploratory controls after the decision

`PYTHONPATH=chess-trainer OPENBLAS_NUM_THREADS=1 python -m chess_trainer.inkling_pass_controls` recomputes these checks from the held-out capture. These are diagnostics, not independent confirmation of a new hypothesis.

1. **Fit both targets deliberately.** Five-fold cross-validation within August, 8 games per stratum per held-out fold. The same linear reader, trained on balanced examples, recovers the sign of relative **alignment** 156, 153, 131, 130 and 126 times out of 160 across the five boundaries. For **actual checks** the counts are 109, 107, 102, 98, 102. In particular the first pass gets 38/40 rook but only 20/40 knight and 18/40 misleading queen check contrasts. The probes distinguish a signal about the two endpoints much more easily than they distinguish legal attacks. Leave-one-game-out gave the same broad picture (149 vs 106 at pass 1).
2. **Remove even empty-board geometry as an answer.** In 18 of the 40 misleading queen pairs, all four candidates would check on a board containing only the queen and the target king. A blocker decides the real answer on each board. The hosted model and all four output rows kept their preferred move on each of the 18 pairs, getting exactly one of two boards right every time. Neither the original nor the corrected edit solved both boards in a single pair. This is a small selected subset; it is not a general estimate of chess ability.

**Decision:** reject this edit. Keep the original serving engine and bot untouched. No Elo claim; none of these tests measures full-game play or even next-move quality. The most informative next intervention is to hold the piece and destination squares fixed while inserting/removing a single blocker on a ray. Check if the network represents the **intervening piece**, not just the two endpoints. Use untouched games to confirm any new hypothesis.

### Cost and teardown

The provider accepted termination, and its instance list returned empty at $0/hour. From launch through verified absence the host cost was approximately $0.64 at the quoted rate. With $38.630059 cumulative token reservations and ~$0.76 estimated checkpoint storage, that brings the experiment to **about $40.03** (not an invoice). Even doubling tokens and reserving $15 for storage plus the entire $2.985 host allocation gives $95.25, below the original $100 cap. The reservation guard retains that full host allocation. No other GPU or training job was started.
