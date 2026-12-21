# Does Inkling distinguish mate from check?

The 100K model found 30 of 128 mates via its notation scores versus 3 normally, but this failed ordinary play. A direct weight edit predictably changed the symbols, not the underlying distinction. See the paired controls and the independent king-swap test below.

## Design frozen before the full run

A direct measurement after each candidate, **not** an engine change or a new training run. Use 256 source games from the first 8 MiB of [September 2026 Lichess](https://database.lichess.org/standard/lichess_db_standard_rated_2026-09.pgn.zst) (CC0). The script `inkling_mate_pairs` replays the game and changes only the last defending move. Require matching side, defending king square, rights, en passant field, counters and material. Exact position keys (first four FEN fields) excluded against both Inkling 50k training halves, both 10k continuations and the two evaluation packs. This is not proof of pretraining disjointness.

Every game produces a four-cell contrast:

| | Actual defense | Alternative defense |
|---|---|---|
| Same target move | Checkmate | Check with a legal reply, no immediate capture on target square |
| Same foil move | Check | Check |

The PGN move stems, UCI moves and move numbers match across boards for each candidate. We ask whether the model changes the *relative* preference for these same moves, not simply whether a stereotyped move looks like mate. The first 128 shuffled games are for fitting one linear readout per format and the remaining 128 are for testing. No player information, result, mate indicator or later play is shown to the model. The actual and alternative defenses need not be equally natural or equally strong. Even the contrast can reflect tactics other than mate.

### Pre-specified comparisons

1. Standard move scoring: summed completion log probability including the newline, using the usual UCI format. Measure target vs foil on each board, and the fraction of **games** where the target's margin over the foil is larger on the mating board (the interaction). Compare raw base with Inkling 100k.
2. Notation scoring: after a standard algebraic game prefix and an unlabeled candidate stem, read log odds `#` vs `+`. Evaluate the same interaction, plus direct target change and foil change. Compare raw base with Inkling 100k. The ratio is a diagnostic, not a calibrated probability of mate. UCI-context punctuation odds are exploratory because the expected next token is a newline.
3. Internal measurement: apply 16 independent perturbations and a seventeenth held-out checksum on unused vocabulary rows of the 100K adapter output B only, never the base or the registry. At the candidate boundary take log odds relative to an untouched reference row, then subtract the same log odds on the original. This cancels normalization and isolates the 16 scaled adapter channels (up to serving precision). Check predicted vs observed logit shift on the seventeenth row and require unchanged odds on two additional untouched rows. This does not measure all 2,304 hidden dimensions or individual loop passes.
4. Fit one direction to the four-cell contrast of the 16 measured channels on games 1–128: ridge regression to +1 with an L2 penalty of 0.1 times mean diagonal of the uncentered Gram matrix. Freeze it for games 129–256. Count positive held-out contrasts, compare with 50% and with shuffled training signs. Do not infer mate from a probe that only separates the actual defense from its alternative without the candidate contrast. No promotion based on these measures. Game-level intervals are descriptive; the tests are correlated.

### Calibration amendment (one discovery game, before full scoring)

The initial linearity check failed (RMS discrepancy 0.117 vs predicted SD 0.690). The [pinned public config](https://huggingface.co/thinkingmachines/Inkling-2-Mini-Base/blob/b733a3f3232b24bf3f8015d80ca16705d972d40a/config.json) specifies a nonlinear final softcap `30 tanh(raw/30)`. Log odds differences cancel normalization but do not undo this. The calibrated meter also changes two unrelated output rows in opposite directions until they hit the cap, verifying a gap of 60 (±0.001). That fixes the log partition on the instrumented copy. Unchanged `#` links the original partition; unchanged newline independently checks the transfer. Invert the softcap before comparing raw scores. The held-out direction, its RMS error limit (10% of predicted SD), the untouched-row tolerance (0.05 log units), the game split and behavioral tests stay fixed. The meter itself is unusable for play; all move comparisons use untouched samplers.

### All-legal comparison (fixed before reading paired results)

Use all legal moves on the 128 held-out mating boards plus the original 120 ordinary validation positions. Compare the 100K standard UCI score with two ways to read *the same untouched model*: (a) the conditional log probability of `#` after the game and candidate stem, (b) the joint log probability of the candidate stem followed by `#`. Compare also raw stem likelihood and the untrained base's PGN scores. Do not feed the real punctuation, filter candidates to checks, or add a mate guard. Count any immediate checkmate as a hit, not only the one played in the source. On ordinary positions measure within 50 cp of the existing teacher scores and the tradeoff at a fixed diagnostic threshold: use the highest model `#` probability only when at least 50%, otherwise standard UCI. This is a tactical screen, not a general-play validation. All-legal scoring is not a deployable rule without independent testing.

### Positive control before all-legal run

A model could detect check but not whether an escape remains. On each board compare marker likelihood for an ordinary nonmating check against nonchecks **with the same moving piece and capture status**, averaging over matches within the board. Independently compare a mating move against nonmating checks with those same constraints. Give each board one vote; report ties and counts of eligible boards. Test both `+` for check and `#` for mate, also whether `#` is itself a predictor of check even among nonmates. Compare with matched standard UCI and PGN stem likelihoods. This analysis was added after viewing the trained parent's two-candidate scores, so it is exploratory.

### Exploratory intervention, after paired results

Both models preferred `+` to `#` for every checkmate here. Could this just be suppressed output weights? Test a **deliberately strong** rank-one correction on the two punctuation rows of B. This is a mechanistic falsification check, not a candidate for deployment. Estimate the shift direction from the mean of the measured PGN signals at actual mates in the first 128 games. Set the magnitude to overcome the median per-game required shift along that direction. Add half to `#` and subtract half from `+`. This changes at most 32 parameters, but much more than their original norm. We have already viewed simulated held-out predictions, so this is confirmation of a mechanistic prediction on a real clone, not a new blind performance test. Check both false mates and whether the measured changes agree with predictions; compare with matched-norm isotropic directions simulated at the measured signals. No engine or registry writes.

## Paired results — December 15, 2026

**Measurement succeeded; the mate-specific probe did not clear its control.** Across 2,048 scored prefixes, the checksum RMS error was 0.00865 logit units against a predicted SD of 0.549 (1.58%). The maximum independent untouched-marker discrepancy was 0.0000037. This is an approximate 16-dimensional projection, not a view into the entire network. Comparing the instrumented copy's own choices would be invalid.

| Fraction where target gained relative to foil on the mating board | Raw base | Trained 100K |
|---|---:|---:|
| UCI move likelihood | 133/256 | 138/256 |
| PGN log odds of `#` over `+` | 136/256 | 132/256 |

On the actual mates, both models always gave `+` a higher probability than `#` (256/256). Median check-to-mate odds were 103:1 at base and 499:1 after tuning. That describes their preferred **notation**; it doesn't establish that the models cannot reason about mate. In the 100K training files, 240 target moves delivered immediate mate (124 + 116). The standard terse examples never require printing `#`. PGN conventions and token frequency are plausible confounds. Tokenizing each of the 1,024 stems with either suffix verified that both were single, distinct next tokens with the identical prefix.

| 16-channel readout on 128 unseen games | UCI | PGN |
|---|---:|---:|
| Mate-specific interaction > 0 | 68/128 (53%) | 74/128 (58%) |
| Wilson 95% interval | 44.5–61.6% | 49.2–66.0% |
| 95% range under training sign randomization (10k draws) | 53–75 | 51–77 |
| Exploratory: which color moved? | 122/128 | 128/128 |

For the side-to-move control, average the two candidate channel vectors on each actual board, fit to ±1 with the same ridge rule and score the sign on the held-out half (69 White). Color is explicit in the UCI prompt and inferable from PGN formatting. This shows the measurement carries usable context, not that the model has a complete internal board. The null on mate is specific to this linear contrast, these board pairs and the final adapter bottleneck. The network could represent mate elsewhere or nonlinearly.

### Independent check-swap control

After seeing the within-board `#` preference for checks, test for move stereotypes. Use 160 new source games not ending in mate, one prefix each. From the same history construct two different quiet king moves. Pick two noncapturing moves from the same attacking piece that are legal on both boards with identical respective stems; the first checks the first king position only, the second checks the other only. None is mate. The model must reverse preference as the king moves. Primary measure: how often the total `+` log probability of the two checking moves beats that of the same moves when they do not check. Also measure `#` and count pairs where the model actually ranks correctly on both boards. Neither king destination is privileged; the ordering is seeded and randomized. This separates a shift in relative preference from a successful reversal.

## Did the intervention do what we predicted?

Yes, for **the effect of the edit**, not chess correctness. The edit changed exactly 32 floating-point entries on a third, separately uploaded copy. Its Frobenius norm was 16.34× the original two adapter rows together, a large perturbation despite its sparsity. On each of 512 inputs in the second half, predict the new log odds by applying the parameter delta to the previously measured adapter signal, adding it to the recovered raw marker scores, then applying the softcap again. Across 128 games × four candidates, the predicted `#` versus `+` winner matched the actual modified network **512/512** times, RMS log-odds error 0.00233. Those 512 comparisons are not 512 independent games. This is a local, final-layer prediction, not a simulation of the whole transformer.

| Preferred `#` over `+` | Before | Simulated | Real edited model |
|---|---:|---:|---:|
| True mate | 0/128 | 75/128 | 75/128 |
| Ordinary check on the same board | 0/128 | 74/128 | 74/128 |
| Same move after the king has a defense | 0/128 | 70/128 | 70/128 |
| Ordinary check on that other board | 0/128 | 75/128 | 75/128 |

The symbols are easy to change but the distinction did not improve. The true positive rate was 58.6%, the false positive rate 57.0%. The paired interaction count went from 70/128 to 59/128, below the central 95% range 63–74 of 2,000 matched-norm **simulated** random edits. This is not a repair. It tests amplifying the mean mate context, not every possible direction.

## What the unedited model chooses

On the 128 held-out boards with mate available (5,160 legal moves), the normal UCI score chose mate 3 times. Uniform random selection among legal moves would average 3.65. The first mating move had median rank 13.5, so a very small shortlist would usually miss it. Ranking the same legal moves by the conditional probability of `#` gave 30 immediate mates (23.4%). That gained 30 and lost 3 relative to UCI (two-sided exact paired p≈0.0000014). This is a tactical subset selected from human games that actually ended in mate. It is **not** a tenfold improvement in playing strength.

Example, held-out index 53: `r1bq1rk1/pp2bppp/4p3/3pP2Q/2p5/3BP1P1/PPPN1PP1/R3K2R w KQ - 0 12`. UCI picked `e4`. The candidate with highest `+` probability was `Bxh7+`, and the highest `#` probability picked `Qxh7#` (absolute probability only 0.055%). No rule identified a checking move before scoring. Relative ranking matters even when the absolute probabilities are tiny.

## Does the model track which move gives check?

On the separate 160-game king-swap pack the `+` score moved in the right direction in **94/160** contrasts (58.8%, Wilson 95% 51.0–66.1%). But when which move actually gave check reversed, the model favored the **same candidate on 153/160 pairs**, reversed correctly on 6 and incorrectly on 1. Overall only 165/320 individual board rankings were correct. The `#` score moved in the right direction for 84/160 (52.5%), reversed correctly on 5 and incorrectly on 6; 159/320 boards correct. A small change in margin is not a reliable change of decision.

Example, first pair: White can play `Kc2` or `Kb1` from the same legal prefix. From a2, Black's knight checks with `Nb4+` only against the king on c2, and `Nc3+` only against the king on b1. After `Kc2` the model assigned `+` probabilities of 3.65% to `Nb4` and 27.63% to `Nc3`; after `Kb1` it assigned 2.71% and 25.55%. It favored `Nc3` both times. No move suffix was shown to it.

## Why the apparent gain is not a playing policy

| Scorer | Mate in one /128 | Within 50 cp /120 | Blunders (≥100 cp) /120 |
|---|---:|---:|---:|
| Trained UCI |3|43|62|
| Trained PGN move stem alone |4|43|66|
| Trained PGN `#` probability |30|10|99|
| Trained PGN joint stem and `#` |24|26|84|
| Base PGN move stem alone |4|49|59|
| Base PGN `#` probability |32|12|101|
| Base PGN joint stem and `#` |29|35|77|

The fixed 50% gate **never triggered** on either sampler. Do not tune a threshold on these boards and call it confirmed. The base's 32/128 means the effect does not require our fine-tuning. On the trained model, switching from UCI to conditional `#` gained 21.1 percentage points for mate (95% paired bootstrap +13.3 to +28.9), but lost 27.5 points on ordinary near-best moves (−37.5 to −17.5). Ordinary labels come from the existing 60k-node Stockfish MultiPV pack, not a game-strength rating. A policy given the *true* set of checks and choosing among them uniformly would average 39.1 mates, but has extra rule-based information. Ranking by the model's `+` rather than `#` gives 22 mates. The 30 vs 22 gap is inconclusive (19 vs 11 discordant pairs, two-sided exact p=0.20).

On 111 tactical boards with comparable nonmating checks and nonchecks by the same piece and same capture status, `#` ranked the check higher **80.8%** of the time, board-weighted (95% board bootstrap 77.3–84.1%). On 45 ordinary boards it did so 77.1% (69.4–84.0%). When both choices gave check on 68 comparable tactical boards, `#` ranked mate over ordinary check only **56.2%** (45.8–66.1%). Combined with the swap test this fits a preference for moves that look like checks, with weak sensitivity to where the king actually moved. It does not prove what the underlying network knows. The 32-weight edit is separate from this decoding experiment and did not produce the 30 mates.

**Decision:** retain the original engine. Stop amplifying punctuation. A better follow-up is to localize where the effect of a king move on the attacked squares becomes decodable, using the king-swap pairs before attempting another intervention. Require causal changes in the right direction for both sides of a pair and preserved general play. No update was made to either serving policy, default checkpoint or bot.

### Reproduction and cost

From the workspace root, run these **offline** (no paid requests):

```sh
export PYTHONPATH=chess-trainer
python -m chess_trainer.inkling_mate_audit
python -m chess_trainer.inkling_mate_intervention
python -m chess_trainer.inkling_mate_choice
python -m chess_trainer.inkling_mate_control
python -m chess_trainer.inkling_check_swap
```

The `inkmate_*`, `inkchoice_*`, and `inkcheck_*` JSON evidence files are archived next to this report. All overlapping scores from the paired and all-legal runs matched exactly: 256 UCI moves for the trained model and 512 PGN marker scores for each model. The 3,854 ordinary legal UCI moves reuse the archived 100K validation run. Derived token reservations: $1.0722 incremental, $38.6075 cumulative; approximately $0.76 cumulative checkpoint storage including three new uploads at 0.742 GB for one day each, **about $39.37 total**, not an invoice. No GPU rentals. External copies expire December 16 UTC. Temporary hosted copies are not required to audit the evidence.
