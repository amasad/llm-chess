# Qwen legal-action scoring audit (task 590)

## Bottom line

The current terse legal-action policy ranks candidates by **summed completion
log probability**, not by token-normalized log probability. Token normalization
is a credible, very small diagnostic because the fixed UCI strings can still
have different token counts. The completed cross-model-correction run is much
closer to identifying it than the older ensemble/search probes: it sealed 798
paired full vectors and matching full Stockfish labels, and its 700-position
representative pack retains history and game-cluster identity. However, the
2,394 sealed leaf payloads are not present in this checkout, per-candidate token
counts were not sealed, incumbent-tokenizer equality remained unresolved, and
the candidate's local-tokenizer counts were not proved equal to Fireworks'
byte-boundary accounting. I therefore did **not** calculate a normalized
ranking, load a tokenizer, or substitute current defaults for missing
historical metadata.

The decisive missing evidence is:

* the correction manifest retains hashes for 798 incumbent vectors, 798
  candidate vectors, and 798 labels, but not their leaf payloads locally;
* the correction candidate tokenizer is content-pinned, but incumbent equality
  and Fireworks completion-boundary parity were explicitly left unresolved;
* no shipped-compatible inspected archive stores per-candidate completion
  token counts or aligned per-token logprobs (the non-shipped Qwen3.8 native
  smoke does);
* the complete ensemble vectors do not retain their move labels or a source-game
  cluster ID locally;
* the search archive has labels but retains only a bounded top-candidate subset
  on most positions;
* neither archive retains the exact prompt/history or a complete policy/guard
  stamp.

Consequently, changed-decision better/worse/tied counts, mean and median regret
change, severe tails, and whole-game bootstrap uncertainty are all
**unavailable**, not zero. No static or playing-strength improvement is claimed.

## Pre-registration and procedure

I inspected metadata/schema first. Before opening any held-out source game, I
froze the one-alternative diagnostic in
[`QWEN_REMAINING_SCORING_PREREG.md`](QWEN_REMAINING_SCORING_PREREG.md):

1. control: maximum retained total completion logprob;
2. alternative: maximum total logprob divided by the exact number of tokens in
   the scorer's completion span, including the leading space and newline.

No alpha sweep, alternate boundaries, prompt normalization, or position-level
bootstrap was permitted. The admissibility check and its machine-readable
result are in
[`qwen590_scoring_archive_audit.py`](../../scripts/qwen590_scoring_archive_audit.py)
and
`qwen_remaining_scoring_diagnostic.json` (not bundled).
The script is standard-library-only and does not import a model provider,
tokenizer, runner, or chess engine.

## What the current scorer actually does

### Score and candidate boundary

`score_legal_moves` builds the complete legal set in sorted UCI order, renders
each trained terse completion as `" {uci}\n"`, and sums logprobs only over the
completion region
([`evaluate.py:965-1048`](../../chess_trainer/evaluate.py#L965-L1048);
[`chess_core.py:81-84,276-278`](../../chess_trainer/chess_core.py#L81-L84);
[`chess_core.py:896-900`](../../chess_trainer/chess_core.py#L896-L900)).
`select_scored_index` then compares those raw totals directly
([`evaluate.py:670-692`](../../chess_trainer/evaluate.py#L670-L692)).

This makes the serving decision a sequence-likelihood argmax. Since logprobs
are non-positive, an otherwise comparable candidate split into more tokens
accumulates more negative terms. UCI strings are fixed-width except promotions,
but fixed character width does **not** prove fixed tokenizer width. The archive
contains no counts with which to measure the effect.

There is one misleading sentence in the scorer docstring: it says every
consumer “normalises before comparing”
([`evaluate.py:981-983`](../../chess_trainer/evaluate.py#L981-L983)). The
single-model serving picker does not; only the optional multi-model ensemble
normalizes each model's score vector for cross-model combination
([`ensemble.py:16-29,169-207`](../../chess_trainer/ensemble.py#L16-L29)).

### Provider boundary behavior

The Tinker path separately tokenizes the prompt and each completion, concatenates
their token IDs, slices returned logprobs at `len(prompt_ids)`, rejects `None`,
and sums the remainder
([`evaluate.py:1013-1038`](../../chess_trainer/evaluate.py#L1013-L1038)).
The Fireworks path sends the concatenated text and includes returned tokens whose
character offset is at least `len(prompt)`; it rejects empty or missing spans
([`fireworks_io.py:538-591`](../../chess_trainer/fireworks_io.py#L538-L591)).

Those are explicit but not byte-identical boundary constructions: one prevents
token merging across a separately encoded prompt/completion seam, while the
other tokenizes concatenated text and selects by character offset. The prompt
ends in `":"` and the completion begins with a space, but without retained token
IDs, offsets, and per-token scores I cannot establish historical cross-provider
boundary parity.

### Prompt, history, and shipped-policy parity

The live prompt includes both FEN and `board.move_stack`
([`chess_core.py:239-273`](../../chess_trainer/chess_core.py#L239-L273)).
The frozen ensemble probe reconstructs `chess.Board(row["fen"])`, so its move
stack is empty; it then applies finishing guards and stores only the filtered
candidate vector
([`ensemble_probe.py:430-446`](../../chess_trainer/ensemble_probe.py#L430-L446)).
This has three consequences:

* archived prompts are history-less (`Moves so far: (none)`), unlike live games;
* repetition/claim-aware draw guards cannot have live-history parity;
* filtered-out candidates cannot be recovered for a new ranking.

The shipped policy also applies mate/draw guards and then, during the configured
opening window, samples a near-best softmax rather than always taking argmax
([`evaluate.py:1066-1125`](../../chess_trainer/evaluate.py#L1066-L1125);
[`evaluate.py:650-700`](../../chess_trainer/evaluate.py#L650-L700)). The archive
has no exact guard configuration or policy stamp and no source-game history.
Accordingly, even a valid static re-ranking would be a **pre-game diagnostic**,
not an exact replay of what players receive.

## Retained archive audit and admissibility

| evidence | useful retained identity/schema | missing for this comparison | admissible now |
|---|---|---|---|
| completed cross-model correction | 798+798 sealed full-vector hashes; 798 sealed full-label hashes; representative 350/350 discovery/confirmation; full history and game clusters; candidate tokenizer SHA-256 | raw leaf payloads absent locally; no per-candidate token counts; incumbent tokenizer equality and Fireworks boundary parity unresolved | no |
| ensemble probe | 4,000 aligned post-guard vectors | labels, game clusters, tokenizer and full pre-guard set | no |
| search probe | 200 labelled records | complete legal vectors on 189/200 rows, tokenizer and game clusters | no |
| Qwen3.8 HF pinned smoke | immutable model/tokenizer/Transformers identity; two teacher-forced checks covering 53 legal moves | only top-three scores retained; no compatible labels/clusters; not shipped Qwen | no |
| Qwen3.8 native pinned smoke | three full legal vectors (20/34/29 candidates), aligned token IDs/logprobs, and full move labels | three-position smoke; null game IDs; different model and native completion interface | no (for shipped task) |
| frozen-eval pinned incumbent | checkpoint, sampler, pack, registry and policy hashes; immutable object prefix | record schema keeps choice/regret, not vectors or token counts; no local pointer/manifest retained | no |

The correction run is therefore the preferred recovery target if its sealed
leaf objects are restored. This audit does not call a provider, retry the
selector, or infer outcomes from the correction verdict.

### Completed cross-model-correction evidence

`cross_model_correction_evidence_manifest.json` contains 2,394 immutable leaf
hashes: 798 incumbent vectors, 798 fullweight candidate vectors, and 798
depth-12 full-action Stockfish labels. The frozen representative pack has 700
states split exactly 350 discovery / 350 untouched confirmation; all 700 retain
complete `history_uci`, game-cluster ID, and source-game fingerprint. The
completed run also includes 98 separately marked challenge states. Thus the
prior report's blanket statement that retained compatible records lacked
labels/history/clusters was too broad.

The producing schema required every vector to contain the exact prompt,
history, complete sorted legal action list, candidate list, finite summed
scores, model identity, and seal
([`cross_model_analysis.py:62-106`](../../chess_trainer/cross_model_analysis.py#L62-L106)).
The final seal confirms 1,596 paired vector files and 798 label files. But the
manifest stores only paths and hashes; none of those 2,394 raw leaves exists in
this checkout. Schema review can establish that compatible evidence was
completed and sealed, but cannot reconstruct scores from hashes.

The candidate export's tokenizer is pinned by SHA-256
`be75606093db2094d7cd20f3c2f385c212750648bd6ea4fb2bf507a6a4c55506`,
matching the correction token inventory. This is genuine identity evidence,
not an inferred current default. It is still insufficient for exact
normalization: that inventory says it used the candidate tokenizer only,
incumbent equality still required a parity check, and Fireworks byte-boundary/
BOS accounting could differ. It reports aggregate request-token accounting,
not one completion-token denominator per legal candidate.

### Ensemble score vectors

`artifacts/runs/ensemble_probe.jsonl` has one uniform schema:
`fen, member, stratum, candidates, scores`.

* 4,000 records; 1,000 unique positions; four members with 1,000 records each.
* All 4,000 candidate and score arrays have equal length.
* Retained candidate counts: minimum 1, median 33, maximum 63.
* The vectors are post-guard, not necessarily the original complete legal set.
* No tokenizer ID/revision, token counts, per-token scores, prompt, history,
  labels, game ID, policy stamp, or guard configuration is present.

The companion aggregate confirms that the underlying v2 probe evaluated 960
usable multi-candidate positions, but it contains aggregate metrics rather than
the missing per-position labels
([`ensemble_probe_results_v2.json:1-41`](ensemble_probe_results_v2.json#L1-L41)).
The dataset registry identifies a 1,000-row depth-12 object, but the actual pack
and metadata are not retained in this checkout, and the registry entry has no
content digest or source-game IDs
(`datasets.json:3773-3784` (not bundled)).

### Search score records

`artifacts/runs/search_probe.jsonl` has schema
`fen, stratum, root, candidates`.

* 200 records.
* Reported legal-move counts: minimum 1, median 28, maximum 55.
* Retained candidate counts: minimum 1, median 5, maximum 5.
* Only 11/200 rows retain as many expanded candidates as the reported legal
  count.

The runner explicitly configures a default top-five candidate expansion
([`search_probe.py:625-637`](../../chess_trainer/search_probe.py#L625-L637)).
Normalization can promote a move outside the total-score top five, so these
records cannot identify the alternative over the complete legal action set.
They also omit tokenizer revision, token counts/per-token scores, exact
prompt/history, policy/guard stamp, and whole-game identity.

### Newer pinned Qwen smoke

The Qwen3.8 HF diagnostic binds model revision
`1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0`, tokenizer SHA-256
`0997f410c57a1f4e53b09e4be8f4a172d90edd9564368fb0847030937229b9f3`,
and Transformers revision
`2e97985096c1952ef4ab6218148e425f212eaab6`. Its two teacher-forced smoke
positions cover 53 legal moves, but each retained result contains only the
ranked top three sequence scores, not a full score vector. This is useful
pinned capability evidence, but it cannot identify the proposed ranking and is
not a substitute for the shipped Qwen checkpoint.

The newer native-interface smoke is stronger schema evidence than that HF
summary. Its immutable transcript retains three complete legal vectors of
20, 34, and 29 candidates. Every candidate has exact completion token IDs,
aligned token logprobs, sequence logprob, candidate text, and a move key; the
pinned pack supplies a full depth-12 move-label map for all three positions.
Consequently, this schema is sufficient to calculate the preregistered
total-versus-token-normalized choice **within that smoke**. I did not use it as
the task-590 comparison because all source-game IDs are null, there is no
representative/confirmation population, and its native
`<move>uci</move><|im_end|>` completion and Qwen3.8 model are not the shipped
terse `" {uci}\n"` scorer. It is explicitly inventoried rather than silently
discarded or presented as a substitute.

### Frozen-eval pinned incumbent contract

`frozen_eval.py` pins the incumbent checkpoint/sampler, registry entry, policy
snapshot, v2 pack hashes, and immutable object prefix
`chess-trainer/evaluations/pinned-incumbent-v1`. Its persisted record schema
contains FEN, selected move, regret, failure, logical score-call count, and
provenance—but deliberately does not persist candidate scores or token counts
([`frozen_eval.py:741-869`](../../chess_trainer/frozen_eval.py#L741-L869)).
No pointer or manifest payload under that prefix is retained locally. Even if
recovered, this schema alone cannot be re-ranked.

## Tokenizer decision

The correction candidate and newer-Qwen smoke do authenticate tokenizer bytes,
so it is inaccurate to call every retained tokenizer unpinned. Neither resolves
the proposed shipped-policy comparison: the correction run lacks proved
incumbent-tokenizer/provider-boundary parity and locally available score leaves,
while the older Qwen3.8 HF smoke retains only top-three scores. Loading
the old HF-smoke tokenizer would not restore the missing scores. The later
native smoke does retain complete token-level vectors, but belongs to a
different model/interface and cannot establish shipped-Qwen effects or
whole-game uncertainty. No tokenizer was loaded and no token count was guessed.

To make this diagnostic identifiable in a future *new* archive, persist:

1. tokenizer repository, immutable revision, and tokenizer-file hashes;
2. exact prompt bytes or a prompt hash plus full move history;
3. unfiltered sorted candidates and one total plus aligned token IDs/logprobs
   (or exact completion-token count) per candidate;
4. depth-labelled value for every candidate;
5. source-game ID and within-game ply;
6. complete policy/guard stamp and provider boundary method.

This is an instrumentation recommendation only. It does not justify new model
calls, replaying a retired experiment, or changing serving behavior.

## Interpretation against prior evidence

Always-score total-logprob ranking was previously adopted because it improved
the measured game policy over greedy+rescue, not because total score was proved
optimal among length treatments
([`ARGMAX_EVERY_MOVE_VERDICT.md:14-43`](ARGMAX_EVERY_MOVE_VERDICT.md#L14-L43)).
Conversely, prior search and ensemble work warns that static mean-regret gains
can be tail-driven and fail to transfer to games
([`SEARCH_TWO_PLY_VERDICT.md:112-138`](SEARCH_TWO_PLY_VERDICT.md#L112-L138);
[`ENSEMBLE_VERDICT.md:27-40`](ENSEMBLE_VERDICT.md#L27-L40)). That is why the
preregistered diagnostic required split, median, severe-tail, and whole-game
cluster reporting. The archive cannot support those requirements, so the honest
result is **missing evidence**. The sealed correction schema shows that a
compatible labelled/game-clustered archive existed and should be preferred if
recoverable, but identity metadata alone does not authorize score
reconstruction or a selector retry. This is not a recommendation to retry any
scoring, correction-selector, or newer-Qwen interface experiment.

## Source and archive hashes

Workspace commit inspected: `76a495c07327c4f01bf6c9af93e832a003285cf8`.

| source/archive | SHA-256 |
|---|---|
| `artifacts/runs/ensemble_probe.jsonl` | `b407839410600ee59d618fb12289a867d5c31544ce063140beb3e40d3da03f72` |
| `artifacts/runs/search_probe.jsonl` | `6e2f006b795e5d3da4dfed96bd12fb14db0431be721fd9e2b67ff0685c6ea2bb` |
| `docs/research/cross_model_correction_evidence_manifest.json` | `12b64341c278d66f13de1650149e9121e8903af696618d7fd38b559c9ff34918` |
| `docs/research/cross_model_correction_pack.json` | `c577e1b8053699280aef75b5a4f738cbdbfda290913ca8415af7848eb53287b8` |
| `docs/research/cross_model_correction_token_inventory.json` | `af172a11d8e3def58061de27033a424cbcd27381d3dcfa077260546171cf63e4` |
| `docs/research/cross_model_correction_source_manifest.json` | `1a45d115395aebb6193ceabb8ec08bc99c10b16e3663730dad4c37291049e39e` |
| `docs/research/qwen38_hf_position_segment_results.json` | `f17b31cee5be0b6097eaa570d0e2860e2cc0df98410aa86464be13897abf0e0e` |
| `docs/research/qwen38_hf_provenance.json` | `ce57239aeaad343f86f9e2acc630833b0c57f87031cb228117e284ce6381b631` |
| `docs/research/qwen38_native/smoke/transcript.jsonl` | `246e1f616639b7c57611792f147ff10e32019a46b1156d7787fea9d8e00d1894` |
| `docs/research/qwen38_native/smoke/setup_receipt.json` | `88366781935d200909895e80673e26bc2010ea7b05fd7f3f449d358dafb2ee66` |
| `docs/research/qwen38_native/pack.json` | `c2674baeff9eb30c29fce105559cc12082b8d038b5a311891618b308f16d051e` |
| `docs/research/ensemble_probe_results_v2.json` | `2b4f3e8da534fcdaa7213d34e17b478061d2be2ec4126871daf5055482848fdd` |
| `artifacts/datasets.json` | `b4b5b0c2bad6c3af92abd31420bc86f3e7e17533a29b6ee102e0502ff8977261` |
| `chess_trainer/evaluate.py` | `4610b9d12b7ee0b123b0ea97b6f108e105dc402dd5e9297e541748a300676bd4` |
| `chess_trainer/fireworks_io.py` | `026a4b3ee67c9c85908b2530174730f8cc12a3c4f1411f9f717a3b1f58d1e96e` |
| `chess_trainer/chess_core.py` | `d3759a83ff8c0812be417dc2c220fdce5ea74f3f6a93d92d5d3ac80f0814aa8a` |
| `chess_trainer/engine_policy.py` | `b8fae089475d47a5afd57e01dfba7281bce2458346fb5e4c0c6ee93451623785` |
| `chess_trainer/ensemble_probe.py` | `d5f17fc46b927b601b3557b89c2077ec07dd5280a17e70e05753929252b68f72` |
| `chess_trainer/search_probe.py` | `76bec846f6fdcd2e53007c8b2ae12ffbb2dd78235a3f239641ee3ec1018b10dc` |
| `chess_trainer/frozen_eval.py` | `3c975b8ddf1c84c00ae7ddac617bd9ae7761aec4c9ed4bf33fd45aaf548f6e1b` |
| preregistration | `2762908a2d4797557655c4d033696303e01a5e95c0e361637497aaa31acabce4` |
| offline audit script | `db17669dedde1072db6d9beb9f6f1d6b742364ad3c186e96db77d012151d1b08` |
| diagnostic result | `4bc79719dc13e2265accf1a013f7f8292e87a6dc65b4a1e5de26b55c365f2ca4` |
