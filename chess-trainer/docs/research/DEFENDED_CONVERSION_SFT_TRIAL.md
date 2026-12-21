# Defended conversion SFT trial

## Status

**Completed — CLOSE at the frozen conversion gate.**

The live log was split at the exact upstream freeze boundary. The full 199-game
evaluation source window was excluded, and 400 earlier attributed games were
audited at Stockfish depth 12. After fallback, identity, and conversion-failure
filters, 146 independent training seeds remained; 102 seeds supported the
declared multi-defence, two-response-round trees and produced 782 deduplicated
full-history terse-UCI rows.

Both fixed-budget arms completed 100/100 steps. The treatment replaced 256 of
12,800 rows (2%) using 96 source seeds; exact parent-tokenizer totals differed
by 5,107 tokens (0.319%, below the pre-registered 0.5% ceiling). On the 98-position
frozen conversion gate, treatment-minus-control deltas were:

- advantage held rate: +0.0204;
- mean advantage retention: +0.0795;
- severe-blunder avoidance: +0.0408;
- Stockfish-best top-1 rate: +0.0102.

Only retention cleared its axis-specific bar; two axes were required. No axis
regressed, but the gate still failed. The shipped-policy wide bench and Elo
ladder were therefore skipped, the idea is closed at this dose, and the serving
default remains `commscale5_sft-3e25da17`.

## Frozen design

- **Mechanism:** supervised terse-UCI action demonstrations, not RL and not
  runtime search.
- **Teacher:** single-threaded, fresh-game Stockfish analysis at depth 14.
- **Tree:** Stockfish conversion move; all top-4 defensive replies within 100cp
  of the strongest defence (at least two required); two supervised conversion
  responses per branch, with the strongest intervening defence.
- **History:** every row replays and stores the complete UCI move stack. Prompts
  and labels are produced by the same `render_prompt` / `render_completion`
  interface the engine serves.
- **Source floors:** at least 40 independent seeds, two phases, four opponent
  clusters, and all three advantage buckets (+100–299, +300–599, +600–900).
- **Source exclusions:** exact evaluation game, position, source-game, and
  opponent-line identities are rejected through the shared conversion holdout
  guard. Unknown or fired fallback provenance rejects the whole split. Every
  ordinary-corpus row must structurally bind its rendered prompt, replayed UCI
  history, FEN, and legal completion; exact frozen evaluation positions are
  rejected before either arm is written. Ordinary rows that carry live-game
  provenance must carry the complete provenance tuple, known non-fired fallback
  state, and recomputed source-game/opponent-line fingerprints.
- **Training:** 12,800 rows per arm, batch 128, exactly 100 steps, same parent,
  learning rate 5e-5, rank 128. Treatment replaces 256 rows (2%) with distinct
  defended examples. Control and treatment must be within 0.5% in exact parent
  tokenizer tokens. Defended terse rows replace only ordinary terse rows, so
  any standard CoT regularizer remains byte-identical and both arms register
  the same automatically detected interface set.
- **Restart safety:** isolated signature-keyed checkpoint namespaces and status
  docs and corpus paths, SHA-256-bound trainer resumes, state checkpoints every
  25 steps or 15 minutes, asynchronous candidate screens at those same
  25-step points through the existing bench watcher, serial arms, and an atomic
  campaign sidecar. The declared 100-step budget is never extended.
- **Evaluation identity:** the validated frozen pack is copied to an immutable
  hash-named campaign path and revalidated before every stage.
- **Serving:** training appends checkpoints but never promotes one. A fresh run
  refuses an empty registry, and checkpoint registration itself requires the
  pre-existing default so a race cannot implicitly promote an experiment.

## Ordered decision rule

1. Score control and treatment on the frozen live-conversion gate.
2. Continue only if at least two conversion axes clear the preregistered
   improvement bars (rate axes +10 percentage points; retention +0.05) and no
   axis regresses by more than 5 points.
3. Run the normal shipped-policy wide bench only after step 2. Continue only if
   treatment-control match score exceeds the two-independent-arm 2-SE band,
   with no beyond-band completion or blunder regression and both policy stamps
   confirming serving parity.
4. Run matched Elo ladders only after both prior gates pass. Recommend scaling
   only if the treatment wins with non-overlapping Elo intervals; otherwise
   close the tested dose.

A static conversion score only authorizes the next gate. It never establishes
or implies an Elo gain.

## Executed launch inputs

Run through the existing Lane Runner workflow with:

- `DEFCONV_TRAIN_SPLIT`: a `live-conversion-train-split/1` JSON document bound
  to the current evaluation pack hash;
- `DEFCONV_ORDINARY_CORPUS`: the ordinary parent-compatible SFT JSONL;
- `DEFCONV_PARENT_STATE`: the common Tinker state checkpoint for both arms.

The launcher re-hashed both input files into the campaign identity before any
training call. Changing either file after registration was refused.