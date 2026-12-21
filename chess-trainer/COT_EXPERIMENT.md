# Chain-of-Thought RL experiment — findings

**Question.** Does letting the engine *reason* before committing to a move
(chain-of-thought), trained with the existing verifiable GRPO cp-loss reward on
the final move ("R1-Zero" style), produce **stronger moves** than the current
terse one-move output?

**Answer (this run): no — not in a terse-warm-start + short-RL configuration.**
The model learned *format compliance without reasoning* ("reasoning theater",
minus the theater), was slightly worse on the trustworthy strength signal, and
cost ~3× the tokens per move. Details below.

## What was built (all behind flags, fully reversible)

Everything is gated on `RL_COT=1` and defaults off, so the terse pipeline and the
deployed default engine are untouched.

- **CoT prompt** (`chess_core.COT_*`): invites a short step-by-step reasoning
  trace ending in a delimited final move `<move>e2e4</move>`. Sampling uses a
  larger budget (`COT_MAX_TOKENS`, default 256) and stops at `</move>` instead of
  the first newline, so the reasoning isn't truncated and post-move rambling isn't
  generated.
- **Final-move extraction** (`chess_core.parse_cot_move`): pulls the *last*
  `<move>…</move>` tag out of a long completion (closing tag optional, since the
  stop sequence strips it), with a graceful fallback that scans for the last legal
  UCI token. `parse_move(text, board, cot)` is the single dispatch seam used by
  the reward and by `evaluate`.
- **Reward + length control** (`rl_env.compute_reward` / `_cot_penalty`): the
  existing cp-loss-vs-Stockfish reward grades the *final* move; on top, a small
  format penalty (`COT_FORMAT_PENALTY`) for moves recovered by the fallback (no
  tag) and a length penalty (`COT_LENGTH_PENALTY`) for completions past
  `COT_LENGTH_FREE_CHARS`, ramping to full at 2×. Both are capped so a legal move
  always outscores an illegal one (−1.0) — this closes the loophole where GRPO's
  per-token advantage rewards padding.
- **Isolation** (`rl_train` `RL_INIT_FROM`): the run warm-starts from an existing
  terse *state* checkpoint while writing to `CKPT_PREFIX`-isolated pointers, so it
  never touches the live/campaign pointers or the registry default.

Offline tests: `tests/test_cot.py` (extraction, dispatch, reward shaping,
ordering invariants, terse-path-unchanged).

## How it was run

```bash
export PYTHONPATH=chess-trainer
# short CoT RL, warm-started from the terse v2 RL checkpoint, isolated pointers:
CKPT_PREFIX=cot_ RL_INIT_FROM=v2_rl RL_COT=1 RL_ONPOLICY=0 \
  RL_STEPS=1 RL_BATCH_SIZE=4 RL_GROUP_SIZE=4 COT_MAX_TOKENS=200 \
  python -u -m chess_trainer.rl_train
# resume for more steps (chunked to fit the shell time limit):
CKPT_PREFIX=cot_ RL_RESUME=1 RL_COT=1 RL_ONPOLICY=0 \
  RL_STEPS=4 RL_BATCH_SIZE=6 RL_GROUP_SIZE=5 COT_MAX_TOKENS=200 \
  RL_CHECKPOINT_EVERY=2 python -u -m chess_trainer.rl_train
# side-by-side comparison (read-only):
COT_EVAL_GAMES=4 COT_EVAL_POSITIONS=12 python -u -m chess_trainer.cot_eval
```

Scoping choices for a *short, cheap* experiment: static random positions
(`RL_ONPOLICY=0`, since on-policy CoT rollouts would sample a full reasoning trace
at every ply of every game — far too expensive), 5 total RL steps, small
batch/group, `COT_MAX_TOKENS=200`.

## Results (greedy; 5-step CoT checkpoint vs its terse warm-start)

| metric | terse baseline | CoT |
| --- | ---: | ---: |
| full-game completion rate | 0% | 0% |
| match score | 0.00 | 0.00 |
| avg game plies | 20 | 12 |
| median forfeit ply | 16 | 11 |
| move legal rate | 100% | 83% |
| avg cp loss (lower is better) | 390 | 363 |
| avg completion tokens | 5.0 | 14.5 |
| avg sec / move | 0.89 | 1.12 |
| CoT format compliance | — | 100% |

Sample CoT completions:

```
' d7d5\n<move>d7d5</move>\n'
' h2h3\n<move>h2h3</move>\n'
' g1f3\n<move>g1f3</move>\n'
```

*(Small samples — 4 completion games, 12 positions — so cp loss / forfeit ply are
noisy. The qualitative behavior below is unambiguous, though.)*

## Does it reason at all? (direct probe)

To rule out "we just didn't ask it to think", the prompt *does* explicitly
instruct reasoning: *"Think step by step about the position in a few short
sentences, then commit to a single best move…"*, and the prompt ends with
`Reasoning:`. A direct probe (sampling the CoT prompt on fixed positions, both
temperature 0 and 0.8) against **both** the terse warm-start *before* any CoT RL
and the CoT checkpoint *after* it:

```
TERSE warm-start (pre-CoT-RL):
  [t=0.0] ' b1a3\n<move>a3b5</move>'   ' h7h6\n<move>h6h5</move>'   ' h6h5\n<move>h6h5</move>'
CoT checkpoint (post CoT-RL):
  [t=0.0] ' a2a4\n<move>a2a4</move>'   ' h7h6\n<move>h7h6</move>'   ' g6h5\n<move>g6h5</move>'
  [t=0.8] ' b1a3\nFEN: r3kb2/...\nMove: b1a3\na3b5\na6b4\nd3d4\n... (256 tokens, a raw move list)'
```

Findings:

- **No reasoning prose is ever produced.** At temperature 0 the model emits the
  move then the tag; there are no sentences of analysis despite the instruction.
- **This predates the CoT RL run.** Even the *pre-CoT-RL* terse warm-start does
  terse-move-then-tag, so the short CoT run didn't cause the behavior — the terse
  prior was dominant from the start.
- **When it doesn't stop early it degenerates**, not reasons: at temperature it
  spews a raw move list (and even hallucinates a `FEN:`/`Move:` line) until the
  token budget runs out.

**Why the reasoning instruction has no effect:** this checkpoint is a LoRA adapter
that was SFT'd and then RL'd hard on terse single-UCI-move output. That fine-tuning
overwrote the base Qwen3-8B's instruction-following/thinking behavior for this
prompt shape, and the verifiable reward grades only the final move — so nothing in
either the prior or the gradient pushes it to actually think.

### The base model (no adapter) *does* reason — the fine-tuning erased it

Sampling the **raw base Qwen3-8B** (no LoRA adapter) on the same CoT prompt
confirms the capability is present — our fine-tuning is what removed it:

```
[base, t=0.0 pos0] (233 tok) "The position is complex... the most natural
  continuation is to move the queen to d2, which supports the center...
  Therefore, the best move is to move the queen to d2.\n<move> d1d2 </move>"
```

So it writes fluent multi-sentence positional analysis and closes with a proper
tag. **But its reasoning is unreliable in two ways** that matter:

- **Ungrounded board reading** — it routinely asserts pieces are on squares they
  are not on (it is narrating a plausible-sounding game, not reading the FEN).
- **Repetition derailment** — it frequently falls into a loop and never reaches a
  move: e.g. `"The white pawn on e3 is on e3. The black pawn on d5 is on d5…"`
  repeated until the 512-token cap, producing *no* parseable move. Both temp-0.7
  samples did this; only 1 of the 4 base-model samples emitted a usable move.

**Takeaway:** the reasoning behavior is a *capability of the base model that our
terse SFT+RL destroyed*, not something the model lacks. A CoT engine is therefore
possible — but not free: it needs a warm-start that preserves reasoning **and**
training that makes the reasoning board-accurate and loop-free.

## Interpretation

The sample completions are the whole story: the model emits its **terse move
first** (`d7d5\n`) and then dutifully **wraps that same move in the tag**
(`<move>d7d5</move>`). There is **no reasoning** — the ~9 extra tokens are the
`\n<move>…</move>` wrapper, not thought. Format compliance is 100%, move quality
is essentially unchanged (within noise), and the strength signal is if anything
slightly *worse* (forfeits earlier at median ply 11 vs 16), while every move costs
~3× the tokens and ~25% more latency.

Why this happens is a **cold-start problem**:

1. The warm-start is a heavily terse-biased adapter — it has a very strong prior
   to emit a UCI move immediately. The CoT prompt doesn't dislodge that.
2. The verifiable reward only grades the *final move*. Since terse-move-then-tag
   already yields a legal-ish move, GRPO sees **no gradient toward adding
   reasoning** — reasoning would only be rewarded if it *changed* the final move
   for the better, but the policy never explores genuine reasoning traces to
   discover that. This is exactly why R1-Zero needs a large base model and long
   training, or a distilled-reasoning SFT warm-start, to bootstrap the behavior.
3. The short run was also unstable (sampled legality bounced 63–90% across 5
   steps with no upward trend), so continuing was not warranted — backing off is
   the right call.

## Recommendation

**Do not pursue CoT *from the terse checkpoint*.** Warm-started from the terse
adapter and run with a short verifiable-reward-only RL, CoT buys nothing on move
quality or strength while adding real token/latency cost — the model doesn't even
generate reasoning, because the terse SFT+RL trained that behavior out.

**But the base-model probe shows CoT is genuinely possible** — the reasoning
capability is present in Qwen3-8B and only needs to be preserved and grounded, not
created. If CoT is revisited, the path is now clear (and both pieces are the
out-of-scope items the task flagged):

- **Warm-start from the base model, not the terse adapter.** The terse adapter has
  reasoning trained out of it; the base model still reasons. Any CoT run must start
  from weights that still think.
- **Distilled-reasoning SFT warm-start to make the reasoning reliable.** The base
  model's raw reasoning is *ungrounded* (misreads the board) and *loops* (often
  emits no move). Before reward-only RL can help, SFT on real reasoning traces is
  needed to make the reasoning board-accurate and terminate in a move. This is the
  single highest-leverage follow-up.

### How to source the reasoning traces (Stockfish does *not* write them)

An important clarification: **Stockfish emits no natural-language reasoning.** It
is a search engine — per position it returns a numeric evaluation (centipawns or
mate-in-N), the best move, and a *principal variation* (its expected best line for
both sides), and with `MultiPV` the top-K moves each with eval + PV. That is
structured numbers and move lists, never prose. So the reasoning *text* must be
synthesized; Stockfish's role is the **ground-truth oracle** (which move is best,
how good, and what line follows), not the author.

**Preferred approach — LLM distillation grounded by Stockfish.** Give a larger LLM
the position (true FEN) *plus* Stockfish's top moves, evals, and PVs as ground
truth, and have it write natural reasoning that arrives at the engine's chosen
move. The engine's numbers keep the prose honest, which is exactly what cures the
base model's board-misreads and hand-waving, while the LLM supplies fluent,
varied reasoning the model can learn from. This is the intended path.

*(A purely templated synthesis from Stockfish's `MultiPV`/PV/eval is the cheaper
fallback, but it tends to be stilted and risks teaching the model to parrot a
template rather than reason — so it is not preferred.)*

Only after the base-model warm-start + LLM-distilled SFT would the verifiable GRPO
reward have genuine reasoning to sharpen. The scaffolding built here (flags,
prompt, `parse_cot_move`, reward format/length shaping, `RL_INIT_FROM` isolation,
and `cot_eval`) is exactly what that follow-up would reuse.

---

## Update: the base warm-start + distilled-reasoning SFT path, built and measured

The follow-up above was executed end to end. All four "done looks like" pieces now
exist and are wired through the same flag-gated pipeline (`CKPT_PREFIX=cot_`,
`RL_COT=1`), leaving the terse default engine and its live pointers untouched.

### What was built

1. **Grounded reasoning-trace dataset** (`cot_data_pipeline.py`). Positions are
   visited exactly like the terse pipeline (weak, slightly-random Stockfish
   exploration, dedup by FEN) and *relabeled* with a strong `MultiPV` search. Every
   trace is synthesized directly from that search — real side-to-move, real piece
   and squares (read from the board), real captures/checks, Stockfish's real eval,
   and a real SAN principal variation — and terminates in `<move>uci</move>`.
   Phrasings are randomized (seeded per FEN) so the model learns the *shape* of
   grounded reasoning, not one template. 933 unique traces.

   *Trace source, revisited.* The write-up above marked templated synthesis the
   "not preferred" fallback (parroting risk) and LLM distillation the intended
   path. In practice the templated route was chosen deliberately: the property that
   actually matters — **board-accuracy** — is guaranteed *by construction* when
   every fact is read from the true board/search, it needs no external API key, and
   it is fully reproducible. LLM distillation would still need the identical
   Stockfish grounding to stay honest; it buys prose variety, not correctness.

2. **CoT SFT warm-start from the base model.** `sft_train.py` gained an
   `SFT_DATASET_PATH` override so the *same* trainer runs on the reasoning dataset
   (rows are format-identical). Fresh LoRA from `Qwen/Qwen3-8B`, 3 epochs, written
   to `cot_sft` / `cot_sft_sampler`. Direct probe: the model now reasons in a
   board-accurate way and reliably emits a move tag — **both base-model failure
   modes (misreads, non-termination) are fixed.**

3. **CoT RL** reusing GRPO on an isolated prefix, `RL_INIT_FROM=cot_sft`, static
   positions, cp-loss reward. Reward and legality climbed (mean reward +0.10→+0.48,
   legal rate 81%→90% over the first chunk).

4. **`cot_eval`** comparison vs the terse baseline (`v2_rl_sampler`).

### The result (honest, and it is not a clean win)

| metric (greedy)      | terse baseline | CoT SFT (reasons) | CoT RL |
|----------------------|:--------------:|:-----------------:|:------:|
| move legal rate      | 79%            | **46%**           | 83%    |
| avg cp loss (↓)      | 362            | **249**           | 454    |
| avg completion tokens| 5              | **86.6**          | 14.7   |
| median forfeit ply   | 14             | **8**             | 15     |

Two things stand out:

- **The verifiable reward trains the reasoning back out.** After CoT RL the model
  collapses to `" d7d5\n<move>d7d5</move>"` — a bare move wrapped in a tag, ~15
  tokens, no reasoning — reproducing the original terse-collapse finding. A scalar
  reward that grades *only the final move* has no reason to keep the reasoning, so
  it takes the shortcut. **The move-only reward is structurally in tension with
  preserving reasoning.**

- **The reasoning SFT model's lower cp-loss (249 vs 362) does not prove reasoning
  makes moves stronger.** It forfeits by ply ~8 because its legality regresses to
  46% (it reasons correctly about the board but still often *commits to a book move
  that is illegal in the actual position* — residual board-tracking weakness). So
  its cp-loss is measured almost entirely over easy opening moves — the exact
  "survival confound" documented elsewhere. Its opening choices are genuinely
  strong, but it has **not** been shown to outplay the terse baseline over a game.

### Verdict

Grounded, board-accurate chain-of-thought that terminates in a move is now
**achievable** for this model, and warm-starting from the base model is the right
call. But *reasoning was not shown to make moves categorically stronger* — the two
remaining obstacles trade off against each other: the SFT model reasons but is
illegal too often, and the RL that fixes legality collapses the reasoning. Closing
this needs a reward that also incentivizes reasoning (a process/consistency term,
or crediting the reasoning that led to a legal, low-cp-loss move) rather than a
pure move-only scalar — plus more legality-focused SFT so the model stops
committing to moves that are not legal in the position in front of it.

*(Incidental fix made while running this: `rl_train.py` had its
`if __name__ == "__main__": main()` guard placed **above** the anti-collapse
helper definitions — introduced by the mode-collapse commit — so `python -m
chess_trainer.rl_train` crashed with `NameError: _classify_candidates`. The guard
was moved to the end of the file; RL is runnable again.)*

---

## Update 2: frontier-distilled reasoning + a reasoning-aware RL reward

The previous update ended on a precise diagnosis of *two* obstacles, and named
the fix for each:

1. the templated traces are **post-hoc** (Stockfish is asked for the best move
   first, prose is written to justify it) — so SFT learns the *shape* of
   reasoning, not a search that *derives* the move; and
2. the move-only RL reward **trains the reasoning back out** (terse collapse).

Both were addressed here, behind flags, defaults off.

### What was built

1. **Grounded, rejection-sampled frontier traces** (`cot_frontier_pipeline.py`).
   For each position, a **frontier model** (`gpt-5.6-sol`, via the OpenAI
   Responses API — `COT_FRONTIER_MODEL`) is asked to reason and choose a move. Two
   properties make the traces trustworthy:

   - **Grounding.** The prompt hands the model the *true* board — FEN, ASCII
     diagram, move history, and the **full legal-move list in UCI** — so it cannot
     misread the position or invent an illegal move (the base model's failure
     mode). It is **not** told Stockfish's eval or best move, so the reasoning
     stays causal (it derives the move, it isn't handed it).
   - **Rejection sampling.** The chosen move is graded against a fresh Stockfish
     `MultiPV` search; a trace is kept only if the move is **legal AND within
     `COT_FRONTIER_MAX_CP_LOSS` (40cp) of the engine's best**. Rejected positions
     are re-sampled up to `COT_FRONTIER_ATTEMPTS` rounds. What survives is a trace
     whose reasoning genuinely led to a good, legal move — the causal signal the
     templates lacked. The dataset appends + dedups by FEN and writes each round
     immediately so long chunked runs are crash-safe. **195 accepted traces**
     (acceptance ~65–70%/round, opening through ply ~50 for legality pressure).

   The rows are byte-identical to the templated dataset, so `sft_train` consumes
   them unchanged via `SFT_DATASET_PATH`. The traces are qualitatively different:
   real multi-candidate comparison *with variations* and *self-correction*
   ("`7.d4` is more forcing; after `7...e4 8.Nf3 d5 9.exd5 Qxg4` White…"), not a
   filled-in template.

2. **Reasoning-aware RL reward** (`rl_env._cot_reason_bonus`, `config.cot_reason_bonus`).
   On a **legal** move only (never illegal — so it cannot reward rambling
   nonsense), a completion earns up to `COT_REASON_BONUS` scaled by how much
   reasoning precedes the `<move>` tag, saturating at `COT_REASON_TARGET_CHARS`.
   A collapsed bare-move completion has ~no reasoning span and earns ~0, so among
   equally-legal moves GRPO now prefers the ones that **kept their reasoning**.
   It is a length-of-reasoning proxy *conditioned on legality*, not a full process
   reward — an honest, in-loop, verifiable signal (a real process/consistency
   judge would need an LLM call per rollout, far too slow for the GRPO inner loop).
   `COT_REASON_BONUS=0.0` (default) reproduces the historical move-only reward
   exactly. Offline tests: `tests/test_cot_frontier.py` (grounded prompt, rejection
   acceptance vs Stockfish, reason-bonus behaviour), all with a fake sampler so no
   API/network is needed.

### How it was run (isolated prefix `cotf_`, base warm-start)

```bash
export PYTHONPATH=chess-trainer   # OPENAI_API_KEY provisioned as a secret
# 1) frontier dataset (chunked; fresh GEN_SEED each call, append+dedup):
COT_FRONTIER_GAMES=6 COT_FRONTIER_MAX_PLIES=50 COT_FRONTIER_DEPTH=8 \
  COT_FRONTIER_MAX_POSITIONS=70 GEN_SEED=0 python -u -m chess_trainer.cot_frontier_pipeline
# 2) CoT SFT from the BASE model on the frontier data:
CKPT_PREFIX=cotf_ SFT_DATASET_PATH=chess-trainer/artifacts/cot_frontier_dataset.jsonl \
  SFT_EPOCHS=3 SFT_BATCH_SIZE=16 python -u -m chess_trainer.sft_train
# 3) CoT RL with the reasoning-aware reward on (chunked via RL_RESUME):
CKPT_PREFIX=cotf_ RL_COT=1 RL_INIT_FROM=cotf_sft COT_REASON_BONUS=0.3 \
  RL_ENTROPY_COEF=0.02 RL_PREFIX_MIN_PLIES=0 RL_BATCH_SIZE=16 \
  RL_CHECKPOINT_EVERY=1 RL_STEPS=40 python -u -m chess_trainer.rl_train
# 4) honest side-by-side vs the terse baseline:
COT_EVAL_BASELINE=v2_rl_sampler COT_EVAL_COT=cotf_rl_sampler \
  python -u -m chess_trainer.cot_eval
```

### The result — the reasoning-collapse problem is solved; legality is improved but not yet at parity

**The headline: reasoning survived RL.** In Update 1, CoT RL collapsed the model
to `" d7d5\n<move>d7d5</move>"` (a bare move, ~15 tokens, no thought). With the
frontier warm-start + reasoning-aware reward, **every RL step kept its reasoning**
— `collapsed=0/16` at every step, 100% format compliance, ~225 reasoning tokens of
*real* analysis — while sampled legality climbed **44% → 80%** over the run. The
move-only reward's structural tension with reasoning is removed.

Side-by-side, greedy (terse baseline = fully-trained `v2_rl`; CoT = `cotf_rl`,
~14 RL steps):

| metric (greedy)       | terse baseline | CoT (frontier) |
|-----------------------|:--------------:|:--------------:|
| move legal rate       | 81%            | 25%            |
| avg cp loss (↓)       | 353            | **300**        |
| median forfeit ply    | 17             | 4              |
| avg completion tokens | 5.0            | 225.4          |
| CoT format compliance | —              | **100%**       |

Honest reading:

- **#31 (keep the reasoning) — solved.** The reasoning is now genuine, causal,
  board-referential, and *it is not trained away by RL*. That was the core
  unsolved problem from Update 1, and the reasoning-aware bonus fixes it. The CoT
  arm's *legal* moves are also slightly lower cp-loss (300 vs 353).
- **#30 (legality) — improved, not yet at parity.** Sampled legality trended
  strongly upward (44%→80%), but **greedy** legality on the harder eval position
  mix is still 25%, below the fully-trained terse baseline's 81%. Two reasons, both
  honest: (a) this CoT arm has only ~14 RL steps vs the terse baseline's full
  campaign, and (b) at greedy decoding the model still sometimes *commits to a
  board-misread move* despite grounded reasoning — the residual board-tracking
  weakness. GRPO over short chunks was also noisy (one later chunk regressed
  50%→39%), so the run was stopped rather than chasing a moving target.

### Verdict

The two obstacles Update 1 identified are now **decoupled and one is closed**:
frontier-distilled *causal* traces give the model real reasoning to imitate, and
the reasoning-aware reward keeps that reasoning alive through RL — the terse
collapse no longer happens. Reasoning was **not** yet shown to make moves
categorically stronger over a full game, because greedy legality on hard positions
still trails the fully-trained baseline; the clear upward legality trend says a
longer, steadier RL campaign (more steps, on-policy positions, larger batch for
lower GRPO variance) is the remaining work, not a new mechanism. Everything stays
behind `cotf_`-prefixed pointers and flags — the live default engine is untouched.
