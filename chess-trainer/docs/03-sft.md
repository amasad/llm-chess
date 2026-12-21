# Chapter 3 — Supervised fine-tuning: learning by imitation

> Code: [`chess_trainer/tinker_io.py`](../chess_trainer/tinker_io.py),
> [`chess_trainer/sft_train.py`](../chess_trainer/sft_train.py)

This is where a fresh model first learns to *behave*: given a position, output a
legal, sensible move in our exact format, by copying the examples from Chapter 2.

## First, what "fine-tuning" even means

A base language model already does one thing obsessively well: **predict the next
token** — the next word or word-piece. Fine-tuning doesn't replace that machinery;
it just keeps showing the model examples until the token it predicts *after* one of
our chess prompts becomes the move we want. "Supervised" simply means we hand it the
right answer for every example. That's the whole idea; the rest is plumbing.

## Tinker in four calls

Tinker's whole philosophy is that training reduces to a tiny set of primitives:

```
forward_backward  → compute the loss and its gradients for a batch
optim_step        → apply those gradients (Adam)
sample            → generate text from the current weights
save_state        → checkpoint
```

Everything else is ordinary Python. `tinker_io.py` is the *only* module that talks
to Tinker, and it stays thin on purpose: if you understand it, you understand how
this project uses Tinker.

## The two ideas worth slowing down for

**1. The causal shift.** The model always predicts the *next* token, so when we
train on a sequence we line up each input token with the token that should come
after it. A worked micro-example — prompt `ABC`, the answer we want is `XY`, so the
full sequence is `A B C X Y`:

```
input :  A   B   C   X
target:  B   C   X   Y
weight:  0   0   1   1
```

Read each column as "given the input, predict the target." That one-cell offset is
the *causal shift*; getting it wrong (off by one) silently turns training into
noise.

**2. Loss masking.** Look at the `weight` row above. We only want to grade the
model on producing *the move*, not on parroting back the prompt we already handed
it. So we switch the weight **on (`1`)** for the answer tokens (`X`, then `Y`) and
leave it **off (`0`)** everywhere else. In code, for a prompt of `p` tokens and a
completion of `c` tokens, that's just:

```
weights = [0]*(p-1) + [1]*c
```

The first `1` lands on "predict the first move token, given the end of the prompt"
— exactly the decision we care about.
[`build_sft_datum`](../chess_trainer/tinker_io.py#build_sft_datum) builds this and
`assert`s that the arrays line up, because a mismatch is the most common cause of a
mysteriously terrible fine-tune.

> The self-test at the bottom of `tinker_io.py` verifies the shift and mask with a
> toy character tokenizer — no Tinker connection required. Run
> `python -m chess_trainer.tinker_io` to see `weights = [0, 0, 1, 1]` for
> prompt `ABC` / completion `XY`.

## The loop

`sft_train.py` is deliberately unremarkable: shuffle, batch, build one datum per
example, `forward_backward` + `optim_step`, log the loss, repeat. When it finishes
it saves the adapter (the small bundle of trained weights) and records where it
lives (in `checkpoints.py`) so the RL trainer and evaluator can load exactly those
weights.

Once the data is right, training really is just a loop.

## What imitation can and can't give you

Because SFT copies Stockfish's diverse, purposeful moves, its *mistakes* are
scattered — a plausible-but-mediocre move here and there, occasionally an illegal
one — never an obsessive fixation on a single idea. That matters later: when the RL
stage instead collapses onto one repetitive move (see
[Chapter 7](07-what-went-wrong.md)), the very *shape* of the failure tells you it
came from RL, not imitation. SFT sets the model's baseline tendencies; RL is what
can amplify — or distort — them.

Next: [Chapter 6 — Reinforcement learning](06-rl.md).
