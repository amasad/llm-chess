# RL for LLMs — a working primer (using our own chess project as the example)

Everything here is explained with the thing you already know: our engine. No prior RL
background assumed. Read time ~15 minutes.

---

## 1. The two ways we teach the model

**SFT (supervised fine-tuning)** is "copy the teacher." We show the model millions of
(board → good move) pairs and train it to imitate them. It learns *what good play looks
like*, but only on positions someone wrote down.

**RL (reinforcement learning)** is "learn from consequences." The model plays moves
itself, each move gets a **reward** (a score), and training nudges the model to make
high-reward moves more likely and low-reward moves less likely. No answer key needed —
just a scorer. Ours is Stockfish: the reward is basically "how many centipawns worse
than the best move was that?"

Why both? SFT can only imitate its dataset; RL lets the model improve on *its own*
games — including the weird positions it gets itself into that no dataset covers.

## 2. Policy = the model's move distribution

A **policy** is just the model viewed as a probability distribution: for a given board,
it doesn't output one move, it outputs probabilities over all possible next tokens —
effectively "e4: 40%, d4: 35%, Nf3: 20%, junk: 5%."

Two ways to use that distribution:
- **Greedy**: always pick the highest-probability move. Deterministic.
- **Sampled**: roll the dice according to the probabilities. This is what our shipped
  app does — it samples 8 moves and plays the majority legal one (**best-of-N voting**).

This distinction is why our benches report *both* greedy and sampled completion. A model
can have a decent greedy line but a garbage distribution around it (voting breaks), or a
robust distribution but a mediocre single best guess.

## 3. How the RL update works (GRPO in one paragraph)

The classic algorithm family is **policy gradient**: sample actions, score them, then
push probability toward the good ones proportionally to *how much better than average*
they were (that "better than average" number is called the **advantage**).

**GRPO** (what we and most LLM labs use) makes "average" concrete: for one position,
sample a *group* of, say, 8 moves from the current model, score them all, and use the
group's own mean as the baseline. Moves above the group mean get pushed up, below get
pushed down. Elegant side effect: if all 8 samples get the same score, there's no
signal — nothing to learn from that position (remember this; it comes back in §6).

## 4. Entropy — how "spread out" the distribution is

**Entropy** measures the spread of a probability distribution. High entropy = many moves
get meaningful probability. Zero entropy = one move gets 100%.

RL has a built-in ratchet toward low entropy: pushing up whatever scored well, over and
over, concentrates the distribution. Some concentration is good (confidence). Too much
is **mode collapse**: the model funnels everything into one habit. We've seen it
literally — the wing-pawn shuffling phase was the model collapsing onto "push the
a/h-pawn, it's always legal and never immediately punished."

An **entropy bonus** (our `rl_entropy_coef`) adds a small reward for staying spread out.
It helped with wing-pawn collapse, but it's a blunt instrument — it can't tell "keep the
three genuinely good moves alive" apart from "keep some junk alive."

## 5. KL divergence — the distance between two policies

**KL divergence** is the standard way to measure how different two probability
distributions are. KL(P‖Q) ≈ "how surprised would someone expecting Q be by samples
from P." Zero means identical; bigger means more different.

The crucial, non-obvious property: **KL is asymmetric.** KL(P‖Q) ≠ KL(Q‖P), and the two
directions penalize *different sins*. Say our SFT warm-start policy plays a position
with three good moves at roughly 33% each, and we're regularizing the RL policy to stay
close to it:

- **Reverse KL** — KL(new‖old), the common choice — only checks that the new policy
  doesn't put probability where the *old one had none*. It is perfectly happy if the new
  policy plays one of the three moves at 100% and abandons the other two. It seeks a
  single mode of the old distribution: **mode-seeking**. That's exactly the collapse we
  were trying to prevent — which is why "just add a KL penalty to the start point" (the
  original task #66 idea) is documented to fail.
- **Forward KL** — KL(old‖new) — checks the opposite: everywhere the *old* policy put
  mass, the new one must too. Dropping any of the three moves to ~0% costs a lot. It
  forces the new policy to keep *covering* the old one's options: **mass-covering**.
  This is the direction that actually preserves the vote.

- **JS (Jensen–Shannon) divergence** is the symmetric compromise: roughly the average of
  both directions against their midpoint. Gentler and more numerically stable than
  forward KL, with similar mass-covering behavior in practice.

One more practical trick from the literature: you don't need fancy math to *apply*
forward KL. Sample a bunch of outputs from the frozen old policy once, and during RL,
keep training the model to predict those samples (ordinary SFT loss, mixed in). Keeping
likelihood high on the old policy's samples ≈ minimizing forward KL. That "rehearsal"
term is the heart of the new task #66.

## 6. Why RL runs decay if you keep going

Our vote campaigns showed sampled completion at 70% → 60% → 55% as steps accrued. The
literature calls this **overtraining / diversity collapse**, and the mechanism is the
GRPO detail from §3: as the model masters a position, all 8 samples start succeeding
equally, signal vanishes there, and the *only* remaining gradient comes from sharpening
easy stuff further. Every extra step past the plateau spends diversity to buy nothing.

Two fixes we're adopting: **gate out already-solved positions** (keep gradient on the
frontier), and **treat the bench plateau as the stop signal**, not an obstacle.

## 7. Glossary in ten seconds

| Term | Means |
|---|---|
| policy | the model as a probability distribution over moves |
| reward | the score a move gets (ours: Stockfish centipawn loss) |
| advantage | how much better than the group average a sample scored |
| GRPO | policy gradient using each group's own mean as the baseline |
| entropy | spread of the distribution; zero = one move only |
| mode collapse | distribution funnels into one habit (wing pawns) |
| KL divergence | asymmetric distance between two distributions |
| mode-seeking / reverse KL | fine with keeping just one of the old policy's options |
| mass-covering / forward KL | must keep *all* of the old policy's options alive |
| pass@k / sampled metrics | quality of the distribution, not just the top guess |
| rehearsal | mixing SFT loss on the old policy's samples into RL ≈ forward KL |

## 8. If you want more (short, no books)

- **Andrej Karpathy — "Deep RL: Pong from Pixels"** (blog post). The classic policy-
  gradient intuition builder; ~30 min, everything in §3 clicks after it.
- **Hugging Face — "Illustrating RLHF"** (blog post). How RL is bolted onto LLMs
  specifically; where the KL-to-reference term traditionally comes from.
- **Andrej Karpathy — "Deep Dive into LLMs like ChatGPT"** (YouTube, 2025). The last
  section covers SFT → RL post-training end to end; watchable at 1.5×.

And the paper that reshaped task #66, if you're curious: *"The Choice of Divergence"*
(arXiv:2509.07430) — the reverse-vs-forward KL story of §5 with experiments.
