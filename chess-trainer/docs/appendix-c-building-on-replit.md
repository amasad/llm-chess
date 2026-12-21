# Appendix C — How this was built: experiments as parallel tasks

This appendix is about *process* rather than chess. The project you've been
reading is not one program — it's several things that grew up together:

- the **trainer** (the `chess_trainer` package these chapters annotate),
- a **playable engine app** where you can sit across the board from the model,
- a small **API server**, and
- this **walkthrough** you're reading now.

Building a research idea, a product, and its documentation *at the same time* is
usually where projects fall apart — the code drifts from the docs, and experiments
stall the app. What kept those from fighting each other here was the way the work
was organised on Replit: as a queue of **tasks**, several of which could run as
isolated experiments in parallel while the app and this tutorial kept moving.

## Experiments as tasks

Most of the interesting chapters in this book started life as a task. "The engine
shuffles wing pawns — why?" became the mode-collapse investigation
([Chapter 8](08-mode-collapse.md)). "Would reasoning make it stronger?"
became the chain-of-thought thread ([Appendix A](appendix-a-chain-of-thought.md)).
"Does teaching more than one good move per position help?" became the
[diversity-prior experiment](09-diversity-at-scale.md).

The rhythm was the same every time:

1. **Brainstorm** an idea and write it down as a task, small enough to measure.
2. **Run it in isolation** — each experiment got its own working environment and
   its own checkpoint prefix, so a half-finished RL run could never corrupt the
   engine people were actually playing. When the work was done it merged back into
   the main project in one reviewed step.
3. **Write down the result honestly**, win or lose, and merge the write-up as a new
   chapter. Chapters 7, 8, 9, and Appendix A are literally the merged reports of
   experiment tasks — including the ones that didn't pan out.

Because experiments were isolated, several could be in flight without stepping on
each other, and none of them blocked the parts of the project that needed to stay
stable.

## The app and the tutorial, side by side

The same setup made it painless to keep three *products* alive at once. On Replit
each one is its own **artifact** — the engine app, the API server, and this
walkthrough each have their own preview and their own run command — so working on
the reading experience never meant taking the playable engine offline, and vice
versa. You can switch between them from the preview dropdown.

This walkthrough has one more trick worth calling out, because it's the reason the
docs and the code never drift apart: the site is **generated from the source**. The
chapters are the Markdown files in `chess-trainer/docs/`, and the annotated-code
pages are rendered straight out of the Python modules' own comments (the technique
from [Appendix D](appendix-d-website.md)). Change a module's reasoning and save,
and the page updates — there is no second copy of the explanation to forget to
update.

## Why it mattered here

Research is a numbers game: you have to be able to try a lot of ideas cheaply,
because most of them won't work (Appendix A is four rounds of attempts for one
still-open question). A workflow where an idea becomes an isolated, mergeable task
— while the app stays playable and the docs regenerate themselves — is what made it
practical to run those experiments *and* ship a product *and* keep an honest written
record of the whole journey, all at the same time.

That's the tour. Back to [Chapter 0 — Overview](00-overview.md), or go
play the engine (not bundled) and see how far the experiments got.
