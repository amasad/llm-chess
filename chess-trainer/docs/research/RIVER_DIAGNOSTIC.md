# River checkpoint legality diagnostic — confirmed eval (2026-07-18)

## Question
The prior diagnostic hypothesized that the 12.5% greedy legality on the River
speed-bench checkpoint (`spdrv_sft_sampler`, 100k-row SFT) was a sampling-bug
artifact: `max_move_tokens=8` exhausted inside the thinking trace, and
`stop=["\n"]` firing mid-thought. Both were fixed in
`river_io.make_sampling_params` (300-token budget, no stop sequences).
This eval ran the corrected params against the live River API to confirm.

## Result: hypothesis REFUTED for this checkpoint

`river_ckpt_eval` on 20 benchmark positions (results in
`artifacts/river_ckpt_eval.json`):

| arm | params | legal rate |
|---|---|---|
| `ckpt_broken` | greedy, 8 tok, stop=`["\n"]` | **5%** |
| `ckpt` | greedy, 300 tok, no stop | **5%** |
| `ckpt_sampled` | N=8 majority vote, T=0.8, 300 tok | **55%** |

The budget fix changed nothing on the greedy axis (expected 40%+; got the
same 5%). Raw-output inspection shows why:

- The SFT checkpoint emits **no `<think>` trace at all** — training on terse
  move targets overrode the base model's native thinking. The first line of
  every greedy completion is already a bare UCI move (e.g. `d1d4`), so the
  original `stop=["\n"]` was actually capturing it cleanly.
- After the first move the completion degenerates into garbage
  (newlines, `3`s, `roach`), which the parser correctly ignores — parser
  first-line legality and full-parse legality agree exactly (verified on 8
  positions: 1/8 both ways).
- The moves themselves are simply illegal: the model repeats `d1d4`-style
  moves across different positions, indicating the 100k-row run is far too
  under-trained for greedy play.

## Interpretation

1. **Greedy weakness is a training-scale problem, not a sampling bug.** This
   matches the established SFT-at-scale pattern: data scales the sampled
   axis first; greedy legality is brittle and needs much more data
   (1M+ rows moved Tinker/Fireworks checkpoints; 100k is nowhere near).
2. **Sampled 55% at 100k rows is a healthy signal** — the River SFT did
   learn chess; majority-vote over 8 samples finds a legal move in over half
   of positions.
3. **The sampling-params fix is still correct and worth keeping**: any
   checkpoint that *does* emit a thinking trace (base model, native-thinking
   lanes) genuinely needs the 300-token budget and no `\n` stop. It just
   wasn't the binding constraint for this terse-SFT checkpoint.

## Gate decision for the full 1M-row River run

The original gate ("does the budget fix raise legality?") is answered: no,
because the limit is data volume. The go/no-go should instead rest on:
- River SFT throughput (~16k ex/h, slowest of the three providers), and
- whether the goal is provider independence (Task: port RL loop to River)
  rather than raw strength.

A 1M-row River run should be expected to behave like the 1M Tinker run
(sampled strong, greedy still weak) — commit to it for provider parity,
not for a greedy-legality jump.

## Reproduce

```bash
CHESS_PROVIDER=river RIVER_EVAL_ARMS=ckpt_broken,ckpt,ckpt_sampled \
  RIVER_EVAL_POSITIONS=20 PYTHONPATH=chess-trainer \
  python -m chess_trainer.experiments.river_ckpt_eval
```

Note: run it as a workflow, not a background shell process (long-running
processes launched via nohup get silently reaped in this environment).
