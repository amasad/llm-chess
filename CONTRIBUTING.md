# Contributing

Keep the explanation next to the experiment. If you change an inference rule, add a position or a game that exercises it. If you change an evaluation, explain how its interpretation changes.

1. Run the offline examples in the [README](README.md) and the tests relevant to your change. For the web apps, generate the book with `node artifacts/learn/scripts/content-gen.mjs` and run `pnpm run typecheck`.
2. Keep training examples separate from held-out examples. State whether the model generated freely, ranked legal moves, or used a fallback. Record the baseline and uncertainty as well as the best result.
3. Do not submit credentials, private checkpoint pointers, logs, player records, downloaded datasets or trained weights. Keep generated runs in `chess-trainer/artifacts/`.
4. Mention any provider, license or compute requirements. Do not make a paid job start automatically on install, server startup or test collection.

Small corrections and well-documented negative results are welcome.
