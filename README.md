# Teaching a language model to play chess

What does a language model learn when the next token is a chess move? This project follows that question from a first supervised training run through complete games, failed reinforcement-learning experiments, and direct edits to the weights.

**Start here:** [Read the walkthrough](chess-trainer/docs/00-overview.md) · [Browse the experiments](chess-trainer/docs/research/) · [Explore the Python trainer](chess-trainer/README.md)

## Three results worth reproducing

| Question | What happened | Evidence |
| --- | --- | --- |
| Can we get the model to finish games without more training? | Scoring legal moves changed how often the engine finished. That does not mean the underlying model stopped generating illegal moves. | [The greedy gap](chess-trainer/docs/research/GREEDY_GAP_VERDICT.md) |
| Does an edit transfer between endgames? | On the Inkling reconstruction, a direction learned on queen endings took rook checkmates from **2 to 138 in 256 games** with five-ply search. This was a specific endgame test, not a general rating. | [Two output rows](chess-trainer/docs/research/INKLING_END_VERDICT.md) · [Illustrated report](chess-trainer/docs/research/Inkling-Endgames.html) |
| Does a better puzzle score mean stronger play? | A Qwen edit solved one additional non-mating puzzle out of 768. In 128 games split between the edit and a scrambled control, their scores against the original were 50.8% and 49.2%. No clear strength gain. | [Tactical transfer](chess-trainer/docs/research/QWEN_TRANSFER_VERDICT.md) · [Game statistics](chess-trainer/docs/research/transfer_games.json) |

For more negative results, see [wing-pawn collapse](chess-trainer/docs/08-mode-collapse.md), [the anti-blunder curriculum](chess-trainer/docs/research/BLUNDER_CURRICULUM_VERDICT.md), [scaling the training set](chess-trainer/docs/research/SCALE5X_VERDICT.md) and [two-ply search](chess-trainer/docs/research/SEARCH_TWO_PLY_VERDICT.md).

## Run an offline experiment

Run these commands from the **repository root**. Use Python 3.12, [uv](https://docs.astral.sh/uv/) and [Stockfish 17](https://stockfishchess.org/) on your `PATH`. The locked environment includes optional research dependencies. Installation requires network access the first time; the following tests do not require a hosted model or a paid account.

```sh
uv sync --frozen
export PYTHONPATH=chess-trainer
uv run --frozen python -m pytest -q \
  chess-trainer/tests/test_reward.py \
  chess-trainer/tests/test_scoring.py \
  chess-trainer/tests/test_transfer.py
```

Read [the reward function](chess-trainer/chess_trainer/rl_env.py) alongside its tests. Try replacing the move in a mate-in-one position. What should an illegal move score? What if a legal move throws away the win?

## Explore the web apps

Use Node.js 24 and pnpm 10.26.1. The interactive book is generated from the Markdown chapters and annotated Python modules. It works without model access.

```sh
pnpm install --frozen-lockfile
PORT=20579 BASE_PATH=/learn/ pnpm --filter @workspace/learn dev
```

Open `http://localhost:20579/learn/`. For a production build, replace `dev` with `build`.

The chess client needs the Python engine on port 8000. Run these in separate terminals **after** configuring your own model access:

```sh
PYTHONPATH=chess-trainer CHESS_ENGINE_PORT=8000 python -m chess_trainer.webapp.server
PORT=20069 BASE_PATH=/ pnpm --filter @workspace/chess dev
```

Use the Python environment installed above (`uv run --frozen python` in place of `python` if not activated). The optional TypeScript service in `artifacts/api-server` is separate from the chess engine.

## Training and model access

There are **no hosted weights or active accounts** in this repository. See [the example environment](.env.example), [training instructions](chess-trainer/README.md) and [registry format](chess-trainer/checkpoints.example.json). Supply only the settings needed by your chosen provider. Use environment variables or a secret manager, never client-side configuration for keys.

The trainer saves checkpoints locally under `chess-trainer/artifacts/`. Training, hosted inference, model comparisons and GPU rental commands **can spend real money**. None is part of the offline test or book commands above. Review a campaign's dataset, model selection, cost limits and storage requirements before running it. Never use a historical example as approval for a paid run.

## Repository map

| Directory | What to look for |
| --- | --- |
| [chess-trainer/chess_trainer](chess-trainer/chess_trainer/) | Prompts, training, inference, rewards, evaluation and the engine server |
| [chess-trainer/tests](chess-trainer/tests/) | Offline invariants and experiment-specific tests |
| [chess-trainer/docs](chess-trainer/docs/) | Teaching chapters, experiment write-ups and selected results |
| [chess-trainer/gpu_box](chess-trainer/gpu_box/) | Workers used for offline GPU experiments |
| [artifacts/learn](artifacts/learn/) | Interactive walkthrough |
| [artifacts/chess](artifacts/chess/) | Playable chess client |

This is a research release, not a copy of a running deployment. Some older chapters describe earlier versions. See [what is and isn't reproducible](RELEASE.md) and [how to contribute](CONTRIBUTING.md).

## License

The project's original code and documentation are licensed under the [MIT License](LICENSE). See [third-party notices](NOTICE.md) for materials covered by other terms.
