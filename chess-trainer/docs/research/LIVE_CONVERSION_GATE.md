# Live conversion gate

The generic wide bench measures average move quality and full-game strength.
This gate is deliberately separate: it measures whether a checkpoint can hold
advantages in the exact real positions where the live engine failed.

## Frozen pack

`live_conversion_pack.json` freezes the latest 199-game audit window at
Stockfish depth 12. It keeps positions where:

- the engine was between +100cp and +900cp;
- its played move lost at least 300cp;
- the game recorded the exact serving checkpoint and policy.

Only the worst qualifying failure from each game is eligible. The builder then
deduplicates the board position, exact game replay, and deterministic opponent
reply line. Each row preserves the full history before the decision, the full
finished game, played and Stockfish-best moves, checkpoint/policy attribution,
outcome, and a frozen Stockfish label for every legal move.

The pack's position, game, and opponent-line fingerprints are evaluation
holdouts. The conversion-corpus builder and loader remove matching rows, so a
future training run cannot consume the examples it will be judged on.

## Score a checkpoint

```bash
PYTHONPATH=chess-trainer python -m chess_trainer.conversion_gate score \
  --checkpoint default
```

`--checkpoint` accepts the same registry-first grammar as other evaluation
commands: `default`, a registry checkpoint id, `pointer:<name>`, or an explicit
sampler URI. The command never trains, promotes, or modifies a checkpoint.

It scores every legal move's terse completion with the production always-score
primitive, applies the shipped finishing guards and opening policy, and reports:

- advantage held rate and retained centipawn fraction;
- avoidance of a new 300cp severe blunder;
- where Stockfish's best move ranks in the model's full legal set.

The tracked `live_conversion_baseline.json` binds these metrics to the pinned
shipped checkpoint, complete effective policy configuration, and pack content
hash. Candidate reports fail closed when the baseline is absent, stale, or was
measured under different policy knobs. Opening-policy randomness uses one
content-hash-derived common random draw per frozen position, making comparisons
reproducible. These results must be read next to, never folded into, the generic
wide bench.

## Refreshing the pack

Refreshing creates a new evaluation instrument and should be deliberate:

```bash
PYTHONPATH=chess-trainer python -m chess_trainer.conversion_gate build \
  --max-games 199 --workers 8
PYTHONPATH=chess-trainer python -m chess_trainer.conversion_gate score \
  --checkpoint default \
  --out chess-trainer/docs/research/live_conversion_baseline.json \
  --baseline chess-trainer/docs/research/live_conversion_baseline.json \
  --refresh-baseline
```

The first command requires the append-only Lichess game log and matching audit
cache. The resulting JSON carries a content hash; manual edits fail validation.
The build also fails if even one game in the selected attributed window lacks
its exact-depth cache, preventing a moving live window from being frozen only
partially.