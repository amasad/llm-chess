# FULLWEIGHT2M Verdict

**Decision: CLOSE**

Pre-registration sha256: `e3d93952db2231a8..`

## Corpus
- Total rows: 2,000,000
- Terse rows: 1,840,000
- Structured rows: 160,000
- Corpus sha256: `0c8dc9c5f48f4604..`
- Source interval: {'start': 62760000, 'end': 64600000}
- Terse holdout removed: {'game_id': 0, 'position': 0, 'exact_game': 0, 'opponent_line': 0}
- Structured holdout removed: {'game_id': 0, 'position': 0, 'exact_game': 0, 'opponent_line': 0}

## Training
- Checkpoint: `fullweight2m_sft-a0ba15c2`
- Sampler: `fireworks://accounts/example-account/models/sample-3e5739e8739f#accounts/example-account/deployments/sample-71e48344be74`
- Base model: Qwen/Qwen3-8B @ b968826d9c46dd6066d109eabc6255188de91218
- Full-param: yes, no LoRA
- Final eligible step: 8750 / 15,625
- Rows consumed: 1120000 / 2,000,000
- Stop reason: degradation_stop

## Evaluation Gates

### Gate 1: Conversion gate — PASS
- Status: scored
- Positions: 98
- Pack sha: 76962801290f28fee39647fd486b4fb5f166abad29b9794532d84ea996d7dd81
- Delta vs baseline: {'advantage_held_rate': 0.2551020408163265, 'mean_advantage_retention': 1.5143523357226294, 'severe_blunder_avoidance_rate': 0.40816326530612246, 'stockfish_best_top1_rate': 0.11224489795918367}

### Gate 2: Wide bench — FAIL
- Status: scored
- Games: 150
- Threshold: 0.11547005383792516
- Candidate sampled match score: 0.0733
- Shipped sampled match score: 0.5333
- Match-score gain: -0.45999999999999996
- Candidate sampled completion: 0.58
- Shipped sampled completion: 0.9333

### Gate 3: Elo — NOT RUN
- Status: N/A
- Delta vs shipped: None
- Required band: 50.0
- Beats band: False

## Operations
- Actual spend: $1245.7987 (hard cap: $2000.00)
- Throughput: 144000 rows/h
- Training interruptions: 3
- Evaluation workspace disconnects: 3

## Termination
- Instance: sample-5910e00fbd8e
- Terminated at: 2026-08-26T21:30:05Z
- Confirmed by: lambda_api_listing_absent
- Listing checked: 2026-08-26T21:30:05Z

## Decision
CLOSE: wide bench failed.

No serving default was changed. No follow-on campaign auto-launched.
