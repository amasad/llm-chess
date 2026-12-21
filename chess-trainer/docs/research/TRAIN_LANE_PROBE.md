# Does concurrent training scale on our provider?

**Task #465, step 1.** Parallel arm training is only worth building if two
training runs at once actually finish faster than the same two runs back to
back. Earlier throughput work found the provider *latency*-bound rather than
capacity-bound — deepening one run's in-flight pipeline 3 → 12 bought ~4.5× —
which predicts that independent runs should overlap well. This probe replaces
that prediction with a measurement, and the measurement sets
`train_lanes.DEFAULT_LANES`.

Everything above the results line was written **before** the probe ran. The
bar also lives in machine-checkable form as `train_lane_probe.BAR`, and the
probe copies it verbatim into `train_lane_probe.json`, so a report can never
quietly disagree with what was pre-registered.

## Pre-registered bar

**Metric** — *aggregate* throughput: total examples trained across all lanes,
divided by the wall-clock span from the first lane's first step to the last
lane's last step, in examples/hour. Per-lane throughput is reported too, but
the decision is made on the aggregate, because the aggregate is what a
campaign's wall-clock feels.

| Condition | Bar | Consequence |
|---|---|---|
| 2 lanes vs 1 lane | **≥ 1.50×** aggregate | default cap becomes 2 |
| 3 lanes vs 2 lanes | **≥ 1.25×** aggregate | default cap becomes 3 |
| neither | — | `TRAIN_LANES` stays **1**; the measured verdict is the deliverable |
| worst lane at 2 vs its solo rate | **≥ 40%** | below this, flag "lanes fighting" |

A perfect scale-up is 2.0×; 1.5× means concurrency wins clearly while leaving
room for the provider's jitter. The 3-lane bar is deliberately a *marginal*
one: extra concurrency that buys nothing only adds failure surface, so 3 lanes
must earn the slot rather than merely not being worse. The per-lane floor
guards a degenerate read where the aggregate looks fine but each arm crawls —
a campaign would then see distorted per-arm timing.

## Method

Each lane runs the same shape of work the real SFT trainer does, minus
everything that is not provider throughput: build a fixed batch of datums,
submit `forward_backward` + `optim_step`, and keep `SFT_PIPELINE_DEPTH`
batches in flight. Pipelining is not optional — an unpipelined probe measures
round-trip *latency* instead of throughput and has previously inverted the
ranking it was supposed to measure.

* Synthetic fixed-length token ids (192 prompt + 16 completion), so every lane
  does byte-identical work and a difference between phases is the provider.
* Client creation and the tokenizer fetch happen **before** the clock starts,
  and the parent warms the shared tokenizer cache once before any fan-out —
  otherwise N cold lanes race N identical downloads and the 1-lane phase looks
  artificially good.
* Lanes are separate processes (`--worker`), exactly as a campaign runs them.

```
PYTHONPATH=chess-trainer python -m chess_trainer.train_lane_probe
```

## Results

Qwen3-8B LoRA r32, 30 steps × 32 examples × 208 tokens per lane, pipeline
depth 3. Machine-readable copy in `train_lane_probe.json`.

| Lanes | Aggregate ex/h | Per-lane ex/h | Span |
|---|---|---|---|
| 1 | 75,575 | 75,575 | 45.7 s |
| 1 *(repeat)* | 88,314 | 88,314 | 39.1 s |
| **2** | **204,506** | 110,330 / 102,253 | 33.8 s |
| 2 *(repeat)* | 154,884 | 93,698 / 77,442 | 44.6 s |
| 3 | 100,661 | 98,735 / **33,603** / 104,160 | 103.0 s |

Repeats were run *after* the phases they repeat, so they also serve as an
ordering control: single-lane throughput is 76–88k either way, and the 2-lane
advantage survives in both directions.

## Verdict

**`TRAIN_LANES = 2`.**

* **Two lanes clear the bar by a wide margin** — 2.71× on the scored pair,
  2.19× comparing the means of both repeats, against a 1.5× bar. Neither lane
  is starved: each lane's own rate at two lanes (77–110k) is at or *above* the
  solo rate, nowhere near the 40% floor.
* The gain is superlinear, which is the signature of a **latency-bound**
  service rather than a capacity-bound one: a single client spends most of its
  wall-clock waiting on round trips, and a second client fills that idle time.
  This is the same effect the in-run pipeline-depth work found, arriving now
  from a second direction.
* **Three lanes are worse than two, not merely flat** — 0.49× of the 2-lane
  aggregate, and one of the three lanes collapsed to 33,603 ex/h, a third of
  its solo rate. Past the second lane the provider stops absorbing the
  concurrency and starts rationing it, and an arm that crawls is worse than an
  arm that waits: it distorts the per-arm timing a campaign reports. So the
  3-lane bar is unmet and the cap is 2.

`TRAIN_LANES` overrides the default per campaign; `TRAIN_LANES=1` is the
serial fallback and stays a supported path (there is no separate serial code
path to rot). Re-run the probe if the provider or base model changes — the
number is a property of them, not of the campaign.
