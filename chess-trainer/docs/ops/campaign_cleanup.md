# Cleaning up after a campaign

Every fixed-budget A/B builds its own corpora under `chess-trainer/artifacts/`:
a terse pool, a CoT slice, one full per-arm training corpus per arm, tokenizer
caches beside each, sometimes shards and a scratch chunk dir. A three-arm 160k
campaign is a couple of hundred MB. They used to sit there forever, on the same
disk the live training caches need.

## The rule

> **A campaign may delete its reproducible intermediates once its verdict is
> persisted.**

Both halves matter.

**"Verdict is persisted"** means `docs/research/<ns>_results.json` or
`docs/research/<NS>_VERDICT.md` exists (a few campaigns write theirs into
`artifacts/` instead — that counts too). Until then the campaign owns its files:
a re-run, an extension, or a re-bench all still need them. This is also how
campaigns are *discovered*, so nothing has to be registered anywhere — a new
campaign enters the sweep the moment it writes its verdict, and never before.

**"Reproducible intermediates"** means the derived data, never the evidence.
The evidence is the results JSON, the verdict markdown, the run-status docs
under `artifacts/runs/`, and the checkpoints in the registry — all small, all
git-tracked. The corpora are rebuildable from the same registered slices and
seeds, and the ones a campaign mirrored are re-pulled from object storage
without a rebuild at all. **Object storage is never touched** — the mirrored
copy is what makes deleting the local one safe.

## Doing it

```bash
# what would be reclaimed, grouped by campaign (dry run — the default)
PYTHONPATH=chess-trainer python -m chess_trainer.artifact_gc

# actually delete
PYTHONPATH=chess-trainer python -m chess_trainer.artifact_gc --apply
```

Each line says whether object storage holds a copy (`mirrored` = re-pull, no
rebuild), and every file a guard spared is listed with the reason.

A campaign cleans up after itself in one line, right after it persists its
verdict:

```python
from chess_trainer import artifact_gc
artifact_gc.release_campaign(NS, protect=[SHARED_POOL_A_SIBLING_STILL_READS])
```

`release_campaign` waives only the age guard (the campaign knows it is done
with its own corpora); every other guard still applies.

## What it will not delete

The matcher is a **safelist**, so only these shapes are ever candidates, and
only for a campaign that has a persisted verdict:

| shape | what it is |
| --- | --- |
| `<ns>_*.jsonl` | corpora, pools, sources, slices |
| `<ns>_*.jsonl.shard<N>`, `<ns>_*.shard<N>` | corpus shards |
| `<ns>_*.meta.json` | the row-count sidecar of one of those |
| `<ns>_*.tokcache*.pkl`, `<ns>_*.tokenize.lock` | tokenizer cache beside a corpus |
| `cache/<ns>_*/` | per-campaign scratch chunk dirs |

Everything else is out of reach by construction: `<ns>_results.json`,
`<ns>_campaign.json`, `<ns>_corpus_report.json`, `<ns>_shards.json`,
`<ns>_<arm>_sft_status.json`, any `.md`, and the whole of `artifacts/runs/`,
`artifacts/syzygy/`, `artifacts/provider_parity*/` and
`artifacts/fireworks_exports/` are never walked or matched.

Four guards then spare a file that *does* match:

1. **A `datasets.json` pointer names it.** If the filename stem is a dataset
   registry key, that file is the local cache another run adopts by name, so it
   stays. Per-arm corpora are keyed `<stem>_s<rows>` rather than `<stem>`, so
   they are not caught by this — they are collected, and re-pulled by key if a
   re-run wants them back.
2. **The campaign is still live** — an armed launcher (`artifacts/.arm-<ns>`), a
   campaign doc still saying `in_progress`, or a run-status doc that is neither
   `done` nor `failed`. A re-run of an already-verdicted campaign is exactly the
   case where its corpora are live again.
3. **It was touched recently** — `--min-age-hours` (default 24) never races a
   build that just started.
4. **The caller protected it** — `protect=[...]`.

## If your files are not named after your verdict

Most campaigns name both after the same thing (`commrep_results.json` ↔
`commrep_*_dataset.jsonl`) and need no configuration. A few don't:
`phase_router` writes `phasespec_*`, `blunder_curriculum` writes
`blunder_sft_*`, `perception` reports its lanes as `percctl_*`/`percprc_*`.

Those need one line in `ALIASES` in `chess_trainer/artifact_gc.py`, or their
intermediates are invisible to the sweep **and their live run docs will not
protect them**. `--prefix` / `prefixes=[...]` does the same thing for a one-off.
A test asserts every alias points at a campaign that really has a verdict, so
dead entries do not accumulate.
