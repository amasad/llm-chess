# Archived training-source window audit (Task 590)

**Verdict:** the successful Qwen incumbent is
`commscale5_sft-3e25da17`, not the later failed fullweight2m lane. Its manifests
identify the actual continuation windows and source recipes, but its row bodies
are not local and the transformed general schema discarded depth/margin/game
provenance. The retained archive does support a small, exact audit of one
synthetic Syzygy endgame slice and a limited exposure audit of two compact
rehearsal supplies. The available evidence does not establish a broad
teacher-label defect and does not justify manufacturing a training pilot.

Machine-readable **single-run observation receipt** (not deterministic
Stockfish output):
[`qwen590_source_window_results.json`](qwen590_source_window_results.json).
Receipt verifier and optional new-measurement script:
[`../../scripts/qwen590_source_window_audit.py`](../../scripts/qwen590_source_window_audit.py).
The constants at the top of that script are the preregistration and were fixed
before adjudication.

## Availability and provenance inventory first

| Intended source | What is retained | Availability in this workspace | What can be identified |
|---|---|---|---|
| **Incumbent commscale5 general source** | Registry key `public_eval_d20_47906b2b`; source URL; 67,817,569 cached rows; source/ledger interval `[36,920,000, 38,920,000)` | Registry/manifest only; the multi-GB object is not local | The fixed-budget CoT swap replaced the last 160,000 rows, so the trained terse dose was 1,840,000 rows from `[36,920,000, 38,760,000)`, while `[38,760,000, 38,920,000)` was consumed/reserved but not trained as terse. Input is Lichess evaluations and the builder requires a deepest analysis of at least depth 20. The transformed cache retains only prompt, completion, FEN, and best move; exact depth, nodes, alternate PVs/scores, and source-game ID are absent. |
| **Incumbent commscale5 CoT source** | `commentary_cot_cp15_v5`, 162,687-row exhausted registry object; commscale5 selected 160,000 (8%) | Registry/manifest only; object not local | Metadata: human-commentary reason-then-move, Stockfish depth 12, max accepted cp loss 15, seed 0; v5 extends 125,879 base rows with 36,808 kept rows from a Lichess studies/broadcast crawl. It reports 108,340 unique FENs in the harvest and substantial overlap/duplication, but no row-level game IDs/margins survive in the registry. |
| **Incumbent commscale5 dedicated endgame source** | None in this continuation | Not applicable | `prodmix_run.py` explicitly pins legacy campaign name `commscale5` to `PRODMIX_EG_FRACTION=0`. Therefore its new 2M-row dose had zero dedicated Syzygy rows. Endgame knowledge may be inherited through parent weights, but a cumulative parent-corpus attribution cannot be reconstructed from the commscale5 report alone. |
| Immediate parent lineage | `commscale5` continued `commscale_sft-bf6c5d9c`; that checkpoint continued `mix_sft-35d76d5f` | Reports/registry available | `commscale` used source interval `[35,760,000,36,760,000)`, with 920,000 trained terse rows after an 80,000-row swap from `commentary_cot_cp15_all`; it also had zero dedicated endgame rows. `mix_sft` continued `scale30m_sft` using 460,000 terse rows from offset 23,700,000 plus 40,000 fresh explore-game CoT rows. This identifies immediate ancestry, not all cumulative examples encoded by the weights. |
| Failed fullweight2m comparison (not incumbent) | Terse interval `[62,760,000,64,600,000)` plus reused 160,000-row structured slice | Registry/manifest only | Included only to prevent lineage confusion. Its failed outcome is outside this incumbent source audit and is not used as evidence about commscale5 quality. |
| Endgame cache | `endgame_seed1022_wb0.750`, 816,000 rows, synthetic random positions, Syzygy labels | Local | FEN and target are retained. The local file SHA-256 is `9ec95c17c9e6235d263177964f6a508f59c6d93c3e39b81c1c15e20bf01db1f6`; registry says seed 1022 and win bias 0.75. No game history/source game exists by construction. |
| Compact rehearsal supplies | Two tracked 1,000-row files with FEN, target, prompt history, and retained reward | Local | These are model-harvested rehearsal supply, **not** the exact commscale5 training interval. Their metadata names the sampler lineage, temperature 0.5, seed 0, and a `max_cp_loss=40` acceptance setting. It does not retain teacher depth or per-move scores. |

The commscale5 verdict is a PASS and documents promotion after a +58 Elo
shipped-policy comparison. That is why it is the primary lineage here. The
registry points to its archived objects, but existing repository read plumbing
downloads an object in full; it exposes no bounded byte/range read. No tracked
compact excerpt is identified as rows from either exact commscale5 window.
Downloading a 67.8M-row object would violate this diagnostic's bounded-read constraint.
Therefore “not local” is not being treated as “never archived.” Conversely,
exact teacher depth, margins, alternate PVs, and source-game IDs are genuinely
absent from the transformed general-cache schema and would remain absent after
downloading that object. The upstream Lichess URL is known, but was not
re-streamed.

The two tracked rehearsal files are compact and hashable, but their metadata
identifies later sampler-harvest supply (`scale10m_sft_sampler` and
`vote11_rl_sampler`). They are not excerpts of the commscale5 cache or
`commentary_cot_cp15_v5`, so they are used only as explicit proxies.

## Preregistered sample

Before engine analysis, the diagnostic fixed:

* the first 20,000 nonblank endgame rows as the candidate window;
* the 48 rows with smallest
  `SHA256("qwen590-v1|" + one_based_line + "|" + fen)`;
* one process/worker, Stockfish `Threads=1`, `Hash=64`, all-legal-move MultiPV,
  1.5 seconds per root, and a 110-second total wall cap;
* `ucinewgame` plus `isready` before every root, preventing hash/history reuse;
* a 24-row hash sample from each compact rehearsal file.

Before adjudication, the local source was bound by its full-file SHA-256
`9ec95c17…01db1f6`. The explicit first-20,000-row byte SHA-256
`403bb254…254b84` was computed and revalidated **after the original diagnostic**
during review; it must not be read as part of the original preregistration. The
new-measurement path now fails closed if either differs and computes both in one
streaming pass. The checked-in JSON records this chronology in separate fields.
To verify the original receipt's observation hash, row invariants and aggregates
**without any new engine analysis**, from the workspace root:

```bash
env PYTHONPATH=chess-trainer \
  .pythonlibs/bin/python chess-trainer/scripts/qwen590_source_window_audit.py
```

Only the **sample selection and aggregation of retained observations** are
deterministically reproducible. The 1.5-second Stockfish searches are not:
CPU scheduling changes the achieved depth, scores and ranks even with the same
binary and fresh contexts. The command above verifies the receipt; it does not
claim to recreate those measurements. A new engine run requires explicit
`--adjudicate --output <new-file>` and cannot overwrite the original receipt.
No new run is needed to validate this audit.

The sample is **not** uniform over all 816,000 endgame rows.
Generator ordering and the single seed can affect the observed mix. The compact
selected records and their source line numbers are embedded in the result, so
future review does not depend on resampling.

## Findings

### Exact endgame target quality and alternatives

All 48 targets were legal and all 48 preserved the best available Syzygy WDL
outcome. This is the relevant exact quality check for the retained endgame
teacher. Forty-five of 48 positions had more than one WDL-equivalent move; only
three had a unique outcome-optimal move. Thus a high rate of disagreement with
the archived target—even by another deep or majority teacher—would not by
itself imply label error.

The sample has 21 wins, 4 draws, and 23 losses for the side to move, 22
White-to-move and 26 Black-to-move positions, and only 3–5 pieces (7/24/17
positions respectively). This local file is therefore a specialized endgame
source, not evidence about opening/middlegame quality. Its sampled WDL mix also
does not reproduce the nominal 75% win bias. That is a window/selection warning,
not proof that the full cache missed its generator target.

The probes were entirely local through `python-chess` and
`chess.syzygy.open_tablebase("artifacts/syzygy")`; no network or tablebase
builder was invoked. The available directory contains 290 files / 983,957,920
bytes. Its reproducible inventory identity is SHA-256
`7bc2e33b151322f21ca62fbb1a82ce391f65329e99d5df93a3fa3ec1c1fbbc7c`
over sorted NUL-delimited relative-filename/byte-size pairs. This identity binds
availability, not every tablebase file's contents; successful probes bind the
sampled positions to the local files that answered them.

The source generator ranks moves by WDL and then a DTZ heuristic. This audit
tested exact **WDL optimality**, not exact DTZ optimality: it retained only the
signed child DTZ for diagnosis and did not reproduce the generator's full
zeroing-aware tie-break. Syzygy has no “teacher depth.” WDL equivalence does not
mean equal conversion speed or equal pedagogical value, and DTZ depends on the
fifty-move counter.

### Finite Stockfish comparison — original single-run receipt only

Stockfish 17 binary SHA-256
`c6e9c394649d11d8ce72789b423d9d8768f4ad1473f334283c1d4de329a31603`
completed all 48 roots in 78.38 seconds **in the original observation**. These
numbers describe that receipt, not expected rerun values. The target was finite-search
rank 1 in 18/48 positions. Median target regret was only 1 cp; 37/48 were within
10 cp and 43/48 within 50 cp. The reported mean (6,227 cp) is not representative:
three WDL-equivalent targets received mate-sentinel gaps near 99,400 cp. Excluding
those three sentinel cases, mean regret is 13.4 cp (median remains 1 cp; maximum
313 cp).

These finite ranks are **not errors**. In particular, all three huge apparent
misses preserve the exact tablebase outcome and have 7–20 WDL-equivalent moves.
Short MultiPV search is unstable around mate distance and cannot overrule exact
WDL. The result records achieved depth/nodes per root; the time limit, rather
than a claimed uniform depth, is the finite-search budget.

Completion review independently repeated the bounded measurement and observed
17 rather than 18 rank-1 targets and approximately 8,299 rather than 6,227 cp
mean regret, with changed sentinel/threshold counts. That sensitivity is a
reason **not to interpret the finite-search aggregates as stable teacher-quality
estimates**, not a reason to keep rerunning until they match. The original
receipt remains unchanged. Its 48-row observation digest is
`80bc0aa2551dc7d9b3659a83e9b8c5d0e152ad628638fed02731cfac6c443c87`
(canonical sorted-key compact JSON). The verifier recomputes every reported
aggregate and checks per-row legal-target, WDL-flag and regret arithmetic
invariants. This is receipt consistency, not independent teacher validation.
The zero-bad-WDL finding is based on local tablebase outcomes, not these
time-sensitive Stockfish ranks.

### Position mix and lineage exposure

The endgame sample spans 31 material signatures, but has no openings,
middlegames, source games, or histories. Its rows are unique in the sample.
Those facts constrain what it can teach and prevent game-cluster uncertainty
estimation; independent-looking FENs may still share generator seed/mechanism.

The two compact rehearsal files are opening-heavy: median history is 6 plies and
median piece count is 32 in each (ranges 0–59 plies and 16–32 / 14–32 pieces).
All 2,000 retained targets are legal, but legality is not evidence of quality.
Within-file unique-FEN rates are only 616/1,000 and 594/1,000. This directly
shows repeated-position exposure in these supplies. It cannot be projected onto
the exact commscale5 interval because these files are separate
sampler-generated rehearsal artifacts. Their retained rewards (means 0.961 and
0.969) are acceptance scores, not teacher margins; treating them as margins
would fabricate evidence.

The commscale5 manifest establishes that its general source interval was fresh
by cache offset while its 160,000 commentary rows came from a finite,
cumulative v5 supply. Offset freshness establishes row non-reuse under the
cache ledger, not independent source games, positions, openings, or player
lineages. The v5 metadata itself reports 34,500 duplicate candidates against
the base and only 108,340 unique FENs across its harvest. Selection of 160,000
from a 162,687-row cumulative object therefore implies extensive inherited
source exposure, but exact multiplicities in the selected rows cannot be
computed without the body. Game IDs were not retained, so cluster-level lineage
exposure cannot be recovered.

## Interpretation

1. **Teacher depth:** incumbent general targets have a known floor of depth 20,
   but their exact depth distribution is unidentifiable from retained rows.
   Incumbent CoT metadata says depth 12 with a 15-cp acceptance cap, but lacks
   row-level depth/margins. The diagnostic endgame labels are exact Syzygy WDL
   labels, so engine depth is inapplicable.
2. **Target quality:** the bounded endgame check found no WDL-bad target. This
   does not validate the unavailable general/structured windows.
3. **Margins and alternative-good moves:** alternative-good moves are common
   in the sampled endgames (45/48). Exact general-policy margins are missing.
   Finite Stockfish margins are uncertainty-bearing diagnostics, not replacements
   for retained teacher vectors.
4. **Position mix:** commscale5 added no dedicated endgame slice. Exact
   phase/material mix for its general and CoT windows is unavailable. The
   auditable endgame diagnostic is necessarily 3–5-man and the unrelated
   rehearsal proxies are early-game-heavy.
5. **Lineage:** commscale5 is a continuation of commscale, then mix_sft; its terse
   offset freshness and cumulative CoT-source reuse are explicit. Game/player
   lineage and whole-game clusters are not retained. No defensible cluster
   confidence interval can be computed.

This audit finds a **measurement/provenance gap**, not evidence that the majority
teacher was wrong. It makes no playing-strength claim and recommends no paid or
training action from this source diagnostic alone.