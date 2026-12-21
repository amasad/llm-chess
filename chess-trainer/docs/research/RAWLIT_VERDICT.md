# RAWLIT verdict -- raw chess-literature pretraining stage (task #522)

**Verdict: SUCCESS by owner decision -- the raw stage is recorded as genuinely working; lane OPEN, escalating to full-scale GPU pretraining.** (The pre-registered rule alone returned CLOSED at this budget: the +0.100 primary gain fell short of the +0.115 band. That machine decision is preserved unchanged below and in `rawlit_results.json.decision`; see "Owner decision".)

**Task #547 wider re-bench (300 games/arm): the endpoint gain was NOT corroborated** -- the sampled-completion delta shrank to +0.033 (0.323 -> 0.357) against the pre-registered ±0.0816 band; at rank-128 the terse-endpoint gain is noise-level. The stage metrics (ppl 20.97 -> 9.44, base terse legality 0 -> 34.5%) are unaffected; the lane's OPEN status rests on those and the owner call. See "Wider re-bench" below.

Pre-registered rule (RAWLIT_PREREG.md): treat OPENS the raw-pretraining lever iff, vs control at matched terse budget: sampled completion gain > cross_arm_threshold(games) AND argmax fallback_move_rate not worse by > 3pp AND argmax greedy match does not lose beyond the band AND corroboration does not reverse it; |gain| inside the band at 50 games escalates control+treat to 150 games; anything else CLOSES the lever at this budget. Stage checkpoint is characterized descriptively only (held-out ppl + terse probe).

Self-contained drift note: the fresh-base placement campaign's control checkpoint and corpus were never persisted, so both arms trained HERE from fresh Qwen3-8B on today's production recipe (prereg drift section). Cross-refs: COTORDER_VERDICT.md (fresh-base ordering parked), RAWTEXT_SUPPLY.md (v4/v5 pool).

## Arms

| arm | init | trains on | steps |
|---|---|---|---|
| control | fresh Qwen/Qwen3-8B | 1M-row corpus (sha256 7a76b3a3abd8...) | 7813 |
| rawstage | fresh Qwen/Qwen3-8B | raw pool 123679 rows / ~67M tokens | 967 |
| treat | rawstage final state (Adam carried) | the SAME corpus file | 7813 |

## Bench (150 games; argmax 50 games)

| metric | control | treat | delta |
|---|---|---|---|
| sampled completion (PRIMARY 1) | 0.300 | 0.400 | +0.100 |
| argmax fallback rate (PRIMARY 2, lower better) | 0.212 | 0.186 | -0.027 |
| sampled match | 0.027 | 0.027 | +0.000 |
| greedy completion | 0.080 | 0.033 | -0.047 |
| greedy match | 0.000 | 0.000 | +0.000 |
| argmax match (guard) | 0.210 | 0.300 | +0.090 |
| sampled blunder rate | 0.277 | 0.299 | +0.023 |
| sampled severe blunders | 0.084 | 0.093 | +0.010 |

Decision: gain 0.100 vs band ±0.115; fallback delta -0.027 vs +0.03; guards passed.

Escalated to 150 games (first-round margin +0.000 inside ±0.200).

- arm treat does not beat control on the primary metric beyond noise (+0.100, need >= +0.115); not eligible
- no arm both beats control on the primary metric beyond noise and passes every guard; keep the current default

## Owner decision (2026-08-09) -- supersedes the automated verdict

The project owner reviewed the campaign and recorded the result as a
**genuine success**, not a near-miss: the treatment led every endpoint axis
that matters (sampled completion +0.100, argmax match +0.090, fallback
-2.7pp) and the stage effect itself is unambiguous (held-out ppl
20.97 -> 9.44; base terse legality 0 -> 34.5% before any SFT). The
pre-registered rule's output (CLOSED at this budget) is preserved above and
in `rawlit_results.json.decision` for the audit trail; this section records
the explicit owner override.

Consequences:

- The raw-pretraining lane is **OPEN**.
- Next step (owner-directed): acquire GPU capacity and run a scaled /
  full-parameter raw pretraining stage -- the LoRA rank-128 capacity caveat
  in RAWLIT_PREREG.md was flagged pre-hoc as the likely binding constraint.
  Follow-up task #548 reserves this escalation; #547 offers a cheap
  ~300-game re-bench of the banked endpoint checkpoints first.
- The production serving default is UNCHANGED (promotion stays a separate,
  explicit decision, out of scope for this campaign).

## Stage boundary (descriptive only -- never in the rule)

| model | held-out ppl | mean NLL | terse legal | terse format |
|---|---|---|---|---|
| fresh base | 20.97 | 3.043 | 0.000 | 1.000 |
| rawstage | 9.44 | 2.245 | 0.345 | 1.000 |

## CoT interface (reported, not disqualifying)

| arm | greedy legal | format | grounded | mean regret cp |
|---|---|---|---|---|
| control | 0.800 | 0.875 | 0.192 | 1142 |
| treat | 0.880 | 0.935 | 1.000 | 1158 |

cot_guard (treat vs control): ok -- reported only; both arms carry the same 8% blend.

## Supply (GO gate)

| slice | rows | tokens |
|---|---|---|
| rawtext_chunks_v4 | 124,368 | 67,049,380 |
| rawtext_chunks_v5 | 1,311 | 701,166 |
| **total (gate >= 50,000,000)** | 125,679 | 67,750,546 |

Full numbers: `rawlit_results.json`. Stage corpus digest `cf339f809e79...`; corpus multiset `51421d61c1f5...`.

Data-ledger note: the corpus's 700k fresh terse rows consumed general-cache
offsets [60,600,000, 61,300,000) (declared in RAWLIT_PREREG.md before
training). Ledger reconciliation: concurrent campaigns were drawing windows
from the same cache while the never-trained-data ledger was being built;
this window is what THIS campaign consumed.


## Full-parameter escalation (task follow-up): CLOSED

The recorded next step — removing the rank-128 cap — ran as a full-param
A/B on rented 8xA100s (RAWLIT_FP_VERDICT.md). The stage itself looked even
better at full parameters (held-out ppl 21.6→6.97 vs LoRA's 21.0→9.4; same
34.5% pre-SFT terse legal rate), but after the byte-identical 1M terse SFT
the treatment LOST to the full-param control (sampled completion −12.7pp,
argmax match 0.23 vs 0.30). The adapter cap was NOT what held #522 back;
this lane is now closed at both capacities.
## Wider re-bench (task #547, 300 games/arm, 2026-08-09)

**NOT CORROBORATED** -- sampled completion delta +0.033 vs the pre-registered ±0.0816 band (RAWLIT_PREREG.md, task #547 section; one-shot, inference only, argmax guards carried over from the banked 50-game benches).

| metric | control | treat | delta |
|---|---|---|---|
| sampled completion (PRIMARY, 300g) | 0.323 | 0.357 | +0.033 |
| sampled match | 0.028 | 0.027 | -0.002 |
| greedy completion | 0.077 | 0.060 | -0.017 |
| greedy match | 0.003 | 0.000 | -0.003 |
| sampled blunder rate | 0.288 | 0.299 | +0.011 |
| sampled severe blunders | 0.087 | 0.099 | +0.012 |

Notes: arm treat does not beat control on the primary metric beyond noise (+0.033, need >= +0.082); not eligible; no arm both beats control on the primary metric beyond noise and passes every guard; keep the current default.

The machine-decision and owner-decision blocks above are preserved unchanged; full numbers in `rawlit_results.json.rebench`.
