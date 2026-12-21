"""Task #563 step 1 -- instrument check for the rawlit cross-era gap.

Pre-registered in RAWLIT_FP_PREREG.md ("Addendum -- task #563") BEFORE any
benching; this script only executes that rule.

The #522 LoRA-era control (rawlit_control_sft-0654a180) read 32.3% sampled
completion on the Tinker bench path; the full-param fp_control read 52.7% on
the Fireworks path. This re-benches the SAME LoRA control weights -- merged to
full bf16 and served from Fireworks -- through the IDENTICAL bench path/config
fp_control used, to see whether the cross-era gap was the instrument.

Usage:
  PYTHONPATH=chess-trainer python chess-trainer/scripts/rawlit563_instrument.py \
      --pointer fireworks://MODEL#DEPLOYMENT [--benches-only]

Steps: register the pointer (append-only, never touches serving default) ->
150-game sampled + 50-game argmax wide bench via bench_lanes (same envs as
scripts/rawlitfp_verdict.py) -> pre-registered read -> append the capacity
resolution to RAWLIT_FP_VERDICT.md via verdict_tables.append.
"""
from __future__ import annotations

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from chess_trainer import (ab_stats, bench_lanes, checkpoints, run_status,
                           verdict_tables)  # noqa: E402

CAMPAIGN = "rawlit563"
SAMPLED_GAMES = 150
ARGMAX_GAMES = 50
# Pre-registered anchors (RAWLIT_FP_PREREG.md addendum):
TINKER_ERA_SAMPLED = 0.3233   # rawlit_control_sft-0654a180, Tinker path
FP_CONTROL_SAMPLED = 0.5267   # fp_control, Fireworks path
DOC = os.path.join(os.path.dirname(__file__), "..",
                   "docs", "research", "RAWLIT_FP_VERDICT.md")


def _bench(cid: str, pointer: str) -> dict:
    jobs = [
        bench_lanes.BenchJob(
            cid, pointer, key="wide_bench", games=SAMPLED_GAMES,
            env=(("CHESS_PROVIDER", "fireworks"),),
            label=f"{CAMPAIGN}:lora_merged:sampled", campaign=CAMPAIGN),
        bench_lanes.BenchJob(
            cid, pointer, key="wide_bench_argmax", games=ARGMAX_GAMES,
            env=(("WIDE_BENCH_ARGMAX", "1"), ("CHESS_PROVIDER", "fireworks")),
            label=f"{CAMPAIGN}:lora_merged:argmax", campaign=CAMPAIGN),
    ]
    rs = run_status.RunStatus(f"{CAMPAIGN}_verdict", kind="bench")
    rs.update(phase="bench", force=True)
    results = bench_lanes.run_benches(jobs, rs=rs)
    return {
        "sampled": (results[(cid, "wide_bench")] or {}).get("sampled") or {},
        "argmax": (results[(cid, "wide_bench_argmax")] or {}).get("greedy") or {},
    }


def _fmt(v, pct=False):
    if v is None or v != v:
        return "--"
    return f"{v:.1%}" if pct else f"{v:.3f}"


def _publish(b: dict, cid: str, pointer: str) -> None:
    thr = ab_stats.cross_arm_threshold(SAMPLED_GAMES)
    comp = b["sampled"].get("completion_rate", float("nan"))
    cut = TINKER_ERA_SAMPLED + thr
    instrument = comp == comp and comp >= cut
    if instrument:
        head = ("**INSTRUMENT -- the cross-era gap was the bench "
                "path/serving instrument, not full-param capacity. The $300 "
                "GPU A/B (prereg step 2) does NOT run; capacity question "
                "CLOSED at this budget.**")
    else:
        head = ("**INSTRUMENT EXONERATED at this band -- the merged LoRA "
                "control still reads low on the Fireworks path; the capacity "
                "question stays open (prereg step 2 authorized).**")
    lines = [
        "", "## Task #563 -- instrument check on the cross-era gap", "",
        "Pre-registered in RAWLIT_FP_PREREG.md (addendum). The #522 LoRA-era "
        "control's weights, merged to full bf16 and re-benched through the "
        "IDENTICAL Fireworks path/config fp_control used:", "",
        head, "",
        f"Read: merged-LoRA sampled completion {_fmt(comp, pct=True)} vs "
        f"pre-registered cut {cut:.1%} (Tinker-era {TINKER_ERA_SAMPLED:.1%} "
        f"+ band {thr:.3f}); fp_control read {FP_CONTROL_SAMPLED:.1%}.", "",
        "| arm | policy | games | completion | match | fallback | blunder |",
        "|---|---|---|---|---|---|---|",
    ]
    for key, label in (("sampled", "sampled"), ("argmax", "argmax")):
        m = b[key]
        lines.append(
            f"| lora_merged | {label} | {m.get('games', '--')} | "
            f"{_fmt(m.get('completion_rate'), pct=True)} | "
            f"{_fmt(m.get('match_score'))} | "
            f"{_fmt(m.get('fallback_move_rate'), pct=True)} | "
            f"{_fmt(m.get('blunder_rate'), pct=True)} |")
    lines += [
        "",
        f"Checkpoint `{cid}` = `{pointer}` (merge of "
        "`rawlit_control_sft-0654a180`'s sampler; provenance manifest + "
        "provider-parity evidence under `artifacts/fireworks_exports/` and "
        "`artifacts/provider_parity/`). Secondary axes reported, never "
        "gating (argmax-match band 0.20 swamps the 0.30-vs-0.21 delta).", "",
    ]
    verdict_tables.append(DOC, "\n".join(lines))
    print(f"appended #563 section to {DOC}")
    print("verdict:", "INSTRUMENT (CLOSED)" if instrument
          else "EXONERATED (step 2 authorized)")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pointer", required=True)
    ap.add_argument("--benches-only", action="store_true")
    args = ap.parse_args()
    cid = checkpoints.register_checkpoint_once(
        stage=CAMPAIGN,
        sampler_path=args.pointer,
        label="rawlit LoRA control merged to full bf16 (task #563 "
              "instrument check)",
        modes=["terse"],
    )
    print("registered:", cid)
    b = _bench(cid, args.pointer)
    print(json.dumps(b, indent=2, default=str)[:2000])
    if args.benches_only:
        return
    _publish(b, cid, args.pointer)


if __name__ == "__main__":
    main()
