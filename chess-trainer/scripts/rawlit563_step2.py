"""Task #563 step 2 -- LoRA-128 vs full-param at matched data (GPU trainer).

Pre-registered in RAWLIT_FP_PREREG.md step-2 amendment (2026-08-11, before
training). The full-param comparator is the ALREADY-benched fp_control
(rawlitfp-51ffec81); this script benches only the freshly-trained fp_lora128
endpoint through the identical Fireworks path, then applies the prereg rule:

  primary: fp_control sampled completion - fp_lora128 sampled completion,
           band = ab_stats.cross_arm_threshold(150) = 0.115
  guards:  argmax fallback <= control + 3pp; argmax match not below control
           by more than cross_arm_threshold(50) = 0.20; corroboration note.

Usage:
  PYTHONPATH=chess-trainer python chess-trainer/scripts/rawlit563_step2.py \
      --pointer fireworks://MODEL#DEPLOYMENT [--benches-only]
"""
from __future__ import annotations

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from chess_trainer import (ab_stats, bench_lanes, checkpoints, run_status,
                           verdict_tables)  # noqa: E402

CAMPAIGN = "rawlit563s2"
CONTROL_ID = "rawlitfp-51ffec81"
SAMPLED_GAMES = 150
ARGMAX_GAMES = 50
DOC = os.path.join(os.path.dirname(__file__), "..",
                   "docs", "research", "RAWLIT_FP_VERDICT.md")


def _bench(cid: str, pointer: str) -> dict:
    jobs = [
        bench_lanes.BenchJob(
            cid, pointer, key="wide_bench", games=SAMPLED_GAMES,
            env=(("CHESS_PROVIDER", "fireworks"),),
            label=f"{CAMPAIGN}:fp_lora128:sampled", campaign=CAMPAIGN),
        bench_lanes.BenchJob(
            cid, pointer, key="wide_bench_argmax", games=ARGMAX_GAMES,
            env=(("WIDE_BENCH_ARGMAX", "1"), ("CHESS_PROVIDER", "fireworks")),
            label=f"{CAMPAIGN}:fp_lora128:argmax", campaign=CAMPAIGN),
    ]
    rs = run_status.RunStatus(f"{CAMPAIGN}_verdict", kind="bench")
    rs.update(phase="bench", force=True)
    results = bench_lanes.run_benches(jobs, rs=rs)
    return {
        "sampled": (results[(cid, "wide_bench")] or {}).get("sampled") or {},
        "argmax": (results[(cid, "wide_bench_argmax")] or {}).get("greedy") or {},
    }


def _control() -> dict:
    m = (checkpoints.get_checkpoint(CONTROL_ID) or {}).get("metrics") or {}
    return {
        "sampled": (m.get("wide_bench") or {}).get("sampled") or {},
        "argmax": (m.get("wide_bench_argmax") or {}).get("greedy") or {},
    }


def _fmt(v, pct=False):
    if v is None or v != v:
        return "--"
    return f"{v:.1%}" if pct else f"{v:.3f}"


def _decide(lora: dict, ctl: dict):
    band = ab_stats.cross_arm_threshold(SAMPLED_GAMES)
    band50 = ab_stats.cross_arm_threshold(ARGMAX_GAMES)
    gain = (ctl["sampled"].get("completion_rate", float("nan"))
            - lora["sampled"].get("completion_rate", float("nan")))
    notes = []
    fb_delta = (lora["argmax"].get("fallback_move_rate", float("nan"))
                - ctl["argmax"].get("fallback_move_rate", float("nan")))
    match_delta = (ctl["argmax"].get("match_score", float("nan"))
                   - lora["argmax"].get("match_score", float("nan")))
    notes.append(f"argmax fallback delta (lora - control): {fb_delta:+.3f} "
                 f"(guard: <= +0.03 for a LoRA win claim)")
    notes.append(f"argmax match delta (control - lora): {match_delta:+.3f} "
                 f"(band at {ARGMAX_GAMES} games: {band50:.2f}; secondary)")
    if gain != gain:
        verdict = "NO-READ: missing sampled completion"
    elif gain > band:
        verdict = ("FULL-PARAM WINS beyond the band: full-weight capacity is "
                   "REAL at matched data on this trainer")
    elif gain < -band:
        verdict = ("LORA-128 WINS beyond the band: the cross-era gap was NOT "
                   "full-param capacity")
    else:
        verdict = ("WITHIN BAND: no resolvable capacity difference at matched "
                   "data; the cross-era gap is attributed to residual "
                   "instrument/provenance differences, and a scaled GPU run "
                   "is NOT justified by this evidence")
    return verdict, gain, band, notes


def _publish(lora: dict, ctl: dict, cid: str, pointer: str) -> None:
    verdict, gain, band, notes = _decide(lora, ctl)
    lines = [
        "", "## Task #563 step 2 -- LoRA-128 vs full-param, same GPU trainer",
        "",
        "Prereg: RAWLIT_FP_PREREG.md step-2 amendment (2026-08-11). fp_lora128 "
        "= rank-128 adapters on every linear projection incl. lm_head, LR "
        "2e-4, base frozen; otherwise byte-identical recipe + corpus "
        "(sha 7a76b3a3..., re-asserted on box) to fp_control. Trained on "
        "2x H100 80GB (8xA100 had no capacity; step math world-size "
        "invariant). Comparator is the already-benched fp_control "
        f"(`{CONTROL_ID}`).", "",
        f"**{verdict}.**", "",
        f"Primary axis: control-minus-LoRA sampled completion {gain:+.3f} "
        f"(band {band:.3f}).", "",
        "| arm | policy | games | completion | match | fallback | blunder |",
        "|---|---|---|---|---|---|---|",
    ]
    for arm, b in (("fp_control", ctl), ("fp_lora128", lora)):
        for key, label in (("sampled", "sampled"), ("argmax", "argmax")):
            m = b[key]
            lines.append(
                f"| {arm} | {label} | {m.get('games', '--')} | "
                f"{_fmt(m.get('completion_rate'), pct=True)} | "
                f"{_fmt(m.get('match_score'))} | "
                f"{_fmt(m.get('fallback_move_rate'), pct=True)} | "
                f"{_fmt(m.get('blunder_rate'), pct=True)} |")
    lines += ["", "Guard notes:", ""]
    lines += [f"- {n}" for n in notes]
    lines += ["", f"fp_lora128 checkpoint `{cid}` = `{pointer}`.", ""]
    verdict_tables.append(DOC, "\n".join(lines))
    print(f"appended #563 step-2 section to {DOC}")
    print("verdict:", verdict)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pointer", required=True)
    ap.add_argument("--benches-only", action="store_true")
    args = ap.parse_args()
    cid = checkpoints.register_checkpoint_once(
        stage=CAMPAIGN,
        sampler_path=args.pointer,
        label="rank-128 LoRA arm, GPU trainer, rawlit 1M corpus (task #563 "
              "step 2)",
        modes=["terse"],
    )
    print("registered:", cid)
    lora = _bench(cid, args.pointer)
    print(json.dumps(lora, indent=2, default=str)[:1500])
    if args.benches_only:
        return
    _publish(lora, _control(), cid, args.pointer)


if __name__ == "__main__":
    main()
