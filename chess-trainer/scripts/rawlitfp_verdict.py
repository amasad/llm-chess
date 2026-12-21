"""RAWLIT-FP (task: full-param raw pretraining A/B) bench + verdict driver.

Runs AFTER both arms' final weights are uploaded to Fireworks and deployed.
Everything gating here was pre-registered in docs/research/RAWLIT_FP_PREREG.md
BEFORE campaign training started; this script only executes that rule.

Usage (workspace):
  PYTHONPATH=chess-trainer python chess-trainer/scripts/rawlitfp_verdict.py \
      --control fireworks://MODEL#DEPLOYMENT \
      --treat   fireworks://MODEL#DEPLOYMENT \
      [--benches-only]        # stop after benches (inspect before publish)

Steps: register pointers (append-only, never touches serving default) ->
150-game sampled + 50-game argmax wide bench per arm via bench_lanes ->
prereg decision rule via verdict_fallback -> RAWLIT_FP_VERDICT.md via
verdict_tables (misalignment-guarded).
"""
from __future__ import annotations

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from chess_trainer import (ab_stats, bench_lanes, checkpoints, run_status,
                           verdict_fallback, verdict_tables)  # noqa: E402

CAMPAIGN = "rawlitfp"
SAMPLED_GAMES = 150
ARGMAX_GAMES = 50
FALLBACK_BAND_PP = 0.03            # argmax fallback_move_rate guard (prereg)
DOC = os.path.join(os.path.dirname(__file__), "..",
                   "docs", "research", "RAWLIT_FP_VERDICT.md")


def _register(arm: str, sampler_path: str) -> str:
    return checkpoints.register_checkpoint_once(
        stage="rawlitfp",
        sampler_path=sampler_path,
        label=f"rawlitfp {arm} (full-param, Lambda 8xA100)",
        modes=["terse"],
    )


def _bench(ids: dict[str, str], samplers: dict[str, str]) -> dict:
    jobs = []
    for arm, cid in ids.items():
        jobs.append(bench_lanes.BenchJob(
            cid, samplers[arm], key="wide_bench", games=SAMPLED_GAMES,
            env=(("CHESS_PROVIDER", "fireworks"),),
            label=f"{CAMPAIGN}:{arm}:sampled", campaign=CAMPAIGN))
        jobs.append(bench_lanes.BenchJob(
            cid, samplers[arm], key="wide_bench_argmax", games=ARGMAX_GAMES,
            env=(("WIDE_BENCH_ARGMAX", "1"), ("CHESS_PROVIDER", "fireworks")),
            label=f"{CAMPAIGN}:{arm}:argmax", campaign=CAMPAIGN))
    rs = run_status.RunStatus(f"{CAMPAIGN}_verdict", kind="bench")
    rs.update(phase="bench", force=True)
    results = bench_lanes.run_benches(jobs, rs=rs)
    out: dict[str, dict] = {}
    for arm, cid in ids.items():
        # wide_bench nests axes: the sampled half under "sampled", the
        # argmax bench's play under "greedy" (argmax-legal every ply).
        wb = results[(cid, "wide_bench")]
        wba = results[(cid, "wide_bench_argmax")]
        out[arm] = {
            "sampled": wb.get("sampled") or {},
            "argmax": wba.get("greedy") or {},
        }
    return out


def _decide(b: dict) -> tuple[str | None, float, list[str], dict]:
    thr = ab_stats.cross_arm_threshold(SAMPLED_GAMES)
    ctl, tr = b["fp_control"], b["fp_treat"]

    def gain(_arm):
        return (tr["sampled"].get("completion_rate", float("nan"))
                - ctl["sampled"].get("completion_rate", float("nan")))

    def guard_ok(_arm) -> bool:
        fb_t = tr["argmax"].get("fallback_move_rate")
        fb_c = ctl["argmax"].get("fallback_move_rate")
        if fb_t is None or fb_c is None or fb_t > fb_c + FALLBACK_BAND_PP:
            return False
        m_t = tr["argmax"].get("match_score")
        m_c = ctl["argmax"].get("match_score")
        band = ab_stats.cross_arm_threshold(ARGMAX_GAMES)
        if m_t is None or m_c is None or m_t < m_c - band:
            return False
        return True

    winner, notes = verdict_fallback.pick_guarded_winner(
        ["fp_treat"], gain, guard_ok, thr)
    winner, decision, corr_notes = verdict_fallback.corroborate(
        winner, thr, label="arm")
    return winner, thr, notes + corr_notes, decision


def _fmt(v, pct=False):
    if v is None or v != v:
        return "--"
    return f"{v:.1%}" if pct else f"{v:.3f}"


def _publish(b: dict, winner, thr, notes, decision,
             char: dict | None) -> None:
    ctl, tr = b["fp_control"], b["fp_treat"]
    gain = (tr["sampled"].get("completion_rate", float("nan"))
            - ctl["sampled"].get("completion_rate", float("nan")))
    verdict = ("**OPEN -- full-parameter raw pretraining beats the "
               "full-parameter control beyond noise.**" if winner
               else "**CLOSED at this budget -- no guarded win over the "
                    "full-parameter control.**")
    lines = [
        "# RAWLIT-FP verdict -- full-parameter raw pretraining A/B",
        "",
        "Pre-registered in RAWLIT_FP_PREREG.md before training; ops record",
        "in RAWLIT_FP_OPSLOG.md; the adapter-limited (#522 LoRA) campaign is",
        "RAWLIT_VERDICT.md. Both arms full-parameter on identical 8xA100",
        "boxes; byte-identical terse corpus; shuffle off; weights-only warm",
        "start for the treatment.",
        "",
        verdict,
        "",
        f"Primary axis: sampled completion gain {gain:+.3f} "
        f"(band: need > +{thr:.3f}).",
        "",
        "| arm | policy | games | completion | match | fallback | blunder |",
        "|---|---|---|---|---|---|---|",
    ]
    for arm in ("fp_control", "fp_treat"):
        for key, label in (("sampled", "sampled"), ("argmax", "argmax")):
            m = b[arm][key]
            lines.append(
                f"| {arm} | {label} | {m.get('games', '--')} | "
                f"{_fmt(m.get('completion_rate'), pct=True)} | "
                f"{_fmt(m.get('match_score'))} | "
                f"{_fmt(m.get('fallback_move_rate'), pct=True)} | "
                f"{_fmt(m.get('blunder_rate'), pct=True)} |")
    lines += ["", "## Guard notes", ""]
    lines += [f"- {n}" for n in notes]
    lines += ["", f"- corroboration record: `{json.dumps(decision)}`"]
    if char:
        lines += [
            "", "## Stage characterization (descriptive only, on-box)", "",
            "| model | held-out ppl | mean NLL | terse legal | terse format |",
            "|---|---|---|---|---|",
        ]
        for name in ("base", "rawstage"):
            c = char.get(name) or {}
            ppl, probe = c.get("nll") or {}, c.get("probe") or {}
            lines.append(
                f"| {name} | {ppl.get('ppl', '--')} | "
                f"{ppl.get('mean_nll', '--')} | "
                f"{_fmt(probe.get('legal_rate'), pct=True)} | "
                f"{_fmt(probe.get('format_rate'), pct=True)} |")
    lines += ["", "## Capacity question (the task's actual point)", "",
              "Cross-campaign context vs #522's rank-128 LoRA arms lives in "
              "RAWLIT_VERDICT.md; different trainer/hardware, so those deltas "
              "are context, never gating.", ""]
    verdict_tables.write(DOC, "\n".join(lines))
    print(f"published {DOC}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--control", required=True)
    ap.add_argument("--treat", required=True)
    ap.add_argument("--char-json", help="stage characterization json "
                    "(keys base/rawstage -> {nll, probe})")
    ap.add_argument("--benches-only", action="store_true")
    args = ap.parse_args()

    samplers = {"fp_control": args.control, "fp_treat": args.treat}
    ids = {arm: _register(arm, sp) for arm, sp in samplers.items()}
    print("registered:", ids)
    b = _bench(ids, samplers)
    print(json.dumps(b, indent=2, default=str)[:2000])
    if args.benches_only:
        return
    winner, thr, notes, decision = _decide(b)
    char = json.load(open(args.char_json)) if args.char_json else None
    _publish(b, winner, thr, notes, decision, char)
    print("winner:", winner)


if __name__ == "__main__":
    main()
