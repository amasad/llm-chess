#!/usr/bin/env python3
"""Fit an SFT scaling law from the checkpoint registry (task: scaling-law).

Reads chess-trainer/artifacts/checkpoints.json, extracts every SFT
checkpoint's corpus size + bench metrics with provenance, fits a saturating
curve (logistic in log10 rows) and a log-linear reference per metric, and
writes:

  - docs/research/sft_scaling_law.json   (table + fitted params + extrapolation)
  - docs/research/sft_scaling_completion.svg
  - docs/research/sft_scaling_match.svg

No new games are played; only recorded registry metrics are used. Missing
cells stay missing and are flagged. Dependency-free (no numpy/scipy) so it
runs in any environment the trainer runs in.

Run from the workspace root:
  PYTHONPATH=chess-trainer python chess-trainer/scripts/sft_scaling_law.py
"""

from __future__ import annotations

import json
import math
import random
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REGISTRY = ROOT / "artifacts" / "checkpoints.json"
OUT_DIR = ROOT / "docs" / "research"

# 30M cumulative corpus size comes from the campaign results doc (the registry
# entries for scale30m carry corpus: null because the run resumed a lineage).
SCALE30M_RESULTS = OUT_DIR / "scale30m_results.json"

# ---------------------------------------------------------------------------
# Extraction
# ---------------------------------------------------------------------------

# The pure-scale lane: terse-format, rank-128, one full epoch, benched with
# 20+ games vs Stockfish skill 0, final-epoch checkpoint (consistent selection
# rule — best-of-trajectory points are kept as annotations, not fit inputs,
# to avoid selection bias). Stages listed with their lane role.
PURE_SCALE_STAGES = {
    "ab_rank_sft": "final",     # 80k + 20k Syzygy, rank-128
    "scale_sft": "final",       # 1M + 20k
    "scale2m_sft": "final",     # 2M + 40k
    "scale10m_sft": "final+best",  # 10M + 200k (two entries: final, best)
    "scale30m_sft": "final+best",  # 30.2M cumulative (two entries)
}
MIX_STAGES = ["mix_sft", "mixd_sft", "mixf_sft", "mixf2_sft", "mixf3_sft"]

# Best-trajectory registry ids (annotation series, not fitted).
BEST_TRAJECTORY_IDS = {"scale10m_sft-057113c7", "scale30m_sft-9af9e813"}

EXCLUDE_REASONS = {
    "pub_sft": "rank-64 adapter (capacity-confounded with the rank-128 lane)",
    "ab_data_sft": "rank-64 adapter (capacity-confounded with the rank-128 lane)",
    "eg15_sft": "partial epoch (74%) + 15% endgame composition variant",
    "sft": "mid-run export benched with 6 games / River ablation arms (no comparable bench)",
    "cot_sft": "chain-of-thought format lane (different output format)",
    "cottest_sft": "chain-of-thought format lane",
    "cotf_sft": "chain-of-thought format lane",
    "dense_sft": "dense enumerate-and-score CoT lane",
    "value_sft": "value-distillation lane (not a move policy)",
    "pick_sft": "shortlist-pick harness lane (different task)",
    "river_sft": "River provider ablation (rank-32 cap, different base)",
    "prod_div_sft": "pre-scale-era 3k-position corpus (diversity-prior lane)",
    "dexp_div_sft": "pre-scale-era diversity experiment",
    "dexp_single_sft": "pre-scale-era diversity experiment",
    "fw_sft": "provider speed benchmark (no bench metrics recorded)",
    "spdtk_sft": "provider speed benchmark (no bench metrics recorded)",
    "spdfw_sft": "provider speed benchmark (no bench metrics recorded)",
    "spdrv_sft": "provider speed benchmark (no bench metrics recorded)",
    "fwb256_sft": "batch-size speed benchmark (no bench metrics recorded)",
    "fwb1024_sft": "batch-size speed benchmark (no bench metrics recorded)",
    "tkb256_sft": "batch-size speed benchmark (no bench metrics recorded)",
    "ctrab_norm_sft": "FEN move-counter A/B arm (no registry bench metrics)",
    "ctrab_real_sft": "FEN move-counter A/B arm (no registry bench metrics)",
}


def load_registry():
    return json.loads(REGISTRY.read_text())["registry"]["checkpoints"]


def corpus_rows(metrics: dict, stage: str, cum30m: int) -> int | None:
    c = (metrics or {}).get("corpus")
    if isinstance(c, dict):
        total = c.get("total_rows")
        if total and stage in MIX_STAGES:
            # Mix vintages warm-start from a lineage: cumulative data seen is
            # everything the warm-start saw plus the incremental mixed slice.
            # mix_sft resumes scale30m; the mixd/mixf* vintages resume mix_sft
            # (which itself added 500k rows on top of the 30M corpus).
            ws = (metrics or {}).get("warm_start")
            base = cum30m + (500_000 if ws == "mix_sft" else 0)
            return base + total
        return total
    if stage == "scale30m_sft":
        return cum30m
    return None


def point(ck: dict, rows: int, lane: str, flags: list[str]) -> dict:
    m = ck.get("metrics") or {}
    g, s = m.get("greedy") or {}, m.get("sampled") or {}
    return {
        "id": ck["id"],
        "stage": ck.get("stage"),
        "label": ck.get("label"),
        "lane": lane,
        "rows": rows,
        "games": m.get("games"),
        "vs_stockfish_skill": m.get("vs_stockfish_skill"),
        "greedy_completion": g.get("completion_rate"),
        "sampled_completion": s.get("completion_rate"),
        "greedy_match": g.get("match_score"),
        "sampled_match": s.get("match_score"),
        "greedy_blunder_rate": g.get("blunder_rate"),
        "sampled_blunder_rate": s.get("blunder_rate"),
        "flags": flags,
    }


def extract(cum30m: int):
    cks = load_registry()
    fit_points, best_points, mix_points, excluded = [], [], [], []
    for ck in cks:
        stage = ck.get("stage") or ""
        if not stage.endswith("_sft") and stage != "sft":
            continue  # RL-stage entries are out of scope by design
        m = ck.get("metrics") or {}
        if stage in PURE_SCALE_STAGES:
            rows = corpus_rows(m, stage, cum30m)
            flags = []
            if ck["id"] in BEST_TRAJECTORY_IDS:
                flags.append("best-of-trajectory selection (annotation only, not fitted)")
                if m.get("games") and m["games"] != 20:
                    flags.append(f"benched with {m['games']} games (others use 20)")
                best_points.append(point(ck, rows, "pure-scale-best", flags))
                continue
            if stage == "ab_rank_sft":
                flags.append("25% endgame composition (others ~2%); smallest scale point")
            if stage == "scale30m_sft":
                flags.append("warm-started from the 10M lineage; cumulative 21.5% endgame")
            fit_points.append(point(ck, rows, "pure-scale", flags))
        elif stage in MIX_STAGES:
            rows = corpus_rows(m, stage, cum30m)
            flags = ["mixed-format vintage (terse + grounded CoT), warm-started"]
            mix_points.append(point(ck, rows, "mix-family", flags))
        else:
            reason = EXCLUDE_REASONS.get(stage, "not part of a comparable scale lane")
            excluded.append({"id": ck["id"], "stage": stage, "reason": reason})
    fit_points.sort(key=lambda p: p["rows"])
    mix_points.sort(key=lambda p: p["rows"])
    return fit_points, best_points, mix_points, excluded


# ---------------------------------------------------------------------------
# Fitting (dependency-free)
# ---------------------------------------------------------------------------

def loglinear_fit(xs, ys, ws):
    """Weighted least squares of y = a + b * log10(x). Returns (a, b, r2)."""
    ts = [math.log10(x) for x in xs]
    W = sum(ws)
    tbar = sum(w * t for w, t in zip(ws, ts)) / W
    ybar = sum(w * y for w, y in zip(ws, ys)) / W
    stt = sum(w * (t - tbar) ** 2 for w, t in zip(ws, ts))
    sty = sum(w * (t - tbar) * (y - ybar) for w, t, y in zip(ws, ts, ys))
    b = sty / stt if stt else 0.0
    a = ybar - b * tbar
    ss_res = sum(w * (y - (a + b * t)) ** 2 for w, t, y in zip(ws, ts, ys))
    ss_tot = sum(w * (y - ybar) ** 2 for w, y in zip(ws, ys))
    r2 = 1 - ss_res / ss_tot if ss_tot else float("nan")
    return a, b, r2


def logistic(t, L, m, s):
    return L / (1 + math.exp(-(t - m) / s))


def saturating_fit(xs, ys, ws):
    """Grid-search a logistic in t=log10(rows): y = L/(1+exp(-(t-m)/s)).

    Small n (5 points) rules out gradient fitting heroics; an honest dense
    grid over a bounded, interpretable parameter space is more robust.
    L is the asymptote (ceiling), m the log10-rows midpoint, s the width.
    """
    ts = [math.log10(x) for x in xs]
    best = None
    ymax = max(ys)
    Ls = [min(1.0, ymax + d) for d in
          [0.0, 0.02, 0.05, 0.08, 0.1, 0.15, 0.2, 0.25, 0.3, 0.4, 0.5]]
    for L in sorted(set(round(v, 3) for v in Ls if v > 0)):
        for m in [3.5 + 0.05 * i for i in range(int((10.5 - 3.5) / 0.05) + 1)]:
            for s in [0.15 + 0.05 * i for i in range(int((3.0 - 0.15) / 0.05) + 1)]:
                sse = sum(w * (y - logistic(t, L, m, s)) ** 2
                          for w, t, y in zip(ws, ts, ys))
                if best is None or sse < best[0]:
                    best = (sse, L, m, s)
    sse, L, m, s = best
    ybar = sum(w * y for w, y in zip(ws, ys)) / sum(ws)
    ss_tot = sum(w * (y - ybar) ** 2 for w, y in zip(ws, ys))
    r2 = 1 - sse / ss_tot if ss_tot else float("nan")
    return {"L": L, "m": m, "s": s, "r2": r2, "sse": sse}


def bootstrap(xs, ys, ns, n_boot=400, targets=(1e8,), seed=243):
    """Binomial parametric bootstrap: resample successes per bench point,
    refit the saturating curve, collect prediction bands."""
    rng = random.Random(seed)
    preds = {x: [] for x in targets}
    curves = []
    grid_t = [3.6 + 0.1 * i for i in range(55)]  # 10^3.6 .. 10^9
    for _ in range(n_boot):
        ys_b, ws_b = [], []
        for y, n in zip(ys, ns):
            k = sum(1 for _ in range(n) if rng.random() < y)
            p = k / n
            ys_b.append(p)
            ws_b.append(n / max(p * (1 - p), 0.01))
        fit = saturating_fit(xs, ys_b, ws_b)
        for x in targets:
            preds[x].append(logistic(math.log10(x), fit["L"], fit["m"], fit["s"]))
        curves.append([logistic(t, fit["L"], fit["m"], fit["s"]) for t in grid_t])
    def pct(vals, q):
        vals = sorted(vals)
        idx = min(len(vals) - 1, max(0, int(q * (len(vals) - 1))))
        return vals[idx]
    bands = {
        "grid_log10_rows": grid_t,
        "lo": [pct([c[i] for c in curves], 0.025) for i in range(len(grid_t))],
        "hi": [pct([c[i] for c in curves], 0.975) for i in range(len(grid_t))],
    }
    ci = {f"{x:g}": {"lo": pct(preds[x], 0.025), "hi": pct(preds[x], 0.975)}
          for x in targets}
    return bands, ci


def fit_metric(points, key):
    usable = [p for p in points if p.get(key) is not None and p.get("games")]
    if len(usable) < 4:
        return {"metric": key, "fitted": False,
                "reason": f"only {len(usable)} usable points"}
    xs = [p["rows"] for p in usable]
    ys = [p[key] for p in usable]
    ns = [p["games"] for p in usable]
    # Binomial-variance weights (floored so p=0 points don't dominate).
    ws = [n / max(y * (1 - y), 0.01) for y, n in zip(ys, ns)]
    a, b, r2_ll = loglinear_fit(xs, ys, ws)
    sat = saturating_fit(xs, ys, ws)
    bands, ci = bootstrap(xs, ys, ns)
    at100m = logistic(8.0, sat["L"], sat["m"], sat["s"])
    at30m = logistic(math.log10(30.2e6), sat["L"], sat["m"], sat["s"])
    return {
        "metric": key,
        "fitted": True,
        "n_points": len(usable),
        "points": [{"rows": x, "value": y, "games": n}
                   for x, y, n in zip(xs, ys, ns)],
        "loglinear": {"a": a, "b_per_decade": b, "r2": r2_ll},
        "saturating": sat,
        "band": bands,
        "extrapolation_100m": {"value": at100m, "ci95": ci["1e+08"],
                               "delta_vs_30m_curve": at100m - at30m},
    }


def equivalent_rows(sat, y):
    """Invert the logistic: rows at which the pure-scale curve reaches y."""
    L, m, s = sat["L"], sat["m"], sat["s"]
    if y >= L:
        return None  # above the fitted asymptote — unreachable by pure scale
    t = m - s * math.log(L / y - 1)
    return 10 ** t


# ---------------------------------------------------------------------------
# SVG plots (matching the walkthrough's dependency-free chart style)
# ---------------------------------------------------------------------------

W, H = 640, 300
PAD = {"top": 18, "right": 16, "bottom": 40, "left": 48}
COL = {"greedy": "#6366f1", "sampled": "#10b981", "mix": "#f59e0b"}


def svg_chart(title, series, fits, path, y_label, y_max=1.0):
    """series: list of (name, color, [(rows, y, marker)]), fits: list of
    (color, band, curve_fn) — band may be None."""
    t0, t1 = 4.6, 8.3  # log10 rows axis: ~40k .. 200M
    def X(rows):
        t = math.log10(rows)
        return PAD["left"] + (t - t0) / (t1 - t0) * (W - PAD["left"] - PAD["right"])
    def Y(v):
        return PAD["top"] + (y_max - v) / y_max * (H - PAD["top"] - PAD["bottom"])
    parts = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" '
             f'role="img" aria-label="{title}" font-family="system-ui,sans-serif">']
    # grid + y labels
    for v in [0, 0.2, 0.4, 0.6, 0.8, 1.0]:
        if v > y_max:
            continue
        parts.append(f'<line x1="{PAD["left"]}" y1="{Y(v):.1f}" x2="{W-PAD["right"]}" '
                     f'y2="{Y(v):.1f}" stroke="#94a3b8" stroke-opacity="0.25"/>')
        parts.append(f'<text x="{PAD["left"]-8}" y="{Y(v)+4:.1f}" text-anchor="end" '
                     f'font-size="11" fill="#64748b">{int(v*100)}%</text>')
    # x ticks at decades
    for rows, lab in [(1e5, "100k"), (1e6, "1M"), (1e7, "10M"), (1e8, "100M")]:
        parts.append(f'<line x1="{X(rows):.1f}" y1="{PAD["top"]}" x2="{X(rows):.1f}" '
                     f'y2="{H-PAD["bottom"]}" stroke="#94a3b8" stroke-opacity="0.15"/>')
        parts.append(f'<text x="{X(rows):.1f}" y="{H-PAD["bottom"]+16}" text-anchor="middle" '
                     f'font-size="11" fill="#64748b">{lab}</text>')
    parts.append(f'<text x="{(W)/2:.0f}" y="{H-6}" text-anchor="middle" font-size="11" '
                 f'fill="#64748b">training rows (log scale)</text>')
    parts.append(f'<text x="14" y="{H/2:.0f}" text-anchor="middle" font-size="11" '
                 f'fill="#64748b" transform="rotate(-90 14 {H/2:.0f})">{y_label}</text>')
    # confidence bands + fitted curves
    for color, band, fn in fits:
        if band:
            ts = band["grid_log10_rows"]
            pts_hi = [(10 ** t, v) for t, v in zip(ts, band["hi"]) if t0 <= t <= t1]
            pts_lo = [(10 ** t, v) for t, v in zip(ts, band["lo"]) if t0 <= t <= t1]
            d = "M" + " L".join(f"{X(r):.1f},{Y(min(v, y_max)):.1f}" for r, v in pts_hi)
            d += " L" + " L".join(f"{X(r):.1f},{Y(min(v, y_max)):.1f}"
                                  for r, v in reversed(pts_lo)) + " Z"
            parts.append(f'<path d="{d}" fill="{color}" fill-opacity="0.12"/>')
        if fn:
            samples = [(10 ** (t0 + i * (t1 - t0) / 120)) for i in range(121)]
            d = "M" + " L".join(f"{X(r):.1f},{Y(min(fn(r), y_max)):.1f}" for r in samples)
            parts.append(f'<path d="{d}" fill="none" stroke="{color}" '
                         f'stroke-width="2" stroke-opacity="0.8"/>')
    # extrapolation divider at 30.2M (last fitted point)
    parts.append(f'<line x1="{X(30.2e6):.1f}" y1="{PAD["top"]}" x2="{X(30.2e6):.1f}" '
                 f'y2="{H-PAD["bottom"]}" stroke="#64748b" stroke-dasharray="5 4" stroke-opacity="0.5"/>')
    parts.append(f'<text x="{X(30.2e6)+4:.1f}" y="{PAD["top"]+12}" font-size="10" '
                 f'fill="#64748b">extrapolation →</text>')
    # points
    for name, color, pts in series:
        for rows, y, marker in pts:
            cx, cy = X(rows), Y(min(y, y_max))
            if marker == "hollow":
                parts.append(f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="4.5" fill="none" '
                             f'stroke="{color}" stroke-width="2" stroke-dasharray="2 2"/>')
            elif marker == "diamond":
                parts.append(f'<path d="M{cx:.1f},{cy-5.5:.1f} L{cx+5.5:.1f},{cy:.1f} '
                             f'L{cx:.1f},{cy+5.5:.1f} L{cx-5.5:.1f},{cy:.1f} Z" fill="{color}"/>')
            else:
                parts.append(f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="4.5" fill="{color}"/>')
    # legend
    lx = PAD["left"] + 8
    for i, (name, color, _) in enumerate(series):
        ly = PAD["top"] + 10 + i * 16
        parts.append(f'<circle cx="{lx}" cy="{ly}" r="4" fill="{color}"/>')
        parts.append(f'<text x="{lx+10}" y="{ly+4}" font-size="11" fill="#334155">{name}</text>')
    parts.append("</svg>")
    path.write_text("".join(parts))


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    cum30m = json.loads(SCALE30M_RESULTS.read_text())["corpus"]["cumulative_rows"]
    fit_points, best_points, mix_points, excluded = extract(cum30m)

    fits = {}
    for key in ["greedy_completion", "sampled_completion",
                "greedy_match", "sampled_match"]:
        fits[key] = fit_metric(fit_points, key)

    # Match score: check whether there is real signal (non-zero variation).
    for key in ["greedy_match", "sampled_match"]:
        f = fits[key]
        if f.get("fitted"):
            nonzero = [p for p in f["points"] if p["value"] > 0]
            if len(nonzero) < 2:
                f["fitted"] = False
                f["reason"] = (
                    f"{len(nonzero)}/{f['n_points']} points non-zero — match score "
                    "is a threshold effect (first appears at 30M), not a curve; "
                    "fitting would be numerology")

    # Blunder rate: recorded only for the mix family — flagged, not fitted.
    fits["blunder_rate"] = {
        "metric": "blunder_rate", "fitted": False,
        "reason": "recorded only for mix-family benches (metric introduced later); "
                  "no pure-scale points exist — flagged missing, not backfilled",
    }

    # Composition uplift in equivalent rows.
    uplift = []
    for p in mix_points:
        entry = {"id": p["id"], "rows": p["rows"], "flags": p["flags"]}
        for key in ["greedy_completion", "sampled_completion"]:
            f = fits[key]
            if not f.get("fitted") or p.get(key) is None:
                continue
            eq = equivalent_rows(f["saturating"], p[key])
            entry[key] = {
                "value": p[key],
                "equivalent_pure_scale_rows": eq,
                "note": ("above fitted asymptote — no amount of pure-scale data "
                         "reaches this on the fitted curve") if eq is None else None,
            }
        uplift.append(entry)

    out = {
        "generated_by": "scripts/sft_scaling_law.py",
        "bench_harness": "20+ games per policy vs Stockfish skill 0 "
                         "(greedy and shipped best-of-N legal majority vote)",
        "selection_rule": "final-epoch checkpoints fitted; best-of-trajectory "
                          "points shown as annotations only",
        "fit_points": fit_points,
        "best_trajectory_points": best_points,
        "mix_points": mix_points,
        "excluded": excluded,
        "fits": fits,
        "composition_uplift": uplift,
    }
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    def sanitize(o):
        """Strict JSON: non-finite floats (R² of a zero-variance series) -> None."""
        if isinstance(o, float) and not math.isfinite(o):
            return None
        if isinstance(o, dict):
            return {k: sanitize(v) for k, v in o.items()}
        if isinstance(o, list):
            return [sanitize(v) for v in o]
        return o

    (OUT_DIR / "sft_scaling_law.json").write_text(
        json.dumps(sanitize(out), indent=2, allow_nan=False))

    # ---- plots ----
    def curve_fn(f):
        sat = f["saturating"]
        return lambda rows: logistic(math.log10(rows), sat["L"], sat["m"], sat["s"])

    gc, sc = fits["greedy_completion"], fits["sampled_completion"]
    svg_chart(
        "SFT scaling law: completion rate vs training rows",
        [
            ("greedy (fitted, final-epoch)", COL["greedy"],
             [(p["rows"], p["value"], "dot") for p in gc["points"]]),
            ("shipped vote (fitted, final-epoch)", COL["sampled"],
             [(p["rows"], p["value"], "dot") for p in sc["points"]]),
            ("best-of-trajectory (not fitted)", COL["greedy"],
             [(p["rows"], p["greedy_completion"], "hollow") for p in best_points]),
            ("mix vintages (off-curve)", COL["mix"],
             [(p["rows"], p["greedy_completion"], "diamond") for p in mix_points]),
        ],
        [
            (COL["greedy"], gc["band"], curve_fn(gc)),
            (COL["sampled"], sc["band"], curve_fn(sc)),
        ],
        OUT_DIR / "sft_scaling_completion.svg",
        "completion rate",
    )
    mix_match = [(p["rows"], p["sampled_match"], "diamond")
                 for p in mix_points if p.get("sampled_match") is not None]
    svg_chart(
        "Match score vs training rows: a threshold, not a curve",
        [
            ("greedy match (pure scale)", COL["greedy"],
             [(p["rows"], p["greedy_match"], "dot")
              for p in fit_points if p.get("greedy_match") is not None]),
            ("shipped-vote match (pure scale)", COL["sampled"],
             [(p["rows"], p["sampled_match"], "dot")
              for p in fit_points if p.get("sampled_match") is not None]),
            ("mix vintages shipped-vote match", COL["mix"], mix_match),
        ],
        [],
        OUT_DIR / "sft_scaling_match.svg",
        "match score vs SF0",
        y_max=0.8,
    )

    # ---- console summary ----
    print(f"fit points ({len(fit_points)}):")
    for p in fit_points:
        print(f"  {p['rows']:>12,}  greedy={p['greedy_completion']}  "
              f"sampled={p['sampled_completion']}  games={p['games']}  "
              f"[{p['id']}]" + (f"  FLAGS: {'; '.join(p['flags'])}" if p['flags'] else ""))
    for key in ["greedy_completion", "sampled_completion"]:
        f = fits[key]
        sat = f["saturating"]
        e = f["extrapolation_100m"]
        print(f"\n{key}: logistic L={sat['L']:.3f} m={sat['m']:.2f} s={sat['s']:.2f} "
              f"R2={sat['r2']:.3f} | log-linear slope {f['loglinear']['b_per_decade']:+.3f}/decade "
              f"R2={f['loglinear']['r2']:.3f}")
        print(f"  @100M: {e['value']:.3f} (95% CI {e['ci95']['lo']:.3f}-{e['ci95']['hi']:.3f}), "
              f"delta vs 30M on-curve {e['delta_vs_30m_curve']:+.3f}")
    for key in ["greedy_match", "sampled_match", "blunder_rate"]:
        f = fits[key]
        if not f.get("fitted"):
            print(f"\n{key}: NOT FITTED — {f['reason']}")
    print("\ncomposition uplift (equivalent pure-scale rows):")
    for u in uplift:
        for key in ["greedy_completion", "sampled_completion"]:
            if key in u:
                eq = u[key]["equivalent_pure_scale_rows"]
                eqs = f"{eq:,.0f}" if eq else "UNREACHABLE (above asymptote)"
                print(f"  {u['id']} {key}={u[key]['value']}: ≈ {eqs} pure rows "
                      f"(actual {u['rows']:,})")
    print(f"\nwrote {OUT_DIR / 'sft_scaling_law.json'} + 2 SVGs")


if __name__ == "__main__":
    main()
