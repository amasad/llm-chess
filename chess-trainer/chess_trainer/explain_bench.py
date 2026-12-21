"""
explain_bench -- does this checkpoint actually *explain* moves?
===============================================================

The ``modes`` field says a checkpoint *can* answer the CoT "explain this
move" prompt; it says nothing about whether the prose is worth reading. The
human-commentary blend (our best strength regularizer) teaches annotator
waffle -- hedging with no board-specific claims -- so dual-format checkpoints
trained on it qualify for the explain picker while producing hallucination.

This bench measures explanation *quality* under the serving policy (sampled
CoT traces at the explain temperature) over the standard frozen position
pack, and writes the result into the checkpoint's registry metrics as
``explain_quality``:

* ``grounded_claim_rate`` -- share of piece-on-square claims that are true on
  the board (the same scripted check as ``frozen_eval.groundedness``);
* ``avg_reason_chars`` -- how much reasoning there is at all;
* ``hedging_rate`` -- share of traces containing annotator-waffle markers
  ("I am not sure", "no idea", "hopefully", ...).

Per the mixed-format lessons we never judge by legal rate alone -- a model
can emit perfectly legal moves while explaining nothing.

Serving then *routes* on this: ``checkpoints.explain_default_id`` prefers the
best-grounded scored entry, and the UI flags entries below
``EXPLAIN_GROUNDED_MIN``. This is measurement + routing only -- no training
recipe or corpus change.

Run (workspace root)::

    PYTHONPATH=chess-trainer python -m chess_trainer.explain_bench

Env knobs:
  EXPLAIN_BENCH_POSITIONS   pack positions to use (default 40)
  EXPLAIN_BENCH_SAMPLES     traces per position (default 3, like serving)
  EXPLAIN_BENCH_FORCE=1     re-score entries that already have explain_quality
  EXPLAIN_BENCH_ONLY=id,... limit to specific checkpoint ids
"""

from __future__ import annotations

import json
import os
import re
import statistics
import time
from datetime import datetime, timezone

import chess

from chess_trainer import checkpoints, chess_core, frozen_eval, run_status
from chess_trainer import verdict_tables
from chess_trainer.config import CONFIG

# Mirror the serving explain path: several sampled CoT traces at the CoT
# serving temperature (webapp EXPLAIN_SAMPLES / ENGINE_COT_TEMPERATURE).
BENCH_POSITIONS = int(os.environ.get("EXPLAIN_BENCH_POSITIONS", "40"))
BENCH_SAMPLES = int(os.environ.get("EXPLAIN_BENCH_SAMPLES", "3"))
BENCH_TEMPERATURE = float(os.environ.get("ENGINE_COT_TEMPERATURE", "0.5"))

TRANSCRIPT_DIR = os.path.join(CONFIG.data_dir, "runs", "explain_quality")
VERDICT_PATH = os.path.normpath(
    os.path.join(os.path.dirname(__file__), "..", "EXPLAIN_QUALITY.md")
)

# Annotator-waffle markers: unfalsifiable hedging that references the
# annotator's state of mind instead of the board. Case-insensitive, matched
# anywhere in the reasoning span. Deliberately conservative -- "maybe"/"perhaps"
# alone appear in genuine analysis ("... maybe Nf6 is met by e5") so we only
# count first-person uncertainty and filler.
_HEDGE_RE = re.compile(
    r"(?:\bi(?:'m| am)? not (?:really |quite |entirely )?sure\b"
    r"|\bi (?:have|had) no idea\b"
    r"|\bno idea what\b"
    r"|\bi (?:don't|do not) (?:really )?know\b"
    r"|\bnot sure what (?:i|to|we)\b"
    r"|\bi guess\b"
    r"|\bhopefully\b"
    r"|\bi suppose\b"
    r"|\bwhat (?:i|we) should be doing\b"
    r"|\bjust develop(?:ing)? (?:and|then) see\b"
    r"|\bwait and see\b"
    r"|\bsee what happens\b)",
    re.IGNORECASE,
)


def is_hedged(reasoning: str) -> bool:
    """True when a reasoning trace contains an annotator-waffle marker."""
    return bool(_HEDGE_RE.search(reasoning or ""))


def _reasoning_span(text: str) -> str:
    """The pre-``<move>`` reasoning span of a CoT completion."""
    return text.split("<move>")[0].strip()


def score_traces(rows: list[dict], groups: list[list[str]]) -> dict:
    """Pure scoring: pack rows + sampled completion groups -> quality metrics.

    ``groups[i]`` are the sampled texts for ``rows[i]``. Every trace is scored
    (serving shows a sampled trace, not just the greedy one).
    """
    g_ok = g_total = 0
    hedged = traces = 0
    reason_chars: list[int] = []
    for row, texts in zip(rows, groups):
        board = chess.Board(row["fen"])
        for t in texts:
            span = _reasoning_span(t)
            traces += 1
            reason_chars.append(len(span))
            ok, tot = frozen_eval.groundedness(span, board)
            g_ok += ok
            g_total += tot
            hedged += is_hedged(span)
    return {
        "grounded_claim_rate": (g_ok / g_total) if g_total else None,
        "grounded_claims": g_total,
        "avg_reason_chars": statistics.fmean(reason_chars) if reason_chars else 0.0,
        "hedging_rate": (hedged / traces) if traces else None,
        "traces": traces,
        "positions": len(rows),
        "samples_per_position": BENCH_SAMPLES,
        "temperature": BENCH_TEMPERATURE,
        "pack": frozen_eval.PACK_VERSION,
        "measured_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }


def _tinker_sample_fn(sampler_path: str):
    from chess_trainer.tinker_io import (batch_sample_moves,
                                         make_sampling_params,
                                         make_service_client)

    client = make_service_client().create_sampling_client(model_path=sampler_path)
    tokenizer = client.get_tokenizer()
    params = make_sampling_params(temperature=BENCH_TEMPERATURE, cot=True)

    def sample_fn(prompts: list[str], n: int) -> list[list[str]]:
        groups = batch_sample_moves(client, tokenizer, prompts, n, params)
        return [[s.text for s in g] for g in groups]

    return sample_fn


def bench_checkpoint(entry: dict, rows: list[dict]) -> dict:
    """Sample + score one checkpoint; returns the explain_quality dict."""
    prompts = [
        chess_core.render_prompt(chess.Board(r["fen"]), cot=True) for r in rows
    ]
    sample_fn = _tinker_sample_fn(entry["sampler_path"])
    groups = sample_fn(prompts, BENCH_SAMPLES)
    score = score_traces(rows, groups)

    # Keep raw transcripts next to the run docs so the verdict is auditable.
    os.makedirs(TRANSCRIPT_DIR, exist_ok=True)
    tpath = os.path.join(TRANSCRIPT_DIR, f"{entry['id']}.jsonl")
    with open(tpath, "w") as f:
        for row, texts in zip(rows, groups):
            board = chess.Board(row["fen"])
            for t in texts:
                span = _reasoning_span(t)
                ok, tot = frozen_eval.groundedness(span, board)
                f.write(json.dumps({
                    "fen": row["fen"],
                    "reasoning": span,
                    "grounded_ok": ok,
                    "grounded_total": tot,
                    "hedged": is_hedged(span),
                }, allow_nan=False) + "\n")
    score["transcripts"] = os.path.relpath(tpath, CONFIG.data_dir)
    return score


def _fleet(only: set[str] | None) -> list[dict]:
    """Explain-capable, served, tinker-sampled registry entries to score."""
    out = []
    for e in checkpoints.list_checkpoints():
        if only and e["id"] not in only:
            continue
        if not checkpoints.is_explain_capable(e):
            continue
        path = str(e.get("sampler_path") or "")
        if not path.startswith("tinker://"):
            print(f"[explain_bench] skip {e['id']}: non-tinker path ({path.split('://')[0]}://)")
            continue
        out.append(e)
    return out


def main() -> None:
    force = os.environ.get("EXPLAIN_BENCH_FORCE", "0") == "1"
    only_env = os.environ.get("EXPLAIN_BENCH_ONLY", "").strip()
    only = {s.strip() for s in only_env.split(",") if s.strip()} or None

    pack = frozen_eval.load_pack(frozen_eval.build_pack())
    rows = pack[:BENCH_POSITIONS]
    fleet = _fleet(only)
    if not fleet:
        raise SystemExit("explain_bench: no eligible checkpoints to score.")

    rs = run_status.RunStatus(
        os.environ.get("RUN_ID", "explain_bench"), kind="bench",
        total_steps=len(fleet), positions=len(rows),
        samples=BENCH_SAMPLES, temperature=BENCH_TEMPERATURE,
    )
    results: dict[str, dict] = {}
    try:
        for i, entry in enumerate(fleet):
            cid = entry["id"]
            existing = (entry.get("metrics") or {}).get("explain_quality")
            if existing and not force:
                print(f"[explain_bench] {cid}: already scored "
                      f"(grounded {existing.get('grounded_claim_rate')}); skipping.")
                results[cid] = existing
                rs.update(step=i + 1, phase=f"skip {cid}", force=True)
                continue
            print(f"[explain_bench] scoring {cid} ({entry.get('stage')}) ...")
            t0 = time.time()
            score = bench_checkpoint(entry, rows)
            checkpoints.merge_metrics(cid, {"explain_quality": score})
            results[cid] = score
            print(f"[explain_bench] {cid}: grounded="
                  f"{score['grounded_claim_rate']} hedging={score['hedging_rate']} "
                  f"chars={score['avg_reason_chars']:.0f} ({time.time()-t0:.0f}s)")
            rs.update(step=i + 1, phase=f"scored {cid}", force=True)
            run_status.append_bench(rs.run, {"checkpoint": cid, **{
                k: v for k, v in score.items() if k != "transcripts"}})
        _write_verdict(results)
        rs.finish(note=f"scored {len(results)} checkpoints")
    except BaseException as e:
        rs.fail(str(e))
        raise


def _write_verdict(results: dict[str, dict]) -> None:
    """Human-readable verdict doc: ranking table + sample transcripts."""
    thr = checkpoints.explain_grounded_min()
    default = checkpoints.explain_default_id()
    lines = [
        "# Explanation quality across the dual-format fleet",
        "",
        f"Measured by `chess_trainer.explain_bench` on the frozen pack "
        f"(`{frozen_eval.PACK_VERSION}`, {BENCH_POSITIONS} positions × "
        f"{BENCH_SAMPLES} sampled traces @ T={BENCH_TEMPERATURE}, the serving "
        "explain policy). Groundedness is the scripted piece-on-square check; "
        "hedging is the annotator-waffle marker share. Never judged by legal "
        "rate alone.",
        "",
        f"Flag threshold: grounded-claim rate < {thr:.2f} "
        "(`EXPLAIN_GROUNDED_MIN`). The explain default auto-pick now prefers "
        f"the best-grounded scored entry — currently **{default}**.",
        "",
        "| checkpoint | grounded claims | hedging | avg reason chars | verdict |",
        "|---|---|---|---|---|",
    ]
    ranked = sorted(
        results.items(),
        key=lambda kv: -(kv[1].get("grounded_claim_rate") or 0.0),
    )
    for cid, s in ranked:
        g = s.get("grounded_claim_rate")
        h = s.get("hedging_rate")
        verdict = (
            "no claims to check" if g is None
            else "flagged (waffle)" if g < thr
            else "explains"
        )
        g_cell = "—" if g is None else f"{g:.0%} ({s.get('grounded_claims')} claims)"
        h_cell = "—" if h is None else f"{h:.0%}"
        lines.append(
            f"| `{cid}` | {g_cell} | {h_cell} | "
            f"{s.get('avg_reason_chars', 0):.0f} | {verdict} |"
        )
    lines += ["", "## Sample transcripts", ""]
    for cid, s in ranked:
        tpath = os.path.join(CONFIG.data_dir, s.get("transcripts") or "")
        lines.append(f"### `{cid}`")
        lines.append("")
        picked = 0
        if s.get("transcripts") and os.path.exists(tpath):
            for line in open(tpath):
                rec = json.loads(line)
                if not rec["reasoning"]:
                    continue
                lines.append(
                    f"> {rec['reasoning'][:400]}\n>\n"
                    f"> — grounded {rec['grounded_ok']}/{rec['grounded_total']}"
                    f"{', hedged' if rec['hedged'] else ''} "
                    f"(`{rec['fen']}`)"
                )
                lines.append("")
                picked += 1
                if picked >= 2:
                    break
        if picked == 0:
            lines.append("_(no non-empty reasoning traces)_")
            lines.append("")
    verdict_tables.write(VERDICT_PATH, "\n".join(lines) + "\n")
    print(f"[explain_bench] verdict written to {VERDICT_PATH}")


if __name__ == "__main__":
    main()
