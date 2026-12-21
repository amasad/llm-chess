"""
opus_cot_probe -- Stage 0: can a chess-*playing* frontier model out-write human commentary?
===========================================================================================

Task #427. The ~8% grounded CoT blend is the proven terse-strength regularizer
and human commentary (``commentary_cot_cp15_v5``) is the reigning source: it beat
the gpt frontier slice beyond noise, while three frontier arms (rich, strict,
condensed -- all written by ``gpt-5.6-sol``) failed the grade. The new fact is
that Claude Opus 5 plays real chess in the arena, and *none* of the failed
generators could play at all. Hypothesis: a model that genuinely evaluates
positions writes reasoning that derives the move instead of describing it.

This module is the cheap kill gate that fires before any generation or training
money is committed. It is deliberately **paired**: Opus writes traces on the very
positions commentary v5 already covers, so both sources are graded by the same
Stockfish search on the same boards, and the comparison cannot be confounded by
position difficulty or by how the two corpora sample the game tree.

What it measures
----------------
* **Keep rate / economics** -- share of positions where Opus's own move is legal
  and within ``cp<=15`` of Stockfish's best (the standard rejection gate), the
  real OpenRouter bill, ``$/kept trace``, and what that projects to at slice
  scale. Acceptance decays with depth, so this is measured on commentary's real
  ply distribution, never on openings.
* **Paired move quality (ungated)** -- the cp loss of Opus's *first-attempt*
  move next to the cp loss of the human's annotated move on the same board.
  Acceptance filtering hides this, which is why every attempt is recorded.
* **Trace quality** -- ``explain_bench.score_traces`` (grounded-claim rate,
  reasoning length, hedging) over both sources' prose on the same positions.
  Commentary's known weakness is annotator waffle; the frontier lane's known
  weakness is prose written *about* a move it did not derive.

The decision rule is pre-registered below in :data:`GATES` and applied by
:func:`decide` -- the tolerances are ``cot_guard``'s own noise bands, so "match"
means the same thing here as it does when a continuation is gated.

Run (workspace root; resumable -- each phase caches, re-running continues)::

    PYTHONPATH=chess-trainer python -u -m chess_trainer.opus_cot_probe

Env (all defaulted):
  OPUS_PROBE_MODEL      anthropic/claude-opus-5   generator (OpenRouter id)
  OPUS_PROBE_EFFORT     low        reasoning effort (the only strength knob)
  OPUS_PROBE_POSITIONS  175        positions to probe
  OPUS_PROBE_BASELINE   commentary_cot_cp15_v5    slice to pair against
  OPUS_PROBE_SEED       427        position sample seed
  OPUS_PROBE_BATCH      60         positions per resumable generation batch
  OPUS_PROBE_WORKERS    12         concurrent generator calls
  OPUS_PROBE_SF_POOL    8          Stockfish processes for position analysis
  COT_FRONTIER_ATTEMPTS 2          rejection-sampling rounds
  COT_FRONTIER_MAX_CP_LOSS 15      acceptance gate (matches the commentary gate)
  COT_FRONTIER_DEPTH    12         grading depth (matches the commentary gate)
"""

from __future__ import annotations

import json
import os
import random
import statistics
import time

import chess

# Acceptance/grading knobs are read from the environment by the shared
# pipeline, so they are set (not overridden) before it is imported.
os.environ.setdefault("COT_FRONTIER_MAX_CP_LOSS", "15")
os.environ.setdefault("COT_FRONTIER_ATTEMPTS", "2")
os.environ.setdefault("COT_FRONTIER_DEPTH", "12")
os.environ.setdefault("COT_FRONTIER_TOP_K", "5")

from chess_trainer import cot_frontier_pipeline as fp
from chess_trainer import dataset_registry, decision_split
from chess_trainer import explain_bench
from chess_trainer import stockfish_engine as sf
from chess_trainer.config import CONFIG

ART = "chess-trainer/artifacts"
RESEARCH = "chess-trainer/docs/research"

MODEL = os.environ.get("OPUS_PROBE_MODEL", "anthropic/claude-opus-5")
EFFORT = os.environ.get("OPUS_PROBE_EFFORT", "low")
N_POSITIONS = int(os.environ.get("OPUS_PROBE_POSITIONS", "175"))
BASELINE_KEY = os.environ.get("OPUS_PROBE_BASELINE", "commentary_cot_cp15_v5")
SEED = int(os.environ.get("OPUS_PROBE_SEED", "427"))
BATCH = int(os.environ.get("OPUS_PROBE_BATCH", "60"))
WORKERS = int(os.environ.get("OPUS_PROBE_WORKERS", "12"))
SF_POOL = int(os.environ.get("OPUS_PROBE_SF_POOL", "8"))
# Reasoning models spend this budget on hidden thinking first: too small a cap
# and the whole reply is thinking with no visible trace ("starved"), which reads
# as an illegal move and would libel the model. High effort needs headroom.
MAX_TOKENS = int(os.environ.get("OPUS_PROBE_MAX_TOKENS", "2000"))
# Mate scores are worth thousands of centipawns; a couple of missed forced mates
# would otherwise set the mean single-handedly. Cap for the headline statistic.
CP_CAP = int(os.environ.get("OPUS_PROBE_CP_CAP", "300"))
DEPTH = int(os.environ["COT_FRONTIER_DEPTH"])
MAX_CP = int(os.environ["COT_FRONTIER_MAX_CP_LOSS"])
TOP_K = int(os.environ["COT_FRONTIER_TOP_K"])

# Generator-setting arms share the cached positions (so every arm is paired
# against commentary *and* against each other) but never share output files.
ARM = os.environ.get("OPUS_PROBE_ARM", "").strip()
_SUFFIX = f"_{ARM}" if ARM else ""

BASELINE_JSONL = f"{ART}/opus_probe_baseline.jsonl"
POSITIONS_PATH = f"{ART}/opus_probe_positions.json"
RECORDS_PATH = f"{ART}/opus_probe_records{_SUFFIX}.jsonl"
USAGE_PATH = f"{ART}/opus_probe_usage{_SUFFIX}.json"
TRACES_PATH = f"{ART}/opus_probe_traces{_SUFFIX}.jsonl"
RESULTS_PATH = f"{RESEARCH}/opus_cot_probe{_SUFFIX}.json"
NOTE_PATH = f"{RESEARCH}/OPUS_COT_PROBE{_SUFFIX.upper()}.md"

# Slice scales the go/kill note prices out: the 8%-of-400k target and the
# 12,273-row scale at which the cot_ab campaign originally proved the CoT
# regularizer (the plan's fallback if the full slice is not affordable).
SLICE_SCALES = (32000, 12273, 3200)

# --------------------------------------------------------------------------- #
# Pre-registered decision rule (written before any number was seen).
#
# Tolerances are cot_guard's own bands -- grounded-claim rate 10pp, regret 25cp
# -- so "matches commentary" means here exactly what it means when a CoT
# continuation is gated against its parent.
# --------------------------------------------------------------------------- #
GATES = {
    "grounded_tolerance": 0.10,   # cot_guard.GROUNDED_DROP
    "regret_tolerance_cp": 25.0,  # cot_guard.REGRET_RISE_CP
    # A generator handed the full legal-move list that still cannot pick from it
    # is not a trace source, whatever its prose looks like.
    "min_legal_rate": 0.90,
    # Stage-1 affordability: the note reports GO only if some scale in
    # SLICE_SCALES fits this cap.
    "stage1_budget_usd": float(os.environ.get("OPUS_PROBE_STAGE1_BUDGET_USD", "250")),
}


# --------------------------------------------------------------------------- #
# small IO helpers
# --------------------------------------------------------------------------- #
def _read_jsonl(path: str) -> list[dict]:
    if not os.path.exists(path):
        return []
    out = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line:
                out.append(json.loads(line))
    return out


def _append_jsonl(path: str, rows: list[dict]) -> None:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "a") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
        f.flush()


_USAGE_KEYS = ("calls", "input_tokens", "output_tokens", "reasoning_tokens", "cost_usd")


def _load_usage() -> dict:
    """Cumulative generator spend across (possibly resumed) probe runs."""
    if os.path.exists(USAGE_PATH):
        with open(USAGE_PATH) as f:
            return json.load(f)
    return {k: 0 for k in _USAGE_KEYS}


def _save_usage(session: dict, base: dict) -> dict:
    """Persist ``base + session`` spend. ``session`` is this process's running total."""
    total = {k: (base.get(k, 0) or 0) + (session.get(k, 0) or 0) for k in _USAGE_KEYS}
    _write_json(USAGE_PATH, total)
    return total


def _write_json(path: str, obj: dict) -> None:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=2, allow_nan=False)
    os.replace(tmp, path)


# --------------------------------------------------------------------------- #
# Phase 1 -- positions: commentary's own boards, re-graded by our Stockfish
# --------------------------------------------------------------------------- #
def _load_baseline_rows() -> list[dict]:
    """The registry's commentary slice, pulled from object storage if needed."""
    if not os.path.exists(BASELINE_JSONL):
        meta = BASELINE_JSONL.replace(".jsonl", ".meta.json")
        dataset_registry.pull(BASELINE_KEY, BASELINE_JSONL, meta)
    if not os.path.exists(BASELINE_JSONL):
        raise SystemExit(
            f"Baseline slice {BASELINE_KEY!r} could not be pulled from the "
            "dataset registry; the probe must pair against the real slice."
        )
    return _read_jsonl(BASELINE_JSONL)


def build_positions() -> list[dict]:
    """Sample commentary positions and attach Stockfish's top-K + the human's cp loss.

    Cached: the analysis is the slow part and every later phase reads it."""
    if os.path.exists(POSITIONS_PATH):
        with open(POSITIONS_PATH) as f:
            cached = json.load(f)
        if cached.get("key") == BASELINE_KEY and cached.get("seed") == SEED \
                and len(cached.get("positions", [])) >= N_POSITIONS:
            print(f"positions: reusing {len(cached['positions'])} cached")
            return cached["positions"][:N_POSITIONS]

    rows = _load_baseline_rows()
    print(f"positions: {BASELINE_KEY} has {len(rows):,} rows")
    rng = random.Random(SEED)
    # Oversample: a few rows will be unusable (game already over, annotated move
    # not legal in the stored FEN).
    picks = rng.sample(rows, min(len(rows), int(N_POSITIONS * 1.3)))

    boards, keep = [], []
    for row in picks:
        try:
            board = chess.Board(row["fen"])
        except ValueError:
            continue
        move = chess.Move.from_uci(row["best_move"])
        if board.is_game_over() or move not in board.legal_moves:
            continue
        boards.append(board)
        keep.append((row, board, move))
        if len(keep) >= N_POSITIONS:
            break

    print(f"positions: analysing {len(boards)} boards at depth {DEPTH} "
          f"(multipv {TOP_K}, {SF_POOL} engines)", flush=True)
    t0 = time.time()
    with sf.EnginePool(size=SF_POOL) as pool:
        scored_all = pool.top_moves_many(boards, depth=DEPTH, k=TOP_K)
        # The human's move is usually in the top-K (the slice gated at cp<=15);
        # the rest need one direct evaluation of the resulting position.
        misses, miss_boards = [], []
        for i, ((row, board, move), scored) in enumerate(zip(keep, scored_all)):
            if scored and not any(s.move == move for s in scored):
                after = board.copy()
                after.push(move)
                misses.append(i)
                miss_boards.append(after)
        miss_cp = pool.evaluate_many(miss_boards, depth=DEPTH) if miss_boards else []
    miss_by_index = dict(zip(misses, miss_cp))
    print(f"positions: analysis took {time.time() - t0:.0f}s "
          f"({len(misses)} human moves outside top-{TOP_K})")

    out: list[dict] = []
    for i, ((row, board, move), scored) in enumerate(zip(keep, scored_all)):
        if not scored:
            continue
        best_cp = scored[0].cp
        if i in miss_by_index:
            human_cp_loss = max(0, best_cp - (-miss_by_index[i]))
        else:
            human_cp_loss = max(
                0, best_cp - next(s.cp for s in scored if s.move == move))
        out.append({
            "fen": row["fen"],
            "ply": row.get("ply", 0),
            "scored": [{"uci": s.move.uci(), "cp": s.cp} for s in scored],
            "best_cp": best_cp,
            "human_move": move.uci(),
            "human_cp_loss": human_cp_loss,
            "human_completion": row["completion"],
        })
    _write_json(POSITIONS_PATH, {"key": BASELINE_KEY, "seed": SEED,
                                 "depth": DEPTH, "top_k": TOP_K,
                                 "positions": out})
    print(f"positions: cached {len(out)} to {POSITIONS_PATH}")
    return out


# --------------------------------------------------------------------------- #
# Phase 2 -- generation: Opus writes traces on those exact positions
# --------------------------------------------------------------------------- #
def _as_pipeline_positions(entries: list[dict]):
    """Rehydrate cached JSON into the pipeline's ``(board, scored, best_cp, ply)``."""
    out = []
    for e in entries:
        board = chess.Board(e["fen"])
        scored = [sf.ScoredMove(move=chess.Move.from_uci(s["uci"]), cp=s["cp"])
                  for s in e["scored"]]
        out.append((board, scored, e["best_cp"], e["ply"]))
    return out


def generate(entries: list[dict]) -> dict:
    """Run the standard rejection-sampling pipeline over ``entries``.

    Batched and append-only so an interrupted probe resumes where it stopped
    instead of paying twice for the same positions."""
    done = {r["fen"] for r in _read_jsonl(RECORDS_PATH) if r.get("batch_done")}
    todo = [e for e in entries if e["fen"] not in done]
    print(f"generate: {len(todo)} positions to sample "
          f"({len(entries) - len(todo)} already done)", flush=True)
    if not todo:
        return _load_usage()

    base_usage = _load_usage()
    sampler = fp.make_frontier_sampler(MODEL, workers=WORKERS, reasoning_effort=EFFORT,
                                       max_output_tokens=MAX_TOKENS)
    with sf.open_engine() as engine:
        for start in range(0, len(todo), BATCH):
            chunk = todo[start:start + BATCH]
            records: list[dict] = []
            accepted = fp.generate_frontier_examples(
                engine, CONFIG, SEED, set(), sampler,
                positions=_as_pipeline_positions(chunk),
                records=records,
            )
            for r in records:
                r["batch_done"] = True
            _append_jsonl(RECORDS_PATH, records)
            _append_jsonl(TRACES_PATH, [json.loads(ex.to_json()) for ex in accepted])
            total = _save_usage(dict(getattr(sampler, "usage", {})), base=base_usage)
            print(f"generate: batch {start // BATCH + 1} -> "
                  f"{len(accepted)}/{len(chunk)} accepted, "
                  f"${total['cost_usd']:.2f} spent (probe total)", flush=True)
    return _load_usage()


# --------------------------------------------------------------------------- #
# Phase 3 -- the paired offline grade
# --------------------------------------------------------------------------- #
def _mean(xs) -> float | None:
    xs = [x for x in xs if x is not None]
    return statistics.fmean(xs) if xs else None


def _median(xs) -> float | None:
    xs = [x for x in xs if x is not None]
    return statistics.median(xs) if xs else None


def grade(entries: list[dict], usage: dict) -> dict:
    """Pair Opus's traces against commentary's on the same boards."""
    by_fen = {e["fen"]: e for e in entries}
    records = [r for r in _read_jsonl(RECORDS_PATH) if r["fen"] in by_fen]
    traces = [t for t in _read_jsonl(TRACES_PATH) if t["fen"] in by_fen]
    # The first attempt is the honest sample of the generator's move quality:
    # later rounds only exist for positions the gate already rejected.
    first = {}
    for r in records:
        if r["round"] < first.get(r["fen"], {"round": 99})["round"]:
            first[r["fen"]] = r
    probed = sorted(first)
    accepted_fens = {t["fen"] for t in traces}

    # -- move quality, ungated: Opus's first attempt vs the human's annotation -- #
    opus_first_cp = [first[f]["cp_loss"] for f in probed if first[f]["legal"]]
    paired = [(first[f]["cp_loss"], by_fen[f]["human_cp_loss"])
              for f in probed if first[f]["legal"]]
    human_all_cp = [by_fen[f]["human_cp_loss"] for f in probed]
    cap = lambda c: min(c, CP_CAP)  # noqa: E731
    # A reply that spends its whole budget on hidden reasoning comes back empty.
    # That is a harness/token-budget failure, not an illegal move: count it apart
    # so a too-small budget can never be read as the model playing badly.
    starved = sum(1 for f in probed if not (first[f].get("text") or "").strip())
    move = {
        "positions_probed": len(probed),
        "legal_rate": round(sum(first[f]["legal"] for f in probed) / max(1, len(probed)), 4),
        "starved_rate": round(starved / max(1, len(probed)), 4),
        "legal_rate_of_answered": round(
            sum(first[f]["legal"] for f in probed) / max(1, len(probed) - starved), 4),
        "opus_mean_cp_loss": _mean(opus_first_cp),
        "opus_median_cp_loss": _median(opus_first_cp),
        "opus_mean_cp_loss_capped": _mean([cap(c) for c in opus_first_cp]),
        "human_mean_cp_loss": _mean(human_all_cp),
        "human_median_cp_loss": _median(human_all_cp),
        "human_mean_cp_loss_capped": _mean([cap(c) for c in human_all_cp]),
        "cp_cap": CP_CAP,
        "paired_positions": len(paired),
        "paired_mean_regret_delta_cp": (
            _mean([o - h for o, h in paired]) if paired else None),
        "paired_mean_regret_delta_cp_capped": (
            _mean([cap(o) - cap(h) for o, h in paired]) if paired else None),
        # Task #449: never state a paired regret mean without its shape --
        # median + better/worse/tied of the changed decisions, warning on a
        # near-even split (delta = opus - human, negative = Opus better).
        "paired_changed_decisions": decision_split.split_paired_deltas(
            [o - h for o, h in paired if o != h]),
        "opus_within_gate_rate": (
            round(sum(1 for c in opus_first_cp if c <= MAX_CP) / max(1, len(probed)), 4)),
        "keep_rate": round(len(accepted_fens) / max(1, len(probed)), 4),
        "keep_rate_first_round": round(
            sum(1 for f in probed if first[f]["accepted"]) / max(1, len(probed)), 4),
    }

    # -- trace quality: same scorer, same positions, both sources -------------- #
    def _score(pairs: list[tuple[str, str]]) -> dict:
        rows = [{"fen": fen} for fen, _ in pairs]
        groups = [[text] for _, text in pairs]
        s = explain_bench.score_traces(rows, groups)
        return {k: s[k] for k in ("grounded_claim_rate", "grounded_claims",
                                  "avg_reason_chars", "hedging_rate", "traces")}

    opus_pairs = [(t["fen"], t["completion"]) for t in traces]
    human_same = [(f, by_fen[f]["human_completion"]) for f in sorted(accepted_fens)]
    human_all = [(f, by_fen[f]["human_completion"]) for f in probed]
    prose = {
        "opus_kept": _score(opus_pairs) if opus_pairs else None,
        "human_same_positions": _score(human_same) if human_same else None,
        "human_all_probed": _score(human_all) if human_all else None,
    }

    # -- economics ------------------------------------------------------------ #
    kept = len(accepted_fens)
    cost = float(usage.get("cost_usd") or 0.0)
    per_kept = (cost / kept) if kept else None
    econ = {
        "model": MODEL,
        "reasoning_effort": EFFORT,
        "calls": usage.get("calls"),
        "input_tokens": usage.get("input_tokens"),
        "output_tokens": usage.get("output_tokens"),
        "reasoning_tokens": usage.get("reasoning_tokens"),
        "cost_usd": round(cost, 4),
        "kept_traces": kept,
        "usd_per_kept_trace": round(per_kept, 5) if per_kept else None,
        "projected_usd": {str(n): (round(per_kept * n, 2) if per_kept else None)
                          for n in SLICE_SCALES},
    }
    return {"move_quality": move, "trace_quality": prose, "economics": econ}


def decide(result: dict) -> dict:
    """Apply the pre-registered gates. Returns the verdict block."""
    move, prose, econ = (result["move_quality"], result["trace_quality"],
                         result["economics"])
    checks: list[dict] = []

    legal_ok = (move["legal_rate"] or 0) >= GATES["min_legal_rate"]
    checks.append({
        "gate": "legality",
        "detail": f"first-attempt legal rate {move['legal_rate']:.1%} "
                  f"(floor {GATES['min_legal_rate']:.0%})",
        "pass": legal_ok,
    })

    # Gate on the capped delta: a handful of missed forced mates (cp loss in the
    # thousands) otherwise decide the gate by themselves. Capping is the reading
    # most favourable to the generator, and the raw delta is reported alongside.
    delta = move["paired_mean_regret_delta_cp_capped"]
    raw = move["paired_mean_regret_delta_cp"]
    regret_ok = delta is not None and delta <= GATES["regret_tolerance_cp"]
    checks.append({
        "gate": "paired move quality",
        "detail": f"Opus - human mean cp loss = {delta:+.1f}cp capped at "
                  f"{move['cp_cap']}cp ({raw:+.1f}cp raw) on "
                  f"{move['paired_positions']} paired positions "
                  f"(tolerance +{GATES['regret_tolerance_cp']:.0f}cp)"
                  if delta is not None else "no paired positions",
        "pass": bool(regret_ok),
    })

    o = (prose.get("opus_kept") or {}).get("grounded_claim_rate")
    h = (prose.get("human_same_positions") or {}).get("grounded_claim_rate")
    grounded_ok = o is not None and h is not None and o >= h - GATES["grounded_tolerance"]
    checks.append({
        "gate": "grounded-claim rate",
        "detail": (f"Opus {o:.1%} vs commentary {h:.1%} on the same positions "
                   f"(tolerance -{GATES['grounded_tolerance']:.0%})"
                   if o is not None and h is not None else "not measurable"),
        "pass": bool(grounded_ok),
    })

    per_kept = econ["usd_per_kept_trace"]
    affordable = [n for n in SLICE_SCALES
                  if per_kept and per_kept * n <= GATES["stage1_budget_usd"]]
    checks.append({
        "gate": "stage-1 affordability",
        "detail": (f"${per_kept:.4f}/kept trace -> "
                   + ", ".join(f"{n:,} rows ${per_kept * n:,.0f}" for n in SLICE_SCALES)
                   + f" (cap ${GATES['stage1_budget_usd']:,.0f})")
        if per_kept else "no kept traces",
        "pass": bool(affordable),
    })

    return {
        "gates": GATES,
        "checks": checks,
        "largest_affordable_scale": max(affordable) if affordable else None,
        "decision": "GO" if all(c["pass"] for c in checks) else "KILL",
    }


# --------------------------------------------------------------------------- #
# Report
# --------------------------------------------------------------------------- #
def _pct(x) -> str:
    return "n/a" if x is None else f"{x:.1%}"


def _cp(x) -> str:
    return "n/a" if x is None else f"{x:.1f}"


def write_note(result: dict) -> None:
    move, prose, econ = (result["move_quality"], result["trace_quality"],
                         result["economics"])
    v = result["verdict"]
    ok = {True: "PASS", False: "FAIL"}
    lines = [
        "# Stage 0 probe -- Claude Opus 5 vs human commentary as the CoT slice",
        "",
        f"*Task #427. Generated {result['measured_at']}.*",
        "",
        f"**Decision: {v['decision']}**"
        + (f" -- largest affordable stage-1 scale: {v['largest_affordable_scale']:,} rows."
           if v["largest_affordable_scale"] else " -- no affordable stage-1 scale."),
        "",
        "## What was compared",
        "",
        f"{move['positions_probed']} positions sampled (seed {SEED}) from "
        f"`{BASELINE_KEY}`, the reigning CoT source. Opus wrote a trace for each "
        "through the unchanged frontier pipeline -- same grounded prompt (FEN, "
        "ASCII board, history, full legal-move list; no engine answer revealed), "
        f"same rejection gate (legal and cp<={MAX_CP} at depth {DEPTH}), same "
        "acceptance code. Because both sources are graded on the *same boards* by "
        "the same search, the comparison is paired: no position-difficulty or "
        "sampling confound.",
        "",
        "## Move quality (ungated -- what acceptance filtering hides)",
        "",
        "| Metric | Opus 5 | Commentary v5 |",
        "|---|---|---|",
        f"| First-attempt legal rate | {_pct(move['legal_rate'])} | 100% (annotated) |",
        f"| ... of replies that answered at all | {_pct(move['legal_rate_of_answered'])} | -- |",
        f"| Empty replies (budget spent on hidden reasoning) | {_pct(move['starved_rate'])} | -- |",
        f"| Mean cp loss (capped at {move['cp_cap']}) | {_cp(move['opus_mean_cp_loss_capped'])} "
        f"| {_cp(move['human_mean_cp_loss_capped'])} |",
        f"| Mean cp loss (raw, mate scores included) | {_cp(move['opus_mean_cp_loss'])} "
        f"| {_cp(move['human_mean_cp_loss'])} |",
        f"| Median cp loss | {_cp(move['opus_median_cp_loss'])} | {_cp(move['human_median_cp_loss'])} |",
        f"| Share within the cp<={MAX_CP} gate | {_pct(move['opus_within_gate_rate'])} | 100% (gate) |",
        "",
        f"Paired difference on the {move['paired_positions']} positions where Opus "
        f"produced a legal first move: **{_cp(move['paired_mean_regret_delta_cp_capped'])}cp** "
        f"capped at {move['cp_cap']}cp, {_cp(move['paired_mean_regret_delta_cp'])}cp raw "
        "(Opus minus human; negative = Opus picked stronger moves). The gate reads the "
        "capped figure -- the reading most favourable to Opus -- because a few missed "
        "forced mates otherwise decide it by themselves.",
        "",
        f"Keep rate: **{_pct(move['keep_rate'])}** overall "
        f"({_pct(move['keep_rate_first_round'])} on the first attempt).",
        "",
        "## Trace quality (same scorer, same positions)",
        "",
        "| Metric | Opus 5 (kept) | Commentary v5 (same positions) | Commentary v5 (all probed) |",
        "|---|---|---|---|",
    ]

    def _cell(block, key, fmt):
        if not block or block.get(key) is None:
            return "n/a"
        return fmt(block[key])

    for label, key, fmt in [
        ("Grounded-claim rate", "grounded_claim_rate", _pct),
        ("Grounded claims counted", "grounded_claims", lambda x: f"{x:,}"),
        ("Avg reasoning chars", "avg_reason_chars", lambda x: f"{x:.0f}"),
        ("Hedging rate", "hedging_rate", _pct),
        ("Traces scored", "traces", lambda x: f"{x:,}"),
    ]:
        lines.append(
            f"| {label} | {_cell(prose.get('opus_kept'), key, fmt)} "
            f"| {_cell(prose.get('human_same_positions'), key, fmt)} "
            f"| {_cell(prose.get('human_all_probed'), key, fmt)} |")

    lines += [
        "",
        "## Economics",
        "",
        f"- Model `{econ['model']}` at reasoning effort `{econ['reasoning_effort']}`",
        f"- {econ['calls']} calls, {econ['input_tokens']:,} in / "
        f"{econ['output_tokens']:,} out tokens "
        f"({econ['reasoning_tokens']:,} of them hidden reasoning)",
        f"- **${econ['cost_usd']:.2f} total, ${econ['usd_per_kept_trace']:.4f} per kept trace**"
        if econ["usd_per_kept_trace"] else f"- ${econ['cost_usd']:.2f} total, no kept traces",
        "- Projected slice cost: "
        + ", ".join(f"{int(n):,} rows ${c:,.0f}" if c else f"{int(n):,} rows n/a"
                    for n, c in econ["projected_usd"].items()),
        "",
        "## Pre-registered gates",
        "",
        "| Gate | Result | Detail |",
        "|---|---|---|",
    ]
    for c in v["checks"]:
        lines.append(f"| {c['gate']} | {ok[c['pass']]} | {c['detail']} |")
    lines += [
        "",
        "Tolerances are `cot_guard`'s own noise bands (grounded-claim rate 10pp, "
        "regret 25cp), so \"matches commentary\" means the same thing here as it "
        "does when a CoT continuation is gated against its parent.",
        "",
        "## What this can and cannot settle",
        "",
        "It settles whether Opus can *produce* the slice: legal picks from the "
        "supplied move list, move strength at least as good as a human annotator's "
        "on the same board, prose at least as grounded, at a price that buys a "
        "slice. It cannot settle whether the slice *trains* better -- the three "
        "failed gpt arms all looked reasonable offline too, which is why the "
        "training A/B (stage 2) remains the real gate.",
        "",
    ]
    os.makedirs(os.path.dirname(NOTE_PATH), exist_ok=True)
    with open(NOTE_PATH, "w") as f:
        f.write("\n".join(lines))
    print(f"wrote {NOTE_PATH}")


def main() -> dict:
    entries = build_positions()
    usage = generate(entries)
    result = grade(entries, usage)
    result["verdict"] = decide(result)
    result["measured_at"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    result["baseline_key"] = BASELINE_KEY
    result["seed"] = SEED
    _write_json(RESULTS_PATH, result)
    write_note(result)
    print(json.dumps(result["verdict"], indent=2))
    return result


if __name__ == "__main__":
    main()
