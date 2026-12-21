"""
search_probe -- Stage-0: can the model rate its *opponent's* replies?
---------------------------------------------------------------------

Task #439, step 1. Two-ply search values a candidate by what the model, playing
the opponent, says it would do in the resulting position. If the model ranks
opponent replies near chance, searching over its opinions amplifies noise --
the learned-value lane already closed once for exactly that reason -- so the
lane gets a cheap offline probe with a **pre-registered floor** before any
serving code is trusted with a game.

Pre-registration lives in ``docs/research/SEARCH_TWO_PLY_DESIGN.md`` section 3
and is restated in :data:`GATES` below. It was written before this ran.

What it measures, on held-out positions from the frozen eval pack
(``r1z2_evalpack_v1``: every legal move's mover-view centipawn eval cached at
depth 12):

1. **Own-move ranking** -- the model echo-scores every legal root move; how
   often is its top pick Stockfish's, and how much centipawn regret does it
   carry, against a uniformly-random-move baseline on the same positions.
2. **Reply ranking** -- for each of the top ``PROBE_CANDIDATES`` root moves we
   push the move and let the same model score the *opponent's* legal replies,
   graded against a fresh depth-12 label of that reply position. Same three
   statistics, so reply quality can be read next to own-move quality.
3. **Threat-term signal** -- every pre-listed threat variant
   (:data:`search.THREAT_VARIANTS`) against the candidate's true regret, as a
   within-position Kendall tau averaged over positions with a position
   bootstrap CI.
4. **Offline policy simulation** -- because the pack caches ground truth for
   the root moves, the search pick and the one-ply pick can be compared
   directly for every (variant, lambda, K), at zero extra model cost. This is
   what picks the knobs the ladder arm plays.

Everything is resumable: per-position records append to a JSONL sidecar and
Stockfish reply labels are cached by FEN, so an interrupted run replays
neither. That is what makes it safe to run in the foreground in short chunks
(the workflow slots are all taken, and this is a ~20-minute job, not a
multi-hour campaign)::

    PYTHONPATH=chess-trainer python -m chess_trainer.search_probe
    # interrupted? just run it again -- it resumes and re-aggregates.

Env:
  SEARCH_PROBE_CHECKPOINT_ID  registry id to probe (default: the pinned default)
  SEARCH_PROBE_POSITIONS      held-out positions to use (default 80)
  SEARCH_PROBE_CANDIDATES     root candidates expanded per position (default 5)
  SEARCH_PROBE_DEPTH          Stockfish depth for reply labels (default: pack depth)
  SEARCH_PROBE_WORKERS        engine workers (default: cores - 1)
  RUN_ID                      run-status doc (default search_probe_<ckpt>)

Outputs:
  artifacts/runs/search_probe.jsonl              per-position records (append-only)
  artifacts/runs/search_probe_labels.jsonl       depth-12 reply labels, by FEN
  docs/research/search_probe_results.json        aggregated metrics + gate calls
"""

from __future__ import annotations

import itertools
import json
import math
import os
import random
import statistics
from concurrent.futures import ThreadPoolExecutor

import chess

from chess_trainer import checkpoints, chess_core, decision_split, frozen_eval, search
from chess_trainer import stockfish_engine as sf
from chess_trainer.run_status import RunStatus

ART = os.path.join("chess-trainer", "artifacts")
RUNS = os.path.join(ART, "runs")
RECORDS_PATH = os.path.join(RUNS, "search_probe.jsonl")
LABELS_PATH = os.path.join(RUNS, "search_probe_labels.jsonl")
RESULTS_PATH = os.path.join("chess-trainer", "docs", "research",
                            "search_probe_results.json")

# Regret is clipped before averaging: the pack scores a forced mate at
# +/-10,000cp, and a single mate blows up a mean. 1000cp is "already lost".
REGRET_CLIP_CP = 1000

# --------------------------------------------------------------------------- #
# PRE-REGISTERED FLOORS (design doc section 3 -- written before the run)
# --------------------------------------------------------------------------- #
GATES = {
    "gate1_reply_best_rate_multiple_of_chance": 2.0,
    "gate1_reply_regret_ratio_max": 0.60,
    "gate2_reply_over_root_regret_ratio_max": 1.5,
    "gate3_min_kendall_tau": 0.10,
}
LAMBDA_GRID = (0.25, 0.5, 1.0, 2.0, 4.0)
K_GRID = (2, 3, 4, 5)


# --------------------------------------------------------------------------- #
# Stockfish labels for reply positions (cached by FEN)
# --------------------------------------------------------------------------- #
def _load_labels() -> dict[str, dict[str, int]]:
    out: dict[str, dict[str, int]] = {}
    if not os.path.exists(LABELS_PATH):
        return out
    with open(LABELS_PATH) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue  # torn tail from a reaped run: drop and relabel
            out[rec["fen"]] = rec["moves"]
    return out


class Labeler:
    """Depth-``depth`` mover-view centipawn labels for every legal move of a
    position, memoised on disk by FEN.

    One shared Stockfish pool for the whole probe: the position loop is
    threaded, and a pool per thread would fork tens of engines and thrash the
    8 usable cores. Labels are constructed exactly like the frozen pack
    (evaluate the after-board, negate to the mover's view, mate =
    MATE_VALUE_CP) so pack root labels and probe reply labels are the same
    quantity.
    """

    def __init__(self, *, depth: int, workers: int):
        import threading

        self.depth = depth
        self._cache = _load_labels()
        self._lock = threading.Lock()
        self._pool = sf.EnginePool(size=workers)
        self._labeled = 0

    def close(self) -> None:
        self._pool.close()

    def __enter__(self) -> "Labeler":
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    def label(self, boards: list[chess.Board]) -> dict[str, dict[str, int]]:
        with self._lock:
            todo = [b for b in boards if b.fen() not in self._cache]
        jobs: list[chess.Board] = []
        spans: list[tuple[int, list[str]]] = []
        for board in todo:
            ucis = [m.uci() for m in board.legal_moves]
            spans.append((len(jobs), ucis))
            for uci in ucis:
                after = board.copy(stack=False)
                after.push(chess.Move.from_uci(uci))
                jobs.append(after)
        evals = self._pool.evaluate_many(jobs, depth=self.depth) if jobs else []
        fresh = []
        for board, (start, ucis) in zip(todo, spans):
            moves: dict[str, int] = {}
            for j, uci in enumerate(ucis):
                after = board.copy(stack=False)
                after.push(chess.Move.from_uci(uci))
                moves[uci] = (sf.MATE_VALUE_CP if after.is_checkmate()
                              else -evals[start + j])
            fresh.append({"fen": board.fen(), "moves": moves,
                          "depth": self.depth})
        with self._lock:
            if fresh:
                os.makedirs(RUNS, exist_ok=True)
                with open(LABELS_PATH, "a") as f:
                    for rec in fresh:
                        f.write(json.dumps(rec) + "\n")
                    f.flush()
                    os.fsync(f.fileno())
                for rec in fresh:
                    self._cache[rec["fen"]] = rec["moves"]
                self._labeled += len(fresh)
            return {b.fen(): self._cache[b.fen()] for b in boards
                    if b.fen() in self._cache}


# --------------------------------------------------------------------------- #
# Ranking statistics
# --------------------------------------------------------------------------- #
def _regret(labels: dict[str, int], uci: str) -> float:
    best = max(labels.values())
    return min(max(0.0, float(best - labels[uci])), float(REGRET_CLIP_CP))


def ranking_stats(labels: dict[str, int], ucis: list[str],
                  scores: list[float]) -> dict:
    """How well one score vector ranks one position, plus its chance baseline.

    ``chance_regret`` is the mean regret over *all* legal moves -- the expected
    regret of a uniformly random pick -- and ``chance_best_rate`` is
    ``1/n_moves``, both on this exact position, so the aggregate floor is a
    multiple of chance rather than an absolute number pulled from the air."""
    ranked = sorted(labels, key=lambda u: -labels[u])
    top = ucis[max(range(len(scores)), key=lambda i: scores[i])]
    n = len(labels)
    return {
        "n_moves": n,
        "pick": top,
        "regret_cp": _regret(labels, top),
        "is_best": top == ranked[0],
        "in_top3": top in ranked[:3],
        "chance_regret_cp": statistics.fmean(
            _regret(labels, u) for u in labels
        ),
        "chance_best_rate": 1.0 / n,
        "spearman": _spearman(
            [labels[u] for u in ucis], scores
        ),
    }


def _rank(xs: list[float]) -> list[float]:
    order = sorted(range(len(xs)), key=lambda i: xs[i])
    ranks = [0.0] * len(xs)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and xs[order[j + 1]] == xs[order[i]]:
            j += 1
        avg = (i + j) / 2.0 + 1.0
        for k in range(i, j + 1):
            ranks[order[k]] = avg
        i = j + 1
    return ranks


def _spearman(a: list[float], b: list[float]) -> float | None:
    if len(a) < 3:
        return None
    ra, rb = _rank(a), _rank(b)
    ma, mb = statistics.fmean(ra), statistics.fmean(rb)
    num = sum((x - ma) * (y - mb) for x, y in zip(ra, rb))
    den = math.sqrt(sum((x - ma) ** 2 for x in ra)
                    * sum((y - mb) ** 2 for y in rb))
    return num / den if den else None


def kendall_tau(a: list[float], b: list[float]) -> float | None:
    """Tau-b over a handful of siblings (exact, O(n^2) -- n is <= 5 here)."""
    n = len(a)
    if n < 2:
        return None
    conc = disc = ta = tb = 0
    for i, j in itertools.combinations(range(n), 2):
        da, db = a[i] - a[j], b[i] - b[j]
        if da == 0 and db == 0:
            ta += 1
            tb += 1
        elif da == 0:
            ta += 1
        elif db == 0:
            tb += 1
        elif (da > 0) == (db > 0):
            conc += 1
        else:
            disc += 1
    total = n * (n - 1) / 2
    den = math.sqrt((total - ta) * (total - tb))
    return (conc - disc) / den if den else None


def _bootstrap_ci(values: list[float], *, seed: int = 0,
                  rounds: int = 2000) -> tuple[float, float]:
    """Percentile bootstrap over positions (the unit of independence)."""
    if not values:
        return (float("nan"), float("nan"))
    rng = random.Random(seed)
    n = len(values)
    means = []
    for _ in range(rounds):
        means.append(statistics.fmean(values[rng.randrange(n)] for _ in range(n)))
    means.sort()
    return (means[int(0.025 * rounds)], means[int(0.975 * rounds)])


# --------------------------------------------------------------------------- #
# Per-position probe
# --------------------------------------------------------------------------- #
def probe_position(row: dict, scorer, labeler: "Labeler", *,
                   candidates: int) -> dict:
    """One held-out position: root scores, expansions, reply scores + labels."""
    board = chess.Board(row["fen"])
    root_labels: dict[str, int] = row["moves"]
    ucis, scores = scorer(board)

    # Serving applies the finishing guards before anything ranks the set, so
    # the probe does too -- otherwise it would measure a candidate list the
    # engine never actually chooses from.
    from chess_trainer.evaluate import finishing_guard_keep

    keep = finishing_guard_keep(board, ucis)
    if keep is not None:
        ucis = [ucis[i] for i in keep]
        scores = [scores[i] for i in keep]

    rec = {
        "fen": row["fen"],
        "stratum": row.get("stratum"),
        "root": ranking_stats({u: root_labels[u] for u in ucis}, ucis, scores),
        "candidates": [],
    }

    order = sorted(range(len(ucis)), key=lambda i: scores[i], reverse=True)
    picked = order[:candidates]
    children: list[tuple[int, chess.Board | None]] = []
    for i in picked:
        # Copy WITH the move stack (task #450): render_prompt rebuilds
        # "Moves so far: ..." from board.move_stack, and production's
        # expand_candidate carries the pushed candidate in the child prompt.
        # Pack roots are bare FENs (empty stack), so the child prompt reads
        # "Moves so far: <candidate>" -- the same shape serving produces one
        # ply after this position. A stack=False copy would score the reply
        # under "Moves so far: (none)", a shape the engine never uses.
        child = board.copy()
        child.push(chess.Move.from_uci(ucis[i]))
        children.append((i, child))

    live = [c for _, c in children
            if c is not None and not c.is_game_over(claim_draw=True)]
    labels = labeler.label(live) if live else {}

    for i, child in children:
        move = chess.Move.from_uci(ucis[i])
        is_capture = board.is_capture(move)
        entry = {
            "uci": ucis[i],
            "root_score": scores[i],
            "root_deficit": max(scores) - scores[i],
            "true_regret_cp": _regret({u: root_labels[u] for u in ucis}, ucis[i]),
            "gives_check": child.is_check(),
            "is_capture": is_capture,
        }
        if child.is_checkmate():
            entry["terminal"] = "checkmate"
        elif child.is_game_over(claim_draw=True):
            entry["terminal"] = "draw"
        else:
            reply_ucis, reply_scores = scorer(child)
            rl = labels[child.fen()]
            entry["reply"] = ranking_stats(rl, reply_ucis, reply_scores)
            # Raw reply scores are kept so future threat variants can be
            # recomputed offline without re-scoring 1000 positions (#448
            # had to re-run the whole probe for exactly this reason).
            entry["reply_ucis"] = reply_ucis
            entry["reply_scores"] = reply_scores
            sq = chess.square_name(move.to_square)
            entry["recapturable"] = is_capture and any(
                u[2:4] == sq for u in reply_ucis)
            entry["threats"] = search.threat_terms(
                reply_scores, replies=4, gives_check=entry["gives_check"],
                reply_ucis=reply_ucis,
                recapture_square=move.to_square if is_capture else None,
            )
        rec["candidates"].append(entry)
    return rec


# --------------------------------------------------------------------------- #
# Aggregation + the gates
# --------------------------------------------------------------------------- #
def _mean(xs) -> float:
    xs = [x for x in xs if x is not None]
    return statistics.fmean(xs) if xs else float("nan")


def simulate_policy(records: list[dict], *, variant: str, lam: float,
                    k: int) -> dict:
    """Offline: what would search have played, and what did that cost in cp?

    Mirrors :func:`search.rank_expansions` exactly (same value rule, same
    tie-break toward the one-ply pick) over the cached expansions. The delta
    carries a **paired** position bootstrap CI -- both arms answer the same
    positions, so pairing is what makes a 20cp difference readable at all.

    Task #449: the mean delta alone sold a lane worth zero Elo. Every config
    therefore also reports the **median** delta and the better/worse/tied
    split of the decisions search actually changed (``changed_decisions``),
    with a near-even split flagged as a warning."""
    one_ply, searched, changed = [], [], 0
    one_ply_caps, search_caps = [], []
    override_deltas: list[float] = []
    for rec in records:
        cands = rec["candidates"][:k]
        if not cands:
            continue
        one_ply.append(cands[0]["true_regret_cp"])  # candidates are score-ordered
        best_root = max(c["root_score"] for c in cands)
        values = []
        for c in cands:
            if c.get("terminal") == "checkmate":
                values.append(search.WIN_VALUE)
                continue
            threat = (c.get("threats") or {}).get(variant, 0.0)
            values.append(search.candidate_value(
                best_root - c["root_score"], threat, lam
            ))
        top = max(values)
        winners = [i for i, v in enumerate(values) if v == top]
        pick = max(winners, key=lambda i: (cands[i]["root_score"], -i))
        searched.append(cands[pick]["true_regret_cp"])
        one_ply_caps.append(bool(cands[0].get("is_capture")))
        search_caps.append(bool(cands[pick].get("is_capture")))
        if pick != 0:
            changed += 1
            override_deltas.append(cands[pick]["true_regret_cp"]
                                   - cands[0]["true_regret_cp"])
    n = max(1, len(one_ply))
    lo, hi = _bootstrap_ci([s - o for s, o in zip(searched, one_ply)])
    return {
        "variant": variant, "lambda": lam, "k": k, "positions": len(one_ply),
        "one_ply_mean_regret_cp": _mean(one_ply),
        "search_mean_regret_cp": _mean(searched),
        "delta_regret_cp": _mean(searched) - _mean(one_ply),
        "delta_ci_low": lo,
        "delta_ci_high": hi,
        "one_ply_blunder_rate": sum(r >= 100 for r in one_ply) / n,
        "search_blunder_rate": sum(r >= 100 for r in searched) / n,
        "changed_move_rate": changed / n,
        # The bias this task exists to measure: does search decline captures?
        "one_ply_capture_rate": sum(one_ply_caps) / n,
        "search_capture_rate": sum(search_caps) / n,
        # The offline gate's real currency (see the verdict doc): the typical
        # override, not the mean -- a fat good tail can hide a coin flip.
        "overrides": {
            "n": len(override_deltas),
            "mean_delta_cp": _mean(override_deltas),
            "median_delta_cp": (statistics.median(override_deltas)
                                if override_deltas else None),
            "better": sum(d < 0 for d in override_deltas),
            "worse": sum(d > 0 for d in override_deltas),
            "tied": sum(d == 0 for d in override_deltas),
        },
        # Task #449: the diagnosis that used to be computed by hand, with the
        # near-even-split warning attached (same deltas as "overrides").
        "changed_decisions": decision_split.split_paired_deltas(override_deltas),
    }


def aggregate(records: list[dict]) -> dict:
    root_regret = [r["root"]["regret_cp"] for r in records]
    root_chance = [r["root"]["chance_regret_cp"] for r in records]
    root_best = [r["root"]["is_best"] for r in records]
    root_chance_best = [r["root"]["chance_best_rate"] for r in records]

    replies = [c["reply"] for r in records for c in r["candidates"] if "reply" in c]
    reply_regret = [x["regret_cp"] for x in replies]
    reply_chance = [x["chance_regret_cp"] for x in replies]
    reply_best = [x["is_best"] for x in replies]
    reply_chance_best = [x["chance_best_rate"] for x in replies]

    root_ratio = _mean(root_regret) / max(1e-9, _mean(root_chance))
    reply_ratio = _mean(reply_regret) / max(1e-9, _mean(reply_chance))
    reply_best_rate = _mean([float(b) for b in reply_best])
    reply_chance_rate = _mean(reply_chance_best)

    out = {
        "positions": len(records),
        "expansions": len(replies),
        "root": {
            "best_move_rate": _mean([float(b) for b in root_best]),
            "chance_best_rate": _mean(root_chance_best),
            "top3_rate": _mean([float(r["root"]["in_top3"]) for r in records]),
            "mean_regret_cp": _mean(root_regret),
            "chance_regret_cp": _mean(root_chance),
            "regret_ratio": root_ratio,
            "mean_spearman": _mean([r["root"]["spearman"] for r in records]),
            "mean_legal_moves": _mean([r["root"]["n_moves"] for r in records]),
        },
        "reply": {
            "best_move_rate": reply_best_rate,
            "chance_best_rate": reply_chance_rate,
            "top3_rate": _mean([float(x["in_top3"]) for x in replies]),
            "mean_regret_cp": _mean(reply_regret),
            "chance_regret_cp": _mean(reply_chance),
            "regret_ratio": reply_ratio,
            "mean_spearman": _mean([x["spearman"] for x in replies]),
            "mean_legal_moves": _mean([x["n_moves"] for x in replies]),
        },
    }

    # --- Gate 3: threat-variant signal against true candidate regret --------
    taus: dict[str, dict] = {}
    for variant in search.THREAT_VARIANTS:
        per_position = []
        for rec in records:
            cands = [c for c in rec["candidates"] if "threats" in c]
            if len(cands) < 2:
                continue
            t = kendall_tau(
                [c["threats"][variant] for c in cands],
                [c["true_regret_cp"] for c in cands],
            )
            if t is not None:
                per_position.append(t)
        lo, hi = _bootstrap_ci(per_position)
        taus[variant] = {
            "mean_tau": _mean(per_position), "ci_low": lo, "ci_high": hi,
            "positions": len(per_position),
            "passes": (_mean(per_position) >= GATES["gate3_min_kendall_tau"]
                       and lo > 0),
        }
    out["threat_variants"] = taus

    # --- Capture bias per variant (#448) ------------------------------------
    # How many more nats of "threat" does each variant hang on a capture than
    # on a quiet move? The confound this measures: a forced recapture is sharp,
    # sharp reads as dangerous, so search declines routine exchanges. A variant
    # that removes the bias should show these gaps near zero.
    bias: dict[str, dict] = {}
    cands = [c for r in records for c in r["candidates"] if "threats" in c]
    caps = [c for c in cands if c.get("is_capture")]
    noncaps = [c for c in cands if not c.get("is_capture")]
    recaps = [c for c in cands if c.get("recapturable")]
    quiet = [c for c in cands
             if not c.get("is_capture") and not c.get("gives_check")]
    for variant in search.THREAT_VARIANTS:
        t = lambda group: _mean([c["threats"][variant] for c in group])
        bias[variant] = {
            "capture_mean_threat": t(caps),
            "noncapture_mean_threat": t(noncaps),
            "capture_minus_noncapture": t(caps) - t(noncaps),
            "recapturable_mean_threat": t(recaps),
            "quiet_mean_threat": t(quiet),
            "recapturable_minus_quiet": t(recaps) - t(quiet),
        }
    out["capture_bias"] = {
        "n_candidates": len(cands),
        "n_captures": len(caps),
        "n_recapturable": len(recaps),
        "n_quiet": len(quiet),
        "variants": bias,
    }

    # --- Offline policy simulation over the whole grid ----------------------
    sims = [
        simulate_policy(records, variant=v, lam=lam, k=k)
        for v in search.THREAT_VARIANTS
        for lam in LAMBDA_GRID
        for k in K_GRID
    ]
    sims.sort(key=lambda s: s["delta_regret_cp"])
    out["policy_simulation"] = {
        "best": sims[0],
        "worst": sims[-1],
        "all": sims,
    }

    # --- The pre-registered calls -------------------------------------------
    g1a = reply_best_rate >= (GATES["gate1_reply_best_rate_multiple_of_chance"]
                              * reply_chance_rate)
    g1b = reply_ratio <= GATES["gate1_reply_regret_ratio_max"]
    passing = [v for v, d in taus.items() if d["passes"]]
    out["gates"] = {
        "gate1_reply_best_rate": {
            "value": reply_best_rate,
            "floor": GATES["gate1_reply_best_rate_multiple_of_chance"] * reply_chance_rate,
            "pass": g1a,
        },
        "gate1_reply_regret_ratio": {
            "value": reply_ratio,
            "floor": GATES["gate1_reply_regret_ratio_max"],
            "pass": g1b,
        },
        "gate1_pass": bool(g1a and g1b),
        "gate2_reply_over_root_regret_ratio": {
            "value": reply_ratio / max(1e-9, root_ratio),
            "floor": GATES["gate2_reply_over_root_regret_ratio_max"],
            "pass": (reply_ratio / max(1e-9, root_ratio)
                     <= GATES["gate2_reply_over_root_regret_ratio_max"]),
        },
        "gate3_passing_variants": passing,
        "gate3_pass": bool(passing),
        "gate3_best_variant": (
            max(passing, key=lambda v: taus[v]["mean_tau"]) if passing else None
        ),
    }
    return out


# --------------------------------------------------------------------------- #
# Entry point
# --------------------------------------------------------------------------- #
def _load_records() -> dict[str, dict]:
    out: dict[str, dict] = {}
    if not os.path.exists(RECORDS_PATH):
        return out
    with open(RECORDS_PATH) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            out[rec["fen"]] = rec
    return out


def _append_record(rec: dict) -> None:
    os.makedirs(RUNS, exist_ok=True)
    with open(RECORDS_PATH, "a") as f:
        f.write(json.dumps(rec) + "\n")
        f.flush()
        os.fsync(f.fileno())


def main() -> None:
    ckpt_id = os.environ.get("SEARCH_PROBE_CHECKPOINT_ID", "").strip()
    entry = (checkpoints.get_checkpoint(ckpt_id) if ckpt_id
             else checkpoints.get_default_checkpoint())
    if not entry:
        raise SystemExit(f"no such checkpoint: {ckpt_id or '<default>'}")
    ckpt_id = entry["id"]
    sampler_path = entry.get("sampler_path") or entry.get("path")
    n_positions = int(os.environ.get("SEARCH_PROBE_POSITIONS", "80"))
    n_candidates = int(os.environ.get("SEARCH_PROBE_CANDIDATES", "5"))
    depth = int(os.environ.get("SEARCH_PROBE_DEPTH", str(frozen_eval.PACK_DEPTH)))
    workers = int(os.environ.get("SEARCH_PROBE_WORKERS",
                                 str(max(4, (os.cpu_count() or 4) - 1))))
    run_id = os.environ.get("RUN_ID") or f"search_probe_{ckpt_id}"

    pack = frozen_eval.load_pack(frozen_eval.build_pack())
    # Deterministic held-out slice, stratum-balanced by pack order.
    rows = pack[:n_positions]
    print(f"[search_probe] checkpoint {ckpt_id}")
    print(f"[search_probe] {len(rows)} positions x top-{n_candidates} candidates, "
          f"reply labels at depth {depth}")
    print(f"[search_probe] pre-registered gates: {json.dumps(GATES)}")

    done = _load_records()
    todo = [r for r in rows if r["fen"] not in done]
    if done:
        print(f"[search_probe] resumed: {len(done)} positions already recorded")

    rs = RunStatus(run_id, kind="bench", total_steps=max(1, len(rows)))
    try:
        from chess_trainer.evaluate import score_legal_moves
        from chess_trainer.tinker_io import ResilientSamplingClient

        client = ResilientSamplingClient(model_path=sampler_path)
        tokenizer = client.get_tokenizer()

        def scorer(board: chess.Board):
            return score_legal_moves(client, board, tokenizer)

        # Positions are independent; overlap a few so the shared Stockfish
        # pool and the model round-trips interleave instead of alternating.
        with Labeler(depth=depth, workers=workers) as labeler:
            def _one(row):
                rec = probe_position(row, scorer, labeler,
                                     candidates=n_candidates)
                _append_record(rec)
                return rec

            with ThreadPoolExecutor(max_workers=4) as pool:
                for i, rec in enumerate(pool.map(_one, todo), start=1):
                    done[rec["fen"]] = rec
                    if i % 5 == 0 or i == len(todo):
                        print(f"  {i}/{len(todo)} positions")
                    rs.update(step=len(done), metrics={"positions": len(done)})

        records = [done[r["fen"]] for r in rows if r["fen"] in done]
        result = aggregate(records)
        result["checkpoint_id"] = ckpt_id
        result["sampler_path"] = sampler_path
        result["depth"] = depth
        result["gates_preregistered"] = GATES

        result = _json_safe(result)
        os.makedirs(os.path.dirname(RESULTS_PATH), exist_ok=True)
        with open(RESULTS_PATH, "w") as f:
            json.dump(result, f, indent=2, allow_nan=False)
            f.write("\n")
        print(json.dumps({k: result[k] for k in ("root", "reply", "gates")},
                         indent=2))
        print("[search_probe] best offline config: "
              f"{json.dumps(result['policy_simulation']['best'])}")
        # Task #449: surface the shape of the win next to its mean -- a
        # near-even better/worse split means the mean is a tail artifact.
        print("[search_probe] "
              + decision_split.format_split(
                  result["policy_simulation"]["best"].get("changed_decisions") or {},
                  label="best config changed decisions"))
        print(f"[search_probe] wrote {RESULTS_PATH}")
        rs.finish(note=("gate1 PASS" if result["gates"]["gate1_pass"]
                        else "gate1 FAIL -- lane closes at Stage 0"))
    except BaseException as e:
        rs.fail(str(e))
        raise


def _json_safe(o):
    """Recursively replace NaN/Infinity with null.

    ``json.dumps`` emits *bare* ``NaN``, which ``JSON.parse`` rejects -- and
    every reader of these result files that swallows a parse error reports
    "no data" instead of a crash."""
    if isinstance(o, float):
        return o if math.isfinite(o) else None
    if isinstance(o, dict):
        return {k: _json_safe(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_json_safe(v) for v in o]
    return o


if __name__ == "__main__":
    main()
