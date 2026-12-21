"""
frozen_eval -- deterministic frozen eval pack + the ordered checkpoint gate
===========================================================================

Design doc: ``docs/research/R1ZERO_V2_DESIGN.md`` section 6. River sampling has
no seed control, so checkpoint comparisons are built from two parts:

1. **A versioned frozen position pack with cached per-move evals** -- every
   metric derived from it (legal rate, regret conditional on legality,
   best-move/top-3 accuracy, blunder rate, mate found/avoided) is fully
   deterministic *given the cache*: the model's sampled text is the only
   stochastic input, and greedy (T=0) is as deterministic as the provider
   allows.
2. The 50-game completion benches (run by the campaign module) vs frozen
   opponents at fixed config, including the shipped best-of-N vote policy.

The **ordered promotion gate** replaces the completion-only trend rule:

  1. greedy pack legality must be non-inferior within 3pt;
  2. lower mean regret + blunder rate;
  3. stronger frozen-opponent results (completion / match score);
  4. completion rate.

A noisy 50-game completion bump alone never approves a checkpoint; a >10pt
completion collapse flags investigation regardless of 1-3.  A 3-5pt legality
gap is inconclusive rather than a campaign kill; >5pt is a hard promotion
failure.  Campaign continuation has a separate base-relative safety gate so an
early checkpoint is not killed merely for trailing a longer-trained reference.
"""

from __future__ import annotations

import json
import math
import os
import re
import statistics
import argparse
import hashlib
import tempfile
from datetime import datetime, timezone
from pathlib import Path

import chess

from chess_trainer.config import Config, CONFIG
from chess_trainer import chess_core, decision_split
from chess_trainer import stockfish_engine as sf
from chess_trainer.pointer_file import write_json_atomic

PACK_VERSION = "r1z2_evalpack_v1"
DEFAULT_PACK_PATH = os.path.normpath(
    os.path.join(os.path.dirname(__file__), "..", "artifacts", f"{PACK_VERSION}.jsonl")
)
# The wide pack (task #459): >=1000 positions so paired regret deltas of
# 10-20cp stop drowning in +/-17cp bootstrap CIs (the two-ply search and
# ensemble lanes both died on that resolution). Same strata philosophy, same
# depth; the v1 rows are embedded VERBATIM as a prefix (published numbers keep
# referencing v1 untouched, and per-fen score caches carry over for free).
# Consumers opt in explicitly -- nothing defaults to v2.
PACK_V2_VERSION = "r1z2_evalpack_v2"
DEFAULT_PACK_V2_PATH = os.path.normpath(
    os.path.join(os.path.dirname(__file__), "..", "artifacts", f"{PACK_V2_VERSION}.jsonl")
)
PACK_V2_POSITIONS = 1000
PACK_DEPTH = 12
BLUNDER_CP = 200
SEVERE_BLUNDER_CP = 300
ONPOLICY_HOLDOUT = 40
_TRANSCRIPT_DIR = os.path.normpath(
    os.path.join(os.path.dirname(__file__), "..", "artifacts", "runs", "r1zero_transcripts")
)
_FEN_RE = re.compile(r"FEN ([^=\n]+?) =====")

# This is deliberately separate from the campaign pack evaluator: it is the
# paid, exact-incumbent measurement authorized by task 582.  Keeping the
# protocol here makes its move scorer identical to the serving always-score
# primitive rather than accidentally evaluating a sampled completion.
PINNED_INCUMBENT_ID = "commscale5_sft-3e25da17"
PINNED_INCUMBENT_SAMPLER = (
    "tinker://sample-6e8185402d17:train:0/"
    "sampler_weights/chess-sft-sampler-e73ece06"
)
PINNED_INCUMBENT_REGISTRY_SHA256 = "c6fdc4242c9106e61216b091d7be7c0d0bd3aa8034a3d17290990343741df17b"
PINNED_POLICY_SNAPSHOT_SHA256 = "940b633f7db3e6a9f530bd720745191b5911727cc6664b1e614a22827c57a105"
PINNED_V2_SHA256 = "3c7760e10702ee53d06961bac738b1ed30937780693c6384e0accdef5815d0ad"
PINNED_V2_META_SHA256 = "2701af7e46b07dc23b77b96c0916d985ab735235eb5588cb58324faa11311070"
INCUMBENT_EVAL_PREFIX = "chess-trainer/evaluations/pinned-incumbent-v1"


def _prior_harvest_fens(limit: int = ONPOLICY_HOLDOUT) -> list[str]:
    """Held-out positions from the *prior campaign's* on-policy harvest
    distribution -- recovered from its saved rollout transcripts (free, and
    exactly the distribution the v1 model visited in real play)."""
    fens: list[str] = []
    seen: set[str] = set()
    if not os.path.isdir(_TRANSCRIPT_DIR):
        return fens
    for name in sorted(os.listdir(_TRANSCRIPT_DIR)):
        if not name.endswith(".txt"):
            continue
        for line in open(os.path.join(_TRANSCRIPT_DIR, name)):
            m = _FEN_RE.search(line)
            if not m:
                continue
            fen = m.group(1).strip()
            if fen in seen:
                continue
            try:
                chess.Board(fen)
            except ValueError:
                continue
            seen.add(fen)
            fens.append(fen)
            if len(fens) >= limit:
                return fens
    return fens


def build_pack(
    n_positions: int = 200,
    path: str = DEFAULT_PACK_PATH,
    corpus_path: str | None = None,
    workers: int | None = None,
) -> str:
    """Build (or pull) the frozen pack: stratified corpus positions plus the
    on-policy holdout, each with every legal move's mover-view centipawn eval
    cached at depth ``PACK_DEPTH``."""
    from chess_trainer import dataset_registry, regret_corpus

    meta_path = path + ".meta.json"
    if os.path.exists(path):
        dataset_registry.ensure_pushed(PACK_VERSION, path, meta_path,
                                       params={"version": PACK_VERSION, "depth": PACK_DEPTH})
        return path
    if dataset_registry.pull(PACK_VERSION, path, meta_path):
        print(f"[frozen_eval] pulled {PACK_VERSION} from object storage")
        return path

    rows = regret_corpus.load(corpus_path or regret_corpus.DEFAULT_PATH)
    # Stratified, deterministic pick: round-robin over strata in file order.
    by_stratum: dict[str, list[dict]] = {}
    for r in rows:
        by_stratum.setdefault(r["stratum"], []).append(r)
    picked: list[dict] = []
    quota = n_positions - min(ONPOLICY_HOLDOUT, len(_prior_harvest_fens()))
    strata = sorted(by_stratum)
    i = 0
    while len(picked) < quota and any(by_stratum.values()):
        s = strata[i % len(strata)]
        if by_stratum[s]:
            picked.append(by_stratum[s].pop(0))
        i += 1
    boards = [(chess.Board(r["fen"]), r["stratum"]) for r in picked]
    boards += [(chess.Board(f), "onpolicy_holdout") for f in _prior_harvest_fens()]

    workers = workers or max(4, (os.cpu_count() or 4) - 1)
    print(f"[frozen_eval] labeling {len(boards)} positions at depth {PACK_DEPTH} "
          f"({workers} engine workers)")
    # Flatten: one eval per (position, legal move) on the after-board.
    jobs: list[chess.Board] = []
    spans: list[tuple[int, list[str], bool]] = []  # (start, ucis, any eval needed)
    for board, _ in boards:
        ucis = [m.uci() for m in board.legal_moves]
        start = len(jobs)
        for uci in ucis:
            after = board.copy()
            after.push(chess.Move.from_uci(uci))
            jobs.append(after)
        spans.append((start, ucis, True))
    with sf.EnginePool(size=workers) as pool:
        evals = pool.evaluate_many(jobs, depth=PACK_DEPTH)

    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        for (board, stratum), (start, ucis, _) in zip(boards, spans):
            moves: dict[str, int] = {}
            mates: list[str] = []
            for j, uci in enumerate(ucis):
                after = board.copy()
                after.push(chess.Move.from_uci(uci))
                if after.is_checkmate():
                    moves[uci] = sf.MATE_VALUE_CP
                    mates.append(uci)
                else:
                    moves[uci] = -evals[start + j]  # opponent view -> mover view
            f.write(json.dumps({
                "fen": board.fen(), "stratum": stratum, "moves": moves,
                "mate_moves": mates,
            }) + "\n")
    os.replace(tmp, path)
    write_json_atomic(meta_path, {"version": PACK_VERSION,
                                  "positions": len(boards),
                                  "depth": PACK_DEPTH})
    dataset_registry.push(PACK_VERSION, path, meta_path, rows=len(boards),
                          exhausted=True,
                          params={"version": PACK_VERSION, "depth": PACK_DEPTH})
    return path


def load_pack(path: str = DEFAULT_PACK_PATH) -> list[dict]:
    return [json.loads(l) for l in open(path)]


# --------------------------------------------------------------------------- #
# Wide pack v2 (task #459)
# --------------------------------------------------------------------------- #
def _fen_key(fen: str) -> str:
    """Position identity for dedup: placement + side to move (counters and
    en-passant fields can be normalised differently by round-trips)."""
    parts = fen.split(" ")
    return parts[0] + " " + (parts[1] if len(parts) > 1 else "w")


def select_v2_rows(
    v1_rows: list[dict],
    corpus_rows: list[dict],
    quota: int,
) -> list[tuple[str, str]]:
    """Deterministic ``(fen, stratum)`` picks for the v2 extension: the same
    round-robin-over-strata philosophy as v1, excluding every position already
    in the v1 pack. Pure, so the selection is unit-testable."""
    taken = {_fen_key(r["fen"]) for r in v1_rows}
    by_stratum: dict[str, list[dict]] = {}
    for r in corpus_rows:
        if _fen_key(r["fen"]) in taken:
            continue
        taken.add(_fen_key(r["fen"]))
        by_stratum.setdefault(r["stratum"], []).append(r)
    picked: list[tuple[str, str]] = []
    strata = sorted(by_stratum)
    i = 0
    while len(picked) < quota and any(by_stratum.values()):
        s = strata[i % len(strata)]
        if by_stratum[s]:
            r = by_stratum[s].pop(0)
            picked.append((r["fen"], r["stratum"]))
        i += 1
    return picked


def build_pack_v2(
    path: str = DEFAULT_PACK_V2_PATH,
    n_positions: int = PACK_V2_POSITIONS,
    workers: int | None = None,
) -> str:
    """Build (or pull) the wide pack: the v1 pack verbatim as a prefix, plus
    stratified corpus positions (v1 corpus remainder + the v2 supplement
    shard) labelled identically (every legal move, mover-view cp, depth
    ``PACK_DEPTH``). Resumable: labelled rows append to ``path + ".partial"``
    and an interrupted build re-runs for free; ``FROZEN_PACK_BUDGET_S`` bounds
    one call's labelling time."""
    import time

    from chess_trainer import dataset_registry, regret_corpus

    meta_path = path + ".meta.json"
    params = {"version": PACK_V2_VERSION, "depth": PACK_DEPTH,
              "prefix": PACK_VERSION}
    if os.path.exists(path):
        dataset_registry.ensure_pushed(PACK_V2_VERSION, path, meta_path,
                                       params=params)
        return path
    if dataset_registry.pull(PACK_V2_VERSION, path, meta_path):
        print(f"[frozen_eval] pulled {PACK_V2_VERSION} from object storage")
        return path

    v1_rows = load_pack(build_pack())
    corpus_rows = regret_corpus.load(regret_corpus.build())
    supp_path = regret_corpus.build_supplement()
    if not supp_path:
        raise RuntimeError(
            "v2 corpus supplement is budget-paused; re-run to continue")
    corpus_rows += regret_corpus.load(supp_path)
    picks = select_v2_rows(v1_rows, corpus_rows, n_positions - len(v1_rows))
    if len(v1_rows) + len(picks) < n_positions:
        raise RuntimeError(
            f"only {len(v1_rows) + len(picks)} positions available for the "
            f"{n_positions}-position pack -- grow the corpus supplement")

    # Resumable labelling: one JSONL row per position, appended + fsynced.
    partial = path + ".partial"
    done_keys: set[str] = set()
    if os.path.exists(partial):
        for line in open(partial):
            try:
                done_keys.add(_fen_key(json.loads(line)["fen"]))
            except (json.JSONDecodeError, KeyError):
                continue  # torn tail: relabel that position
        print(f"[frozen_eval] resuming v2 build: {len(done_keys)} labelled")
    todo = [(f, s) for f, s in picks if _fen_key(f) not in done_keys]

    workers = workers or max(4, (os.cpu_count() or 4) - 1)
    budget_s = float(os.environ.get("FROZEN_PACK_BUDGET_S", "0")) or None
    t0 = time.time()
    print(f"[frozen_eval] labeling {len(todo)} new positions at depth "
          f"{PACK_DEPTH} ({workers} engine workers)")
    chunk_size = workers * 4
    with sf.EnginePool(size=workers) as pool, open(partial, "a") as out:
        for c0 in range(0, len(todo), chunk_size):
            if budget_s and time.time() - t0 > budget_s:
                print(f"[frozen_eval] budget pause at {c0}/{len(todo)} new "
                      "positions (re-run to continue)")
                return ""
            chunk = todo[c0:c0 + chunk_size]
            jobs: list[chess.Board] = []
            spans: list[tuple[int, list[str]]] = []
            boards = []
            for fen, stratum in chunk:
                board = chess.Board(fen)
                boards.append((board, stratum))
                ucis = [m.uci() for m in board.legal_moves]
                spans.append((len(jobs), ucis))
                for uci in ucis:
                    after = board.copy()
                    after.push(chess.Move.from_uci(uci))
                    jobs.append(after)
            evals = pool.evaluate_many(jobs, depth=PACK_DEPTH)
            for (board, stratum), (start, ucis) in zip(boards, spans):
                moves: dict[str, int] = {}
                mates: list[str] = []
                for j, uci in enumerate(ucis):
                    after = board.copy()
                    after.push(chess.Move.from_uci(uci))
                    if after.is_checkmate():
                        moves[uci] = sf.MATE_VALUE_CP
                        mates.append(uci)
                    else:
                        moves[uci] = -evals[start + j]
                out.write(json.dumps({"fen": board.fen(), "stratum": stratum,
                                      "moves": moves, "mate_moves": mates}) + "\n")
            out.flush()
            os.fsync(out.fileno())
            print(f"  {min(c0 + chunk_size, len(todo))}/{len(todo)} labelled")

    labelled = {}
    for line in open(partial):
        try:
            row = json.loads(line)
            labelled[_fen_key(row["fen"])] = row
        except (json.JSONDecodeError, KeyError):
            continue
    rows = list(v1_rows)
    for fen, _ in picks:
        rows.append(labelled[_fen_key(fen)])
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        for row in rows:
            f.write(json.dumps(row) + "\n")
    os.replace(tmp, path)
    os.remove(partial)
    write_json_atomic(meta_path, {**params, "positions": len(rows)})
    dataset_registry.push(PACK_V2_VERSION, path, meta_path, rows=len(rows),
                          exhausted=True, params=params)
    print(f"[frozen_eval] built {PACK_V2_VERSION}: {len(rows)} positions")
    return path


# --------------------------------------------------------------------------- #
# Scripted groundedness check (eval-only; never a reward term)
# --------------------------------------------------------------------------- #
_PIECE_TYPES = {"king": chess.KING, "queen": chess.QUEEN, "rook": chess.ROOK,
                "bishop": chess.BISHOP, "knight": chess.KNIGHT, "pawn": chess.PAWN}
_CLAIM_RE = re.compile(
    r"\b(king|queen|rook|bishop|knight|pawn)s?\s+(?:on|at|from)\s+([a-h][1-8])\b",
    re.IGNORECASE,
)


def groundedness(reasoning: str, board: chess.Board) -> tuple[int, int]:
    """Count (verified, total) piece-on-square claims in a reasoning trace."""
    ok = total = 0
    for m in _CLAIM_RE.finditer(reasoning or ""):
        total += 1
        piece = board.piece_at(chess.parse_square(m.group(2).lower()))
        if piece is not None and piece.piece_type == _PIECE_TYPES[m.group(1).lower()]:
            ok += 1
    return ok, total


# --------------------------------------------------------------------------- #
# Pack evaluation of a checkpoint
# --------------------------------------------------------------------------- #
def evaluate_pack(
    sample_fn,
    pack: list[dict],
    config: Config = CONFIG,
    sampled_n: int = 4,
) -> dict:
    """Run one checkpoint over the pack.

    ``sample_fn(prompts, n, temperature) -> list[list[str]]`` is the provider
    seam (metered by the caller). Every derived number below is a pure
    function of the returned texts + the cached labels."""
    prompts = [chess_core.render_prompt(chess.Board(r["fen"]), cot=True) for r in pack]
    greedy_texts = [g[0] for g in sample_fn(prompts, 1, 0.0)]
    sampled_groups = sample_fn(prompts, sampled_n, config.rl_temperature)

    regrets: list[int] = []
    per_position: list[dict] = []
    greedy_legal = greedy_format_ok = 0
    best_hits = top3_hits = blunders = severe_blunders = 0
    mate_found = mate_total = 0
    mate_avoid_ok = mate_avoid_total = 0
    reason_chars: list[int] = []
    g_ok = g_total = 0
    for row, text in zip(pack, greedy_texts):
        board = chess.Board(row["fen"])
        moves: dict[str, int] = row["moves"]
        best_cp = max(moves.values())
        ranked = sorted(moves, key=lambda u: -moves[u])
        parsed = chess_core.parse_move(text, board, cot=True)
        greedy_format_ok += bool(parsed.format_ok)
        span = text.split("<move>")[0]
        reason_chars.append(len(span.strip()))
        ok, tot = groundedness(span, board)
        g_ok += ok
        g_total += tot
        if row.get("mate_moves"):
            mate_total += 1
        # "mate against us is threatened by some of our moves": positions where
        # at least one legal move hands the opponent a mate-sized eval.
        hangs_mate = {u for u, cp in moves.items() if cp <= -(sf.MATE_VALUE_CP // 2)}
        if hangs_mate and len(hangs_mate) < len(moves):
            mate_avoid_total += 1
        if not (parsed.legal and parsed.move is not None):
            per_position.append({"legal": False, "regret_cp": None,
                                 "grounded_ok": ok, "grounded_total": tot})
            continue
        # Canonical UCI: the pack keys moves as ``board.legal_moves`` renders
        # them ("e1c1" for queenside castling), but a model may write castling
        # in king-takes-rook form ("e1a1"), which python-chess accepts as legal
        # and ``Move.uci()`` echoes back verbatim. Normalise through the board
        # so the label lookup sees the same spelling the pack was built with.
        uci = board.uci(parsed.move)
        greedy_legal += 1
        scored = moves.get(uci)
        if scored is None:
            # Legal but unlabelled: never let one unexpected key abort a probe.
            per_position.append({"legal": True, "regret_cp": None,
                                 "grounded_ok": ok, "grounded_total": tot})
            continue
        regret = best_cp - scored
        regrets.append(regret)
        per_position.append({"legal": True, "regret_cp": regret,
                             "grounded_ok": ok, "grounded_total": tot})
        best_hits += uci == ranked[0]
        top3_hits += uci in ranked[:3]
        blunders += regret >= BLUNDER_CP
        severe_blunders += regret >= SEVERE_BLUNDER_CP
        if row.get("mate_moves"):
            mate_found += uci in row["mate_moves"]
        if hangs_mate and len(hangs_mate) < len(moves):
            mate_avoid_ok += uci not in hangs_mate

    sampled_legal = sampled_total = 0
    for row, texts in zip(pack, sampled_groups):
        board = chess.Board(row["fen"])
        for t in texts:
            sampled_total += 1
            p = chess_core.parse_move(t, board, cot=True)
            sampled_legal += bool(p.legal and p.move is not None)

    n = len(pack)
    nl = max(1, greedy_legal)
    return {
        "positions": n,
        "greedy_legal_rate": greedy_legal / n,
        "greedy_format_ok_rate": greedy_format_ok / n,
        "sampled_legal_rate": sampled_legal / max(1, sampled_total),
        "mean_regret_cp": statistics.fmean(regrets) if regrets else float("nan"),
        "median_regret_cp": statistics.median(regrets) if regrets else float("nan"),
        "best_move_rate": best_hits / nl,
        "top3_rate": top3_hits / nl,
        "blunder_rate": blunders / nl,
        "severe_blunder_rate": severe_blunders / nl,
        "mate_found_rate": mate_found / mate_total if mate_total else None,
        "mate_avoided_rate": mate_avoid_ok / mate_avoid_total if mate_avoid_total else None,
        "avg_reason_chars": statistics.fmean(reason_chars) if reason_chars else 0.0,
        "grounded_claim_rate": g_ok / g_total if g_total else None,
        "grounded_claims": g_total,
        # Per-position greedy records, pack order. Enables PAIRED quality
        # comparisons (regret/groundedness on positions BOTH checkpoints
        # answered legally) -- unpaired means are survival-confounded when
        # legality differs (see cot_guard).
        "per_position": per_position,
    }


# --------------------------------------------------------------------------- #
# The ordered gate
# --------------------------------------------------------------------------- #
LEGALITY_NONINFERIOR_MARGIN = 0.03
LEGALITY_HARD_FAIL_MARGIN = 0.05
COMPLETION_COLLAPSE_MARGIN = 0.10


def paired_regret_split(ref_pack: dict, new_pack: dict) -> dict | None:
    """Task #449: the shape of a paired regret comparison, not just its mean.

    Pairs the two packs' aligned ``per_position`` records on the positions
    BOTH answered legally and returns
    :func:`decision_split.split_paired_deltas` over the decisions whose
    regret actually changed (delta = new - ref, negative = new is better).
    ``None`` when either side lacks aligned records (older results)."""
    rp, np_ = ref_pack.get("per_position"), new_pack.get("per_position")
    if not rp or not np_ or len(rp) != len(np_):
        return None
    deltas = [
        n["regret_cp"] - r["regret_cp"]
        for r, n in zip(rp, np_)
        if r.get("legal") and n.get("legal")
        and r.get("regret_cp") is not None and n.get("regret_cp") is not None
        and n["regret_cp"] != r["regret_cp"]
    ]
    return decision_split.split_paired_deltas(deltas)


def ordered_gate(new_pack: dict, ref_pack: dict, new_bench: dict, ref_bench: dict) -> tuple[bool, str]:
    """Design-doc section 6 promotion verdict for `new` vs a reference.

    Order: legality -> regret+blunder -> frozen-opponent strength ->
    completion. Completion alone never approves; a >10pt completion collapse
    flags investigation regardless.

    This is deliberately a *promotion* gate, not an early-stop gate.  A
    3-5pt legality deficit on the 200-position pack is inconclusive; the
    separate ``continuation_gate`` decides whether training is unsafe.
    """
    notes: list[str] = []
    leg_drop = ref_pack["greedy_legal_rate"] - new_pack["greedy_legal_rate"]
    if leg_drop > LEGALITY_HARD_FAIL_MARGIN:
        return False, (
            f"FAIL promotion gate 1: greedy pack legality regressed "
            f"{leg_drop:.1%} (> {LEGALITY_HARD_FAIL_MARGIN:.0%})"
        )
    if leg_drop > LEGALITY_NONINFERIOR_MARGIN:
        return False, (
            f"INCONCLUSIVE promotion gate 1: greedy pack legality trails "
            f"{leg_drop:.1%} (target <= {LEGALITY_NONINFERIOR_MARGIN:.0%}; "
            f"hard fail > {LEGALITY_HARD_FAIL_MARGIN:.0%})"
        )
    notes.append(f"gate1 ok (legal {new_pack['greedy_legal_rate']:.0%} vs {ref_pack['greedy_legal_rate']:.0%})")

    regret_better = new_pack["mean_regret_cp"] < ref_pack["mean_regret_cp"]
    blunder_better = new_pack["blunder_rate"] <= ref_pack["blunder_rate"]
    notes.append(f"gate2 {'ok' if regret_better and blunder_better else 'NO'} "
                 f"(regret {new_pack['mean_regret_cp']:.0f} vs {ref_pack['mean_regret_cp']:.0f}cp, "
                 f"blunder {new_pack['blunder_rate']:.0%} vs {ref_pack['blunder_rate']:.0%})")
    # Task #449: a mean-regret win alone sold a lane worth zero Elo. When both
    # packs carry aligned per-position records, state the shape of the win --
    # median delta + better/worse/tied of the changed decisions on the
    # both-legal intersection -- and flag a near-even split loudly.
    split = paired_regret_split(ref_pack, new_pack)
    if split is not None:
        notes.append(decision_split.format_split(split,
                                                 label="gate2 changed decisions"))

    def _score(b: dict) -> float:
        return float(b.get("greedy", {}).get("match_score", 0.0)) + \
               float(b.get("sampled", {}).get("match_score", 0.0))

    stronger = _score(new_bench) > _score(ref_bench)
    notes.append(f"gate3 {'ok' if stronger else 'NO'} (bench score {_score(new_bench):.2f} vs {_score(ref_bench):.2f})")

    nc = float(new_bench.get("sampled", {}).get("completion_rate", 0.0))
    rc = float(ref_bench.get("sampled", {}).get("completion_rate", 0.0))
    collapse = rc - nc > COMPLETION_COLLAPSE_MARGIN
    if collapse:
        notes.append(f"WARNING: sampled completion collapsed {rc:.0%} -> {nc:.0%} -- investigate")

    ok = (regret_better and blunder_better) or stronger
    verdict = ("improved (ordered gate)" if ok else "not improved (ordered gate)") + \
              " | " + "; ".join(notes)
    return ok and not collapse, verdict


def continuation_gate(
    new_pack: dict,
    base_pack: dict,
    new_bench: dict,
    base_bench: dict,
    *,
    groundedness_floor: float | None = None,
) -> tuple[bool, str]:
    """Base-relative kill criteria for authorizing another training chunk.

    Passing this gate means only "no pre-registered catastrophic regression";
    it does not promote the checkpoint or claim that it is stronger.  Keeping
    this separate prevents a mature-reference promotion threshold from acting
    as an underpowered early-stop test.
    """
    notes: list[str] = []
    leg_drop = float(base_pack["greedy_legal_rate"]) - float(new_pack["greedy_legal_rate"])
    if leg_drop > LEGALITY_HARD_FAIL_MARGIN:
        return False, (
            f"STOP continuation safety: greedy pack legality is "
            f"{leg_drop:.1%} below base"
        )
    notes.append(
        f"legal {float(new_pack['greedy_legal_rate']):.0%} "
        f"vs base {float(base_pack['greedy_legal_rate']):.0%}"
    )

    nc = float(new_bench.get("sampled", {}).get("completion_rate", 0.0))
    bc = float(base_bench.get("sampled", {}).get("completion_rate", 0.0))
    if bc - nc > COMPLETION_COLLAPSE_MARGIN:
        return False, (
            f"STOP continuation safety: sampled completion collapsed "
            f"{bc:.0%} -> {nc:.0%}"
        )
    notes.append(f"sampled completion {nc:.0%} vs base {bc:.0%}")

    if groundedness_floor is not None:
        _g = new_pack.get("grounded_claim_rate")
        grounded = float(_g) if _g is not None else float("nan")
        if not math.isfinite(grounded) or grounded < groundedness_floor:
            return False, (
                f"STOP continuation safety: groundedness "
                f"{grounded:.1%} below floor {groundedness_floor:.1%}"
            )
        notes.append(f"groundedness {grounded:.0%}")

    return True, "CONTINUE safety gate passed | " + "; ".join(notes)


def post_chunk_stop_reason(
    *,
    continuation_ok: bool,
    continuation_verdict: str,
    promoted: bool,
    promotion_verdict: str,
    steps_total: int,
    prior_best_steps: int,
    chunks_this_session: int,
    stop_after: int,
) -> str | None:
    """Pure campaign-control policy, environment-neutral for test isolation."""
    if not continuation_ok:
        return continuation_verdict
    if steps_total >= prior_best_steps and not promoted:
        return (
            f"mandatory matched-exposure review at {steps_total} steps: "
            f"{promotion_verdict}"
        )
    if stop_after and chunks_this_session >= stop_after:
        return (
            f"session cap: {chunks_this_session} chunk(s) evaluated; "
            "mandatory review before more spend"
        )
    return None


def pending_chunk_for(state: dict, chunk_number: int) -> dict | None:
    """Return a valid evaluation-only resume record, or fail closed."""
    pending = state.get("pending_chunk")
    if not pending:
        return None
    if int(pending.get("chunk", -1)) != chunk_number:
        raise RuntimeError(
            f"pending chunk {pending.get('chunk')} does not match "
            f"next chunk {chunk_number}"
        )
    required = ("steps_total", "ckpt")
    missing = [key for key in required if not pending.get(key)]
    if missing:
        raise RuntimeError(
            f"pending chunk {chunk_number} is missing {', '.join(missing)}"
        )
    return pending


# --------------------------------------------------------------------------- #
# Task 582: resumable, content-addressed incumbent static-pack evaluation
# --------------------------------------------------------------------------- #
def _sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def verify_pinned_v2_pack(path: str = DEFAULT_PACK_V2_PATH) -> list[dict]:
    """Fail closed unless the exact storage-pinned v2 pack is present.

    ``dataset_registry.pull`` is intentionally used only to recover a missing
    cache.  The bytes are then checked against the plan pin, not merely a row
    count or a mutable registry entry.
    """
    meta = str(Path(path).with_suffix(".meta.json"))
    from chess_trainer import dataset_registry, object_store
    if not os.path.exists(path):
        dataset_registry.pull(PACK_V2_VERSION, path, meta)
    if not os.path.isfile(path) or not os.path.isfile(meta):
        raise RuntimeError("exact r1z2_evalpack_v2 is missing; storage pull is required")
    if _sha256_file(path) != PINNED_V2_SHA256 or _sha256_file(meta) != PINNED_V2_META_SHA256:
        raise RuntimeError("r1z2_evalpack_v2 bytes do not match the storage-pinned hashes")
    # When storage is configured, require both immutable source objects too.
    if object_store.is_enabled() and not (
        object_store.exists(f"chess-trainer/datasets/{PACK_V2_VERSION}.jsonl")
        and object_store.exists(f"chess-trainer/datasets/{PACK_V2_VERSION}.meta.json")
    ):
        raise RuntimeError("storage-pinned v2 source objects are absent")
    rows = load_pack(path)
    if len(rows) != PACK_V2_POSITIONS:
        raise RuntimeError(f"pinned v2 pack has {len(rows)} rows, expected {PACK_V2_POSITIONS}")
    return rows


def _canonical_bytes(value: object) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def verify_pinned_registry_entry(entry: dict | None) -> None:
    if not entry or entry.get("sampler_path") != PINNED_INCUMBENT_SAMPLER:
        raise RuntimeError("pinned incumbent registry identity no longer matches")
    if hashlib.sha256(_canonical_bytes(entry)).hexdigest() != PINNED_INCUMBENT_REGISTRY_SHA256:
        raise RuntimeError("pinned incumbent registry entry hash no longer matches")


def _load_state(path: Path) -> dict:
    if not path.exists():
        return {
            "schema": "pinned-incumbent-static-eval-state/1",
            "pack_sha256": PINNED_V2_SHA256,
            "pack_meta_sha256": PINNED_V2_META_SHA256,
            "checkpoint_id": PINNED_INCUMBENT_ID,
            "sampler_path": PINNED_INCUMBENT_SAMPLER,
            "policy": "raw-full-legal-set-sequence-logprob-first-argmax/1",
            "next_index": 0,
            "records": [],
        }
    state = json.loads(path.read_text())
    if not isinstance(state.get("next_index"), int) or not isinstance(state.get("records"), list):
        raise RuntimeError("invalid incumbent evaluation resume state")
    return state


def run_pinned_incumbent_eval(
    scorer,
    *,
    state_path: str,
    pack_path: str = DEFAULT_PACK_V2_PATH,
    max_usd: float,
    usd_per_score_call: float,
    max_score_calls: int,
    run_id: str = "incumbent-v2",
    upload: bool = True,
    manifest_path: str | None = None,
    pointer_path: str | None = None,
    observed_retry_warnings: int | None = None,
) -> dict:
    """Score the exact incumbent under the shipped full-legal-set policy.

    ``scorer(board) -> (legal_uci, logprobs)`` is normally
    :func:`evaluate.score_legal_moves`.  State is atomically persisted after
    every position, so a killed process can resume without repeating paid
    calls.  The dollar guard uses a caller-supplied *upper bound* per scoring
    call and checks the next complete position before it is sent.
    """
    if not (0 < max_usd <= 100):
        raise ValueError("max_usd must be > 0 and no greater than the authorized $100")
    if usd_per_score_call <= 0 or max_score_calls <= 0:
        raise ValueError("positive conservative per-call price and call cap are required")
    pack = verify_pinned_v2_pack(pack_path)
    state_file = Path(state_path)
    state_file.parent.mkdir(parents=True, exist_ok=True)
    state = _load_state(state_file)
    expected_state_pins = {
        "schema": "pinned-incumbent-static-eval-state/1",
        "pack_sha256": PINNED_V2_SHA256,
        "pack_meta_sha256": PINNED_V2_META_SHA256,
        "checkpoint_id": PINNED_INCUMBENT_ID,
        "sampler_path": PINNED_INCUMBENT_SAMPLER,
        "policy": "raw-full-legal-set-sequence-logprob-first-argmax/1",
    }
    if any(state.get(key) != value for key, value in expected_state_pins.items()):
        raise RuntimeError("resume state is not bound to the frozen pack/checkpoint/policy pins")
    if state["next_index"] != len(state["records"]) or state["next_index"] > len(pack):
        raise RuntimeError("resume state is not aligned to the pinned pack")
    for index, (record, row) in enumerate(zip(state["records"], pack, strict=False)):
        expected_calls = chess.Board(row["fen"]).legal_moves.count()
        provenance = record.get("provenance", {})
        if (
            record.get("index") != index
            or record.get("fen") != row["fen"]
            or record.get("score_calls") != expected_calls
            or provenance.get("checkpoint_id") != PINNED_INCUMBENT_ID
            or provenance.get("sampler_path") != PINNED_INCUMBENT_SAMPLER
            or provenance.get("pack_sha256") != PINNED_V2_SHA256
        ):
            raise RuntimeError(f"resume record {index} is not aligned to the frozen evidence")
        choice = record.get("choice_uci")
        if record.get("failure") is None and (
            choice not in row["moves"]
            or record.get("regret_cp")
            != max(row["moves"].values()) - row["moves"][choice]
        ):
            raise RuntimeError(f"resume record {index} has invalid choice/regret evidence")

    calls = sum(int(r["score_calls"]) for r in state["records"])
    for index in range(state["next_index"], len(pack)):
        row = pack[index]
        board = chess.Board(row["fen"])
        needed = board.legal_moves.count()
        if calls + needed > max_score_calls or (calls + needed) * usd_per_score_call > max_usd:
            break
        failure = None
        choice = regret = None
        try:
            candidates, scores = scorer(board)
            if list(candidates) != chess_core.legal_moves_sorted(board) or len(scores) != needed:
                raise RuntimeError("always-score scorer did not return exactly every sorted legal move")
            best = max(range(len(scores)), key=lambda i: scores[i])  # first argmax is shipped tie break
            choice = candidates[best]
            regret = max(row["moves"].values()) - row["moves"][choice]
        except Exception as exc:
            failure = f"{type(exc).__name__}: {exc}"
        record = {
            "index": index, "fen": row["fen"], "stratum": row.get("stratum"),
            "choice_uci": choice, "regret_cp": regret, "failure": failure,
            "score_calls": needed,
            "provenance": {"checkpoint_id": PINNED_INCUMBENT_ID,
                           "sampler_path": PINNED_INCUMBENT_SAMPLER,
                           "policy": "raw full-legal-set sequence-logprob first-argmax",
                           "pack_sha256": PINNED_V2_SHA256},
        }
        state["records"].append(record)
        state["next_index"] += 1
        calls += needed
        write_json_atomic(str(state_file), state)

    complete = state["next_index"] == len(pack)
    manifest = {
        "schema": "pinned-incumbent-static-eval/1", "run_id": run_id,
        "created_at": datetime.now(timezone.utc).isoformat(), "complete": complete,
        "next_index": state["next_index"], "score_calls": calls,
        "failures": sum(bool(record.get("failure")) for record in state["records"]),
        "max_score_calls": max_score_calls, "max_usd": max_usd,
        "usd_per_score_call_upper_bound": usd_per_score_call,
        "pack": {"version": PACK_V2_VERSION, "sha256": PINNED_V2_SHA256,
                 "metadata_sha256": PINNED_V2_META_SHA256},
        "provenance": {
            "provider": "tinker",
            "checkpoint_id": PINNED_INCUMBENT_ID,
            "sampler_path": PINNED_INCUMBENT_SAMPLER,
            "registry_entry_canonical_sha256": PINNED_INCUMBENT_REGISTRY_SHA256,
            "shipped_policy_snapshot_sha256": PINNED_POLICY_SNAPSHOT_SHA256,
            "policy": "raw full-legal-set sequence-logprob first-argmax",
            "excluded_shipped_stages": [
                "opening variance (requires move history)",
                "mate guard",
                "draw guard (requires move history for repetition claims)",
            ],
            "tie_break": "first maximum in sorted legal UCI order",
            "failure_handling": "one nullable failure field per aligned position; zero failures required for a frozen comparison",
            "transport_watchdog_seconds": 300,
            "transport_max_attempts_per_position": 3,
            "observed_retry_warnings": observed_retry_warnings,
            "retry_accounting_limitation": "score_calls count logical legal completions; Tinker exposes no idempotency key, so transport-level exactly-once is not claimed",
        },
        "records": state["records"],
    }
    payload = _canonical_bytes(manifest)
    digest = hashlib.sha256(payload).hexdigest()
    result = {"manifest": manifest, "sha256": digest,
              "object_key": f"{INCUMBENT_EVAL_PREFIX}/{run_id}/{digest}.json"}
    if manifest_path:
        Path(manifest_path).parent.mkdir(parents=True, exist_ok=True)
        write_json_atomic(manifest_path, manifest)
    if upload:
        from chess_trainer import object_store
        if not object_store.is_enabled():
            raise RuntimeError("Object Storage is required; refusing local-only paid evidence")
        with tempfile.NamedTemporaryFile("wb", delete=False) as out:
            out.write(payload)
            temp_name = out.name
        try:
            if not object_store.upload_file(temp_name, result["object_key"]):
                raise RuntimeError("could not upload immutable evaluation manifest")
        finally:
            os.unlink(temp_name)
        # Read-after-write verification makes this a tracked hash pointer, not
        # an optimistic upload claim.
        remote = object_store.download_text(result["object_key"])
        if remote is None or hashlib.sha256(remote.encode()).hexdigest() != digest:
            raise RuntimeError("Object Storage manifest verification failed")
        if pointer_path:
            pointer = {
                "schema": "pinned-incumbent-static-eval-pointer/1",
                "run_id": run_id,
                "object_key": result["object_key"],
                "manifest_sha256": digest,
                "pack_sha256": PINNED_V2_SHA256,
                "pack_meta_sha256": PINNED_V2_META_SHA256,
                "checkpoint_id": PINNED_INCUMBENT_ID,
                "sampler_path": PINNED_INCUMBENT_SAMPLER,
                "complete": manifest["complete"],
                "positions": len(manifest["records"]),
                "failures": manifest["failures"],
            }
            Path(pointer_path).parent.mkdir(parents=True, exist_ok=True)
            write_json_atomic(pointer_path, pointer)
    return result


def _validate_static_manifest(
    value: dict,
    *,
    incumbent: bool = False,
    pack_rows: list[dict] | None = None,
) -> list[dict]:
    records = value.get("records")
    pack = value.get("pack", {})
    if (
        value.get("complete") is not True
        or value.get("failures") != 0
        or value.get("next_index") != PACK_V2_POSITIONS
        or not isinstance(records, list)
        or len(records) != PACK_V2_POSITIONS
        or pack.get("version") != PACK_V2_VERSION
        or pack.get("sha256") != PINNED_V2_SHA256
        or pack.get("metadata_sha256") != PINNED_V2_META_SHA256
    ):
        raise ValueError("result is not a complete failure-free pinned v2 static manifest")
    if [row.get("index") for row in records] != list(range(PACK_V2_POSITIONS)):
        raise ValueError("static manifest indices are not contiguous and complete")
    pack_rows = pack_rows if pack_rows is not None else verify_pinned_v2_pack()
    if len(pack_rows) != PACK_V2_POSITIONS:
        raise ValueError("verified pinned pack has an unexpected row count")
    for index, (record, pack_row) in enumerate(zip(records, pack_rows, strict=True)):
        choice = record.get("choice_uci")
        moves = pack_row["moves"]
        if (
            record.get("index") != index
            or record.get("fen") != pack_row["fen"]
            or choice not in moves
            or record.get("regret_cp") != max(moves.values()) - moves[choice]
        ):
            raise ValueError(
                f"static manifest position {index} does not match the pinned pack labels"
            )
    if incumbent:
        provenance = value.get("provenance", {})
        if (
            provenance.get("provider") != "tinker"
            or provenance.get("checkpoint_id") != PINNED_INCUMBENT_ID
            or provenance.get("sampler_path") != PINNED_INCUMBENT_SAMPLER
            or provenance.get("registry_entry_canonical_sha256")
            != PINNED_INCUMBENT_REGISTRY_SHA256
            or provenance.get("shipped_policy_snapshot_sha256")
            != PINNED_POLICY_SNAPSHOT_SHA256
            or provenance.get("observed_retry_warnings") != 0
        ):
            raise ValueError("incumbent manifest provenance does not match the frozen pins")
    return records


def verify_local_incumbent_manifest(pointer_file: str, manifest_file: str) -> dict:
    """Authenticate a local incumbent manifest against the tracked pointer."""
    pointer = json.loads(Path(pointer_file).read_text())
    manifest = json.loads(Path(manifest_file).read_text())
    if pointer.get("schema") != "pinned-incumbent-static-eval-pointer/1":
        raise ValueError("invalid incumbent pointer schema")
    digest = hashlib.sha256(_canonical_bytes(manifest)).hexdigest()
    if digest != pointer.get("manifest_sha256"):
        raise ValueError("local incumbent manifest hash does not match the tracked pointer")
    if (
        pointer.get("pack_sha256") != PINNED_V2_SHA256
        or pointer.get("pack_meta_sha256") != PINNED_V2_META_SHA256
        or pointer.get("checkpoint_id") != PINNED_INCUMBENT_ID
        or pointer.get("sampler_path") != PINNED_INCUMBENT_SAMPLER
        or pointer.get("complete") is not True
        or pointer.get("positions") != PACK_V2_POSITIONS
        or pointer.get("failures") != 0
    ):
        raise ValueError("incumbent pointer does not match the frozen evaluation pins")
    _validate_static_manifest(manifest, incumbent=True)
    return manifest


def pull_incumbent_manifest(pointer_file: str, manifest_file: str) -> dict:
    """Materialize the immutable incumbent result from storage, then verify it."""
    from chess_trainer import object_store

    pointer = json.loads(Path(pointer_file).read_text())
    object_key = pointer.get("object_key")
    if not isinstance(object_key, str) or not object_key.startswith(INCUMBENT_EVAL_PREFIX + "/"):
        raise ValueError("incumbent pointer has an invalid object key")
    text = object_store.download_text(object_key)
    if text is None:
        raise RuntimeError("frozen incumbent manifest is unavailable in Object Storage")
    destination = Path(manifest_file)
    destination.parent.mkdir(parents=True, exist_ok=True)
    tmp = destination.with_name(destination.name + ".tmp")
    tmp.write_text(text)
    try:
        verified = verify_local_incumbent_manifest(pointer_file, str(tmp))
        os.replace(tmp, destination)
    finally:
        if tmp.exists():
            tmp.unlink()
    return verified


def paired_external_comparison(
    pointer_file: str, incumbent_file: str, external_file: str
) -> dict:
    """Read-only, strictly authenticated aligned regret comparison."""
    left = verify_local_incumbent_manifest(pointer_file, incumbent_file)
    right = json.loads(Path(external_file).read_text())
    pack_rows = verify_pinned_v2_pack()
    a = _validate_static_manifest(left, incumbent=True, pack_rows=pack_rows)
    b = _validate_static_manifest(right, pack_rows=pack_rows)
    if len(a) != len(b):
        raise ValueError("result files do not contain the same number of positions")
    pairs = []
    for x, y in zip(a, b, strict=True):
        if x.get("index") != y.get("index") or x.get("fen") != y.get("fen"):
            raise ValueError("result files are not aligned to the same pinned positions")
        if x.get("regret_cp") is not None and y.get("regret_cp") is not None:
            pairs.append(x["regret_cp"] - y["regret_cp"])
    mean = statistics.fmean(pairs) if pairs else None
    se = (
        statistics.stdev(pairs) / math.sqrt(len(pairs))
        if len(pairs) > 1 else None
    )
    return {"aligned_positions": len(a), "paired_regret_positions": len(pairs),
            "incumbent_minus_external_mean_regret_cp": mean,
            "paired_regret_se_cp": se,
            "paired_regret_95ci_cp": (
                [mean - 1.96 * se, mean + 1.96 * se]
                if mean is not None and se is not None else None
            )}


def main() -> None:
    parser = argparse.ArgumentParser(description="Capped resumable pinned incumbent evaluation")
    parser.add_argument("--execute", action="store_true", help="required acknowledgement before paid calls")
    parser.add_argument("--state")
    parser.add_argument("--max-usd", type=float)
    parser.add_argument("--usd-per-score-call", type=float,
                        help="conservative provider upper bound, including retries")
    parser.add_argument("--max-score-calls", type=int)
    parser.add_argument("--run-id", default="incumbent-v2")
    parser.add_argument("--manifest")
    parser.add_argument("--pointer")
    parser.add_argument("--observed-retry-warnings", type=int)
    parser.add_argument(
        "--compare", nargs=3,
        metavar=("INCUMBENT_POINTER", "INCUMBENT_JSON", "EXTERNAL_JSON"),
    )
    parser.add_argument(
        "--pull-incumbent", nargs=2,
        metavar=("INCUMBENT_POINTER", "LOCAL_JSON"),
    )
    args = parser.parse_args()
    if args.pull_incumbent:
        manifest = pull_incumbent_manifest(*args.pull_incumbent)
        print(json.dumps({
            "local_path": args.pull_incumbent[1],
            "positions": len(manifest["records"]),
            "manifest_sha256": hashlib.sha256(_canonical_bytes(manifest)).hexdigest(),
        }, indent=2))
        return
    if args.compare:
        print(json.dumps(paired_external_comparison(*args.compare), indent=2))
        return
    if not args.execute:
        raise SystemExit("refusing paid calls: pass --execute after confirming the conservative price bound")
    if None in (args.state, args.max_usd, args.usd_per_score_call, args.max_score_calls):
        parser.error("--state, --max-usd, --usd-per-score-call and --max-score-calls are required with --execute")
    from chess_trainer.evaluate import score_legal_moves
    from chess_trainer.tinker_io import ResilientSamplingClient
    from chess_trainer import checkpoints
    entry = checkpoints.get_checkpoint(PINNED_INCUMBENT_ID)
    try:
        verify_pinned_registry_entry(entry)
    except RuntimeError as exc:
        raise SystemExit(f"{exc} task 582") from exc
    # Construct from the byte-pinned sampler URI directly.  The generic
    # evaluate loader follows provider/default precedence and can therefore
    # select an unrelated current default when CHESS_PROVIDER is set.
    client = ResilientSamplingClient(model_path=PINNED_INCUMBENT_SAMPLER)
    print(json.dumps(run_pinned_incumbent_eval(
        lambda board: score_legal_moves(client, board), state_path=args.state,
        max_usd=args.max_usd, usd_per_score_call=args.usd_per_score_call,
        max_score_calls=args.max_score_calls, run_id=args.run_id,
        manifest_path=args.manifest, pointer_path=args.pointer,
        observed_retry_warnings=args.observed_retry_warnings), indent=2))


if __name__ == "__main__":
    main()
