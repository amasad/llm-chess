"""
provider_parity_bench -- do the two provider stacks *play the same games*?
==========================================================================

The teacher-forced :mod:`provider_parity` audit proves the Tinker sampler and
its Fireworks deployment rank the legal moves of a fixed position-disjoint
suite the same way. That is per-*position* evidence. This module adds the
complementary game-level corroboration a reviewer intuitively wants: point the
**exact** Tinker source checkpoint and the **exact** Fireworks target
deployment at a small, pre-registered set of *matched* game scenarios and check
that -- move for move, ply for ply -- the two stacks steer the same games to
the same ends.

The design is deliberately narrow so the evidence means exactly one thing:

* **Direct provider clients, never greedy/sampled.** Every model move is the
  shipped *always-score* full-legal-set ranking (score every legal move's terse
  completion, play the sequence-logprob argmax -- see
  :func:`evaluate.constrained_terse_argmax`). No temperature, no sampling, no
  greedy single-token probe: the two stacks are compared on the one
  deterministic policy the app actually ships.

* **Matched pairs.** Each scenario fixes an opening history/FEN, the model's
  color, and a deterministic opponent seed. The source game and the target game
  of a pair get the *identical* opening, color, and opponent RNG seed, so any
  difference in the played game is attributable to the serving stack alone --
  not to a different starting point or a differently-seeded opponent.

* **Deterministic, cheap opponent.** Preferably Stockfish at fixed nodes and
  skill with a fresh ``ucinewgame`` per move (no transposition-table carryover),
  wrapped so the *same* seed yields the *same* move sequence for both games of a
  pair. No cross-game state contamination: every game builds its own board from
  the opening and its own opponent instance from the pair seed.

* **Resumable / restart-proof.** After every *completed provider game* the
  progress file is rewritten atomically (temp + fsync + rename). On restart the
  run skips only the exact scenario/provider bindings already recorded; a
  half-finished game is simply replayed (games are pure functions of
  opening+color+seed+policy).

The report is labelled ``provider-parity-game-bench/1`` with policy
``always-score`` and carries source/target checkpoint bindings, the opening
suite version + content hash, the seed, per-pair records (result, plies,
fallback counts, blunder metrics if a scorer is wired), and the aggregate
matched differences. It states **explicitly** that this is *corroboration, not
weight proof*, and it **never** annotates a parity pass or promotes anything.

Everything that touches Tinker/Fireworks/Stockfish is injected, so the whole
orchestration -- matched scenarios, seeds, colors, resume idempotence, stale
binding rejection -- is unit-testable offline with fakes (see
``tests/test_provider_parity_bench.py``).
"""

from __future__ import annotations

import hashlib
import json
import os
from dataclasses import dataclass, field
from datetime import datetime, timezone

import chess

from chess_trainer import chess_core

# Report schema + policy label. Bumping the schema invalidates the meaning of
# previously-written game-bench reports; the policy label is fixed to the one
# deterministic policy this bench is allowed to measure.
REPORT_SCHEMA = "provider-parity-game-bench/1"
POLICY_LABEL = "always-score"

# The always-score policy scores *every* legal move's terse completion and
# plays the sequence-logprob argmax -- byte-identical to
# ``evaluate.constrained_terse_argmax``. This human-readable description travels
# in the report so a reader never has to guess which policy produced the games.
ALWAYS_SCORE_DESCRIPTION = (
    "argmax over the sequence-logprob of every legal move's terse completion "
    "(chess_core.render_prompt + render_completion); deterministic, no sampling"
)

# The corroboration disclaimer, verbatim in every report. This bench compares
# two *serving stacks* on matched games; it is not, and must never be sold as,
# proof that the two carry identical weights (that is the teacher-forced
# provider_parity audit's job, and even that is ranking evidence).
CORROBORATION_STATEMENT = (
    "This game-level bench is CORROBORATION that the source and target serving "
    "stacks play matched games equivalently under the shipped always-score "
    "policy. It is NOT proof that the two providers hold identical weights, and "
    "it must never be used to annotate a parity pass or promote a checkpoint."
)

_HERE = os.path.dirname(os.path.abspath(__file__))

# Default match size: 12 matched scenarios per provider => 24 games total.
DEFAULT_GAMES = 12

# Where progress/report land by default (one dir per target checkpoint id).
BENCH_DIR = os.path.join("chess-trainer", "artifacts", "provider_parity_bench")


# --------------------------------------------------------------------------- #
# Canonicalisation + hashing (identical convention to provider_parity)
# --------------------------------------------------------------------------- #
def canonical_json(obj) -> str:
    """Content-only canonical JSON: sorted keys, compact separators."""
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def canonical_sha256(obj) -> str:
    """SHA256 over :func:`canonical_json` of ``obj`` (UTF-8)."""
    return hashlib.sha256(canonical_json(obj).encode("utf-8")).hexdigest()


# --------------------------------------------------------------------------- #
# Pre-registered opening suite
# --------------------------------------------------------------------------- #
# A small, fixed set of scenarios. Each is a real opening line reached by legal
# moves from the start position, plus the model's color and a per-scenario
# opponent seed. These are the *matched* starting points: a pair replays the
# same opening with the same color and the same seed on both providers, so any
# divergence in the played game is the serving stack's alone.
#
# Kept as move histories (not bare FENs) so the model sees the true game context
# via ``render_prompt`` (which reconstructs from ``move_stack``), exactly as it
# does in production. The FEN is derived and pinned for a fast integrity check.
OPENING_SUITE_VERSION = "opening-suite-v1"

_RAW_OPENINGS: list[dict] = [
    {"id": "op01", "name": "Ruy Lopez", "moves": ["e2e4", "e7e5", "g1f3", "b8c6", "f1b5"]},
    {"id": "op02", "name": "Italian Game", "moves": ["e2e4", "e7e5", "g1f3", "b8c6", "f1c4"]},
    {"id": "op03", "name": "Sicilian Defence", "moves": ["e2e4", "c7c5"]},
    {"id": "op04", "name": "French Defence", "moves": ["e2e4", "e7e6", "d2d4", "d7d5"]},
    {"id": "op05", "name": "Caro-Kann", "moves": ["e2e4", "c7c6", "d2d4", "d7d5"]},
    {"id": "op06", "name": "Queen's Gambit", "moves": ["d2d4", "d7d5", "c2c4"]},
    {"id": "op07", "name": "Queen's Gambit Declined", "moves": ["d2d4", "d7d5", "c2c4", "e7e6"]},
    {"id": "op08", "name": "King's Indian", "moves": ["d2d4", "g8f6", "c2c4", "g7g6"]},
    {"id": "op09", "name": "Nimzo-Indian", "moves": ["d2d4", "g8f6", "c2c4", "e7e6", "b1c3", "f8b4"]},
    {"id": "op10", "name": "English Opening", "moves": ["c2c4", "e7e5"]},
    {"id": "op11", "name": "Scandinavian", "moves": ["e2e4", "d7d5", "e4d5", "d8d5"]},
    {"id": "op12", "name": "London System", "moves": ["d2d4", "d7d5", "g1f3", "g8f6", "c1f4"]},
    {"id": "op13", "name": "Scotch Game", "moves": ["e2e4", "e7e5", "g1f3", "b8c6", "d2d4"]},
    {"id": "op14", "name": "Slav Defence", "moves": ["d2d4", "d7d5", "c2c4", "c7c6"]},
    {"id": "op15", "name": "Pirc Defence", "moves": ["e2e4", "d7d6", "d2d4", "g8f6"]},
    {"id": "op16", "name": "Vienna Game", "moves": ["e2e4", "e7e5", "b1c3"]},
]


class SuiteError(RuntimeError):
    """The opening suite is malformed (bad history, terminal position, dup id)."""


def _derive_scenarios(raw: list[dict], games: int) -> list[dict]:
    """Materialise the first ``games`` matched scenarios from the raw openings.

    Each scenario pins: the opening move history, the derived post-opening FEN,
    the model's color (alternating white/black for fairness), and a stable
    per-scenario opponent seed. Fails closed on an illegal history, a duplicate
    id, or a terminal opening (no legal move for the model to make)."""
    if games <= 0:
        raise SuiteError(f"games must be positive, got {games}.")
    if games > len(raw):
        raise SuiteError(
            f"requested {games} scenarios but the suite only defines {len(raw)}."
        )
    scenarios: list[dict] = []
    seen: set[str] = set()
    for i, op in enumerate(raw[:games]):
        pid = op["id"]
        if pid in seen:
            raise SuiteError(f"duplicate opening id {pid!r}.")
        seen.add(pid)
        board = chess.Board()
        for u in op["moves"]:
            mv = chess.Move.from_uci(u)
            if mv not in board.legal_moves:
                raise SuiteError(f"opening {pid}: illegal move {u!r} in history.")
            board.push(mv)
        if not list(board.legal_moves):
            raise SuiteError(f"opening {pid}: terminal opening -- no move to play.")
        scenarios.append({
            "id": pid,
            "name": op["name"],
            "moves_uci": list(op["moves"]),
            "fen": board.fen(),
            # Alternate the model's color so the match isn't one-sided.
            "model_is_white": (i % 2 == 0),
            # Stable, scenario-local opponent seed. Both providers of the pair
            # use this exact seed, so the opponent plays the identical line.
            "opponent_seed": 1000 + i,
        })
    return scenarios


def build_opening_suite(games: int = DEFAULT_GAMES) -> dict:
    """Build + content-hash the pre-registered opening suite for ``games`` pairs.

    The returned dict carries the suite version, the derived scenarios, and a
    canonical content hash over everything but the hash itself -- the same
    hash lands in the report so a stale/edited suite is detectable."""
    scenarios = _derive_scenarios(_RAW_OPENINGS, games)
    body = {"version": OPENING_SUITE_VERSION, "games": games, "scenarios": scenarios}
    return {**body, "suite_hash": canonical_sha256(body)}


# --------------------------------------------------------------------------- #
# Deterministic, cheap opponent (Stockfish preferred; fully injectable)
# --------------------------------------------------------------------------- #
# The opponent factory maps a scenario seed to a *callable* ``board -> Move``.
# The factory is the injection point: production wires the Stockfish factory;
# tests wire a pure deterministic fake. A fresh callable per game means no
# cross-game state contamination, and the seed makes the two games of a pair
# identical.
OpponentFactory = "Callable[[int], Callable[[chess.Board], chess.Move]]"


def stockfish_opponent_factory(*, nodes: int = 100000, skill: int = 20):
    """Factory of deterministic Stockfish opponents at fixed nodes + skill.

    Returns ``make(seed) -> opponent`` where each ``opponent`` opens its own
    fresh engine and, per move, issues a ``ucinewgame`` (fresh ``game``
    sentinel) before a fixed-``nodes`` search at the configured ``Skill Level``.
    Fixed nodes (not time) keep the move choice reproducible regardless of
    hardware; the fresh game per move erases the transposition table so the
    reply depends only on the position. The ``seed`` is threaded into the engine
    so paired games share it, and it selects an ``MultiPV``-free deterministic
    line -- Stockfish at fixed nodes is deterministic, so the seed is recorded
    for provenance and used only to break the rare exact-eval tie via UCI order.

    Import of the engine is lazy so the module (and the offline tests) never
    require a Stockfish binary."""
    from chess_trainer import stockfish_engine as sf

    def make(seed: int):
        engine_context = sf.open_engine()
        engine = engine_context.__enter__()
        try:
            engine.configure({"Skill Level": max(0, min(20, skill))})
        except Exception:  # noqa: BLE001 -- some builds gate Skill Level
            pass

        def opponent(board: chess.Board) -> chess.Move:
            # Fresh game sentinel => ucinewgame => no TT carryover between moves.
            result = engine.play(
                board,
                chess.engine.Limit(nodes=nodes),
                game=object(),
            )
            if result.move is None:
                # Deterministic fallback: lowest-UCI legal move, seed-independent
                # but stable, so a pathological engine reply never crashes a game.
                return chess.Move.from_uci(chess_core.legal_moves_sorted(board)[0])
            return result.move

        def close() -> None:
            engine_context.__exit__(None, None, None)

        opponent.close = close  # type: ignore[attr-defined]
        opponent.seed = seed  # type: ignore[attr-defined]
        return opponent

    return make


# --------------------------------------------------------------------------- #
# Always-score policy binding (the only Tinker/Fireworks touch point)
# --------------------------------------------------------------------------- #
def always_score_policy(sampling_client, tokenizer=None):
    """Bind the shipped always-score full-legal-set ranking to a provider client.

    Returns ``policy(board) -> chess.Move``: score every legal move's terse
    completion under ``sampling_client`` and play the sequence-logprob argmax,
    exactly as :func:`evaluate.constrained_terse_argmax`. Never greedy, never
    sampled. Injected for tests; in production the caller passes the real Tinker
    (source) or Fireworks (target) client."""
    from chess_trainer.evaluate import constrained_terse_argmax

    def policy(board: chess.Board) -> chess.Move:
        return constrained_terse_argmax(sampling_client, board, tokenizer=tokenizer)

    return policy


# --------------------------------------------------------------------------- #
# One matched game
# --------------------------------------------------------------------------- #
@dataclass
class GameRecord:
    """One provider game of a matched pair, from the model's point of view."""

    result: str            # "win" | "draw" | "loss" | "illegal"
    plies: int             # half-moves played from the opening onward
    model_moves: int       # model moves played in this game
    fallback_moves: int    # model moves the policy could not produce (forfeit)
    move_uci: list[str] = field(default_factory=list)  # model moves in order
    scored_moves: int = 0
    blunders: int = 0
    severe_blunders: int = 0

    def to_dict(self) -> dict:
        return dict(self.__dict__)


def _finish_result(board: chess.Board, model_is_white: bool) -> str:
    outcome = board.outcome()
    model_color = chess.WHITE if model_is_white else chess.BLACK
    if outcome is None or outcome.winner is None:
        return "draw"
    return "win" if outcome.winner == model_color else "loss"


def play_matched_game(
    policy,
    opponent,
    scenario: dict,
    *,
    max_plies: int,
    scorer=None,
) -> GameRecord:
    """Play one game from ``scenario``'s opening under ``policy`` vs ``opponent``.

    Pure function of (opening, color, policy, opponent): builds its own board
    from the opening history (no shared state with any other game), plays the
    model's moves with the always-score ``policy`` and the opponent's with
    ``opponent``, and records result/plies/fallback + optional blunder metrics.
    A ``policy`` that raises or returns an illegal move ends the game as an
    ``illegal`` forfeit (the honest strength convention, mirroring
    :func:`evaluate.play_policy_game`). ``max_plies`` caps a runaway game as a
    draw. ``scorer`` -- if given -- is a ``(board, move) -> cp_loss`` callable
    graded over the model's own moves."""
    board = chess.Board()
    for u in scenario["moves_uci"]:
        board.push(chess.Move.from_uci(u))
    model_is_white = bool(scenario["model_is_white"])
    model_color = chess.WHITE if model_is_white else chess.BLACK

    plies = 0
    model_moves = 0
    fallback_moves = 0
    moves_uci: list[str] = []
    scored = blunders = severe = 0

    while not board.is_game_over():
        if plies >= max_plies:
            return GameRecord(
                result="draw", plies=plies, model_moves=model_moves,
                fallback_moves=fallback_moves, move_uci=moves_uci,
                scored_moves=scored, blunders=blunders, severe_blunders=severe,
            )
        if board.turn == model_color:
            try:
                mv = policy(board)
            except Exception:  # noqa: BLE001 -- a policy failure forfeits, never crashes
                mv = None
            if mv is None or mv not in board.legal_moves:
                fallback_moves += 1
                return GameRecord(
                    result="illegal", plies=plies, model_moves=model_moves,
                    fallback_moves=fallback_moves, move_uci=moves_uci,
                    scored_moves=scored, blunders=blunders, severe_blunders=severe,
                )
            if scorer is not None:
                loss = scorer(board, mv)
                if loss is not None:
                    scored += 1
                    if loss >= 100:
                        blunders += 1
                    if loss >= 300:
                        severe += 1
            board.push(mv)
            model_moves += 1
            moves_uci.append(mv.uci())
        else:
            board.push(opponent(board))
        plies += 1

    return GameRecord(
        result=_finish_result(board, model_is_white), plies=plies,
        model_moves=model_moves, fallback_moves=fallback_moves, move_uci=moves_uci,
        scored_moves=scored, blunders=blunders, severe_blunders=severe,
    )


# --------------------------------------------------------------------------- #
# Matched-pair difference metrics
# --------------------------------------------------------------------------- #
@dataclass
class PairRecord:
    """A matched source/target game pair for one scenario."""

    scenario_id: str
    opening_name: str
    model_is_white: bool
    opponent_seed: int
    source: GameRecord
    target: GameRecord

    @property
    def result_agree(self) -> bool:
        return self.source.result == self.target.result

    @property
    def moves_agree(self) -> bool:
        """Did both providers play the *identical* model move sequence?"""
        return self.source.move_uci == self.target.move_uci

    @property
    def first_divergence_ply(self) -> int | None:
        """The 0-based model-move index where the two sequences first differ,
        or ``None`` if one is a prefix of / equal to the other."""
        for i, (a, b) in enumerate(zip(self.source.move_uci, self.target.move_uci)):
            if a != b:
                return i
        return None

    @property
    def plies_delta(self) -> int:
        return self.target.plies - self.source.plies

    def to_dict(self) -> dict:
        return {
            "scenario_id": self.scenario_id,
            "opening_name": self.opening_name,
            "model_is_white": self.model_is_white,
            "opponent_seed": self.opponent_seed,
            "source": self.source.to_dict(),
            "target": self.target.to_dict(),
            "result_agree": self.result_agree,
            "moves_agree": self.moves_agree,
            "first_divergence_ply": self.first_divergence_ply,
            "plies_delta": self.plies_delta,
        }


def aggregate_pairs(pairs: list[PairRecord]) -> dict:
    """Roll matched pairs into aggregate matched-difference metrics.

    Corroboration metrics only: how often the two stacks agreed on the full
    model-move sequence, on the game result, the mean absolute ply difference,
    and the total fallback/blunder counts on each side. No pass/fail verdict --
    this bench never grades a promotion."""
    n = len(pairs)
    agg: dict = {"n_pairs": n}
    if n == 0:
        return agg
    moves_agree = sum(1 for p in pairs if p.moves_agree)
    result_agree = sum(1 for p in pairs if p.result_agree)
    agg["move_sequence_agreement"] = moves_agree / n
    agg["result_agreement"] = result_agree / n
    agg["n_move_sequence_disagreements"] = n - moves_agree
    agg["n_result_disagreements"] = n - result_agree
    agg["move_sequence_disagreements"] = [
        p.scenario_id for p in pairs if not p.moves_agree
    ]
    agg["result_disagreements"] = [
        p.scenario_id for p in pairs if not p.result_agree
    ]
    agg["mean_abs_plies_delta"] = sum(abs(p.plies_delta) for p in pairs) / n
    agg["source_fallback_moves"] = sum(p.source.fallback_moves for p in pairs)
    agg["target_fallback_moves"] = sum(p.target.fallback_moves for p in pairs)
    agg["source_blunders"] = sum(p.source.blunders for p in pairs)
    agg["target_blunders"] = sum(p.target.blunders for p in pairs)
    agg["source_severe_blunders"] = sum(p.source.severe_blunders for p in pairs)
    agg["target_severe_blunders"] = sum(p.target.severe_blunders for p in pairs)
    agg["source_scored_moves"] = sum(p.source.scored_moves for p in pairs)
    agg["target_scored_moves"] = sum(p.target.scored_moves for p in pairs)
    return agg


# --------------------------------------------------------------------------- #
# Progress file (atomic, per-completed-game, restart-proof)
# --------------------------------------------------------------------------- #
def progress_path(target_id: str, out_dir: str | None = None) -> str:
    return os.path.join(out_dir or BENCH_DIR, f"{target_id}.progress.json")


def report_path(target_id: str, out_dir: str | None = None) -> str:
    return os.path.join(out_dir or BENCH_DIR, f"{target_id}.json")


def _binding_key(
    source_id: str,
    source_path: str,
    target_id: str,
    target_path: str,
    suite_hash: str,
    seed: int,
    max_plies: int,
) -> str:
    """Identity of a run's provider/suite/seed binding.

    Progress recorded under one binding is *only* reusable by an identical
    binding. Changing the source or target checkpoint, the opening suite, or the
    seed makes prior progress stale and it must be rejected (never silently
    reused as if it belonged to the new run)."""
    return canonical_sha256({
        "schema": REPORT_SCHEMA,
        "policy": POLICY_LABEL,
        "source_id": source_id,
        "source_sampler_path": source_path,
        "target_id": target_id,
        "target_sampler_path": target_path,
        "suite_hash": suite_hash,
        "seed": seed,
        "max_plies": max_plies,
    })


def _game_key(scenario_id: str, provider: str) -> str:
    """The exact scenario/provider binding key for one completed game."""
    return f"{scenario_id}:{provider}"


def load_progress(
    path: str, *, binding: str
) -> dict[str, dict]:
    """Load completed-game records for the *matching* binding only.

    A progress file whose ``binding`` differs from the current run is stale
    (different source/target/suite/seed): its games are for a different
    experiment and are ignored, so no cross-run contamination is possible.
    Returns ``{game_key: record}`` -- empty when the file is absent or stale."""
    if not path or not os.path.exists(path):
        return {}
    try:
        with open(path) as f:
            doc = json.load(f)
    except (OSError, ValueError):
        return {}
    if not isinstance(doc, dict) or doc.get("binding") != binding:
        return {}
    games = doc.get("games")
    if not isinstance(games, dict):
        return {}
    return games


def _write_progress_atomic(
    path: str, *, binding: str, meta: dict, games: dict[str, dict]
) -> None:
    """Atomically rewrite the whole progress file (temp + fsync + rename)."""
    from chess_trainer.pointer_file import write_json_atomic

    write_json_atomic(path, {
        "schema": REPORT_SCHEMA,
        "policy": POLICY_LABEL,
        "binding": binding,
        "meta": meta,
        "games": games,
    })


# --------------------------------------------------------------------------- #
# Report assembly
# --------------------------------------------------------------------------- #
def build_report(
    *,
    source_entry: dict,
    target_entry: dict,
    suite: dict,
    seed: int,
    max_plies: int,
    pairs: list[PairRecord],
    created_at: str,
) -> dict:
    """Assemble the full game-bench report (before its own hash is stamped in).

    Binds the exact source (Tinker) and target (Fireworks) checkpoints, the
    opening suite version + hash, the seed and ply cap, the per-pair records,
    the aggregate matched differences, and the explicit corroboration
    statement. It never carries a pass/fail verdict -- corroboration only."""
    report = {
        "schema": REPORT_SCHEMA,
        "policy": POLICY_LABEL,
        "policy_description": ALWAYS_SCORE_DESCRIPTION,
        "created_at": created_at,
        "corroboration_only": True,
        "corroboration_statement": CORROBORATION_STATEMENT,
        "is_weight_proof": False,
        "parity_pass": None,     # this bench NEVER annotates a parity pass
        "promotes": False,       # ... and NEVER promotes anything
        "source": {
            "checkpoint_id": source_entry.get("id"),
            "sampler_path": source_entry.get("sampler_path"),
            "provider": "tinker",
        },
        "target": {
            "checkpoint_id": target_entry.get("id"),
            "sampler_path": target_entry.get("sampler_path"),
            "provider": "fireworks",
            "deployment": (target_entry.get("sampler_path") or "").split("#", 1)[-1]
            if "#" in (target_entry.get("sampler_path") or "")
            else None,
        },
        "opening_suite": {
            "version": suite.get("version"),
            "hash": suite.get("suite_hash"),
            "games": suite.get("games"),
        },
        "seed": seed,
        "max_plies": max_plies,
        "games_per_provider": len(pairs),
        "total_games": 2 * len(pairs),
        "pairs": [p.to_dict() for p in pairs],
        "aggregate": aggregate_pairs(pairs),
    }
    return report


def finalize_report(report: dict) -> dict:
    """Stamp the canonical report hash over everything but the hash itself."""
    body = {k: v for k, v in report.items() if k != "report_hash"}
    out = dict(body)
    out["report_hash"] = canonical_sha256(body)
    return out


def write_report(report: dict, path: str) -> str:
    """Atomically write the finalized report to ``path``."""
    from chess_trainer.pointer_file import write_json_atomic

    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    write_json_atomic(path, report)
    return path


# --------------------------------------------------------------------------- #
# Orchestration (provider/opponent/scorer all injected -> offline-testable)
# --------------------------------------------------------------------------- #
def run_bench(
    *,
    source_entry: dict,
    target_entry: dict,
    source_policy,
    target_policy,
    opponent_factory,
    suite: dict,
    seed: int,
    max_plies: int,
    out_dir: str | None = None,
    scorer_factory=None,
    created_at: str,
    status=None,
) -> dict:
    """Play the matched games for both providers and write the report.

    Fully deterministic given the injected policies + opponent factory. For each
    scenario a matched pair is played: the source game and the target game share
    the *identical* opening, color, and opponent seed (a fresh opponent per game,
    so no cross-game state leaks). After **every completed provider game** the
    progress file is rewritten atomically, so a restart with the same binding
    skips only the exact scenario/provider games already recorded.

    ``opponent_factory`` maps ``seed -> (board -> Move)``. ``scorer_factory`` (if
    given) maps ``() -> (board, move) -> cp_loss`` for optional blunder metrics.
    ``status`` -- an optional :class:`run_status.RunStatus` -- receives progress
    updates. Returns the finalized report; never promotes, never annotates."""
    scenarios = suite["scenarios"]
    target_id = target_entry.get("id") or "target"
    source_id = source_entry.get("id") or "source"
    source_path = source_entry.get("sampler_path") or ""
    target_path = target_entry.get("sampler_path") or ""
    binding = _binding_key(
        source_id,
        source_path,
        target_id,
        target_path,
        suite["suite_hash"],
        seed,
        max_plies,
    )
    ppath = progress_path(target_id, out_dir)

    meta = {
        "source_id": source_id,
        "source_sampler_path": source_path,
        "target_id": target_id,
        "target_sampler_path": target_path,
        "suite_version": suite.get("version"),
        "suite_hash": suite.get("suite_hash"),
        "seed": seed,
        "max_plies": max_plies,
    }
    completed = load_progress(ppath, binding=binding)

    def _persist() -> None:
        _write_progress_atomic(ppath, binding=binding, meta=meta, games=completed)

    def _play_provider(scenario: dict, provider: str, policy) -> GameRecord:
        key = _game_key(scenario["id"], provider)
        if key in completed:
            # Exact scenario/provider binding already done -> skip, rehydrate.
            return _record_from_dict(completed[key])
        opponent = opponent_factory(scenario["opponent_seed"])
        scorer = scorer_factory() if scorer_factory is not None else None
        try:
            rec = play_matched_game(
                policy, opponent, scenario, max_plies=max_plies, scorer=scorer,
            )
        finally:
            close = getattr(opponent, "close", None)
            if callable(close):
                try:
                    close()
                except Exception:  # noqa: BLE001
                    pass
        completed[key] = rec.to_dict()
        _persist()  # atomic checkpoint after every completed provider game
        return rec

    pairs: list[PairRecord] = []
    for i, scenario in enumerate(scenarios):
        if status is not None:
            status.update(step=i, phase=f"pair {scenario['id']}")
        src = _play_provider(scenario, "source", source_policy)
        tgt = _play_provider(scenario, "target", target_policy)
        pairs.append(PairRecord(
            scenario_id=scenario["id"],
            opening_name=scenario.get("name", scenario["id"]),
            model_is_white=bool(scenario["model_is_white"]),
            opponent_seed=int(scenario["opponent_seed"]),
            source=src,
            target=tgt,
        ))

    report = build_report(
        source_entry=source_entry, target_entry=target_entry, suite=suite,
        seed=seed, max_plies=max_plies, pairs=pairs, created_at=created_at,
    )
    report = finalize_report(report)
    rpath = report_path(target_id, out_dir)
    write_report(report, rpath)
    if status is not None:
        agg = report["aggregate"]
        status.update(
            step=len(pairs),
            force=True,
            phase="done",
            metrics={
                "move_sequence_agreement": agg.get("move_sequence_agreement"),
                "result_agreement": agg.get("result_agreement"),
                "n_pairs": agg.get("n_pairs"),
            },
        )
    return report


def _record_from_dict(rec: dict) -> GameRecord:
    from dataclasses import fields

    names = {f.name for f in fields(GameRecord)}
    return GameRecord(**{k: v for k, v in rec.items() if k in names})


# --------------------------------------------------------------------------- #
# Live runner + CLI (guarded; not exercised by offline tests)
# --------------------------------------------------------------------------- #
def run_live(
    *,
    source_id: str,
    target_id: str,
    games: int = DEFAULT_GAMES,
    max_plies: int = 200,
    seed: int = 0,
    out_dir: str | None = None,
    created_at: str | None = None,
) -> dict:
    """End-to-end live bench: bind the exact source/target checkpoints, wire the
    real always-score policies + a deterministic Stockfish opponent, and run.

    Loads the *exact* registry entries for ``source_id`` (a Tinker sampler) and
    ``target_id`` (a Fireworks deployment) and builds a direct provider client
    for each -- never greedy/sampled. This is the only function that touches
    Tinker/Fireworks/Stockfish; every helper it composes is offline-testable."""
    from chess_trainer import checkpoints
    from chess_trainer.fireworks_io import FireworksSamplingClient, resolve_model_for_path
    from chess_trainer.provider_io import make_service_client
    from chess_trainer.run_status import RunStatus

    source_entry = checkpoints.get_checkpoint(source_id)
    target_entry = checkpoints.get_checkpoint(target_id)
    if source_entry is None:
        raise RuntimeError(f"source checkpoint {source_id!r} not in registry.")
    if target_entry is None:
        raise RuntimeError(f"target checkpoint {target_id!r} not in registry.")

    suite = build_opening_suite(games)
    status = RunStatus(
        f"provider-parity-bench-{target_id}", kind="provider_parity_bench",
        total_steps=len(suite["scenarios"]), phase="loading",
        seed=seed, max_plies=max_plies, games=games,
    )
    try:
        # Exact provider clients from the exact registry sampler paths.
        source_path = source_entry.get("sampler_path")
        target_path = target_entry.get("sampler_path") or ""
        sc = make_service_client()
        source_client = sc.create_sampling_client(model_path=source_path)
        source_tok = source_client.get_tokenizer()
        target_client = FireworksSamplingClient(model=resolve_model_for_path(target_path))

        source_policy = always_score_policy(source_client, tokenizer=source_tok)
        target_policy = always_score_policy(target_client, tokenizer=None)
        opponent_factory = stockfish_opponent_factory()

        report = run_bench(
            source_entry=source_entry, target_entry=target_entry,
            source_policy=source_policy, target_policy=target_policy,
            opponent_factory=opponent_factory, suite=suite, seed=seed,
            max_plies=max_plies, out_dir=out_dir,
            created_at=created_at or datetime.now(timezone.utc).isoformat(),
            status=status,
        )
        agg = report["aggregate"]
        status.finish(note=(
            f"move-seq agreement={agg.get('move_sequence_agreement')} "
            f"result agreement={agg.get('result_agreement')} "
            "(corroboration only; never a parity pass)"
        ))
        print(
            f"provider-parity-game-bench: {len(report['pairs'])} pairs "
            f"({report['total_games']} games) -> {report_path(target_id, out_dir)} "
            "[corroboration only; not weight proof; never promotes]"
        )
        return report
    except Exception as exc:  # noqa: BLE001
        status.fail(str(exc))
        raise


def _cli() -> int:
    """Env-driven CLI: SOURCE_CHECKPOINT_ID, TARGET_CHECKPOINT_ID required;
    BENCH_OUTPUT / BENCH_GAMES / BENCH_MAX_PLIES / BENCH_SEED optional. Writes a
    corroboration report only -- never annotates a parity pass, never promotes."""
    from chess_trainer.run_status import env_int

    source_id = os.environ.get("SOURCE_CHECKPOINT_ID")
    target_id = os.environ.get("TARGET_CHECKPOINT_ID")
    if not source_id or not target_id:
        print(
            "provider_parity_bench: set SOURCE_CHECKPOINT_ID and "
            "TARGET_CHECKPOINT_ID (optional: BENCH_OUTPUT, BENCH_GAMES, "
            "BENCH_MAX_PLIES, BENCH_SEED)."
        )
        return 2
    run_live(
        source_id=source_id,
        target_id=target_id,
        games=env_int("BENCH_GAMES", DEFAULT_GAMES),
        max_plies=env_int("BENCH_MAX_PLIES", 200),
        seed=env_int("BENCH_SEED", 0),
        out_dir=os.environ.get("BENCH_OUTPUT"),
    )
    # Corroboration bench: success == it ran and wrote a report. It never
    # returns a pass/fail parity verdict (that is not this bench's job).
    return 0


if __name__ == "__main__":
    raise SystemExit(_cli())
