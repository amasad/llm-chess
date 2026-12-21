"""Offline freeze/verification helpers for the Searchless Chess comparison.

This module does not load a model, contact a provider, play a game, or run an
engine.  It only verifies the pre-registered inputs and deterministically
materialises scenarios accepted by ``provider_parity_bench.play_matched_game``.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import re
from contextlib import contextmanager
from typing import Any, Iterable

import chess


SCHEMA = "chess-native-reference-evaluation-plan/1"
DOCS_DIR = Path(__file__).resolve().parents[1] / "docs/research/chess_native_reference"
DEFAULT_PLAN_PATH = DOCS_DIR / "evaluation_plan.json"


class PlanIntegrityError(RuntimeError):
    """A frozen plan or one of its inputs no longer matches its pin."""


class FrozenOpponentError(RuntimeError):
    """The experiment-only opponent does not match the frozen specification."""


def canonical_json(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def canonical_sha256(value: Any) -> str:
    return hashlib.sha256(canonical_json(value).encode("utf-8")).hexdigest()


def file_sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _read_json(path: Path) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise PlanIntegrityError(f"cannot read frozen JSON {path}: {exc}") from exc


def load_plan(path: str | Path = DEFAULT_PLAN_PATH) -> dict[str, Any]:
    """Load and verify the plan document and every frozen byte-level pin."""
    plan_path = Path(path).resolve()
    plan = _read_json(plan_path)
    if plan.get("schema") != SCHEMA:
        raise PlanIntegrityError("unexpected evaluation-plan schema")
    expected = plan.get("plan_sha256")
    body = {key: value for key, value in plan.items() if key != "plan_sha256"}
    if expected != canonical_sha256(body):
        raise PlanIntegrityError("evaluation plan canonical hash mismatch")
    ceiling = plan.get("authorization", {}).get("all_in_paid_usd_ceiling")
    if ceiling not in (0, 100):
        raise PlanIntegrityError("evaluation-plan paid ceiling must be the authorized $0 or $100")

    root = plan_path.parents[3]  # chess-trainer/
    for pin in plan.get("file_pins", []):
        target = root / pin["path"]
        if not target.is_file():
            raise PlanIntegrityError(f"pinned input is absent: {pin['path']}")
        if file_sha256(target) != pin["sha256"]:
            raise PlanIntegrityError(f"pinned input hash mismatch: {pin['path']}")
    for pin in plan.get("external_file_pins", []):
        target = Path(pin["path"])
        if not target.is_file():
            raise PlanIntegrityError(f"pinned external input is absent: {target}")
        if file_sha256(target) != pin["sha256"]:
            raise PlanIntegrityError(f"pinned external input hash mismatch: {target}")
    return plan


def _board_from_history(moves: Iterable[str], identifier: str) -> chess.Board:
    board = chess.Board()
    for uci in moves:
        try:
            move = chess.Move.from_uci(uci)
        except ValueError as exc:
            raise PlanIntegrityError(f"{identifier}: malformed move {uci!r}") from exc
        if move not in board.legal_moves:
            raise PlanIntegrityError(f"{identifier}: illegal move {uci!r}")
        board.push(move)
    if board.is_game_over():
        raise PlanIntegrityError(f"{identifier}: terminal frozen history")
    return board


def paired_scenarios(
    records: Iterable[dict[str, Any]],
    *,
    repetitions: int,
    seed_base: int,
    source_cluster_id: str,
) -> list[dict[str, Any]]:
    """Pair every frozen history with both model colours and fixed policy seeds.

    ``records`` use ``id`` and either ``moves`` or ``moves_uci``.  The result is
    directly consumable by the existing common-opening game runner.  A scenario
    is a *matched pair*: candidate and incumbent must both receive the exact
    dictionary, rather than rebuilding or advancing a shared RNG.  The seed is
    only for the incumbent's numpy/random opening variance.  Calibrated
    Stockfish's UCI strength limiting is stochastic and exposes no seed control,
    so this helper deliberately does not claim or emit an opponent seed.
    """
    if repetitions <= 0:
        raise ValueError("repetitions must be positive")
    rows = list(records)
    if not rows:
        raise ValueError("at least one frozen history is required")
    scenarios: list[dict[str, Any]] = []
    seen: set[str] = set()
    for opening_index, record in enumerate(rows):
        opening_id = str(record["id"])
        if opening_id in seen:
            raise PlanIntegrityError(f"duplicate opening id {opening_id!r}")
        seen.add(opening_id)
        history = list(record.get("moves_uci", record.get("moves", [])))
        board = _board_from_history(history, opening_id)
        supplied_fen = record.get("fen")
        if supplied_fen is not None and supplied_fen != board.fen():
            raise PlanIntegrityError(f"{opening_id}: FEN does not match full history")
        for repetition in range(repetitions):
            for color_index, model_is_white in enumerate((True, False)):
                scenario_id = (
                    f"{opening_id}-r{repetition:02d}-"
                    f"{'w' if model_is_white else 'b'}"
                )
                scenarios.append({
                    "id": scenario_id,
                    "name": record.get("name", opening_id),
                    "moves_uci": history,
                    "fen": board.fen(),
                    "model_is_white": model_is_white,
                    "incumbent_rng_seed": seed_base + repetition * 1000
                    + opening_index * 2 + color_index,
                    "source_cluster_id": source_cluster_id,
                    "opening_cluster_id": opening_id,
                })
    return scenarios


def materialize_suites(
    path: str | Path = DEFAULT_PLAN_PATH,
) -> dict[str, list[dict[str, Any]]]:
    """Verify pins and derive the fixed screen and confirmation scenarios."""
    plan = load_plan(path)
    plan_path = Path(path).resolve()
    inputs = _read_json(plan_path.parent / plan["suite_design"]["frozen_inputs"])
    screen = paired_scenarios(
        inputs["screen_openings"],
        repetitions=plan["suite_design"]["screen"]["repetitions"],
        seed_base=plan["suite_design"]["screen"]["seed_base"],
        source_cluster_id=inputs["screen_source_cluster_id"],
    )
    confirmation = paired_scenarios(
        inputs["screen_openings"],
        repetitions=plan["suite_design"]["confirmation"]["repetitions"],
        seed_base=plan["suite_design"]["confirmation"]["seed_base"],
        source_cluster_id=inputs["screen_source_cluster_id"],
    )
    expected = plan["suite_design"]
    if len(screen) != expected["screen"]["matched_pairs"]:
        raise PlanIntegrityError("screen scenario count differs from freeze")
    if len(confirmation) != expected["confirmation"]["matched_pairs"]:
        raise PlanIntegrityError("confirmation scenario count differs from freeze")
    if canonical_sha256(screen) != expected["screen"]["scenario_sha256"]:
        raise PlanIntegrityError("screen scenarios differ from freeze")
    if canonical_sha256(confirmation) != expected["confirmation"]["scenario_sha256"]:
        raise PlanIntegrityError("confirmation scenarios differ from freeze")
    return {"screen": screen, "confirmation": confirmation}


def static_pack_status(path: str | Path = DEFAULT_PLAN_PATH) -> dict[str, Any]:
    """Report local static-pack verification; never pulls, rebuilds, or networks."""
    plan = load_plan(path)
    pack = dict(plan["static_pack"])
    root = Path(path).resolve().parents[3]
    body = root / pack["path"]
    metadata = root / pack["metadata_path"]
    if not body.is_file() or not metadata.is_file():
        pack["local_status"] = "missing_pull_required"
        return pack
    if (
        file_sha256(body) != pack["body_sha256"]
        or file_sha256(metadata) != pack["metadata_sha256"]
    ):
        raise PlanIntegrityError("local static-pack bytes do not match scoring pins")
    pack["local_status"] = "locally_verified"
    return pack


@contextmanager
def open_frozen_opponent(
    path: str | Path = DEFAULT_PLAN_PATH,
    *,
    engine_factory=None,
):
    """Open the exact frozen Stockfish opponent, fresh for one game.

    The executable is re-hashed immediately before launch, the UCI handshake
    name must identify Stockfish 17, and Threads/Hash are configured exactly as
    frozen.  The yielded callable is the existing calibrated Elo-1500 opponent.
    This helper intentionally has no multi-game lifecycle: callers must enter a
    new context for every game.  ``engine_factory`` is solely an offline-test
    seam and receives the already-verified absolute executable path.
    """
    frozen = load_plan(path)
    spec = frozen["suite_design"]["opponent"]
    binary = Path(spec["stockfish_binary_path"])
    expected_hash = spec["stockfish_binary_sha256"]
    external = {
        pin["path"]: pin["sha256"] for pin in frozen.get("external_file_pins", [])
    }
    if external.get(str(binary)) != expected_hash:
        raise PlanIntegrityError("opponent binary is not identically pinned externally")
    if file_sha256(binary) != expected_hash:
        raise PlanIntegrityError("opponent binary changed after plan verification")
    if (
        spec.get("uci_elo") != 1500
        or spec.get("think_time_seconds") != 0.05
        or spec.get("threads") != 1
        or spec.get("hash_mb") != 16
        or not spec.get("fresh_engine_process_per_game")
    ):
        raise PlanIntegrityError("opponent settings differ from the frozen experiment")

    if engine_factory is None:
        import chess.engine

        engine_factory = chess.engine.SimpleEngine.popen_uci
    engine = engine_factory(str(binary))
    try:
        name = str(getattr(engine, "id", {}).get("name", ""))
        if re.match(r"^Stockfish 17(?:\b|$)", name) is None:
            raise FrozenOpponentError(
                f"UCI identity is not the pinned Stockfish 17: {name!r}"
            )
        engine.configure({"Threads": 1, "Hash": 16})
        from chess_trainer.elo_ladder import elo_opponent

        yield elo_opponent(engine, 1500, 0.05)
    finally:
        engine.quit()
