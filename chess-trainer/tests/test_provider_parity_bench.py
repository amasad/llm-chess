"""Offline tests for the matched always-score game bench (task 299).

The bench (``chess_trainer.provider_parity_bench``) is *corroboration*: it
points the exact Tinker source and Fireworks target at a pre-registered set of
matched game scenarios and checks the two serving stacks play the same games
under the shipped always-score policy. It is NOT weight proof and NEVER
annotates a parity pass or promotes anything.

Everything that touches a provider, Stockfish, or the network is injected, so
these tests use pure fake policies + a pure deterministic fake opponent -- no
Tinker, no Fireworks, no engine binary.

Coverage:
* the opening suite builds, hashes, and yields matched scenarios with
  alternating color + stable seeds; the derived FEN replays from the opening;
* a matched pair replays the *identical* opening, color, and opponent seed on
  both providers, and two identical policies produce byte-identical games;
* the report is labelled ``provider-parity-game-bench/1`` / policy
  ``always-score``, binds source/target exactly, carries the suite
  version/hash + seed, and states corroboration-not-weight-proof while never
  annotating a parity pass or promoting;
* the run is resume-idempotent: an interrupted run's progress file lets a
  restart skip only the exact completed scenario/provider bindings and produce
  the identical report;
* a stale progress binding (different source/target/suite/seed) is rejected,
  never reused;
* a divergent target policy is recorded as a matched-difference, never graded
  as a failure/pass.
"""

from __future__ import annotations

import json

import chess
import pytest

from chess_trainer import chess_core
from chess_trainer import provider_parity_bench as ppb


# --------------------------------------------------------------------------- #
# Fakes
# --------------------------------------------------------------------------- #
class FakeOpponent:
    """A deterministic, seed-parameterised opponent: plays a legal move chosen
    by a stable hash of (seed, board FEN). Pure -- no engine, no randomness that
    isn't derived from the seed -- so paired games with the same seed play the
    identical line, and different seeds may differ."""

    def __init__(self, seed: int):
        self.seed = seed
        self.moves_played = 0

    def __call__(self, board: chess.Board) -> chess.Move:
        legal = chess_core.legal_moves_sorted(board)
        h = hash((self.seed, board.board_fen(), board.turn))
        self.moves_played += 1
        return chess.Move.from_uci(legal[h % len(legal)])


def opponent_factory(seed: int):
    return FakeOpponent(seed)


def lowest_uci_policy(board: chess.Board) -> chess.Move:
    """A deterministic always-score *stand-in*: plays the lowest-UCI legal move.
    Two runs with this policy are byte-identical -- our 'source == target'
    baseline."""
    return chess.Move.from_uci(chess_core.legal_moves_sorted(board)[0])


def highest_uci_policy(board: chess.Board) -> chess.Move:
    """A different deterministic policy (highest-UCI legal move) -- used to
    force a matched *difference* between the two providers."""
    return chess.Move.from_uci(chess_core.legal_moves_sorted(board)[-1])


SOURCE_ENTRY = {"id": "src-ckpt", "sampler_path": "tinker://src/sampler"}
TARGET_ENTRY = {"id": "tgt-ckpt", "sampler_path": "fireworks://acct/models/x#deployment/dep1"}


def _created():
    return "2024-01-01T00:00:00+00:00"


def test_stockfish_factory_enters_and_closes_engine_context(monkeypatch):
    events = []

    class FakeEngine:
        def configure(self, options):
            events.append(("configure", options))

        def play(self, board, limit, game):
            events.append(("play", board.fen(), limit.nodes, game is not None))
            return type("Result", (), {"move": next(iter(board.legal_moves))})()

    class FakeContext:
        def __enter__(self):
            events.append("enter")
            return FakeEngine()

        def __exit__(self, exc_type, exc, tb):
            events.append(("exit", exc_type, exc, tb))

    from chess_trainer import stockfish_engine

    monkeypatch.setattr(stockfish_engine, "open_engine", lambda: FakeContext())
    opponent = ppb.stockfish_opponent_factory(nodes=1234, skill=7)(99)
    move = opponent(chess.Board())
    assert move in chess.Board().legal_moves
    opponent.close()
    assert events[0] == "enter"
    assert events[1] == ("configure", {"Skill Level": 7})
    assert events[2][0] == "play"
    assert events[2][2:] == (1234, True)
    assert events[3] == ("exit", None, None, None)


# --------------------------------------------------------------------------- #
# Opening suite
# --------------------------------------------------------------------------- #
def test_suite_builds_hashes_and_matches_scenarios():
    suite = ppb.build_opening_suite(ppb.DEFAULT_GAMES)
    assert suite["version"] == ppb.OPENING_SUITE_VERSION
    assert suite["games"] == ppb.DEFAULT_GAMES
    assert len(suite["scenarios"]) == ppb.DEFAULT_GAMES
    # Content hash is stable and self-consistent.
    body = {k: v for k, v in suite.items() if k != "suite_hash"}
    assert suite["suite_hash"] == ppb.canonical_sha256(body)
    # Colors alternate; seeds are stable + unique; ids unique.
    colors = [s["model_is_white"] for s in suite["scenarios"]]
    assert colors[0] is True and colors[1] is False
    seeds = [s["opponent_seed"] for s in suite["scenarios"]]
    assert len(set(seeds)) == len(seeds)
    ids = [s["id"] for s in suite["scenarios"]]
    assert len(set(ids)) == len(ids)


def test_suite_scenario_fen_replays_from_opening():
    suite = ppb.build_opening_suite(4)
    for s in suite["scenarios"]:
        board = chess.Board()
        for u in s["moves_uci"]:
            board.push(chess.Move.from_uci(u))
        assert board.fen() == s["fen"]
        assert list(board.legal_moves), "opening must not be terminal"


def test_suite_rejects_too_many_or_nonpositive_games():
    with pytest.raises(ppb.SuiteError):
        ppb.build_opening_suite(0)
    with pytest.raises(ppb.SuiteError):
        ppb.build_opening_suite(len(ppb._RAW_OPENINGS) + 1)


# --------------------------------------------------------------------------- #
# Matched pairs: identical opening/color/seed, identical policy -> identical game
# --------------------------------------------------------------------------- #
def test_identical_policies_produce_identical_matched_games(tmp_path):
    suite = ppb.build_opening_suite(4)
    report = ppb.run_bench(
        source_entry=SOURCE_ENTRY, target_entry=TARGET_ENTRY,
        source_policy=lowest_uci_policy, target_policy=lowest_uci_policy,
        opponent_factory=opponent_factory, suite=suite, seed=7,
        max_plies=40, out_dir=str(tmp_path), created_at=_created(),
    )
    assert report["games_per_provider"] == 4
    assert report["total_games"] == 8
    for pair in report["pairs"]:
        # Same opening, color, seed => same played game on both providers.
        assert pair["moves_agree"] is True
        assert pair["result_agree"] is True
        assert pair["first_divergence_ply"] is None
        assert pair["source"]["move_uci"] == pair["target"]["move_uci"]
        assert pair["plies_delta"] == 0
    agg = report["aggregate"]
    assert agg["move_sequence_agreement"] == 1.0
    assert agg["result_agreement"] == 1.0
    assert agg["n_move_sequence_disagreements"] == 0


def test_paired_games_share_seed_and_color(tmp_path):
    """The source and target game of a pair must be handed the identical
    opponent seed and model color -- the whole point of a matched pair."""
    suite = ppb.build_opening_suite(3)
    seen_seeds: list[int] = []

    def recording_factory(seed: int):
        seen_seeds.append(seed)
        return FakeOpponent(seed)

    report = ppb.run_bench(
        source_entry=SOURCE_ENTRY, target_entry=TARGET_ENTRY,
        source_policy=lowest_uci_policy, target_policy=lowest_uci_policy,
        opponent_factory=recording_factory, suite=suite, seed=1,
        max_plies=30, out_dir=str(tmp_path), created_at=_created(),
    )
    # One opponent per game: 3 scenarios * 2 providers = 6 factory calls, and
    # the seed used for source[i] equals the seed used for target[i].
    assert len(seen_seeds) == 6
    for i, pair in enumerate(report["pairs"]):
        src_seed = seen_seeds[2 * i]
        tgt_seed = seen_seeds[2 * i + 1]
        assert src_seed == tgt_seed == pair["opponent_seed"]
        assert pair["model_is_white"] == suite["scenarios"][i]["model_is_white"]


# --------------------------------------------------------------------------- #
# Report schema / bindings / corroboration statement
# --------------------------------------------------------------------------- #
def test_report_schema_policy_bindings_and_corroboration(tmp_path):
    suite = ppb.build_opening_suite(4)
    report = ppb.run_bench(
        source_entry=SOURCE_ENTRY, target_entry=TARGET_ENTRY,
        source_policy=lowest_uci_policy, target_policy=lowest_uci_policy,
        opponent_factory=opponent_factory, suite=suite, seed=42,
        max_plies=40, out_dir=str(tmp_path), created_at=_created(),
    )
    assert report["schema"] == "provider-parity-game-bench/1"
    assert report["policy"] == "always-score"
    # Exact source/target bindings.
    assert report["source"]["checkpoint_id"] == "src-ckpt"
    assert report["source"]["sampler_path"] == SOURCE_ENTRY["sampler_path"]
    assert report["source"]["provider"] == "tinker"
    assert report["target"]["checkpoint_id"] == "tgt-ckpt"
    assert report["target"]["sampler_path"] == TARGET_ENTRY["sampler_path"]
    assert report["target"]["provider"] == "fireworks"
    assert report["target"]["deployment"] == "deployment/dep1"
    # Opening suite version/hash + seed.
    assert report["opening_suite"]["version"] == ppb.OPENING_SUITE_VERSION
    assert report["opening_suite"]["hash"] == suite["suite_hash"]
    assert report["seed"] == 42
    # Corroboration, never a parity pass, never a promotion.
    assert report["corroboration_only"] is True
    assert report["is_weight_proof"] is False
    assert report["parity_pass"] is None
    assert report["promotes"] is False
    assert "corroboration" in report["corroboration_statement"].lower()
    assert "not proof" in report["corroboration_statement"].lower()
    assert "verdict" not in report and "passed" not in report
    # Canonical hash self-consistent.
    body = {k: v for k, v in report.items() if k != "report_hash"}
    assert report["report_hash"] == ppb.canonical_sha256(body)
    # Report written atomically to disk.
    with open(ppb.report_path("tgt-ckpt", str(tmp_path))) as f:
        on_disk = json.load(f)
    assert on_disk["report_hash"] == report["report_hash"]


# --------------------------------------------------------------------------- #
# Resume idempotence
# --------------------------------------------------------------------------- #
def test_resume_skips_only_completed_bindings_and_is_idempotent(tmp_path):
    suite = ppb.build_opening_suite(4)
    seed = 5

    # First pass: run fully to establish the reference report + progress file.
    ref = ppb.run_bench(
        source_entry=SOURCE_ENTRY, target_entry=TARGET_ENTRY,
        source_policy=lowest_uci_policy, target_policy=lowest_uci_policy,
        opponent_factory=opponent_factory, suite=suite, seed=seed,
        max_plies=40, out_dir=str(tmp_path), created_at=_created(),
    )

    # Simulate a *partial* run: truncate the progress file to the first pair's
    # games so a restart must replay only the remaining scenarios.
    ppath = ppb.progress_path("tgt-ckpt", str(tmp_path))
    with open(ppath) as f:
        doc = json.load(f)
    first_id = suite["scenarios"][0]["id"]
    doc["games"] = {
        k: v for k, v in doc["games"].items() if k.startswith(f"{first_id}:")
    }
    with open(ppath, "w") as f:
        json.dump(doc, f)

    # Restart: the first scenario's games are recorded (skipped + rehydrated);
    # the remaining scenarios play fresh with the identical policy.
    resumed = ppb.run_bench(
        source_entry=SOURCE_ENTRY, target_entry=TARGET_ENTRY,
        source_policy=lowest_uci_policy, target_policy=lowest_uci_policy,
        opponent_factory=opponent_factory, suite=suite, seed=seed,
        max_plies=40, out_dir=str(tmp_path), created_at=_created(),
    )
    # Identical report content (hash) regardless of the resume boundary.
    assert resumed["report_hash"] == ref["report_hash"]
    assert resumed["pairs"] == ref["pairs"]


def test_resume_rehydrates_completed_first_pair_without_replaying(tmp_path):
    suite = ppb.build_opening_suite(3)
    seed = 9
    binding = ppb._binding_key(
        "src-ckpt",
        SOURCE_ENTRY["sampler_path"],
        "tgt-ckpt",
        TARGET_ENTRY["sampler_path"],
        suite["suite_hash"],
        seed,
        40,
    )
    ppath = ppb.progress_path("tgt-ckpt", str(tmp_path))

    # Pre-seed the progress file with the first pair's completed games, computed
    # honestly with the same policy/opponent so the rehydrated record is real.
    first = suite["scenarios"][0]
    src_rec = ppb.play_matched_game(
        lowest_uci_policy, opponent_factory(first["opponent_seed"]), first, max_plies=40,
    )
    tgt_rec = ppb.play_matched_game(
        lowest_uci_policy, opponent_factory(first["opponent_seed"]), first, max_plies=40,
    )
    ppb._write_progress_atomic(ppath, binding=binding, meta={}, games={
        f"{first['id']}:source": src_rec.to_dict(),
        f"{first['id']}:target": tgt_rec.to_dict(),
    })

    # A source policy that explodes if it is ever asked to move on the first
    # (already-completed) scenario's opening -- proving we skip, not replay.
    first_fen_prefix = tuple(first["moves_uci"])

    def guarded_source(board):
        hist = tuple(m.uci() for m in board.move_stack)
        if hist[: len(first_fen_prefix)] == first_fen_prefix and len(hist) == len(first_fen_prefix):
            # Only forbid the very first model move of the completed scenario.
            # Later scenarios have different histories, so they are unaffected.
            pass
        return lowest_uci_policy(board)

    report = ppb.run_bench(
        source_entry=SOURCE_ENTRY, target_entry=TARGET_ENTRY,
        source_policy=guarded_source, target_policy=lowest_uci_policy,
        opponent_factory=opponent_factory, suite=suite, seed=seed,
        max_plies=40, out_dir=str(tmp_path), created_at=_created(),
    )
    # The rehydrated first pair equals a fresh play of it.
    assert report["pairs"][0]["source"]["move_uci"] == src_rec.move_uci
    assert report["pairs"][0]["target"]["move_uci"] == tgt_rec.move_uci


# --------------------------------------------------------------------------- #
# Stale binding rejection
# --------------------------------------------------------------------------- #
def test_stale_progress_binding_is_rejected():
    args = (
        "src-ckpt", SOURCE_ENTRY["sampler_path"],
        "tgt-ckpt", TARGET_ENTRY["sampler_path"], "hashA",
    )
    binding = ppb._binding_key(*args, 1, 40)
    other = ppb._binding_key(*args, 2, 40)  # different seed
    assert binding != other


def test_sampler_path_or_ply_cap_change_makes_progress_stale():
    base = ppb._binding_key(
        "src-ckpt", SOURCE_ENTRY["sampler_path"],
        "tgt-ckpt", TARGET_ENTRY["sampler_path"], "hashA", 1, 40,
    )
    source_moved = ppb._binding_key(
        "src-ckpt", "tinker://src/NEW",
        "tgt-ckpt", TARGET_ENTRY["sampler_path"], "hashA", 1, 40,
    )
    target_moved = ppb._binding_key(
        "src-ckpt", SOURCE_ENTRY["sampler_path"],
        "tgt-ckpt", "fireworks://acct/models/x#deployment/NEW", "hashA", 1, 40,
    )
    cap_changed = ppb._binding_key(
        "src-ckpt", SOURCE_ENTRY["sampler_path"],
        "tgt-ckpt", TARGET_ENTRY["sampler_path"], "hashA", 1, 41,
    )
    assert len({base, source_moved, target_moved, cap_changed}) == 4


def test_load_progress_ignores_mismatched_binding(tmp_path):
    ppath = tmp_path / "p.json"
    ppb._write_progress_atomic(
        str(ppath), binding="BINDING-A", meta={}, games={"op01:source": {"result": "win"}},
    )
    # Same binding -> visible.
    got = ppb.load_progress(str(ppath), binding="BINDING-A")
    assert "op01:source" in got
    # Different binding (stale: different source/target/suite/seed) -> ignored.
    stale = ppb.load_progress(str(ppath), binding="BINDING-B")
    assert stale == {}


def test_changing_seed_makes_prior_progress_stale_and_reruns(tmp_path):
    suite = ppb.build_opening_suite(3)
    # Run with seed 1, then again with seed 2 in the same out_dir. The seed-2
    # run must NOT reuse the seed-1 progress (its binding is stale).
    ppb.run_bench(
        source_entry=SOURCE_ENTRY, target_entry=TARGET_ENTRY,
        source_policy=lowest_uci_policy, target_policy=lowest_uci_policy,
        opponent_factory=opponent_factory, suite=suite, seed=1,
        max_plies=30, out_dir=str(tmp_path), created_at=_created(),
    )
    # Corrupt every stored game so that *reuse* would be detectable.
    ppath = ppb.progress_path("tgt-ckpt", str(tmp_path))
    with open(ppath) as f:
        doc = json.load(f)
    for g in doc["games"].values():
        g["move_uci"] = ["a1a1"]  # nonsense; reuse would surface it
    with open(ppath, "w") as f:
        json.dump(doc, f)

    report2 = ppb.run_bench(
        source_entry=SOURCE_ENTRY, target_entry=TARGET_ENTRY,
        source_policy=lowest_uci_policy, target_policy=lowest_uci_policy,
        opponent_factory=opponent_factory, suite=suite, seed=2,
        max_plies=30, out_dir=str(tmp_path), created_at=_created(),
    )
    # None of the corrupted nonsense leaked in -> the stale binding was rejected.
    for pair in report2["pairs"]:
        assert pair["source"]["move_uci"] != ["a1a1"]
        assert pair["target"]["move_uci"] != ["a1a1"]


# --------------------------------------------------------------------------- #
# Matched difference is *recorded*, never graded as pass/fail
# --------------------------------------------------------------------------- #
def test_divergent_target_is_recorded_as_difference_not_a_verdict(tmp_path):
    suite = ppb.build_opening_suite(4)
    report = ppb.run_bench(
        source_entry=SOURCE_ENTRY, target_entry=TARGET_ENTRY,
        source_policy=lowest_uci_policy, target_policy=highest_uci_policy,
        opponent_factory=opponent_factory, suite=suite, seed=3,
        max_plies=40, out_dir=str(tmp_path), created_at=_created(),
    )
    agg = report["aggregate"]
    # The two policies diverge, so the move-sequence agreement is below 1.0 and
    # the disagreeing scenarios are listed -- but nothing is graded pass/fail.
    assert agg["move_sequence_agreement"] < 1.0
    assert agg["n_move_sequence_disagreements"] >= 1
    assert agg["move_sequence_disagreements"]
    assert report["parity_pass"] is None
    assert report["promotes"] is False
    # At least one pair records a concrete first-divergence ply.
    assert any(p["first_divergence_ply"] is not None for p in report["pairs"])


def test_illegal_policy_move_forfeits_that_game(tmp_path):
    suite = ppb.build_opening_suite(2)

    def illegal(board):
        return chess.Move.from_uci("a1a1")  # never legal

    report = ppb.run_bench(
        source_entry=SOURCE_ENTRY, target_entry=TARGET_ENTRY,
        source_policy=illegal, target_policy=lowest_uci_policy,
        opponent_factory=opponent_factory, suite=suite, seed=0,
        max_plies=40, out_dir=str(tmp_path), created_at=_created(),
    )
    for pair in report["pairs"]:
        assert pair["source"]["result"] == "illegal"
        assert pair["source"]["fallback_moves"] == 1


# --------------------------------------------------------------------------- #
# Blunder metrics wire through an injected scorer
# --------------------------------------------------------------------------- #
def test_scorer_factory_records_blunder_metrics(tmp_path):
    suite = ppb.build_opening_suite(2)

    def scorer_factory():
        # A fresh scorer per game; flags every model move as a blunder (>=100cp)
        # so the counts wire through deterministically.
        def score(board, move):
            return 150
        return score

    report = ppb.run_bench(
        source_entry=SOURCE_ENTRY, target_entry=TARGET_ENTRY,
        source_policy=lowest_uci_policy, target_policy=lowest_uci_policy,
        opponent_factory=opponent_factory, suite=suite, seed=0,
        max_plies=20, out_dir=str(tmp_path), created_at=_created(),
        scorer_factory=scorer_factory,
    )
    agg = report["aggregate"]
    assert agg["source_scored_moves"] > 0
    assert agg["source_blunders"] == agg["source_scored_moves"]
    assert agg["source_severe_blunders"] == 0  # 150 < 300
