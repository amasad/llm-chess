"""Task #387: score *conversion*, not just move quality.

Covers the three halves of the change:

* :mod:`chess_trainer.lichess_audit` -- parsing the Lichess export, the
  finishing metrics derived from cached Stockfish evaluations, the analysis
  cache, and attribution to the checkpoint/policy that played;
* :mod:`chess_trainer.lichess_bot` -- finished games record which model and
  which serving flags played them;
* :mod:`chess_trainer.completion_benchmark` -- conversion and mate-conversion
  are reported by the standard bench next to match/blunder rates.

The metric tests feed *synthetic* evaluations so they assert arithmetic, not
Stockfish; one end-to-end test runs the real engine at a shallow depth.
"""

import json
import os
from dataclasses import asdict

import chess
import pytest

from chess_trainer import bench_forensics as bf
from chess_trainer import campaign_resume as cr
from chess_trainer import lichess_audit as la
from chess_trainer import run_status
from chess_trainer.completion_benchmark import CompletionReport, GameOutcome


# --------------------------------------------------------------------------- #
# helpers
# --------------------------------------------------------------------------- #
def _uci(sans: list[str]) -> list[str]:
    board = chess.Board()
    out = []
    for san in sans:
        mv = board.parse_san(san)
        out.append(mv.uci())
        board.push(mv)
    return out


def _game(moves: list[str], **over) -> dict:
    g = {
        "game_id": "abcd1234",
        "url": "https://lichess.org/abcd1234",
        "ts": "2026-08-01T00:00:00Z",
        "opponent": "someone",
        "opponent_rating": 1300,
        "our_rating": 1400,
        "rated": True,
        "speed": "blitz",
        "our_color": "white",
        "outcome": "win",
        "status": "mate",
        "moves": moves,
    }
    g.update(over)
    return g


def _evals(n_moves: int, **at) -> list[dict]:
    """A flat eval list for a game of ``n_moves``; ``at`` overrides positions
    by index, e.g. ``_evals(3, **{"0": {"cp": 500}})``."""
    out = [{"cp": 0, "mate": None, "best": None} for _ in range(n_moves + 1)]
    for k, v in at.items():
        out[int(k)] = {"cp": 0, "mate": None, "best": None, **v}
    return out


# --------------------------------------------------------------------------- #
# export parsing
# --------------------------------------------------------------------------- #
def _raw(**over) -> dict:
    raw = {
        "id": "xyz98765",
        "rated": True,
        "variant": "standard",
        "speed": "blitz",
        "status": "mate",
        "winner": "white",
        "createdAt": 1_750_000_000_000,
        "players": {
            "white": {"user": {"name": "examplebot"}, "rating": 1400},
            "black": {"user": {"name": "human"}, "rating": 1500},
        },
        "moves": "e4 e5 Bc4 Nc6 Qh5 Nf6 Qxf7#",
    }
    raw.update(over)
    return raw


def test_parse_game_normalises_one_export_row():
    g = la.parse_game(_raw(), "examplebot")  # username match is case-insensitive
    assert g["game_id"] == "xyz98765"
    assert g["our_color"] == "white"
    assert g["outcome"] == "win"
    assert g["opponent"] == "human" and g["opponent_rating"] == 1500
    assert g["moves"][:2] == ["e2e4", "e7e5"]
    assert g["url"].endswith("xyz98765")


def test_parse_game_reads_our_colour_and_loss_from_black_side():
    g = la.parse_game(_raw(players={
        "white": {"user": {"name": "human"}, "rating": 1500},
        "black": {"user": {"name": "examplebot"}, "rating": 1400},
    }), "examplebot")
    assert g["our_color"] == "black" and g["outcome"] == "loss"


def test_parse_game_marks_draws_and_aborts():
    assert la.parse_game(_raw(winner=None, status="draw"), "examplebot")["outcome"] == "draw"
    assert la.parse_game(
        _raw(winner=None, status="aborted"), "examplebot")["outcome"] == "abort"


@pytest.mark.parametrize("row", [
    _raw(variant="crazyhouse"),          # not standard chess
    _raw(status="started"),              # still being played
    _raw(moves=""),                      # aborted before a move
    _raw(players={"white": {"user": {"name": "a"}},
                  "black": {"user": {"name": "b"}}}),  # not our game
])
def test_parse_game_rejects_unauditable_rows(row):
    assert la.parse_game(row, "examplebot") is None


def test_parse_game_keeps_the_prefix_of_a_corrupt_move_list():
    g = la.parse_game(_raw(moves="e4 e5 Qzz9 Nf3"), "examplebot")
    assert g["moves"] == ["e2e4", "e7e5"]


# --------------------------------------------------------------------------- #
# finishing metrics
# --------------------------------------------------------------------------- #
def test_conversion_counts_a_won_game_that_reached_plus_300():
    moves = _uci(["e4", "e5", "Nf3", "Nc6", "Bc4"])
    facts = la.game_facts(_game(moves), _evals(len(moves), **{"0": {"cp": 400}}))
    assert facts["peak_cp"] == 400
    assert facts["reached_winning"] is True
    assert facts["reached_crushing"] is False
    summary = la.summarise([facts])
    assert summary["conversion"]["reached_winning"] == 1
    assert summary["conversion"]["won_from_winning"] == 1
    assert summary["conversion"]["conversion_rate"] == 1.0


def test_conversion_rate_counts_a_drawn_won_game_as_a_failure():
    moves = _uci(["e4", "e5", "Nf3"])
    won = la.game_facts(_game(moves), _evals(len(moves), **{"0": {"cp": 1000}}))
    drawn = la.game_facts(_game(moves, game_id="d", outcome="draw", status="draw"),
                          _evals(len(moves), **{"0": {"cp": 1000}}))
    conv = la.summarise([won, drawn])["conversion"]
    assert conv["reached_winning"] == 2 and conv["won_from_winning"] == 1
    assert conv["conversion_rate"] == 0.5
    assert conv["drew_from_winning"] == 1 and conv["lost_from_winning"] == 0
    assert conv["reached_crushing"] == 2 and conv["crushing_conversion_rate"] == 0.5


def test_opponent_advantage_never_counts_as_reaching_a_win():
    # +900 for the OPPONENT (our eval is negative) must not look like a
    # winning position we failed to convert.
    moves = _uci(["e4", "e5", "Nf3"])
    facts = la.game_facts(_game(moves, outcome="loss"),
                          _evals(len(moves), **{"0": {"cp": -900}}))
    assert facts["reached_winning"] is False
    assert la.summarise([facts])["conversion"]["conversion_rate"] is None


def test_mate_in_one_delivered_is_counted_as_a_chance_taken():
    moves = _uci(["e4", "e5", "Bc4", "Nc6", "Qh5", "Nf6", "Qxf7#"])
    facts = la.game_facts(_game(moves), _evals(len(moves)))
    assert facts["mate_in_one_offered"] == 1
    assert facts["mate_in_one_delivered"] == 1
    assert la.summarise([facts])["mate_in_one"]["mate_conversion_rate"] == 1.0


def test_mate_in_one_missed_is_counted_as_a_chance_lost():
    moves = _uci(["e4", "e5", "Bc4", "Nc6", "Qh5", "Nf6", "a3"])
    facts = la.game_facts(_game(moves, outcome="draw", status="draw"),
                          _evals(len(moves)))
    assert facts["mate_in_one_offered"] == 1
    assert facts["mate_in_one_delivered"] == 0
    assert la.summarise([facts])["mate_in_one"]["mate_conversion_rate"] == 0.0


def test_walking_into_a_mate_in_one_is_flagged_as_avoidable():
    # Fool's mate: 1. f3 e5 2. g4?? Qh4#. Every other second move avoids it.
    moves = _uci(["f3", "e5", "g4", "Qh4#"])
    facts = la.game_facts(_game(moves, outcome="loss"), _evals(len(moves)))
    assert facts["walked_into_mate"] == 1
    assert facts["walked_into_mate_avoidable"] == 1


def test_blunders_are_bucketed_by_how_good_the_position_already_was():
    # One move from +500 that leaves us at -100: a 600cp severe blunder in a
    # WINNING position -- the split the flat blunder rate hides.
    moves = _uci(["e4", "e5"])
    facts = la.game_facts(
        _game(moves),
        _evals(len(moves), **{"0": {"cp": 500}, "1": {"cp": 100}}),
    )
    assert facts["blunders"] == 1 and facts["severe_blunders"] == 1
    assert facts["by_bucket"]["winning"] == {"moves": 1, "blunders": 1, "severe": 1}
    bl = la.summarise([facts])["blunders"]
    assert bl["by_position"]["winning"]["blunder_rate"] == 1.0
    assert bl["scored_moves"] == 1  # only OUR moves are graded


def test_opponent_moves_are_never_graded():
    moves = _uci(["e4", "e5", "Nf3"])
    facts = la.game_facts(_game(moves), _evals(len(moves)))
    assert facts["scored_moves"] == 2  # plies 0 and 2, not black's reply


@pytest.mark.parametrize("post,best,expected", [
    ({"cp": 400, "mate": 1}, None, "allowed_mate"),
    ({"cp": 400}, "c6e5", "hung_piece"),
    ({"cp": 400}, "d7d5", "other"),
])
def test_severe_blunder_taxonomy(post, best, expected):
    moves = _uci(["Nf3", "Nc6", "Ne5"])   # 3rd ply hangs the knight on e5
    evals = _evals(len(moves), **{"3": {**post, "best": best}})
    facts = la.game_facts(_game(moves, outcome="loss"), evals)
    assert facts["taxonomy"] == {expected: 1}
    assert facts["worst_moves"][0]["cp_loss"] == 400


def test_missed_mate_outranks_a_hanging_piece_in_the_taxonomy():
    moves = _uci(["e4", "e5", "Bc4", "Nc6", "Qh5", "Nf6", "a3"])
    evals = _evals(len(moves), **{"7": {"cp": 400, "best": "f6h5"}})
    facts = la.game_facts(_game(moves, outcome="loss"), evals)
    assert facts["taxonomy"] == {"missed_mate": 1}


# --------------------------------------------------------------------------- #
# draw mechanics
# --------------------------------------------------------------------------- #
def test_draw_mechanism_threefold_repetition_and_final_material():
    shuffle = ["Nf3", "Nf6", "Ng1", "Ng8"] * 2
    moves = _uci(shuffle)
    facts = la.game_facts(_game(moves, outcome="draw", status="draw"),
                          _evals(len(moves)))
    assert facts["draw"] == "threefold_repetition"
    assert facts["final_material"] == 0
    assert la.summarise([facts])["draw_mechanics"] == {"threefold_repetition": 1}


def test_draw_mechanism_stalemate_is_named_from_the_lichess_status():
    board = chess.Board("7k/5Q2/6K1/8/8/8/8/8 w - - 0 1")
    move = board.parse_san("Qf6")  # stalemate
    board.push(move)
    assert la.classify_draw(board, "stalemate") == "stalemate"


def test_draw_mechanism_falls_back_to_agreement():
    assert la.classify_draw(chess.Board(), "draw") == "agreement"


# --------------------------------------------------------------------------- #
# performance rating
# --------------------------------------------------------------------------- #
def test_performance_rating_uses_the_linear_approximation():
    facts = [
        la.game_facts(_game(_uci(["e4"]), game_id="a", outcome="win",
                            opponent_rating=1200), _evals(1)),
        la.game_facts(_game(_uci(["e4"]), game_id="b", outcome="loss",
                            opponent_rating=1400), _evals(1)),
        la.game_facts(_game(_uci(["e4"]), game_id="c", outcome="draw",
                            opponent_rating=1300), _evals(1)),
    ]
    r = la.performance_rating(facts)
    assert r["games"] == 3 and r["opponent_avg_rating"] == 1300
    assert r["score"] == round(1.5 / 3, 4)
    assert r["performance_rating"] == 1300  # even score -> opponents' average


def test_performance_rating_ignores_casual_and_unrated_opponents():
    facts = [la.game_facts(_game(_uci(["e4"]), rated=False), _evals(1)),
             la.game_facts(_game(_uci(["e4"]), game_id="b",
                                 opponent_rating=None), _evals(1))]
    assert la.performance_rating(facts)["performance_rating"] is None


# --------------------------------------------------------------------------- #
# analysis cache (re-runs are incremental)
# --------------------------------------------------------------------------- #
def test_analysis_cache_roundtrip(tmp_path):
    evals = _evals(2)
    la.save_analysis("gid00001", 12, ["e2e4", "e7e5"], evals, str(tmp_path))
    assert la.load_analysis("gid00001", 12, 2, str(tmp_path)) == evals


def test_analysis_cache_misses_on_a_different_depth_or_length(tmp_path):
    la.save_analysis("gid00001", 12, ["e2e4", "e7e5"], _evals(2), str(tmp_path))
    assert la.load_analysis("gid00001", 20, 2, str(tmp_path)) is None
    assert la.load_analysis("gid00001", 12, 5, str(tmp_path)) is None
    assert la.load_analysis("missing", 12, 2, str(tmp_path)) is None


def test_analysis_cache_ignores_a_torn_file(tmp_path):
    path = la.cache_path("gid00001", str(tmp_path))
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        f.write('{"schema": "lichess-audit/1", "eva')
    assert la.load_analysis("gid00001", 12, 2, str(tmp_path)) is None


def test_analyse_games_uses_the_cache_and_only_analyses_new_games(tmp_path,
                                                                  monkeypatch):
    game = _game(_uci(["e4", "e5"]))
    la.save_analysis(game["game_id"], 12, game["moves"], _evals(2), str(tmp_path))

    def _boom(*a, **k):
        raise AssertionError("cached game must not reach Stockfish")

    monkeypatch.setattr(la.sf, "EnginePool", _boom)
    out = la.analyse_games([game], 12, 2, str(tmp_path), progress=False)
    assert out[game["game_id"]] == _evals(2)


def test_analyse_games_runs_stockfish_and_caches(tmp_path):
    """End-to-end against the real engine (shallow depth: seconds)."""
    game = _game(_uci(["e4", "e5", "Bc4", "Nc6", "Qh5", "Nf6", "Qxf7#"]))
    out = la.analyse_games([game], depth=4, workers=2,
                           cache_dir=str(tmp_path), progress=False)
    evals = out[game["game_id"]]
    assert len(evals) == len(game["moves"]) + 1
    assert all(isinstance(e["cp"], int) for e in evals)
    # The final position is checkmate: no engine call, exact value, no best move.
    assert evals[-1] == {"cp": -la.sf.MATE_VALUE_CP, "mate": 0, "best": None}
    assert la.load_analysis(game["game_id"], 4, len(game["moves"]),
                            str(tmp_path)) == evals


# --------------------------------------------------------------------------- #
# attribution (which checkpoint / policy played)
# --------------------------------------------------------------------------- #
def test_load_attribution_reads_the_bridge_bench_log(tmp_path):
    d = str(tmp_path)
    run_status.append_bench("lichess_bot", {
        "event": "game_finished", "game_id": "g1",
        "checkpoint_id": "sft-abc", "policy": {
            "always_score": True, "finishing_guards": "mate+draw",
            "opening_variance": True},
    }, d)
    run_status.append_bench("lichess_bot", {"event": "rating", "rating": 1400}, d)
    run_status.append_bench("lichess_bot", {
        "event": "game_finished", "game_id": "g0"}, d)  # pre-attribution game
    attr = la.load_attribution("lichess_bot", d)
    assert set(attr) == {"g1"}
    assert attr["g1"]["checkpoint_id"] == "sft-abc"
    assert attr["g1"]["policy_key"] == "always_score+guards=mate+draw+ovar"


def test_policy_key_is_stable_and_honest_about_unknowns():
    assert la.policy_key(None) == "unknown"
    assert la.policy_key({"always_score": False}) == "greedy+guards=none"


def test_report_slices_by_checkpoint_and_policy():
    moves = _uci(["e4", "e5", "Nf3"])
    a = la.game_facts(_game(moves, game_id="a"),
                      _evals(len(moves), **{"0": {"cp": 500}}))
    b = la.game_facts(_game(moves, game_id="b", outcome="loss"),
                      _evals(len(moves), **{"0": {"cp": 500}}))
    a["checkpoint_id"], a["policy_key"] = "ck-new", "always_score+guards=mate"
    b["checkpoint_id"], b["policy_key"] = "ck-old", "greedy+guards=none"
    report = la.build_report([a, b], "examplebot", 12, {"blitz": {"rating": 1400}})
    assert report["overall"]["conversion"]["conversion_rate"] == 0.5
    assert report["by_checkpoint"]["ck-new"]["conversion"]["conversion_rate"] == 1.0
    assert report["by_checkpoint"]["ck-old"]["conversion"]["conversion_rate"] == 0.0
    assert set(report["by_policy"]) == {"always_score+guards=mate",
                                        "greedy+guards=none"}


def test_unattributed_games_are_grouped_not_dropped():
    moves = _uci(["e4"])
    f = la.game_facts(_game(moves), _evals(1))
    f["checkpoint_id"] = f["policy_key"] = None
    report = la.build_report([f], "examplebot", 12)
    assert list(report["by_checkpoint"]) == ["unattributed"]


# --------------------------------------------------------------------------- #
# replay de-duplication and opponent-clustered uncertainty
# --------------------------------------------------------------------------- #
def _cluster_fact(
    sans: list[str], *, game_id: str, opponent: str, outcome: str,
    blunder: bool = False,
) -> dict:
    moves = _uci(sans)
    # Every game reached +400.  Preserve it after our first move unless this
    # fixture explicitly asks for a 400cp blunder.
    post_cp = 0 if blunder else -400
    facts = la.game_facts(
        _game(
            moves, game_id=game_id, opponent=opponent, outcome=outcome,
            status="mate",
        ),
        _evals(len(moves), **{
            "0": {"cp": 400},
            "1": {"cp": post_cp},
        }),
    )
    facts["checkpoint_id"] = facts["policy_key"] = "same"
    return facts


def test_replayed_exact_games_are_counted_raw_but_deduplicated_for_confidence():
    facts = [
        _cluster_fact(
            ["e4"], game_id="a", opponent="RepeatBot", outcome="loss",
            blunder=True,
        ),
        _cluster_fact(
            ["e4"], game_id="b", opponent="RepeatBot", outcome="loss",
            blunder=True,
        ),
        _cluster_fact(
            ["d4"], game_id="c", opponent="OtherBot", outcome="win",
        ),
    ]
    report = la.build_report(facts, "examplebot", 12)
    sampling = report["sampling"]
    assert sampling["total_games"] == report["overall"]["games"] == 3
    assert sampling["unique_move_sequences"] == 2
    assert sampling["duplicate_sequence_games"] == 1
    assert sampling["repeated_sequence_groups"] == 1
    assert sampling["games_in_repeated_sequences"] == 2
    assert sampling["repeated_sequences"][0]["game_ids"] == ["a", "b"]

    # Raw operational rates still count every record.
    assert report["overall"]["conversion"]["conversion_rate"] == round(1 / 3, 4)
    assert report["overall"]["blunders"]["blunder_rate"] == round(2 / 3, 4)
    # Confidence estimates count the repeated loss once.
    dedup = report["overall"]["uncertainty"]["sequence_deduplicated"]
    assert dedup["outcome_score"]["estimate"] == 0.5
    assert dedup["conversion_rate"]["estimate"] == 0.5
    assert dedup["blunder_rate"]["estimate"] == 0.5
    assert dedup["outcome_score"]["games"] == 2


def test_different_games_against_one_opponent_form_one_cluster():
    facts = [
        _cluster_fact(["e4"], game_id="a", opponent="RepeatBot", outcome="loss"),
        _cluster_fact(["d4"], game_id="b", opponent="repeatbot", outcome="win"),
        _cluster_fact(["c4"], game_id="c", opponent="OtherBot", outcome="win"),
    ]
    report = la.build_report(facts, "examplebot", 12)
    sampling = report["sampling"]
    assert sampling["unique_move_sequences"] == 3
    assert sampling["opponent_clusters"] == 2
    concentration = sampling["opponent_concentration"]
    assert concentration["largest_cluster_games"] == 2
    assert concentration["largest_cluster_share"] == round(2 / 3, 4)

    clustered = report["overall"]["uncertainty"]["opponent_clustered"]
    assert clustered["outcome_score"]["games"] == 3
    assert clustered["outcome_score"]["clusters"] == 2
    assert clustered["outcome_score"]["contributing_clusters"] == 2
    # Input-derived seeds make refreshed reports reproducible.
    assert clustered == la.cluster_aware_uncertainty(facts)["opponent_clustered"]


def test_ordinary_unique_records_keep_raw_and_deduplicated_estimates_aligned():
    facts = [
        _cluster_fact(["e4"], game_id="a", opponent="one", outcome="win"),
        _cluster_fact(["d4"], game_id="b", opponent="two", outcome="draw"),
        _cluster_fact(["c4"], game_id="c", opponent="three", outcome="loss"),
    ]
    report = la.build_report(facts, "examplebot", 12)
    sampling = report["sampling"]
    assert sampling["total_games"] == sampling["unique_move_sequences"] == 3
    assert sampling["duplicate_sequence_games"] == 0
    assert sampling["repeated_sequence_groups"] == 0
    assert sampling["opponent_clusters"] == 3

    dedup = report["overall"]["uncertainty"]["sequence_deduplicated"]
    assert dedup["outcome_score"]["estimate"] == 0.5
    assert dedup["conversion_rate"]["estimate"] == round(1 / 3, 4)
    assert dedup["outcome_score"]["interval_status"] == (
        "insufficient_independent_units")
    assert dedup["outcome_score"]["lower_95"] is None
    assert dedup["outcome_score"]["upper_95"] is None


def test_one_opponent_cannot_produce_a_fake_cluster_confidence_interval():
    facts = [
        _cluster_fact(["e4"], game_id="a", opponent="only-bot", outcome="win"),
        _cluster_fact(["d4"], game_id="b", opponent="ONLY-BOT", outcome="loss"),
    ]
    metric = la.cluster_aware_uncertainty(
        facts)["opponent_clustered"]["outcome_score"]
    assert metric["clusters"] == metric["contributing_clusters"] == 1
    assert metric["interval_status"] == "insufficient_independent_units"
    assert metric["lower_95"] is metric["upper_95"] is None


def test_two_perfect_units_do_not_claim_a_fake_confidence_interval():
    facts = [
        _cluster_fact(["e4"], game_id="a", opponent="one", outcome="win"),
        _cluster_fact(["d4"], game_id="b", opponent="two", outcome="win"),
    ]
    uncertainty = la.cluster_aware_uncertainty(facts)
    for mode in ("sequence_deduplicated", "opponent_clustered"):
        wins = uncertainty[mode]["win_rate"]
        clean = uncertainty[mode]["blunder_rate"]
        assert wins["estimate"] == 1.0
        assert wins["interval_status"] == "insufficient_independent_units"
        assert wins["lower_95"] is wins["upper_95"] is None
        assert clean["estimate"] == 0.0
        assert clean["interval_status"] == "insufficient_independent_units"
        assert clean["lower_95"] is clean["upper_95"] is None


def test_enough_varied_independent_units_produce_bootstrap_intervals():
    first_moves = ["e4", "d4", "c4", "Nf3", "g3",
                   "b3", "f4", "Nc3", "a3", "h3"]
    facts = [
        _cluster_fact(
            [san], game_id=f"g{i}", opponent=f"bot-{i}",
            outcome="win" if i % 2 else "loss",
        )
        for i, san in enumerate(first_moves)
    ]
    uncertainty = la.cluster_aware_uncertainty(facts)
    for mode in ("sequence_deduplicated", "opponent_clustered"):
        metric = uncertainty[mode]["outcome_score"]
        assert metric["contributing_clusters"] == la.MIN_BOOTSTRAP_UNITS
        assert metric["interval_status"] == "ok"
        assert metric["lower_95"] < metric["estimate"] < metric["upper_95"]


def test_dedup_never_arbitrarily_discards_opposite_roles_or_results():
    moves = _uci(["e4", "e5"])
    white = la.game_facts(
        _game(
            moves, game_id="white", opponent="same-bot", our_color="white",
            outcome="draw", status="draw",
        ),
        _evals(len(moves)),
    )
    black = la.game_facts(
        _game(
            moves, game_id="black", opponent="same-bot", our_color="black",
            outcome="draw", status="draw",
        ),
        _evals(len(moves)),
    )
    assert white["sequence_id"] == black["sequence_id"]
    assert len(la._deduplicated_facts([white, black])) == 2

    won = _cluster_fact(
        ["d4"], game_id="won", opponent="same-bot", outcome="win")
    lost = _cluster_fact(
        ["d4"], game_id="lost", opponent="same-bot", outcome="loss")
    assert len(la._deduplicated_facts([won, lost])) == 2
    forward = la.cluster_aware_uncertainty([won, lost])
    backward = la.cluster_aware_uncertainty([lost, won])
    assert forward == backward
    assert forward["sequence_deduplicated"]["outcome_score"]["estimate"] == 0.5


# --------------------------------------------------------------------------- #
# the report the API and the monitor read
# --------------------------------------------------------------------------- #
def test_summary_exposes_the_headline_numbers(tmp_path):
    moves = _uci(["e4", "e5", "Bc4", "Nc6", "Qh5", "Nf6", "Qxf7#"])
    facts = [la.game_facts(_game(moves), _evals(len(moves), **{"0": {"cp": 400}}))]
    path = str(tmp_path / "lichess_audit.json")
    la.write_json_atomic(path, la.build_report(facts, "examplebot", 12))
    s = la.summary(path)
    assert s["games"] == 1 and s["depth"] == 12
    assert s["conversion_rate"] == 1.0 and s["threshold_cp"] == 300
    assert s["mate_conversion_rate"] == 1.0 and s["mate_delivered"] == 1
    assert s["unique_move_sequences"] == 1
    assert s["repeated_sequence_groups"] == 0
    assert s["opponent_clusters"] == 1
    assert s["uncertainty"]["opponent_clustered"]["outcome_score"]["clusters"] == 1
    assert s["generated_at"]


def test_summary_is_none_without_a_report(tmp_path):
    assert la.summary(str(tmp_path / "nope.json")) is None


def test_summary_rejects_a_foreign_document(tmp_path):
    path = str(tmp_path / "other.json")
    with open(path, "w") as f:
        json.dump({"schema": "run-status/1"}, f)
    assert la.summary(path) is None


def test_report_json_survives_a_roundtrip(tmp_path):
    """The monitor parses this with JSON.parse: no NaN, no tuples."""
    moves = _uci(["e4", "e5", "Nf3"])
    facts = [la.game_facts(_game(moves), _evals(len(moves)))]
    path = str(tmp_path / "r.json")
    la.write_json_atomic(path, la.build_report(facts, "examplebot", 12))
    with open(path) as f:
        text = f.read()
    assert "NaN" not in text
    json.loads(text)


# --------------------------------------------------------------------------- #
# conversion folded into the standard bench (step 4)
# --------------------------------------------------------------------------- #
def _won_a_queen() -> list[str]:
    """A line where white (the model) ends up a queen for a pawn ahead."""
    return _uci(["e4", "d5", "exd5", "Qxd5", "Nc3", "Qxg2", "Bxg2", "Nf6", "Nf3"])


def test_bench_report_counts_conversion_from_the_games_it_played():
    report = CompletionReport()
    report.add_outcome_conversion(GameOutcome(
        result="win", plies=9, forfeit_ply=None,
        moves=_won_a_queen(), model_is_white=True))
    report.add_outcome_conversion(GameOutcome(
        result="draw", plies=9, forfeit_ply=None,
        moves=_won_a_queen(), model_is_white=True))
    assert report.reached_winning == 2 and report.won_from_winning == 1
    assert report.conversion_rate == 0.5
    m = report.as_metrics()
    assert m["conversion_rate"] == 0.5 and m["reached_winning"] == 2


def test_bench_report_counts_mate_in_one_chances():
    report = CompletionReport()
    report.add_outcome_conversion(GameOutcome(
        result="win", plies=7, forfeit_ply=None,
        moves=_uci(["e4", "e5", "Bc4", "Nc6", "Qh5", "Nf6", "Qxf7#"]),
        model_is_white=True))
    assert report.mate_in_one_offered == 1 and report.mate_in_one_played == 1
    assert report.as_metrics()["mate_conversion_rate"] == 1.0


def test_bench_conversion_metrics_are_absent_without_a_sample():
    report = CompletionReport(games=2, wins=1, losses=1)
    m = report.as_metrics()
    assert "conversion_rate" not in m and "mate_conversion_rate" not in m


def test_bench_conversion_skips_records_it_cannot_replay():
    report = CompletionReport()
    report.add_outcome_conversion(GameOutcome(
        result="win", plies=0, forfeit_ply=None, moves=[], model_is_white=True))
    report.add_outcome_conversion(GameOutcome(
        result="win", plies=9, forfeit_ply=None,
        moves=_won_a_queen(), model_is_white=None))
    assert report.reached_winning == 0 and report.mate_in_one_offered == 0


def test_bench_conversion_survives_the_resume_cache():
    """A half restored from the whole-half cache keeps its conversion counts,
    and a payload written before this existed still rehydrates."""
    report = CompletionReport()
    report.add_outcome_conversion(GameOutcome(
        result="win", plies=9, forfeit_ply=None,
        moves=_won_a_queen(), model_is_white=True))
    restored = cr.report_from_cache(cr.report_to_cache(report))
    assert restored.reached_winning == 1 and restored.won_from_winning == 1
    old = cr.report_from_cache({"report": {"games": 3, "wins": 1}})
    assert old.reached_winning == 0


def test_bench_and_archive_forensics_agree():
    """Both readouts share one primitive, so a bench arm and a post-hoc
    replay of the same games can never disagree."""
    moves = _won_a_queen()
    recs = [{"result": "win", "moves": moves, "model_is_white": True},
            {"result": "loss", "moves": moves, "model_is_white": True}]
    stats = bf.conversion_stats(recs)
    report = CompletionReport()
    for rec in recs:
        report.add_outcome_conversion(GameOutcome(
            result=rec["result"], plies=len(moves), forfeit_ply=None,
            moves=moves, model_is_white=True))
    assert stats["reached_winning"] == report.reached_winning == 2
    assert stats["conversion_rate"] == report.conversion_rate == 0.5


def test_game_conversion_reports_one_game():
    conv = bf.game_conversion(_won_a_queen(), model_is_white=True)
    assert conv["ever_winning"] is True
    assert conv["final_material"] >= 3
    assert conv["stalemate_while_ahead"] is False


# --------------------------------------------------------------------------- #
# attribution written by the bridge (step 3)
# --------------------------------------------------------------------------- #
def test_serving_attribution_falls_back_to_the_pinned_default(monkeypatch):
    from chess_trainer import checkpoints, lichess_bot

    monkeypatch.setattr(checkpoints, "get_default_id", lambda: "sft-pinned")
    attr = lichess_bot._serving_attribution()
    assert attr["checkpoint_id"]  # the engine's id, or the pinned default
    assert set(attr) == {"checkpoint_id", "policy"}


def test_serving_attribution_never_raises(monkeypatch):
    from chess_trainer import lichess_bot

    def _boom():
        raise RuntimeError("registry unavailable")

    monkeypatch.setattr("chess_trainer.checkpoints.get_default_id", _boom)
    monkeypatch.setattr("chess_trainer.webapp.server.shipped_policy_report", _boom)
    assert lichess_bot._serving_attribution()["policy"] is None


def test_finished_games_record_the_model_and_flags(tmp_path, monkeypatch):
    """The bench row a finished game appends carries the attribution the
    audit slices on."""
    from chess_trainer import lichess_bot

    monkeypatch.setenv("RUN_STATUS_DIR", str(tmp_path))
    monkeypatch.setattr(lichess_bot, "_serving_attribution", lambda: {
        "checkpoint_id": "sft-xyz",
        "policy": {"always_score": True, "finishing_guards": "mate+draw"},
    })

    class _Status:
        def update(self, **kw):
            pass

    bot = lichess_bot.LichessBot.__new__(lichess_bot.LichessBot)
    bot.record = {"wins": 0, "losses": 0, "draws": 0, "aborts": 0}
    bot.status = _Status()
    bot.refresh_account = lambda: None
    bot.lock = lichess_bot.threading.Lock()
    bot.fallbacks = {}
    board = chess.Board()
    board.push_san("e4")
    bot._record_result("g42", {"status": "resign", "winner": "white"},
                       chess.WHITE, "human", True, "blitz", board)
    rows = run_status.load_bench("lichess_bot", str(tmp_path))
    assert rows[-1]["checkpoint_id"] == "sft-xyz"
    assert rows[-1]["policy"]["finishing_guards"] == "mate+draw"
    assert la.load_attribution("lichess_bot", str(tmp_path))["g42"][
        "policy_key"] == "always_score+guards=mate+draw"


# --------------------------------------------------------------------------- #
# the monitor's payload
# --------------------------------------------------------------------------- #
def test_lichess_summary_carries_the_audit_block(monkeypatch):
    from chess_trainer import lichess_bot

    monkeypatch.setattr(run_status, "load_run", lambda run, dir=None: {
        "username": "examplebot", "record": {"wins": 1, "losses": 0, "draws": 0},
        "state": "running", "bench": [],
    })
    monkeypatch.setattr(lichess_bot, "_fetch_lichess_games", lambda *a, **k: None)
    monkeypatch.setattr(la, "summary", lambda path=None: {"conversion_rate": 0.57})
    assert lichess_bot.load_summary()["audit"] == {"conversion_rate": 0.57}


def test_lichess_summary_survives_a_missing_audit(monkeypatch):
    from chess_trainer import lichess_bot

    monkeypatch.setattr(run_status, "load_run", lambda run, dir=None: {
        "username": "examplebot", "record": {}, "state": "running", "bench": [],
    })
    monkeypatch.setattr(lichess_bot, "_fetch_lichess_games", lambda *a, **k: None)
    monkeypatch.setattr(la, "summary", lambda path=None: None)
    assert lichess_bot.load_summary()["audit"] is None


def test_report_fields_are_json_serialisable_dataclass_free():
    moves = _uci(["e4", "e5"])
    facts = la.game_facts(_game(moves), _evals(2))
    assert isinstance(asdict, type(asdict))  # sanity: import used
    assert json.loads(json.dumps(facts))["game_id"] == "abcd1234"
