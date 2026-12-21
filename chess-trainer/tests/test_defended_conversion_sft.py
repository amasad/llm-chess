import json
from pathlib import Path

import chess
import pytest

from chess_trainer import conversion_gate
from chess_trainer import checkpoints
from chess_trainer import defended_conversion_sft as dc
from chess_trainer import defended_conversion_sft_run as run
from chess_trainer import elo_ladder
from chess_trainer import sft_train
from chess_trainer import stockfish_engine as sf
from chess_trainer import wide_bench
from chess_trainer.game_phase import phase_of


def _seed(
    *,
    game_id="train-1",
    opponent="opponent-a",
    cluster="cluster-a",
    pre_cp=200,
):
    board = chess.Board()
    history = []
    game_moves = ["e2e4"]
    return {
        "id": game_id,
        "split": "train",
        "source_kind": "live_conversion_failure",
        "fallback_provenance": {"known": True, "fired": False},
        "checkpoint_id": "checkpoint",
        "policy": {"always_score": True},
        "game_id": game_id,
        "opponent": opponent,
        "opponent_cluster": cluster,
        "our_color": "white",
        "history_uci": history,
        "game_moves_uci": game_moves,
        "fen": board.fen(),
        "played_move": "e2e4",
        "pre_cp": pre_cp,
        "played_cp_loss": 350,
        "phase": phase_of(board),
        "advantage_bucket": dc._advantage_bucket(pre_cp),
        "position_fingerprint": conversion_gate.position_fingerprint(board.fen()),
        "source_game_fingerprint": conversion_gate.game_fingerprint(
            game_moves, "white"
        ),
        "opponent_line_fingerprint": conversion_gate.opponent_line_fingerprint(
            history, "white", opponent
        ),
    }


def _split(path: Path, rows, pack_sha="eval-sha"):
    pack = _empty_pack(pack_sha)
    records = []
    for index, row in enumerate(rows):
        records.append({
            "event": "game_finished",
            "game_id": row["game_id"],
            "ts": f"2026-08-20T00:{index:02d}:00Z",
            "moves": row["game_moves_uci"],
            "checkpoint_id": row.get("checkpoint_id") or "checkpoint",
            "policy": row.get("policy") or {"always_score": True},
            "opponent": row["opponent"],
            "our_color": row["our_color"],
            "fallback_fired": False,
            "fallback_count": 0,
            "fallback_plies": [],
        })
    records.append({
        "event": "game_finished",
        "game_id": "eval-window-game",
        "ts": "2026-08-20T00:59:00Z",
        "moves": ["e2e4"],
        "checkpoint_id": "checkpoint",
        "policy": {"always_score": True},
        "opponent": "eval-bot",
        "our_color": "white",
        "fallback_fired": False,
        "fallback_count": 0,
        "fallback_plies": [],
    })
    live_path = path.with_suffix(".live.jsonl")
    live_path.write_text("".join(json.dumps(row) + "\n" for row in records))
    _games, boundary = dc.select_live_training_games(
        records, pack, max_source_games=max(1, len(rows))
    )
    path.write_text(json.dumps({
        "schema": dc.SPLIT_SCHEMA,
        "split": "train",
        "evaluation_pack_sha256": pack_sha,
        "rows_sha256": dc.content_hash(rows),
        "source": {
            "finished_game_log": str(live_path),
            "boundary": boundary,
        },
        "rows": rows,
    }))


def _empty_pack(sha="eval-sha"):
    return {
        "positions_sha256": sha,
        "frozen_at": "2026-08-20T01:00:00Z",
        "source": {"latest_games_requested": 1},
        "holdout": {
            "game_ids": [],
            "position_fingerprints": [],
            "source_game_fingerprints": [],
            "opponent_line_fingerprints": [],
        },
    }


def _small_config():
    return dc.BuildConfig(
        min_seeds=1,
        min_phases=1,
        min_opponent_clusters=1,
        min_advantage_buckets=1,
    )


def test_live_source_selection_excludes_entire_eval_window_and_unknown_fallback():
    def record(index, *, fallback=False):
        return {
            "event": "game_finished",
            "game_id": f"g{index}",
            "ts": f"2026-08-20T00:{index:02d}:00Z",
            "moves": ["e2e4"],
            "checkpoint_id": "checkpoint",
            "policy": {"always_score": True},
            "opponent": f"bot-{index}",
            "our_color": "white",
            "fallback_fired": False if fallback else None,
            "fallback_count": 0 if fallback else None,
            "fallback_plies": [] if fallback else None,
        }

    records = [
        record(1, fallback=True),
        record(2),
        record(3, fallback=True),
        record(4, fallback=True),
        record(5, fallback=True),
    ]
    pack = {
        "frozen_at": "2026-08-20T01:00:00Z",
        "source": {"latest_games_requested": 2},
        "holdout": {"game_ids": ["g4"]},
    }
    games, report = dc.select_live_training_games(records, pack)
    assert [game["game_id"] for game in games] == ["g1", "g3"]
    assert report["evaluation_source_window_games"] == 2
    assert report["rejected"] == {"fallback_unknown_or_fired": 1}


def test_live_source_selection_fails_if_eval_window_cannot_be_reconstructed():
    records = [{
        "event": "game_finished",
        "game_id": f"g{index}",
        "ts": f"2026-08-20T00:{index:02d}:00Z",
        "moves": ["e2e4"],
    } for index in range(3)]
    pack = {
        "frozen_at": "2026-08-20T01:00:00Z",
        "source": {"latest_games_requested": 1},
        "holdout": {"game_ids": ["missing"]},
    }
    with pytest.raises(dc.DefendedConversionError, match="cannot reconstruct"):
        dc.select_live_training_games(records, pack)


def test_live_source_selection_rejects_malformed_frozen_record():
    pack = {
        "frozen_at": "2026-08-20T01:00:00Z",
        "source": {"latest_games_requested": 1},
        "holdout": {"game_ids": []},
    }
    records = [{
        "event": "game_finished",
        "game_id": "broken",
        "moves": ["e2e4"],
    }]
    with pytest.raises(dc.DefendedConversionError, match="lacks a timestamp"):
        dc.select_live_training_games(records, pack)


def test_live_source_selection_ignores_zero_move_event_without_timestamp():
    pack = {
        "frozen_at": "2026-08-20T01:00:00Z",
        "source": {"latest_games_requested": 1},
        "holdout": {"game_ids": []},
    }
    records = [{
        "event": "game_finished",
        "game_id": "aborted",
        "moves": [],
    }]
    for index in range(2):
        records.append({
            "event": "game_finished",
            "game_id": f"g{index}",
            "ts": f"2026-08-20T00:0{index}:00Z",
            "moves": ["e2e4"],
            "checkpoint_id": "checkpoint",
            "policy": {"always_score": True},
            "opponent": f"bot-{index}",
            "our_color": "white",
            "fallback_fired": False,
            "fallback_count": 0,
            "fallback_plies": [],
        })
    games, report = dc.select_live_training_games(records, pack)
    assert [game["game_id"] for game in games] == ["g0"]
    assert report["finished_games_at_freeze"] == 2


def test_training_split_rejects_unattributed_or_unauthenticated_source(
    tmp_path, monkeypatch
):
    monkeypatch.setattr(conversion_gate, "load_pack", lambda _: _empty_pack())
    path = tmp_path / "split.json"
    row = _seed()
    _split(path, [row])
    doc = json.loads(path.read_text())
    doc["rows"][0]["checkpoint_id"] = "fabricated"
    doc["rows_sha256"] = dc.content_hash(doc["rows"])
    path.write_text(json.dumps(doc))
    with pytest.raises(dc.DefendedConversionError, match="attribution mismatch"):
        dc.load_training_split(path, config=_small_config())

    row = _seed()
    row.pop("policy")
    _split(path, [row])
    with pytest.raises(dc.DefendedConversionError, match="policy"):
        dc.load_training_split(path, config=_small_config())


def test_response_rounds_cannot_be_reduced_below_two(monkeypatch):
    with pytest.raises(dc.DefendedConversionError, match="at least two"):
        dc.BuildConfig(response_rounds=1).validate()
    monkeypatch.setenv("DEFCONV_RESPONSE_ROUNDS", "1")
    with pytest.raises(run.CampaignError, match="two response rounds"):
        run.config_from_env()


def test_training_split_requires_known_fallback_and_exact_train_split(
    tmp_path, monkeypatch
):
    monkeypatch.setattr(conversion_gate, "load_pack", lambda _: _empty_pack())
    path = tmp_path / "split.json"
    row = _seed()
    _split(path, [row])
    rows, report, _ = dc.load_training_split(path, config=_small_config())
    assert rows == [row]
    assert report["accepted_seeds"] == 1
    assert report["holdout_removed"] == {
        "game_id": 0,
        "position": 0,
        "exact_game": 0,
        "opponent_line": 0,
    }

    for fallback in (
        {"known": False, "fired": False},
        {"known": True, "fired": True},
        None,
    ):
        bad = _seed()
        bad["fallback_provenance"] = fallback
        _split(path, [bad])
        with pytest.raises(dc.DefendedConversionError, match="fallback"):
            dc.load_training_split(path, config=_small_config())


@pytest.mark.parametrize(
    ("holdout_key", "message"),
    [
        ("game_ids", "holdout game IDs are absent"),
        ("position_fingerprints", "position=1"),
        ("source_game_fingerprints", "exact_game=1"),
        ("opponent_line_fingerprints", "opponent_line=1"),
    ],
)
def test_training_split_fails_closed_on_every_eval_identity(
    tmp_path, monkeypatch, holdout_key, message
):
    row = _seed()
    field = {
        "game_ids": "game_id",
        "position_fingerprints": "position_fingerprint",
        "source_game_fingerprints": "source_game_fingerprint",
        "opponent_line_fingerprints": "opponent_line_fingerprint",
    }[holdout_key]
    pack = _empty_pack()
    pack["holdout"][holdout_key] = [row[field]]
    monkeypatch.setattr(conversion_gate, "load_pack", lambda _: pack)
    path = tmp_path / "split.json"
    _split(path, [row])
    with pytest.raises(dc.DefendedConversionError, match=message):
        dc.load_training_split(path, config=_small_config())


def test_training_split_replays_history_and_recomputes_provenance(
    tmp_path, monkeypatch
):
    monkeypatch.setattr(conversion_gate, "load_pack", lambda _: _empty_pack())
    path = tmp_path / "split.json"
    row = _seed()
    row["fen"] = chess.Board("8/8/8/8/8/8/8/K6k w - - 0 1").fen()
    _split(path, [row])
    with pytest.raises(dc.DefendedConversionError, match="history/FEN"):
        dc.load_training_split(path, config=_small_config())

    row = _seed()
    row["source_game_fingerprint"] = "fabricated"
    _split(path, [row])
    with pytest.raises(dc.DefendedConversionError, match="source_game_fingerprint"):
        dc.load_training_split(path, config=_small_config())


def test_ordinary_corpus_accepts_standard_position_only_prompt(monkeypatch):
    board = chess.Board("8/8/8/8/8/6k1/8/6K1 w - - 0 1")
    move = next(iter(board.legal_moves))
    row = {
        "fen": board.fen(),
        "prompt": dc.chess_core.render_prompt(board),
        "completion": dc.chess_core.render_completion(move),
    }
    report = dc.validate_ordinary_corpus([row], _empty_pack())
    assert report["rows_checked"] == 1


def _scored(uci, cp):
    return sf.ScoredMove(chess.Move.from_uci(uci), cp)


def _tree_analyser(board, k, depth, pv_len):
    del depth, pv_len
    history = tuple(move.uci() for move in board.move_stack)
    choices = {
        (): [_scored("e2e4", 320)],
        ("e2e4",): [_scored("e7e5", -280), _scored("c7c5", -300)],
        ("e2e4", "e7e5"): [_scored("g1f3", 290)],
        ("e2e4", "e7e5", "g1f3"): [_scored("b8c6", -270)],
        ("e2e4", "e7e5", "g1f3", "b8c6"): [_scored("f1b5", 260)],
        ("e2e4", "c7c5"): [_scored("g1f3", 300)],
        ("e2e4", "c7c5", "g1f3"): [_scored("d7d6", -250)],
        ("e2e4", "c7c5", "g1f3", "d7d6"): [_scored("d2d4", 270)],
    }
    return choices[history][:k]


def test_generated_tree_has_multiple_defences_and_full_history():
    seed = _seed()
    rows, tree = dc.generate_seed_tree(
        seed, config=_small_config(), analyse=_tree_analyser
    )
    assert len(tree["branches"]) == 2
    assert len(rows) == 5  # one root + two responses on each of two branches
    assert {row["branch"] for row in rows} == {
        "root", "defence-1", "defence-2"
    }
    assert all(row["interface"] == "terse-uci" for row in rows)
    assert len({conversion_gate.position_fingerprint(r["fen"]) for r in rows}) == 5
    for row in rows:
        board = conversion_gate.board_from_history(row["history_uci"])
        assert board.fen() == row["fen"]
        assert row["prompt"] == dc.chess_core.render_prompt(board)
        move = chess.Move.from_uci(row["best_move"])
        assert move in board.legal_moves
        assert row["completion"] == dc.chess_core.render_completion(move)
    assert rows[-1]["history_uci"] == [
        "e2e4", "c7c5", "g1f3", "d7d6"
    ]


def test_generation_rejects_single_defensive_line():
    def one_line(board, k, depth, pv_len):
        got = _tree_analyser(board, k, depth, pv_len)
        if tuple(move.uci() for move in board.move_stack) == ("e2e4",):
            return got[:1]
        return got

    with pytest.raises(dc.DefendedConversionError, match="credible defensive"):
        dc.generate_seed_tree(
            _seed(), config=_small_config(), analyse=one_line
        )


class _CharTokenizer:
    name_or_path = "char-test"

    def encode(self, text, add_special_tokens=False):
        assert add_special_tokens is False
        return list(text.encode())


def test_token_matched_corpora_are_equal_budget_and_no_treatment_repeat():
    ordinary = [
        {"prompt": "p" * (10 + i % 5), "completion": " e2e4\n"}
        for i in range(20)
    ]
    treatment = []
    board = chess.Board()
    for index, move in enumerate(list(board.legal_moves)[:3]):
        after = board.copy(stack=True)
        after.push(move)
        treatment.append({
            "prompt": "t" * 12,
            "completion": f" {move.uci()}\n",
            "fen": after.fen(),
            "source_seed_id": f"seed-{index}",
            "phase": "opening",
            "opponent_cluster": f"cluster-{index}",
            "advantage_bucket": "100-299",
            "branch": f"defence-{index}",
        })
    ctl, trt, report = dc.build_token_matched_corpora(
        ordinary,
        treatment,
        _CharTokenizer(),
        total_rows=4,
        treatment_rows_count=2,
        max_relative_gap=0.10,
    )
    assert len(ctl) == len(trt) == 4
    assert report["changed_slots"] == 2
    assert report["distinct_treatment_rows"] == 2
    assert report["relative_token_gap"] <= 0.10
    assert sum(row in treatment for row in trt) == 2
    assert not any(row in treatment for row in ctl)

    with pytest.raises(dc.DefendedConversionError, match="repeating lines"):
        dc.build_token_matched_corpora(
            ordinary,
            treatment[:1],
            _CharTokenizer(),
            total_rows=4,
            treatment_rows_count=2,
        )


def test_token_matcher_uses_history_preserving_cot_control_reserve():
    board = chess.Board()
    board.push_uci("e2e4")
    reply = chess.Move.from_uci("e7e5")
    ordinary = []
    for index in range(10):
        ordinary.append({
            "fen": board.fen(),
            "prompt": dc.chess_core.render_prompt(board, cot=True),
            "completion": (
                f"<think>ordinary control {index}</think>"
                f"<move>{reply.uci()}</move>"
            ),
        })
    treatment = []
    for index in range(2):
        treatment.append({
            "prompt": dc.chess_core.render_prompt(board),
            "completion": dc.chess_core.render_completion(reply),
            "fen": board.fen(),
            "source_seed_id": f"seed-{index}",
            "phase": "opening",
            "opponent_cluster": f"cluster-{index}",
            "advantage_bucket": "100-299",
            "branch": f"defence-{index}",
        })
    ctl, trt, report = dc.build_token_matched_corpora(
        ordinary,
        treatment,
        _CharTokenizer(),
        total_rows=4,
        treatment_rows_count=2,
        max_relative_gap=0.50,
    )
    changed_control = [
        row for row in ctl
        if row.get("control_reserve_transform") == "served-cot-to-terse/1"
    ]
    assert len(changed_control) == 2
    assert all(row["prompt"] == dc.chess_core.render_prompt(board)
               for row in changed_control)
    assert all(row["completion"] == dc.chess_core.render_completion(reply)
               for row in changed_control)
    assert report["control_reserve_cot_to_terse"] >= 2
    assert report["control_interface_modes"] == report["treatment_interface_modes"]


def test_ordinary_corpus_uses_same_position_holdout_guard():
    board = chess.Board()
    row = {
        "prompt": dc.chess_core.render_prompt(board, perception=False),
        "completion": dc.chess_core.render_completion(
            chess.Move.from_uci("e2e4")
        ),
        "fen": board.fen(),
    }
    pack = _empty_pack()
    pack["holdout"]["position_fingerprints"] = [
        conversion_gate.position_fingerprint(board.fen())
    ]
    with pytest.raises(dc.DefendedConversionError, match="ordinary corpus overlaps"):
        dc.validate_ordinary_corpus([row], pack)

    pack["holdout"]["position_fingerprints"] = []
    report = dc.validate_ordinary_corpus([row], pack)
    assert report["rows_checked"] == 1
    assert not any(report["holdout_removed"].values())


def test_ordinary_corpus_rejects_eval_prompt_with_decoy_fen():
    eval_board = chess.Board()
    decoy = chess.Board()
    decoy.push_uci("e2e4")
    row = {
        "prompt": dc.chess_core.render_prompt(eval_board, perception=False),
        "completion": dc.chess_core.render_completion(
            chess.Move.from_uci("e2e4")
        ),
        "fen": decoy.fen(),
    }
    pack = _empty_pack()
    pack["holdout"]["position_fingerprints"] = [
        conversion_gate.position_fingerprint(eval_board.fen())
    ]
    with pytest.raises(
        dc.DefendedConversionError, match="metadata does not match its prompt"
    ):
        dc.validate_ordinary_corpus([row], pack)


def test_ordinary_corpus_binds_history_and_legal_completion():
    board = chess.Board()
    board.push_uci("e2e4")
    row = {
        "prompt": dc.chess_core.render_prompt(board, perception=False),
        "completion": " e7e5\n",
        "fen": board.fen(),
    }
    report = dc.validate_ordinary_corpus([row], _empty_pack())
    assert report["rows_checked"] == 1

    bad = dict(row, completion=" e2e4\n")
    with pytest.raises(dc.DefendedConversionError, match="illegal completion"):
        dc.validate_ordinary_corpus([bad], _empty_pack())


def test_ordinary_live_provenance_is_complete_and_recomputed():
    board = chess.Board()
    history = []
    game_moves = ["e2e4"]
    row = {
        "prompt": dc.chess_core.render_prompt(board, perception=False),
        "completion": " e2e4\n",
        "fen": board.fen(),
        "game_id": "ordinary-live-1",
        "game_moves_uci": game_moves,
        "our_color": "white",
        "opponent": "opponent-a",
        "source_game_fingerprint": conversion_gate.game_fingerprint(
            game_moves, "white"
        ),
        "opponent_line_fingerprint": conversion_gate.opponent_line_fingerprint(
            history, "white", "opponent-a"
        ),
        "fallback_provenance": {"known": True, "fired": False},
    }
    report = dc.validate_ordinary_corpus([row], _empty_pack())
    assert report["rows_checked"] == 1

    partial = dict(row)
    del partial["opponent"]
    with pytest.raises(dc.DefendedConversionError, match="partial live provenance"):
        dc.validate_ordinary_corpus([partial], _empty_pack())

    forged = dict(row, source_game_fingerprint="forged")
    with pytest.raises(dc.DefendedConversionError, match="source-game fingerprint"):
        dc.validate_ordinary_corpus([forged], _empty_pack())


def test_sft_dataset_hash_guard_binds_same_path_resume(tmp_path, monkeypatch):
    corpus = tmp_path / "corpus.jsonl"
    corpus.write_text('{"prompt":"p","completion":" c"}\n')
    expected = run._file_sha256(corpus)
    monkeypatch.setenv("SFT_DATASET_SHA256", expected)
    assert sft_train._verified_dataset_sha256(str(corpus)) == expected

    corpus.write_text('{"prompt":"q","completion":" c"}\n')
    with pytest.raises(SystemExit, match="byte identity changed"):
        sft_train._verified_dataset_sha256(str(corpus))


def test_checkpoint_registration_can_require_existing_default(
    tmp_path, monkeypatch
):
    registry = tmp_path / "checkpoints.json"
    monkeypatch.setattr(checkpoints, "_POINTER_FILE", str(registry))
    with pytest.raises(RuntimeError, match="existing pinned serving default"):
        checkpoints.register_checkpoint(
            "test_sft",
            "tinker://run/sampler_weights/final",
            require_existing_default=True,
        )
    assert checkpoints.list_checkpoints() == []


def test_checkpoint_registration_can_pin_expected_default(
    tmp_path, monkeypatch
):
    registry = tmp_path / "checkpoints.json"
    monkeypatch.setattr(checkpoints, "_POINTER_FILE", str(registry))
    existing = checkpoints.register_checkpoint(
        "baseline", "tinker://run/sampler_weights/baseline"
    )
    checkpoints.set_default(existing)
    with pytest.raises(RuntimeError, match="different serving default"):
        checkpoints.register_checkpoint(
            "test_sft",
            "tinker://run/sampler_weights/final",
            expected_default="wrong-id",
        )
    assert len(checkpoints.list_checkpoints()) == 1


def _conversion_report(held, retention, avoided, top1):
    return {"target": {"headline": {
        "advantage_held_rate": held,
        "mean_advantage_retention": retention,
        "severe_blunder_avoidance_rate": avoided,
        "stockfish_best_top1_rate": top1,
    }}}


def test_conversion_gate_order_requires_two_clear_axes_and_no_regression():
    control = _conversion_report(0.4, 0.5, 0.5, 0.3)
    treatment = _conversion_report(0.51, 0.56, 0.61, 0.31)
    passed, report = run.conversion_separates(control, treatment)
    assert passed
    assert set(report["winning_axes"]) >= {
        "advantage_held_rate", "mean_advantage_retention"
    }

    regressed = _conversion_report(0.51, 0.56, 0.61, 0.20)
    passed, report = run.conversion_separates(control, regressed)
    assert not passed
    assert report["regressing_axes"] == ["stockfish_best_top1_rate"]


def _wide(match, completion=0.8, blunder=0.2, severe=0.05, shipped=True):
    return {
        "policy": {"shipped": shipped},
        "greedy": {
            "match_score": match,
            "completion_rate": completion,
            "blunder_rate": blunder,
            "severe_blunder_rate": severe,
        },
    }


def test_wide_gate_requires_shipped_policy_and_cross_arm_separation():
    control = _wide(0.4)
    treatment = _wide(0.65)
    passed, report = run.wide_bench_separates(
        control, treatment, games=50
    )
    assert passed
    assert report["cross_arm_two_se_band"] == pytest.approx(0.2)

    passed, report = run.wide_bench_separates(
        control, _wide(0.65, shipped=False), games=50
    )
    assert not passed
    assert not report["policy_parity"]


def test_runner_fails_closed_without_explicit_split(monkeypatch):
    for name in (
        "DEFCONV_TRAIN_SPLIT",
        "DEFCONV_ORDINARY_CORPUS",
        "DEFCONV_PARENT_STATE",
    ):
        monkeypatch.delenv(name, raising=False)
    with pytest.raises(run.CampaignError, match="No fallback"):
        run.main()


def _campaign_arms():
    return {
        "control": {
            "checkpoint_id": "control-ckpt",
            "sampler_path": "tinker://control/sampler_weights/final",
        },
        "treatment": {
            "checkpoint_id": "treatment-ckpt",
            "sampler_path": "tinker://treatment/sampler_weights/final",
        },
    }


def _conversion_identity_for_test(arms):
    return {
        "campaign_signature": "signature",
        "checkpoint_ids": {
            arm: arms[arm]["checkpoint_id"]
            for arm in ("control", "treatment")
        },
        "sampler_paths": {
            arm: arms[arm]["sampler_path"]
            for arm in ("control", "treatment")
        },
        "evaluation_pack_path": "pinned.json",
        "evaluation_pack_file_sha256": "file-sha",
        "evaluation_positions_sha256": "positions-sha",
        "policy": {"mode": "shipped"},
        "report_ids": {
            "control": "conversion-control",
            "treatment": "conversion-treatment",
        },
    }


def _conversion_stage_report(identity, arm):
    return {
        "schema": conversion_gate.REPORT_SCHEMA,
        "pack": {
            "positions_sha256": identity["evaluation_positions_sha256"],
            "file_sha256": identity["evaluation_pack_file_sha256"],
        },
        "policy": identity["policy"],
        "target": {
            "checkpoint": {
                "checkpoint_id": identity["checkpoint_ids"][arm],
                "sampler_path": identity["sampler_paths"][arm],
            },
            "headline": {},
        },
    }


def _wide_stage_report(identity, arms, arm, match):
    return {
        **_wide(match),
        "policy": identity["policy"],
        "checkpoint_id": identity["checkpoint_ids"][arm],
        "sampler_path": identity["sampler_paths"][arm],
        "games": identity["games"],
        "source": identity["registry_key"],
    }


def _elo_stage_report(identity, arms, arm, rating):
    return {
        "rating_point": rating,
        "checkpoint_id": identity["checkpoint_ids"][arm],
        "sampler_path": identity["sampler_paths"][arm],
        "policy": identity["policy"],
        "levels": [
            {"opponent_elo": 1320, "games": identity["games_per_rung"]},
            {"opponent_elo": 1450, "games": identity["games_per_rung"]},
        ],
    }


def test_conversion_stage_adopts_reports_and_never_rescores_when_sealed(
    tmp_path, monkeypatch
):
    arms = _campaign_arms()
    identity = _conversion_identity_for_test(arms)
    state = {}
    monkeypatch.setattr(run, "ART", tmp_path)
    monkeypatch.setattr(run, "STATE_PATH", tmp_path / "state.json")
    monkeypatch.setattr(
        run,
        "_conversion_identity",
        lambda *_args, **_kwargs: identity,
    )
    monkeypatch.setattr(
        run,
        "conversion_separates",
        lambda *_args: (True, {"pass": True, "winning_axes": ["held"]}),
    )

    # Simulate a process dying after each atomic report write but before the
    # campaign state recorded either result. Resume must adopt both files.
    run._begin_stage(state, "conversion_gate", identity)
    for arm in ("control", "treatment"):
        path = run._conversion_report_path(identity, arm)
        path.write_text(json.dumps(_conversion_stage_report(identity, arm)))

    calls = []

    def must_not_score(*args, **kwargs):
        calls.append((args, kwargs))
        raise AssertionError("conversion scorer was relaunched")

    monkeypatch.setattr(conversion_gate, "score_checkpoint", must_not_score)
    first = run._score_conversion(state, arms, "pinned.json", "signature")
    assert first["status"] == "complete"
    assert first["pass"] is True
    assert calls == []
    original_hash = first["result_sha256"]
    original_reports = first["reports"]

    second = run._score_conversion(state, arms, "pinned.json", "signature")
    assert second["result_sha256"] == original_hash
    assert second["reports"] == original_reports
    assert calls == []


def test_wide_stage_reuses_sealed_evidence_without_launching_jobs(
    tmp_path, monkeypatch
):
    arms = _campaign_arms()
    state = {}
    monkeypatch.setattr(run, "STATE_PATH", tmp_path / "state.json")
    identity = {
        "campaign_signature": "signature",
        "checkpoint_ids": {
            arm: arms[arm]["checkpoint_id"]
            for arm in ("control", "treatment")
        },
        "sampler_paths": {
            arm: arms[arm]["sampler_path"]
            for arm in ("control", "treatment")
        },
        "policy": {"shipped": True},
        "games": 50,
        "registry_key": "wide_bench_argmax",
        "bench_run_ids": {
            "control": "wide_bench_argmax_control-ckpt",
            "treatment": "wide_bench_argmax_treatment-ckpt",
        },
        "report_paths": {
            "control": str(tmp_path / "wide-control.json"),
            "treatment": str(tmp_path / "wide-treatment.json"),
        },
        "env": {"WIDE_BENCH_ARGMAX": "1"},
    }
    jobs = [
        run.bench_lanes.BenchJob(
            checkpoint_id=arms[arm]["checkpoint_id"],
            sampler_path=arms[arm]["sampler_path"],
            key=identity["registry_key"],
            games=50,
        )
        for arm in ("control", "treatment")
    ]
    monkeypatch.setattr(run, "_wide_plan", lambda *_args: (jobs, identity))
    launches = []

    def first_run(jobs, *, rs, adopt_fn):
        launches.append([job.run_id for job in jobs])
        return {
            ("control-ckpt", identity["registry_key"]): _wide_stage_report(
                identity, arms, "control", 0.40
            ),
            ("treatment-ckpt", identity["registry_key"]): _wide_stage_report(
                identity, arms, "treatment", 0.65
            ),
        }

    monkeypatch.setattr(run.bench_lanes, "run_benches", first_run)
    first = run._run_wide(
        run.CampaignConfig(), state, arms, object(), "signature"
    )
    assert first["status"] == "complete"
    assert first["pass"] is True
    assert launches == [[job.run_id for job in jobs]]
    original_hash = first["result_sha256"]

    monkeypatch.setattr(
        run.bench_lanes,
        "run_benches",
        lambda *_args, **_kwargs: pytest.fail("wide bench was relaunched"),
    )
    second = run._run_wide(
        run.CampaignConfig(), state, arms, object(), "signature"
    )
    assert second["result_sha256"] == original_hash
    assert launches == [[job.run_id for job in jobs]]


def test_running_wide_stage_adopts_finished_lane_and_runs_only_missing_arm(
    tmp_path, monkeypatch
):
    arms = _campaign_arms()
    state = {}
    monkeypatch.setattr(run, "STATE_PATH", tmp_path / "state.json")
    identity = {
        "campaign_signature": "signature",
        "checkpoint_ids": {
            arm: arms[arm]["checkpoint_id"]
            for arm in ("control", "treatment")
        },
        "sampler_paths": {
            arm: arms[arm]["sampler_path"]
            for arm in ("control", "treatment")
        },
        "policy": {"shipped": True},
        "games": 50,
        "registry_key": "wide_bench_argmax",
        "bench_run_ids": {
            "control": "wide_bench_argmax_control-ckpt",
            "treatment": "wide_bench_argmax_treatment-ckpt",
        },
        "report_paths": {
            "control": str(tmp_path / "wide-control.json"),
            "treatment": str(tmp_path / "wide-treatment.json"),
        },
        "env": {"WIDE_BENCH_ARGMAX": "1"},
    }
    jobs = [
        run.bench_lanes.BenchJob(
            checkpoint_id=arms[arm]["checkpoint_id"],
            sampler_path=arms[arm]["sampler_path"],
            key=identity["registry_key"],
            games=50,
        )
        for arm in ("control", "treatment")
    ]
    monkeypatch.setattr(run, "_wide_plan", lambda *_args: (jobs, identity))
    run._begin_stage(state, "wide_bench", identity)
    control_report = _wide_stage_report(identity, arms, "control", 0.40)
    Path(identity["report_paths"]["control"]).write_text(
        json.dumps(control_report)
    )
    launched = []

    def resume_run(pending, *, rs, adopt_fn):
        adopted = {
            job.checkpoint_id: adopt_fn(job)
            for job in pending
        }
        assert adopted["control-ckpt"] == control_report
        assert adopted["treatment-ckpt"] is None
        launched.extend(
            job.checkpoint_id
            for job in pending
            if adopted[job.checkpoint_id] is None
        )
        return {
            ("control-ckpt", identity["registry_key"]): control_report,
            ("treatment-ckpt", identity["registry_key"]): _wide_stage_report(
                identity, arms, "treatment", 0.65
            ),
        }

    monkeypatch.setattr(run.bench_lanes, "run_benches", resume_run)
    result = run._run_wide(
        run.CampaignConfig(), state, arms, object(), "signature"
    )
    assert result["status"] == "complete"
    assert launched == ["treatment-ckpt"]


def test_elo_stage_reuses_sealed_evidence_without_launching_jobs(
    tmp_path, monkeypatch
):
    arms = _campaign_arms()
    state = {}
    monkeypatch.setattr(run, "STATE_PATH", tmp_path / "state.json")
    identity = {
        "campaign_signature": "signature",
        "checkpoint_ids": {
            arm: arms[arm]["checkpoint_id"]
            for arm in ("control", "treatment")
        },
        "sampler_paths": {
            arm: arms[arm]["sampler_path"]
            for arm in ("control", "treatment")
        },
        "policy": "shipped",
        "levels": "1320,1450",
        "games_per_rung": 40,
        "elo_run_ids": {
            "control": "defended-control-elo",
            "treatment": "defended-treatment-elo",
        },
        "report_paths": {
            "control": str(tmp_path / "elo-control.json"),
            "treatment": str(tmp_path / "elo-treatment.json"),
        },
    }
    jobs = [
        run.elo_lanes.EloJob(
            sampler_path=arms[arm]["sampler_path"],
            run_id=identity["elo_run_ids"][arm],
            levels=identity["levels"],
            games=identity["games_per_rung"],
        )
        for arm in ("control", "treatment")
    ]
    monkeypatch.setattr(run, "_elo_plan", lambda *_args: (jobs, identity))
    launches = []

    def first_run(jobs, *, rs, adopt_fn):
        launches.append([job.run_id for job in jobs])
        return {
            identity["elo_run_ids"]["control"]: _elo_stage_report(
                identity, arms, "control", 1400
            ),
            identity["elo_run_ids"]["treatment"]: _elo_stage_report(
                identity, arms, "treatment", 1500
            ),
        }

    comparison = {
        "comparison": {
            "treatment": {
                "verdict": "WIN",
            }
        }
    }
    monkeypatch.setattr(run.elo_lanes, "run_ladders", first_run)
    monkeypatch.setattr(
        run.elo_lanes,
        "compare_arms",
        lambda *_args, **_kwargs: comparison,
    )
    first = run._run_elo(
        run.CampaignConfig(), state, arms, object(), "signature"
    )
    assert first["status"] == "complete"
    assert first["decision"] == "WIN"
    assert first["comparison"] == comparison
    assert launches == [[job.run_id for job in jobs]]
    original_hash = first["result_sha256"]

    monkeypatch.setattr(
        run.elo_lanes,
        "run_ladders",
        lambda *_args, **_kwargs: pytest.fail("Elo was relaunched"),
    )
    second = run._run_elo(
        run.CampaignConfig(), state, arms, object(), "signature"
    )
    assert second["result_sha256"] == original_hash
    assert second["comparison"] == comparison
    assert launches == [[job.run_id for job in jobs]]


def test_running_elo_stage_adopts_finished_lane_and_runs_only_missing_arm(
    tmp_path, monkeypatch
):
    arms = _campaign_arms()
    state = {}
    monkeypatch.setattr(run, "STATE_PATH", tmp_path / "state.json")
    identity = {
        "campaign_signature": "signature",
        "checkpoint_ids": {
            arm: arms[arm]["checkpoint_id"]
            for arm in ("control", "treatment")
        },
        "sampler_paths": {
            arm: arms[arm]["sampler_path"]
            for arm in ("control", "treatment")
        },
        "policy": "shipped",
        "levels": "1320,1450",
        "games_per_rung": 40,
        "elo_run_ids": {
            "control": "defended-control-elo",
            "treatment": "defended-treatment-elo",
        },
        "report_paths": {
            "control": str(tmp_path / "elo-control.json"),
            "treatment": str(tmp_path / "elo-treatment.json"),
        },
    }
    jobs = [
        run.elo_lanes.EloJob(
            sampler_path=arms[arm]["sampler_path"],
            run_id=identity["elo_run_ids"][arm],
            levels=identity["levels"],
            games=identity["games_per_rung"],
        )
        for arm in ("control", "treatment")
    ]
    monkeypatch.setattr(run, "_elo_plan", lambda *_args: (jobs, identity))
    run._begin_stage(state, "elo", identity)
    control_report = _elo_stage_report(identity, arms, "control", 1400)
    Path(identity["report_paths"]["control"]).write_text(
        json.dumps(control_report)
    )
    launched = []

    def resume_run(pending, *, rs, adopt_fn):
        adopted = {job.run_id: adopt_fn(job) for job in pending}
        assert adopted[identity["elo_run_ids"]["control"]] == control_report
        assert adopted[identity["elo_run_ids"]["treatment"]] is None
        launched.extend(
            job.run_id
            for job in pending
            if adopted[job.run_id] is None
        )
        return {
            identity["elo_run_ids"]["control"]: control_report,
            identity["elo_run_ids"]["treatment"]: _elo_stage_report(
                identity, arms, "treatment", 1500
            ),
        }

    comparison = {
        "comparison": {
            "treatment": {
                "verdict": "WIN",
            }
        }
    }
    monkeypatch.setattr(run.elo_lanes, "run_ladders", resume_run)
    monkeypatch.setattr(
        run.elo_lanes,
        "compare_arms",
        lambda *_args, **_kwargs: comparison,
    )
    result = run._run_elo(
        run.CampaignConfig(), state, arms, object(), "signature"
    )
    assert result["status"] == "complete"
    assert launched == [identity["elo_run_ids"]["treatment"]]


def test_stage_adoption_rejects_pack_policy_and_sampler_mismatches(tmp_path):
    arms = _campaign_arms()
    conversion_identity = _conversion_identity_for_test(arms)
    conversion_report = _conversion_stage_report(
        conversion_identity, "control"
    )
    conversion_report["pack"]["file_sha256"] = "wrong-pack-file"
    with pytest.raises(run.CampaignError, match="different pack file"):
        run._validate_conversion_report(
            conversion_report,
            arm="control",
            identity=conversion_identity,
        )

    wide_identity = {
        "checkpoint_ids": {
            arm: arms[arm]["checkpoint_id"]
            for arm in ("control", "treatment")
        },
        "sampler_paths": {
            arm: arms[arm]["sampler_path"]
            for arm in ("control", "treatment")
        },
        "policy": {"shipped": True},
        "games": 50,
        "registry_key": "wide_bench_argmax",
    }
    wide_report = _wide_stage_report(
        wide_identity, arms, "control", 0.40
    )
    wide_report["policy"] = {"shipped": False}
    with pytest.raises(run.CampaignError, match="different policy"):
        run._validate_wide_report(
            wide_report,
            arm="control",
            identity=wide_identity,
        )

    elo_identity = {
        "checkpoint_ids": {
            arm: arms[arm]["checkpoint_id"]
            for arm in ("control", "treatment")
        },
        "sampler_paths": {
            arm: arms[arm]["sampler_path"]
            for arm in ("control", "treatment")
        },
        "policy": "shipped",
        "levels": "1320,1450",
        "games_per_rung": 40,
    }
    elo_report = _elo_stage_report(elo_identity, arms, "control", 1400)
    elo_report["sampler_path"] = "tinker://wrong/sampler_weights/final"
    with pytest.raises(run.CampaignError, match="different sampler"):
        run._validate_elo_report(
            elo_report,
            arm="control",
            identity=elo_identity,
        )


def test_wide_result_commits_before_resume_cache_is_consumed(
    tmp_path, monkeypatch
):
    events = []

    def publish(path, payload):
        events.append(("publish", path, payload))

    monkeypatch.setattr(wide_bench, "write_json_atomic", publish)
    monkeypatch.setattr(
        wide_bench.campaign_resume,
        "clear_bench_half",
        lambda path: events.append(("clear-half", path)),
    )
    monkeypatch.setattr(
        wide_bench.campaign_resume,
        "archive_bench_games",
        lambda path: events.append(("archive-games", path)),
    )
    cache = str(tmp_path / "wide-cache.json")
    result = str(tmp_path / "wide-result.json")
    wide_bench._persist_result_then_consume_cache(
        result,
        {"complete": True},
        cache,
    )
    assert events[0] == ("publish", result, {"complete": True})
    assert events[1:] == [
        ("clear-half", cache),
        ("archive-games", f"{cache}.games.jsonl"),
        ("archive-games", f"{cache}.sampled.games.jsonl"),
    ]

    events.clear()
    monkeypatch.setattr(
        wide_bench,
        "write_json_atomic",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(OSError("disk full")),
    )
    with pytest.raises(OSError, match="disk full"):
        wide_bench._persist_result_then_consume_cache(
            result,
            {"complete": True},
            cache,
        )
    assert events == []


def test_elo_result_uses_atomic_json_publisher(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(
        elo_ladder,
        "write_json_atomic",
        lambda path, payload: calls.append((path, payload)),
    )
    result = str(tmp_path / "elo-result.json")
    elo_ladder._persist_result(result, {"complete": True})
    assert calls == [(result, {"complete": True})]