from __future__ import annotations

import hashlib
import json

import chess
import pytest

from chess_trainer import conversion_gate
from chess_trainer import cross_model_pack as pack


def _write_archive(path, policy_id, games):
    checkpoint = pack.POLICIES[policy_id]["checkpoint"]
    lines = [json.dumps({"ckpt": checkpoint})]
    for index, moves in enumerate(games):
        # Deliberately toxic labels: the builder must not copy or select on them.
        lines.append(json.dumps({
            "game_index": index,
            "model_is_white": index % 2 == 0,
            "moves": moves,
            "result": "loss" if index % 2 else "win",
            "move_records": [{"ply": 0, "cp_loss": 9999}],
        }))
    path.write_text("\n".join(lines) + "\n")


def _challenge(path, positions=None):
    positions = positions or []
    while len(positions) < 98:
        i = len(positions)
        positions.append({
            "game_id": f"challenge-{i}",
            "fen": chess.STARTING_FEN,
            "uci_history": ["g1f3", "g8f6", "f3g1", "f6g8"] * (i + 2),
            "position_fingerprint": hashlib.sha256(f"position-{i}".encode()).hexdigest(),
            "source_game_fingerprint": hashlib.sha256(f"game-{i}".encode()).hexdigest(),
            "opponent_line_fingerprint": hashlib.sha256(f"line-{i}".encode()).hexdigest(),
        })
    data = {
        "schema": "live-conversion-pack/1",
        "holdout": {
            "position_fingerprints": [p["position_fingerprint"] for p in positions],
            "source_game_fingerprints": [p["source_game_fingerprint"] for p in positions],
            "opponent_line_fingerprints": [
                p["opponent_line_fingerprint"] for p in positions
            ],
        },
        "positions": positions,
    }
    path.write_text(json.dumps(data))


def _games():
    # Legal, distinct continuations with enough model decision states.
    return [
        ["e2e4", "e7e5", "g1f3", "b8c6", "f1b5", "a7a6", "b5a4", "g8f6",
         "e1g1", "f8e7", "f1e1", "b7b5", "a4b3", "d7d6", "c2c3", "e8g8"],
        ["d2d4", "d7d5", "c2c4", "e7e6", "b1c3", "g8f6", "c1g5", "f8e7",
         "e2e3", "e8g8", "g1f3", "b8d7", "f1d3", "d5c4", "d3c4", "a7a6"],
        ["c2c4", "e7e5", "b1c3", "g8f6", "g2g3", "d7d5", "c4d5", "f6d5",
         "f1g2", "d5b6", "g1f3", "b8c6", "e1g1", "f8e7", "d2d3", "e8g8"],
        ["g1f3", "d7d5", "d2d4", "g8f6", "c2c4", "e7e6", "b1c3", "f8e7",
         "c1f4", "e8g8", "e2e3", "c7c5", "d4c5", "e7c5", "f1d3", "b8c6"],
    ]


def _inputs(tmp_path):
    archives = {}
    for policy_id in pack.POLICIES:
        path = tmp_path / f"{policy_id}.jsonl"
        _write_archive(path, policy_id, _games())
        archives[policy_id] = path
    challenge = tmp_path / "challenge.json"
    _challenge(challenge)
    return archives, challenge


def test_build_is_balanced_label_free_and_replayable(tmp_path):
    archives, challenge = _inputs(tmp_path)
    output = tmp_path / "pack.json"
    built = pack.build_pack_from_test_inputs(
        output, archives=archives, challenge_path=challenge, per_policy=4
    )

    assert built["selection"]["representative_states"] == 8
    for split in ("discovery", "confirmation"):
        assert set(built["selection"]["counts"][split].values()) == {2}
    assert built["claim_scope"].startswith("retrospective")
    assert built["challenge_failures"]["position_count"] == 98
    assert "result" not in json.dumps(built["positions"])
    assert "cp_loss" not in json.dumps(built["positions"])

    for row in built["positions"]:
        board = chess.Board(row["root_fen"])
        for move in row["history_uci"]:
            board.push_uci(move)
        assert board.fen() == row["fen"]
        assert len(row["history_uci"]) == row["ply"]
    first = output.read_bytes()
    pack.build_pack_from_test_inputs(
        output, archives=archives, challenge_path=challenge, per_policy=4
    )
    assert output.read_bytes() == first


def test_any_challenge_position_excludes_the_entire_game(tmp_path):
    archives, challenge = _inputs(tmp_path)
    board = chess.Board()
    board.push_uci("e2e4")
    board.push_uci("e7e5")
    leaked = {
        "game_id": "held-out",
        "fen": board.fen(),
        "uci_history": ["e2e4", "e7e5"],
        "position_fingerprint": conversion_gate.position_fingerprint(board.fen()),
        "source_game_fingerprint": "not-the-game-fingerprint",
        "opponent_line_fingerprint": "not-the-line-fingerprint",
    }
    _challenge(challenge, [leaked])
    built = pack.build_pack_from_test_inputs(
        tmp_path / "out.json",
        archives=archives,
        challenge_path=challenge,
        per_policy=2,
    )
    assert built["challenge_failures"]["excluded_representative_games"] == 2
    assert built["challenge_failures"]["exclusion_reason_game_counts"]["position"] == 2
    assert all(row["game_index"] != 0 for row in built["positions"])


def test_transposed_games_never_cross_splits(tmp_path):
    archives, challenge = _inputs(tmp_path)
    built = pack.build_pack_from_test_inputs(
        tmp_path / "out.json",
        archives=archives,
        challenge_path=challenge,
        per_policy=4,
    )
    cluster_splits = {}
    position_splits = {}
    for row in built["positions"]:
        cluster_splits.setdefault(row["game_cluster_id"], set()).add(row["split"])
        position_splits.setdefault(row["position_fingerprint"], set()).add(row["split"])
    assert all(len(splits) == 1 for splits in cluster_splits.values())
    assert all(len(splits) == 1 for splits in position_splits.values())


def test_wrong_or_missing_exact_policy_evidence_is_not_substituted(tmp_path):
    archives, challenge = _inputs(tmp_path)
    wrong = archives["fullweight2m_sft-fa3a02b5"]
    rows = wrong.read_text().splitlines()
    rows[0] = json.dumps({"ckpt": "some-other-fullweight-reactivation"})
    wrong.write_text("\n".join(rows) + "\n")
    with pytest.raises(pack.PackBuildError, match="expected exact"):
        pack.build_pack_from_test_inputs(
            tmp_path / "out.json",
            archives=archives,
            challenge_path=challenge,
            per_policy=2,
        )


def test_requires_preserved_98_position_challenge(tmp_path):
    archives, challenge = _inputs(tmp_path)
    challenge.write_text(json.dumps({"positions": []}))
    with pytest.raises(pack.PackBuildError, match="98-position"):
        pack.build_pack_from_test_inputs(
            tmp_path / "out.json",
            archives=archives,
            challenge_path=challenge,
            per_policy=2,
        )


def test_output_cannot_overwrite_inputs_gate_or_immutable_pack(tmp_path):
    archives, challenge = _inputs(tmp_path)
    with pytest.raises(pack.PackBuildError, match="protected"):
        pack.build_pack_from_test_inputs(
            challenge,
            archives=archives,
            challenge_path=challenge,
            per_policy=2,
        )
    with pytest.raises(pack.PackBuildError, match="protected"):
        pack.build_pack_from_test_inputs(
            archives["commscale5_sft-3e25da17"],
            archives=archives,
            challenge_path=challenge,
            per_policy=2,
        )
    with pytest.raises(pack.PackBuildError, match="protected"):
        pack.build_pack_from_test_inputs(
            conversion_gate.__file__,
            archives=archives,
            challenge_path=challenge,
            per_policy=2,
        )

    output = tmp_path / "frozen.json"
    pack.build_pack_from_test_inputs(
        output, archives=archives, challenge_path=challenge, per_policy=2
    )
    with pytest.raises(pack.PackBuildError, match="immutable"):
        pack.build_pack_from_test_inputs(
            output, archives=archives, challenge_path=challenge, per_policy=4
        )


def test_raw_opponent_reply_prefix_clusters_different_game_indices():
    moves_a = _games()[0]
    # Different white play and opening, but the same six black replies through
    # ply 12: e5, Nc6, a6, Nf6, Be7, b5.
    moves_b = [
        "d2d4", "e7e5", "d4d5", "b8c6", "e2e4", "a7a6",
        "b1c3", "g8f6", "g1f3", "f8e7", "f1e2", "b7b5",
        "e1g1", "e8g8",
    ]
    games = []
    for index, moves in enumerate((moves_a, moves_b)):
        game = {
            "policy_id": list(pack.POLICIES)[index],
            "source_path": f"archive-{index}",
            "source_line": 2,
            "game_index": index + 10,
            "model_is_white": True,
            "root_fen": chess.STARTING_FEN,
            "moves": moves,
            "_game_key": f"game-{index}",
        }
        game["_states"], game["_transpositions"] = pack._replay_game(game)
        games.append(game)
    clusters = pack._cluster_games(games)
    assert clusters == [[0, 1]]
    assert (
        games[0]["_states"][6]["opponent_reply_prefix_fingerprint"]
        == games[1]["_states"][6]["opponent_reply_prefix_fingerprint"]
    )


def test_raw_challenge_reply_prefix_excludes_whole_games(tmp_path):
    archives, challenge = _inputs(tmp_path)
    # Same six opponent replies as game 0, but deliberately different model
    # moves so this exercises the raw reply identity rather than exact replay.
    different_history = [
        "d2d4", "e7e5", "d4d5", "b8c6", "e2e4", "a7a6",
        "b1c3", "g8f6", "g1f3", "f8e7", "f1e2", "b7b5",
    ]
    held_out = {
        "game_id": "held-out-reply-script",
        "fen": chess.STARTING_FEN,
        "history_uci": different_history,
        "our_color": "white",
        "position_fingerprint": "unrelated-position",
        "source_game_fingerprint": "unrelated-game",
        "opponent_line_fingerprint": "unrelated-named-line",
    }
    _challenge(challenge, [held_out])
    built = pack.build_pack_from_test_inputs(
        tmp_path / "out.json",
        archives=archives,
        challenge_path=challenge,
        per_policy=2,
    )
    failures = built["challenge_failures"]
    assert failures["excluded_representative_games"] == 2
    assert (
        failures["exclusion_reason_game_counts"]["raw_opponent_reply_prefix"] == 2
    )
    assert all(row["game_index"] != 0 for row in built["positions"])