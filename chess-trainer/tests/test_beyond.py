"""Small offline invariants. No provider calls and no local dataset required."""
import chess
import numpy as np
import pytest

from chess_trainer import beyond_graph as graph, beyond_match as match
from chess_trainer import beyond_field as field, beyond_fit as fit, beyond_games as game
from chess_trainer import beyond_rook as rook
from chess_trainer import beyond_chain as chain, beyond_certificate as cert
from chess_trainer.beyond_relative_data import offsets
from chess_trainer.beyond_orbits import folds
from chess_trainer.beyond_data import position


def miniature():
    # 0: a guaranteed winning capture. 1: a defender can return to the
    # original root. 2: a draw exit in addition to the cycle.
    return graph.Graph(black=np.array([[0, 0], [0, 1], [0, 3]]),
                       white=np.array([[3, 3], [1, 3], [2, 2]]),
                       index={}, roots={}, stale=np.array([], int),
                       mate=np.array([], int), locked=True)


def test_proof_rejects_cycles_ties_and_wrong_capture():
    g = miniature()
    assert g.forced(np.array([0, 7, 2, 7]), [True]).tolist() == [True, False, False]
    assert g.forced(np.array([0, 6, 2, 7]), [True]).tolist() == [True, True, False]
    assert not g.forced(np.array([0, 6, 2, 7]), [False]).any()


def test_minimax_refuses_unprotected_pawn_and_rewards_earlier_capture():
    g = miniature()
    v = g.backup([1, 1, 1], np.array([65.]), 2)
    assert v[0] > 0 and v[2] == -100 and v[3] > v[0]
    with pytest.raises(ValueError):
        g.backup([1, 99, 1], np.array([65.]), 1)


def test_mirrored_king_coordinates_and_real_pawn_transition():
    b = position(chess.A8, chess.C5, chess.D4, True, True)
    assert b.is_valid() and graph.key(b) == graph.key(b.transform(chess.flip_horizontal))
    m = b.parse_uci("c5d5")
    g, s = miniature(), miniature()
    s.index[(chess.A8, chess.D5, chess.D4)] = 17
    assert graph.branch(g, s, b, m) == 20
    assert not b.move_stack
    b = position(chess.A8, chess.D5, chess.D7, False, True)
    assert [m.uci() for m in graph.moves(b) if m.promotion] == ["d7d8q"]


def test_value_uses_distance_only_when_winning():
    a, z = fit.targets(np.array([-9, -2, 0, 2, 10]))
    assert a.tolist() == [-1, -1, 0, 1, 1]
    assert z[0] == z[1] < z[2] < z[4] < z[3]


def test_centering_is_within_each_position():
    h = np.arange(16, dtype="f4").reshape(4, 4)
    groups = [[dict(idx=j, after={"cp": cp}) for j, cp in enumerate([400, 100, -500])],
              [dict(idx=3, after={"cp": -999})]]
    x, y = field.centered(h, groups)
    np.testing.assert_allclose(x[:3].mean(0), 0)
    np.testing.assert_allclose(y[:3].mean(0), 0, atol=1e-12)
    assert not x[3].any() and not y[3].any()
    assert y[0, 0]-y[2, 0] == 2
    assert sorted(y[:, 0]) == sorted(y[:, 1])


def test_match_both_arms_obey_shortlist_and_complete_move_coverage(monkeypatch):
    b = chess.Board()
    legal = sorted(m.uci() for m in b.legal_moves)
    monkeypatch.setattr(field.s, "allowed", lambda b: legal[1:])
    scores = [[-j, 0] for j in range(len(legal))]
    scores[4][1] = 100
    scores[2][1] = 3
    assert match.pick(b, scores, "original") == legal[1]
    assert match.pick(b, scores, "edit") == legal[2]
    with pytest.raises(ValueError):
        match.pick(b, scores[:-1], "edit")
    assert match.terminal(b, True, match.LIMIT) == "open"


def test_repetition_and_pawn_loss_do_not_count_as_mates():
    b = chess.Board()
    for u in ["g1f3", "g8f6", "f3g1", "f6g8"]*2:
        b.push_uci(u)
    assert game.end(b) == "repeated"
    assert match.terminal(b, b.turn, 8) == "repetition"
    b = chess.Board("8/8/6k1/6p1/8/8/8/1K6 w - - 0 1")
    assert game.end(b) == "pawn_lost"


def test_cross_fitted_leaf_cannot_use_own_distance():
    rng = np.random.default_rng(32)
    h = rng.normal(size=(100, 7))
    old = rng.normal(size=(2, 7))
    d = rng.integers(2, 22, 100)
    before, heads, _ = rook.cross(h, old, d, np.ones(len(d), bool))
    same_fold = heads["folds"] == heads["folds"][0]
    d[same_fold] += 3
    after, _, _ = rook.cross(h, old, d, np.ones(len(d), bool))
    np.testing.assert_array_equal(before[:, same_fold], after[:, same_fold])
    assert not np.array_equal(before[:, ~same_fold], after[:, ~same_fold])


def test_chain_includes_the_common_finisher_and_only_real_mate():
    g = miniature()
    # Capture in one plus a subsequent two-turn finish; a pawn win
    # alone is not enough. A tied cycle is still a failure.
    costs, _ = chain.backward(g, np.array([0, 7, 2, 7]), np.array([2]))
    assert costs.tolist() == [3, chain.INF, chain.INF]
    no_finish, _ = chain.backward(g, np.array([0, 7, 2, 7]), np.array([chain.INF]))
    assert not (no_finish < chain.INF).any()


def test_independent_proof_refuses_bad_ties_and_missing_replies():
    layout = ({0:np.array([0, 1])}, {0:[], 1:[0]}, {0}, {0}, {0})
    result = cert.check(layout, np.array([2, 1]), np.array([1]))
    assert result["max_plies"] == 1 and result["certified"] == 1
    with pytest.raises(ValueError):
        cert.check(layout, np.array([2, 2]), np.array([1]))
    layout[1][1] = []
    with pytest.raises(ValueError):
        cert.check(layout, np.array([1, 2]), np.array([1]))


def test_translation_equivalence_is_real_even_across_split():
    rows = np.array([[chess.D6, chess.B4, chess.C3],
                     [chess.E6, chess.C4, chess.D3]])
    a, b = offsets(rows)
    np.testing.assert_array_equal(a, b)
    assert not np.array_equal(a, offsets(rows[:1]+8)[0])


def test_fold_holds_out_translation_and_mirror_together():
    # Positions zero, one and two are either translations or reflections.
    mapping = np.array([[7, 5, 7, 1, 4, 8, 11], [5, 7, 5, 2, 6, 9, 10]])
    group = folds(mapping)
    assert group[0] == group[1] == group[2]
    assert len(set(group)) == 5
    for i in range(5):
        assert not np.intersect1d(mapping[:, group == i], mapping[:, group != i]).size
