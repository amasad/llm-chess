import copy

import numpy as np
import pytest

from chess_trainer import repair_analysis as analysis, repair_data as data
from chess_trainer.repair_transfer import quality
from chess_trainer.repair_evidence import vectors


CASE = dict(
    history="e2e4 b8c6 b1c3 e7e5 f2f4 f7f5 g1f3 f5e4 f4e5 e4f3 d1f3 c6e5 f3h5 e5g6 f1d3 d8e7 e1d1 e7d6",
    replies=["c3e2", "c3e4"], moves=["d6f4", "d6f6"], transposed=True, piece="Q", actor="N",
)


def test_transposed_case_has_the_same_fen_and_different_attacker_recency():
    data.validate(CASE)
    for a,b in zip(data.boards(CASE),data.boards(CASE,True),strict=True):
        assert a.fen() == b.fen()
        assert a.peek() == b.move_stack[-3]
        assert a.peek() != b.peek()
        assert a.ply() == b.ply()
        assert data.s.allowed(a) == data.s.allowed(b)


def test_swapping_labels_fails_the_chess_witness_check():
    invalid = copy.deepcopy(CASE)
    invalid["moves"].reverse()
    with pytest.raises(ValueError, match="safety"):
        data.validate(invalid)


def test_common_move_bias_cancels_but_can_prevent_a_switch():
    lp = np.zeros((2,2,5))
    lp[0,0,3] = lp[1,1,3] = -2.
    clean = analysis.margins(lp).sum(-1)
    lp[:,0,3] -= 3.
    biased = analysis.margins(lp).sum(-1)
    assert analysis.summary(clean)["both"] == 1
    assert analysis.summary(biased)["both"] == 0
    assert clean.mean() == biased.mean() == 2
    missed = analysis.missed(biased,clean)
    assert missed["responded_not_strict"]["after"] == 1
    assert missed["responded_not_strict"]["asymmetry"] == 3
    # The newline still counts; this should reverse the wrong move.
    lp[1,1,4] -= 2.
    assert analysis.summary(analysis.margins(lp).sum(-1))["both"] == 1
    with pytest.raises(ValueError):
        analysis.margins(lp[:1])


def test_full_token_accounting_and_mixed_promotion_lengths():
    rows = [([1], [[1,2,3,4,5],[1,2,3,4,6,5]]), ([2], [[1,2,3,4,5]])]
    token = np.arange(16)
    a,b = vectors(token,rows)
    assert a.tolist() == [10, 45] and b.tolist() == [65]
    with pytest.raises(ValueError):
        vectors(token[:-1],rows)


def test_ties_are_fractional_and_direction_of_harm_is_correct():
    a = np.array([[1,1],[1,-1],[0,0.]])
    assert analysis.summary(a)["both"] == 1.25
    assert analysis.summary(a)["interaction"] == 2.
    diff = analysis.compare(a,a)
    assert diff["exact_sign_p"] == 1 and diff["ci"] == [0.,0.]
    q = quality(np.zeros(3), np.array([-20,-300,-310]), np.array([-301,-22,-101]),
                np.array([True,True,False]))
    assert q["fixed"] == q["introduced"] == q["severe"] == 1
    assert q["better100"] == q["worse100"] == 1


def test_head_selectivity_uses_all_controls_but_not_the_unassigned_queen():
    from chess_trainer.repair_selectivity import selectivity
    groups = np.array(list('PBNRQPBNRQ'))
    drops = np.array([4.,1.,1.,1.,500.,4.,1.,1.,1.,500.])
    assert selectivity(drops,groups,'P')['delta'] == pytest.approx(3.)
    assert selectivity(drops,groups,'N')['delta'] == pytest.approx(-1.)
    with pytest.raises(ValueError):
        selectivity(drops[:3],groups[:3],'N')
