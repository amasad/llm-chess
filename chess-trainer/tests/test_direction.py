"""Regression tests for the isolation and scoring of the direction study."""
import copy

import numpy as np
import pytest

from chess_trainer.direction_audit import picks
from chess_trainer.direction_data import check_split
from chess_trainer.direction_results import gate, policy, signature
from chess_trainer.direction_review import rival
from chess_trainer.balance_audit import rank
from chess_trainer.direction_lines import probe


def example():
    arm=dict(mate=20,wrong=3)
    return dict(all={"edit":arm,"original":dict(arm)},safe={"edit":41.5,"original":41.5},
                effects={k:{"both":{"rate":.03,"sign":.024}} for k in ("original","sham")},
                ordinary={k:{"severe":17} for k in ("original","edit")})


def test_better_mates_cannot_hide_new_bad_offers():
    x=example()
    assert all(gate(x).values())
    x["all"]["edit"].update(mate=100,wrong=4)
    assert not gate(x)["avoid"]
    x["safe"]["edit"]=41
    x["ordinary"]["edit"]["severe"]=18
    assert not gate(x)["safety"] and not gate(x)["ordinary"]


def test_two_confirmatory_comparisons_are_required():
    x=example()
    for arm in ("original","sham"):
        for tweak in (dict(sign=.025),dict(rate=0),dict(rate=-.05,sign=.001)):
            y=copy.deepcopy(x)
            y["effects"][arm]["both"].update(tweak)
            assert not gate(y)["primary"]


def test_count_reversals_per_game():
    a=np.array([True,True,False,True,False])
    b=np.array([False,False,False,True,True])
    r=policy(a,b)
    assert (r["gains"],r["losses"])==(2,1)
    assert r["rate"]==pytest.approx(.2)
    assert policy(a,a)["sign"]==1


def test_policy_uses_complete_move_and_guards():
    rows=[dict(job=[[7],[[1]*5,[2]*6,[3]*5]],keep=[1,2])]
    # Move zero is excluded. A promotion appears best until the newline.
    scores=np.array([0.]*5+[-.1]*5+[-10.]+[-1.]*5)
    assert picks(scores,rows)==[2]
    scores[10]=0
    assert picks(scores,rows)==[1]
    with pytest.raises(ValueError):
        picks(scores[:-1],rows)


def test_game_and_position_cannot_cross_panels():
    first=dict(i=123,history="e2e4 e7e5 g1f3 b8c6 f1b5 a7a6")
    with pytest.raises(ValueError,match="repeated game"):
        check_split(dict(anchor=[first],ordinary=[dict(first,history="d2d4 d7d6")]))
    with pytest.raises(ValueError,match="repeated position"):
        check_split(dict(anchor=[first],ordinary=[dict(first,i=124)]))


def test_tactical_line_not_just_move_is_excluded():
    r=dict(offer="e6e8",take="a8e8",proof={"a8e8":"e1e8"})
    assert signature(r)==signature(dict(r,game="other"))
    assert signature(r)!=signature(dict(r,proof={"a8e8":"e2e8"}))


def test_strongest_eligible_rival_can_be_a_third_move():
    row=dict(job=[[7],[[1]*5]*4],keep=[0,1,3],pair=[0,1])
    # The third move is forbidden. The fourth is stronger than both
    # offered choices on the win, but not on the counterfactual.
    lp=np.array([-1.]*5+[-2.]*5+[0.]*5+[-.5]*5+
                [-1.]*5+[-2.]*5+[0.]*5+[-3.]*5)
    assert np.array_equal(rival(lp,[row,row]),[[-2.5,5.]])


def test_balance_criterion_does_not_pay_for_sacrificing_more():
    ref=dict(both=20,bad=3,safe=77,rel=0)
    worse=dict(ref,both=23,bad=5)
    assert rank(worse,ref)<rank(ref,ref)
    assert rank(dict(worse,bad=4,safe=76),ref)[0]==20
    assert rank(dict(ref,safe=78),ref)[0]==20


def test_new_source_game_can_still_repeat_a_motif():
    row=dict(offer="e6e8",take="a8e8",proof={"a8e8":"e1e8"})
    new=dict(row,offer="e4e8")
    moves=[dict(original="a1a2",edit=r["offer"] if i==0 else "a1a2")
           for r in (row,new) for i in range(2)]
    sections=probe([dict(row,game="fresh"),new],moves,["original","edit"],{signature(row)})
    assert sections["seen"]["n"]==sections["new"]["n"]==1
    assert sections["central"]["counts"]["edit"]["both"]==2
    assert sections["new_central"]["effects"]["edit"]["gains"]==1
