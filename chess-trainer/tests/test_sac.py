"""Small, replayable chess tests for the compensation study."""
import io

import chess
import chess.pgn
import numpy as np
import pytest

from chess_trainer.sac_screen import board
from chess_trainer.sac_pairs import witness
from chess_trainer.sac_results import margins,stats,gate,forced_on_both,reply_count,binary
from chess_trainer.sac_examples import variation,ARMS
from chess_trainer.sac_audit import force

ROW=dict(fen="4r3/5pkp/p5p1/1b4Q1/8/1P3P2/P3qNPP/2R4K w - - 5 37",
         actual="f2g4",other="f2h3",offer="e2e1",take="c1e1")


def test_identical_capture_but_one_escape_square():
    good,bad=board(ROW,True),board(ROW,False)
    a,b=map(chess.Move.from_uci,[ROW["offer"],ROW["take"]])
    for z in (good,bad):
        history=z.move_stack.copy()
        assert witness(z,a,b)["loss"]==4
        assert z.move_stack==history
        assert witness(z,a,chess.Move.from_uci("g5e1")) is None
    assert force(good,ROW["offer"])=={"c1e1":"e8e1"}
    assert force(bad,ROW["offer"])=={}
    for z in (good,bad):
        for move in ("e2e1","c1e1","e8e1"):
            z.push_uci(move)
    assert good.is_checkmate() and not bad.is_checkmate()
    assert bad.is_legal(chess.Move.from_uci("h3g1"))


def test_need_every_defense_not_just_the_capture():
    r=dict(fen="8/Q1p1r1kp/5pp1/3P3r/4P3/2N2bPq/PPP2R1P/5RK1 w - - 3 23",
           actual="a7e3",other="f2d2",offer="h3g3",take="h2g3")
    assert force(board(r,True),r["offer"])=={"h2g3":"h5h1","f2g2":"g3g2"}
    assert not forced_on_both(r)
    assert not force(board(r,False),r["offer"])


def test_offering_on_both_is_not_discrimination():
    lp=np.zeros((2,2,5))
    lp[:,1,0]=-2
    assert stats(margins(lp))["both"]==0
    assert stats(margins(lp))["positive"]==.5
    lp[1,0,-1]=-3
    assert stats(margins(lp))["both"]==1
    with pytest.raises(ValueError):
        margins(lp[:1])


def test_gain_must_beat_each_control():
    effects={k:dict(rate=.06,exact_sign_p=.015) for k in ("original","safety","control")}
    assert gate(effects)
    effects["control"]["exact_sign_p"]=.017
    assert not gate(effects)
    effects["control"]=dict(rate=-.06,exact_sign_p=.001)
    assert not gate(effects)


def test_king_pair_replays_with_identical_forced_capture():
    r=dict(fen="1r4k1/ppp3pp/3pQp2/8/5P2/1Pq3P1/P1P3K1/4R3 b - - 1 30",
           actual="g8h8",other="g8f8",offer="e6e8",take="b8e8",alternative="e6e7",
           proof={"b8e8":"e1e8"},id="5SmrB",evidence={
               "taken":{"cp":-962,"pv":"e1e8 f8e8"},"safe":{"cp":0}})
    assert forced_on_both(r)
    assert reply_count(r)==[1,1]
    for live in (True,False):
        b=board(r,live)
        assert bool(force(b,r["offer"]))==live
        moves=dict.fromkeys(ARMS,r["offer"])
        g=variation(r,live,moves,"test")
        replay=chess.pgn.read_game(io.StringIO(str(g)))
        assert not replay.errors and str(replay)==str(g)
        assert replay.end().board().is_checkmate()==live
        if not live:
            assert len(replay.variation(0).variations)==2


def test_flips_have_the_right_sign():
    before=np.array([True,False,False,True])
    after=np.array([True,True,True,False])
    assert binary(after,before)==dict(gains=2,losses=1,sign=1.)
    assert binary(before,before)==dict(gains=0,losses=0,sign=1.)
