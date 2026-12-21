"""Small deterministic checks; never open a provider or touch the registry."""
import chess
import chess.pgn
import io
import pytest

from chess_trainer.transfer_cases import classify
from chess_trainer.transfer_match import choose, end, digest
from chess_trainer.transfer_games import summarize, replay, pgn
from chess_trainer.transfer_divergence import common
from chess_trainer.transfer_checks import threshold


def test_fork_captures_one_of_two_targets():
    position=chess.Board("6k1/5p1p/4p3/4q3/3nN3/2Q3P1/PP3P1P/6K1 w - - 2 37")
    position.push_uci("e4d2")
    line="d4e2 g1f1 e2c3".split()
    assert classify(position,line)=="fork"
    position.remove_piece_at(chess.C3)
    assert classify(position,line) is None


def test_exposed_slider_has_to_have_been_blocked():
    position=chess.Board("4k3/4q3/8/8/4N3/8/8/4R1K1 w - - 0 25")
    assert classify(position,["e4f6","e8f8","e1e7"])=="discovery"
    position.remove_piece_at(chess.E4)
    position.set_piece_at(chess.H5,chess.Piece.from_symbol("N"))
    assert classify(position,["h5f6","e8f8","e1e7"]) is None


def test_defender_must_stop_covering_second_target():
    b=chess.Board("r2q2k1/3n4/8/8/8/8/8/Q2R2K1 w - - 0 19")
    assert classify(b,["d1d7","d8d7","a1a8"])=="overload"
    b.set_piece_at(chess.B8,chess.Piece.from_symbol("b"))
    assert classify(b,["d1d7","d8d7","a1a8"]) is None


def test_unsupported_scores_cannot_win():
    assert choose([-2,-1,0],[0,1],["a","b","c"])=="b"
    for scores in ([1.], [0,float("nan")]):
        with pytest.raises(ValueError):
            choose(scores,[0,1],["a","b"])
    assert digest([1,"D"])!=digest([1,"M"])


def test_claim_only_when_repetition_is_on_board():
    b=chess.Board()
    for move in ("g1f3 g8f6 f3g1 f6g8 "*2).split():
        assert end(b) is None
        b.push_uci(move)
    assert end(b)==("1/2-1/2","CURRENT_THREEFOLD")
    assert end(chess.Board(b.fen())) is None


def test_game_replay_and_pgn_preserve_history():
    opening="e2e4 e7e5 g1f3 b8c6 f1b5 a7a6 b5a4 g8f6 e1g1 f8e7 f1e1 b7b5"
    b=chess.Board()
    for u in opening.split():
        b.push_uci(u)
    start=dict(history=opening,fen=b.fen())
    moves=("a4b3 f6g8 b3a4 g8f6 "*2).split()
    for u in moves:
        b.push_uci(u)
    row=dict(moves=moves,final=b.fen(),arm="D",white=False,opening=0,
             result="1/2-1/2",reason="CURRENT_THREEFOLD")
    assert replay(row,start).is_repetition(3)
    game=chess.pgn.read_game(io.StringIO(pgn(row,start,1)))
    assert not game.errors and game.end().board().move_stack==b.move_stack
    for change in (dict(final=start["fen"]),dict(result="0-1"),dict(moves=moves+["a4b3"])):
        with pytest.raises(ValueError):
            replay(dict(row,**change),start)


def test_pairing_and_caps_are_not_wins_or_draws():
    rows=[dict(arm=k,opening=i,white=w,result="1-0" if w else "0-1",reason="CHECKMATE")
          for i in range(4) for k in ("D","M") for w in (True,False)]
    rows[0].update(result="*",reason="CAP")
    r=summarize(rows)
    assert r["D"]["score"]["mean"]==7.5/8
    assert r["D"]["cap_bounds"]==[7/8,1]
    assert r["D"]["draws"]==0 and r["M"]["wins"]==8
    assert not r["passes"]
    with pytest.raises(ValueError):
        summarize(rows[:-1])


def test_first_disagreement_is_attributed_to_the_correct_color():
    rows=[dict(arm=k,opening=0,white=w,result="1-0",
               moves=["e2e4","e7e5" if w else "c7c5"])
          for k in ("D","M") for w in (True,False)]
    found=common(rows,[dict(history="")])
    assert all(x["edited"]=="c7c5" and x["original"]=="e7e5" for x in found)
    assert all(x["history"]=="e2e4" for x in found)


def test_rate_control_rejects_an_ambiguous_cut():
    assert threshold([.4,.2,.1,.5],2)==pytest.approx(.3)
    with pytest.raises(ValueError):
        threshold([.1,.2,.2,.3],2)
