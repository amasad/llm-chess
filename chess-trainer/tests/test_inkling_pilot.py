import json
import pytest
from chess_trainer import inkling_eval as ev, inkling_games as games


def test_cap_persists_and_refuses_overflow(tmp_path,monkeypatch):
    book=tmp_path/'cost.json'
    book.write_text('[]')
    monkeypatch.setattr(ev,'DIR',tmp_path)
    monkeypatch.setattr(ev,'BOOK',book)
    ev.reserve('train',56000000,.75)
    with pytest.raises(RuntimeError):
        ev.reserve('retry',1,.15)
    assert json.loads(book.read_text())==[['train',56000000,42000000]]


def test_pack_and_history():
    assert ev.digest(ev.HOLD)==ev.HOLD_SHA
    for r in map(json.loads,ev.HOLD.read_text().splitlines()):
        b=ev.board(r)
        assert b.move_stack and {m.uci() for m in b.legal_moves}==r['moves'].keys()


def test_games():
    for opening in games.OPENINGS:
        assert games.replay(dict(opening=opening,moves=[])).ply()==6
    g=dict(opening='f3 e5 g4',moves=['d8h4'],white=True)
    assert games.summary([g])['loss']==1
    assert games.summary([dict(g,white=False)])['win']==1
    assert games.summary([dict(g,moves=[])])['unfinished']==1


def test_first_draw_claim_stops_game():
    game=dict(opening='',moves=['g1f3','g8f6','f3g1','f6g8']*2,white=True)
    with pytest.raises(ValueError,match='after termination'):
        games.replay(game)
    game['moves'].pop()
    assert games.summary([game])['draw']==1
