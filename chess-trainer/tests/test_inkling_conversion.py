import chess
import pytest
from chess_trainer.inkling_conversion_games import replay, pick, outcome, select


def test_guard_has_chance_before_prospective_draw(monkeypatch):
    # Remove Black's queen, then shuffle until White can repeat immediately.
    b=chess.Board()
    b.remove_piece_at(chess.D8)
    for u in ['g1f3','g8f6','f3g1','f6g8','g1f3','g8f6','f3g1','f6g8']:
        if b.is_repetition(2):break
        b.push_uci(u)
    for u in ['g1f3','g8f6']:
        b.push_uci(u)
    monkeypatch.setenv('ENGINE_DRAW_GUARD','1')
    moves={m.uci():int(m.uci()=='f3g1') for m in b.legal_moves}
    assert pick(b,moves,False)=='f3g1'
    assert pick(b,moves,True)!='f3g1'
    b.push_uci('f3g1')
    assert b.can_claim_threefold_repetition() and outcome(b,True)=='open'
    b.push_uci('f6g8')
    assert outcome(b,True)=='THREEFOLD_REPETITION'


def test_replay_rejects_after_actual_draw():
    row={'fen':chess.STARTING_FEN,'history':''}
    moves=['g1f3','g8f6','f3g1','f6g8']*2
    assert outcome(replay(row,moves),True)=='THREEFOLD_REPETITION'
    with pytest.raises(ValueError):replay(row,moves+['e2e4'])
    with pytest.raises(ValueError):pick(chess.Board(),{'e2e4':1},False)
    with pytest.raises(ValueError):select([])
