"""No inference, no tablebase downloads, no external accounts."""
import json
import chess
import numpy as np
import pytest

from chess_trainer import inkling_end_board as game
from chess_trainer import inkling_end_fit as model
from chess_trainer import inkling_end_play as play
from chess_trainer import inkling_end_data as data
from chess_trainer import inkling_end_teacher as teacher


def test_every_afterstate_has_one_orientation():
    assert game.REPS.shape==(28056,3)
    for transform in game.SYMMETRIES:
        idx=game.INDEX[tuple(np.array(transform)[game.REPS].T)]
        np.testing.assert_array_equal(idx,np.arange(len(game.REPS)))
    for i in range(0,len(game.REPS),121):
        t=game.REPS[i]
        assert tuple(t)==game.canonical(*t)
        for kind in game.PIECES:
            b=game.board(kind,t)
            assert b.is_valid() and play.position(b,kind)==i
    assert game.INDEX[0,9,3]==game.INDEX[0,2,2]==-1


def test_starts_and_bounded_outcomes():
    starts=data.checked(teacher.STARTS,data.START_SHA)
    labels=data.checked(teacher.LABELS,data.TEACHER_SHA)
    for k,batch in starts.items():
        assert len({x['fen'] for x in batch})==len(batch)==256
        assert len(labels[k])==len(game.REPS)
        for row in batch:
            b=chess.Board(row['fen'])
            assert b.is_valid() and b.turn and row['dtz']>=3
            moves=play.options(k,row['fen'])
            assert sorted(m.uci() for m in b.legal_moves)==[u for u,_ in moves]
            assert min(labels[k][i] for u,i in moves if labels[k][i]>=0)==row['dtz']-1
    assert play.terminal(chess.Board('7k/5Q2/6K1/8/8/8/8/8 b - - 0 1'))=='stalemate'
    assert play.terminal(chess.Board('7k/6Q1/6K1/8/8/8/8/8 b - - 0 1'))=='checkmate'


def test_matched_norm_and_no_native_override():
    rng=np.random.default_rng(2026)
    h=rng.normal(size=(512,128)).astype('f4')
    head=model.bf16(rng.normal(size=(2,128)))
    rows=model.fit(h,head,rng.integers(-1,25,size=512),99)
    np.testing.assert_array_equal(rows[0],head)
    assert np.linalg.norm(rows[1]-head)==pytest.approx(np.linalg.norm(rows[3]-head),rel=.002)
    np.testing.assert_array_equal(rows[3,0],-rows[3,1])
    original=model.bf16(h@head.T)
    scores=model.project(h,rows,original)
    np.testing.assert_array_equal(scores[:,0],model.score(original))
    assert not np.array_equal(scores[:,2],scores[:,3])


def test_three_host_reservations(tmp_path,monkeypatch):
    from chess_trainer import inkling_eval as ev
    monkeypatch.setattr(ev,'DIR',tmp_path)
    monkeypatch.setattr(ev,'BOOK',tmp_path/'inkling_spend.json')
    ev.BOOK.write_text('[["past",1,38630059]]')
    for lane,exposure in [('pass',2.985),('block',2.985),('end',1.592)]:
        (tmp_path/f'ink{lane}_host.json').write_text(json.dumps(dict(exposure_usd=exposure)))
    ev.reserve('last',88941,1)
    with pytest.raises(RuntimeError,match='spending guard'):
        ev.reserve('over',1,1)
    (tmp_path/'inkend_host.json').unlink()
    (tmp_path/'inkend_frozen.json').write_text('{}')
    with pytest.raises(RuntimeError,match='missing endgame'):
        ev.reserve('missing',1,1)


def test_matched_counts_and_fabricated_games():
    from chess_trainer.inkling_end_audit import transcript
    wins=np.arange(256)<26
    control=np.zeros_like(wins)
    result=play.comparison(wins,control)
    assert result['pp']==100*26/256 and result['p']==2**-25
    assert play.comparison(wins,wins)['p']==1
    row=data.checked(teacher.STARTS,data.START_SHA)['Q'][0]
    with pytest.raises(ValueError,match='recorded outcome'):
        transcript(row,dict(moves='',end='checkmate'))
    with pytest.raises(ValueError,match='illegal move'):
        transcript(row,dict(moves='0000',end='open'))


def test_no_lookahead_inside_one_ply_picker():
    b=chess.Board('7k/8/5KQ1/8/8/8/8/8 w - - 0 1')
    moves=play.options('Q',b.fen())
    assert 'g6g7' in dict(moves)
    assert play.attacker(b,'Q',np.zeros(len(game.REPS)))==moves[0][0]
    nonmate=next(u for u,i in moves if u!='g6g7' and i!=dict(moves)['g6g7'])
    v=np.zeros(len(game.REPS))
    v[dict(moves)[nonmate]]=10
    assert play.attacker(b,'Q',v)==nonmate


def test_all_search_starts_are_out_of_horizon():
    from chess_trainer.inkling_end_search import PACK
    labels=data.checked(teacher.LABELS,data.TEACHER_SHA)
    first=data.checked(teacher.STARTS,data.START_SHA)
    for k,rows in json.loads(PACK.read_text()).items():
        assert len(rows)==256
        used={r['fen'] for r in first[k]}
        for r in rows:
            assert r['fen'] not in used
            used.add(r['fen'])
            distances=[labels[k][i] for _,i in play.options(k,r['fen']) if labels[k][i]>=0]
            assert r['dtz']==min(distances)+1>=9


@pytest.mark.parametrize('kind',['Q','R'])
def test_check_every_search_horizon_against_independent_exact_distances(kind):
    from chess_trainer.inkling_end_search import graph,backup
    g=graph(kind)
    d=np.array(data.checked(teacher.LABELS,data.TEACHER_SHA)[kind])
    for depth in range(4):
        v=backup(g,np.zeros(len(game.REPS)),depth)
        expected=np.where((d>=0)&(d<=2*depth),100+depth-d//2,0)
        np.testing.assert_array_equal(v.clip(0),expected)
        if depth>0:
            np.testing.assert_array_equal(v<0,d<0)


def test_certificates_require_all_best_choices_and_all_replies():
    from chess_trainer.inkling_end_confirm import guaranteed
    from chess_trainer.inkling_end_search import Graph
    # Node 0 mates. At White 1 the second option allows a capture.
    # At White 2 one of Black's two replies would escape. White 3 wins
    # in two moves because its only option forces Black back to White 0.
    g=Graph(white=np.array([[0,0],[0,1],[2,2],[3,3]]),
            black=np.array([[4,4],[4,4],[0,1],[0,0]]),
            mate=np.array([0]),stale=np.array([],dtype=int))
    assert guaranteed(g,np.zeros(4)).tolist()==[1,0,0,2]
    assert guaranteed(g,np.array([1,0,0,0])).tolist()==[1,1,2,2]


def test_progress_fit_uses_only_positive_distances():
    from chess_trainer.inkling_end_progress import solve
    rng=np.random.default_rng(14)
    x=rng.normal(size=(256,48)).astype('f4')
    old=model.bf16(rng.normal(size=(2,48)))
    d=rng.integers(-1,12,size=len(x))
    first=solve(x,old,d,3)
    x[d<=0]=np.nan
    np.testing.assert_array_equal(solve(x,old,d,3),first)
    np.testing.assert_array_equal(first[0],old)
    np.testing.assert_array_equal(first[-1,0],-first[-1,1])
    norms=np.linalg.norm(first-old,axis=(1,2))
    np.testing.assert_allclose(norms[1:4],norms[-1],rtol=.002)
