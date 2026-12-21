"""Offline, including on a fresh checkout: no CUDA or provider requests."""
import json
import numpy as np
import pytest
from chess_trainer import inkling_blockers as packs
from chess_trainer import inkling_block_data as data
from chess_trainer import inkling_block_fit as fit
from chess_trainer import inkling_block_stats as stats
from chess_trainer import inkling_block_audit as audit


def test_games_are_disjoint_and_only_the_blocker_changes():
    positions=set()
    histories=set()
    for part,n in [('fit',384),('blind',192)]:
        rows=data.games(part)
        assert len(rows)==n
        for r in rows:
            assert r['history'] not in histories
            histories.add(r['history'])
            a,b=packs.validate(r)
            assert a.king(not a.turn)==b.king(not b.turn)
            assert (a.occupied^b.occupied).bit_count()==2
            assert packs.geometry(r,a.king(not a.turn))==r['geometry']
            for board in (a,b):
                assert packs.key(board) not in positions
                positions.add(packs.key(board))
    with pytest.raises(ValueError):
        packs.validate(dict(rows[0],moves=rows[0]['moves'][::-1]))


def test_pair_aware_signs_and_guard():
    rows=data.games('blind')
    n=len(rows)
    x=np.zeros((n*4,3,4))
    x[:,:,0]=np.tile([0,-1,0,-1],n)[:,None]
    x[:4*64,2,0]=np.tile([0,-1,-1,0],64)
    r=stats.summarize(x,rows,['original','sham','edit'])
    assert r['passed'] and r['arms']['edit']['boards']==256
    assert r['arms']['edit']['both']==64
    x[:,1,0]=x[:,2,0]
    assert not stats.summarize(x,rows,['original','sham','edit'])['passed']
    x[0,1,0]=np.nan
    with pytest.raises(ValueError):
        stats.summarize(x,rows,['original','sham','edit'])


def test_linear_edit_rejects_fixed_move_bias():
    # A spurious move preference reverses signs across boards, but the
    # checking feature agrees even when the good candidate switches.
    x=np.tile([[1.,4,1],[-1,-4,1],[-1,4,1],[1,-4,1]],(80,1))
    w=fit.fit(x,.1,1,np.ones(80))
    assert fit.count(x@w)['both']==80 and w[1]==w[2]==0
    assert fit.count(x[:,1])['both']==0


def test_norm_matched_sham_and_frozen_arms():
    meta=json.loads(data.FROZEN.read_text())
    audit.check_edits(meta)
    meta['changes']['rows'][1]*=.95
    with pytest.raises(ValueError,match='sham'):
        audit.check_edits(meta)


def test_reproduce_decisions_and_limits_from_frozen_measurements():
    out=audit.audit()
    assert out['passed']
    assert [out['arms'][k]['boards'] for k in fit.NAMES]==[195,197,276,191,225,197,248]
    assert out['arms']['edit']['both']==84
    assert out['arms']['edit']['wrong']==0
    assert out['arms']['edit']['strata']['neither']['boards']==72
    assert out['swaps']['edit']['before_loop']['boards']==148
    assert out['swaps']['edit']['all']['boards']==108
    assert out['shortcuts']['not_aligned']['expected_rate']>276/384
    assert out['king_swap']['change']['pp']==pytest.approx(-1.25)
    assert out['king_swap']['change']['interval'][0]<0<out['king_swap']['change']['interval'][1]
    subset=out['king_swap']['blocked_nonchecks']
    assert (subset['n'],subset['original']['boards'],subset['edit']['boards'])==(18,18,23)


def test_noop_and_whole_bank_are_both_required(tmp_path):
    raw=json.loads((data.ROOT/'inkblock_measurements.json').read_text())
    for i in [0,-1]:
        swaps=np.array(raw['swaps'])
        swaps[0,1,i]-=.1
        with pytest.raises(ValueError,match='swap'):
            audit.interventions(swaps,np.array(raw['scores']))
    bad=tmp_path/'corrupted.json'
    bad.write_text('{}')
    with pytest.raises(ValueError,match='changed evidence'):
        audit.read_pinned(bad,audit.EVIDENCE_SHA)


def test_both_host_reservations_survive_shutdown(tmp_path,monkeypatch):
    from chess_trainer import inkling_eval as ev
    book=tmp_path/'inkling_spend.json'
    book.write_text('[["inkpass-confirm",1,1]]')
    monkeypatch.setattr(ev,'DIR',tmp_path)
    monkeypatch.setattr(ev,'BOOK',book)
    (tmp_path/'inkblock_frozen.json').write_text('{}')
    (tmp_path/'inkpass_host.json').write_text('{"exposure_usd":2.985}')
    with pytest.raises(RuntimeError,match='missing blocker'):
        ev.reserve('new',1,1)
    (tmp_path/'inkblock_host.json').write_text('{"phase":"terminated","exposure_usd":2.985}')
    ev.reserve('new',39_514_999,1)
    with pytest.raises(RuntimeError,match='spending guard'):
        ev.reserve('retry',1,1)
    assert len(json.loads(book.read_text()))==2
