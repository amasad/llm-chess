"""No torch or host. Test the statistics, score controls and replay contract."""
import json
import numpy as np
import pytest
from chess_trainer import inkling_pass_audit as a


def test_interaction_removes_additive_king_and_move_signals():
    rng=np.random.default_rng(44)
    x=rng.normal(size=(160,2,1,7))+rng.normal(size=(160,1,2,7))
    np.testing.assert_allclose(a.interaction(x),0,atol=1e-12)
    x[:,0,0]+=1
    np.testing.assert_allclose(a.interaction(x),1,atol=1e-12)


def test_signs_are_held_out_and_reversals_are_stricter():
    signal=np.tile(np.array([[1.,-1.],[-1.,1.]])[None,...,None],(160,1,1,1))
    out=a.readout(signal,{})
    assert (out['correct'],out['both'],out['boards'])==(80,80,160)
    signal[80:]*=-1
    flipped=a.readout(signal,{})
    assert (flipped['correct'],flipped['wrong_both'])==(0,80)
    signal[80:]*=-1
    # A strong move prior hides a perfectly consistent interaction.
    signal[:,:,0]+=4
    noisy=a.readout(np.concatenate((signal,np.ones_like(signal)),axis=-1),{})
    assert noisy['correct']==80 and noisy['both']==0
    assert 5*a.exact(52,80)<.05<5*a.exact(51,80)


def test_archived_labels_and_hosted_swap_baseline():
    rows,s=a.fixtures()
    labs=a.coordinates(rows)
    assert [np.count_nonzero(y[80:]) for y in labs.values()]==[56,58,54,63]
    same=a.compare(s,s)
    assert same['matched_sign'] and same['approximate']
    assert same['+']['positive']==94 and same['+']['both']==6
    assert same['+']['wrong']==1 and same['+']['correct']==165
    # Relabeling the king nearly preserves absolute scores but must fail the sign gate.
    swap=a.compare(s[:,::-1],s)
    assert not swap['matched_sign'] and swap['+']['sign_agreement']==0
    with pytest.raises(ValueError):
        a.compare(s[:-1],s)


def test_undefined_contrast_is_not_a_chance_score():
    with pytest.raises(ValueError,match='no contrast'):
        a.readout(np.ones((160,2,2,10)),{})


def test_shortcut_has_adversarial_cases():
    rows,_=a.fixtures()
    g=a.shortcuts(rows)[80:]
    assert ((g>0).sum(),(g==0).sum(),(g<0).sum())==(53,9,18)


def test_bad_capture_cannot_be_published(tmp_path):
    path=tmp_path/'bad.npz'
    np.savez(path,states=np.ones((4,49,20)),logp=np.zeros((4,2)),identity=json.dumps({'passes':3}))
    with pytest.raises(ValueError,match='invalid dimensions'):
        a.validate_archive(path,3)


def test_report_replay_checks_scores_and_controls():
    reference={'3':{'+':{'correct':165,'r':.968},'floor':False}}
    a.check_result(reference,json.loads(json.dumps(reference)))
    with pytest.raises(ValueError,match='derived result'):
        a.check_result({'3':{'+':{'correct':164,'r':.968},'floor':False}},reference)


def test_crossed_balances_same_piece_shortcuts():
    from chess_trainer.inkling_crossed import fresh, GROUPS
    rows,cats=fresh()
    assert [sum(cats==g) for g in GROUPS]==[40]*4
    assert len({r['history'] for r in rows})==160
    assert all(np.sign(a.shortcuts(rows))==np.where(np.char.endswith(cats,'+'),1,-1))


def test_single_row_edit_controls():
    from chess_trainer.inkling_crossed import fit,match_counts
    from chess_trainer.inkling_cross_audit import bf16
    rows,_=a.fixtures()
    h=np.random.default_rng(9).normal(size=(160,2,2,64))
    unchanged,plain,corrected,sham=fit(h,rows)
    assert not unchanged.any()
    mean=h.mean(axis=(0,1,2))
    x=h[:,[0,1],[0,1]]-h[:,[0,1],[1,0]]
    counts=match_counts(rows)
    c=counts[:,[0,1],[0,1]]-counts[:,[0,1],[1,0]]
    for direction in (plain,corrected,sham):
        assert abs(mean@direction)<1e-6
    for direction in (plain,corrected):
        assert np.mean((x@direction)**2)==pytest.approx(1)
    assert abs(np.mean(c*(x@corrected)))<1e-6
    assert np.linalg.norm(sham)==pytest.approx(np.linalg.norm(corrected))
    np.testing.assert_array_equal(bf16(np.array([1.,1.+2**-8,1.+3*2**-8])),[1.,1.,1.+2**-6])


def test_historical_hosted_reference_and_challenge_scope():
    from chess_trainer.inkling_cross_hosted import audit
    result=audit()['+']
    assert result['all']['boards']==160
    assert result['all']['both']==5 and result['all']['wrong']==5
    assert result['misleading']['both']==0
    assert result['Q+']['positive']==25 and result['Q-']['positive']==13


def test_frozen_direction_applies_without_refitting():
    from chess_trainer.inkling_cross_audit import learn
    from chess_trainer.inkling_crossed import GROUPS
    samples=np.tile(np.array([[1.,-1.],[-1.,1.]])[None,...,None],(160,1,1,1))
    groups=np.repeat(GROUPS,40)
    test=samples.copy()
    test[groups=='N-']*=-1
    s=learn(samples,test,groups)
    assert s['N-']['wrong']==40 and s['N-']['both']==0
    assert s['all']['both']==120 and s['all']['boards']==240
    assert s['misleading']['reversal_p']==1


def test_replay_edit_decisions_from_compact_evidence():
    from chess_trainer.inkling_pass_controls import audit, choices
    arms,mask,groups,evidence=audit()
    assert mask.sum()==18 and mask[26]
    assert all(groups[mask]=='Q-')
    assert arms['original']['boards']==159
    corrected=arms['corrected']
    assert (corrected['fixes'],corrected['losses'],corrected['boards'])==(2,3,158)
    assert all(x['blockers']['both']==0 for x in arms.values())
    with pytest.raises(ValueError,match='invalid measurements'):
        choices(np.asarray(evidence['interventions'])[:-1],groups,mask)


def test_original_cap_covers_gpu_and_token_retries(tmp_path,monkeypatch):
    from chess_trainer import inkling_eval as ev
    book=tmp_path/'inkling_spend.json'
    book.write_text('[["inkpass-confirm", 1, 1]]')
    monkeypatch.setattr(ev,'DIR',tmp_path)
    monkeypatch.setattr(ev,'BOOK',book)
    with pytest.raises(RuntimeError,match='missing host allocation'):
        ev.reserve('new',1,1)
    (tmp_path/'inkpass_host.json').write_text('{"exposure_usd":2.985}')
    ev.reserve('new',41_007_499,1)
    with pytest.raises(RuntimeError,match='spending guard'):
        ev.reserve('extra',1,1)
