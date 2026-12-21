import json

import chess
import numpy as np
import pytest

from chess_trainer import inkling_mate_readout as meter
from chess_trainer.inkling_mate_audit import contrast, direction
from chess_trainer.inkling_mate_pairs import PACK, boards, key


def test_contrast_cancels_board_and_move_biases():
    rng = np.random.default_rng(42)
    data = rng.normal(size=(100, 2, 1, 16)) + rng.normal(size=(100, 1, 2, 16))
    np.testing.assert_allclose(contrast(data), 0, atol=1e-12)
    data[:, 0, 0, 5] += 1
    d = contrast(data)
    np.testing.assert_allclose(d[:, 5], 1)
    assert np.all(d @ (direction(d) @ np.ones(100)) > .9)


def test_observing_a_weight_change_cancels_normalization():
    rng = np.random.default_rng(42)
    z = rng.normal(size=(45, 16))
    original = rng.normal(size=(45, 25))
    changed = original.copy()
    changed[:, 5:22] += z @ meter.PROBES.T
    changed[:, -1] = original[:, -2]
    changed[:, -3:-1] = [-2000, 2000]
    original = 30*np.tanh(original/30) - rng.uniform(14, 29, (45, 1))
    changed = 30*np.tanh(changed/30) - rng.uniform(30, 31, (45, 1))
    measured, errors, stable = meter.decode(original, changed)
    np.testing.assert_allclose(z, measured, atol=1e-12)
    np.testing.assert_allclose(errors, 0, atol=1e-12)
    np.testing.assert_allclose(stable, 0, atol=1e-12)
    with pytest.raises(ValueError, match='saturated'):
        meter.decode(original, original)
    changed[:, -1] += .1
    with pytest.raises(ValueError, match='validation'):
        meter.decode(original, changed)
    changed[:, -1] -= .1
    changed[:, 21] += .1
    with pytest.raises(ValueError, match='validation'):
        meter.decode(original, changed)


def test_candidate_boundary_and_csr():
    class Tokenizer:
        def encode(self, text):
            assert not text.endswith(('#','+'))
            return type('Tokens', (), {'ids':list(text)})
    row = json.loads(PACK.read_text())[0]
    for b in boards(row):
        ids = meter.prompt(Tokenizer(), b, row['target'], 'pgn')
        assert ''.join(ids[:-1]).endswith(b.san(chess.Move.from_uci(row['target']))[:-1])
        td = meter.targets(len(ids), meter.IDS)
        assert td.shape == [len(ids)-1, 20]
        assert td.sparse_crow_indices == [0]*(len(ids)-1)+[20]
        assert td.data == meter.IDS


def test_pack_has_one_legal_four_way_contrast_per_game():
    assert meter.digest(PACK) == meter.PACK_SHA
    rows = json.loads(PACK.read_text())
    assert len(rows) == len({r['history'].rsplit(' ',1)[0] for r in rows}) == 256
    assert len({key(b) for r in rows for b in boards(r)}) == 512
    with pytest.raises(ValueError):
        boards(dict(rows[0], target=rows[0]['foil']))


def test_all_legal_stems_dont_give_away_check_or_mate():
    from chess_trainer.inkling_mate_choice import san_inputs, winners

    class Tokenizer:
        def encode(self, text):
            return type('Tokens', (), {'ids':[{'#':2,'+':10}.get(c, ord(c)) for c in text]})
    a,b = boards(json.loads(PACK.read_text())[0])
    for pos in (a,b):
        values = list(san_inputs(Tokenizer(),pos))
        assert {x[0] for x in values} == {m.uci() for m in pos.legal_moves}
        assert all(2 not in ids[p:] and 10 not in ids[p:] for _,ids,p in values)
    ref = dict(one=-1, two=-2)
    values = dict(one=[-1.,-10.,-1.], two=[-4.,-.2,-1.])
    assert winners(ref,values)['gated'] == 'two'
    values['two'][1] = -.8
    assert winners(ref,values)['gated'] == 'one'
    assert winners(ref,values)['marker'] == 'two'


def test_control_matches_origin_and_capture_and_excludes_mate():
    from chess_trainer.inkling_mate_control import matched
    labels = {'mate':(2,4,False), 'check':(1,4,False), 'quiet':(0,4,False),
              'take':(0,4,True), 'other':(0,5,False)}
    assert matched(labels,1,0) == [('check','quiet')]
    assert matched(labels,2,1) == [('mate','check')]


def test_two_row_correction_is_fit_only_on_first_half():
    from chess_trainer.inkling_mate_intervention import correction, predicted
    rng = np.random.default_rng(891)
    z = 4 + rng.normal(size=(256,2,2,16))
    raw = np.zeros((256,2,2,2))
    raw[...,1] = 1
    d = correction(z,raw)
    np.testing.assert_allclose(d[0],-d[1])
    assert np.linalg.matrix_rank(d) == 1
    assert (predicted(z,raw,d)[:128,0,0]>0).sum() == 64
    raw[128:] += rng.normal(size=raw[128:].shape)
    z[128:] *= 20
    np.testing.assert_array_equal(d,correction(z,raw))


def test_check_swap_reverses_the_correct_move():
    from chess_trainer.inkling_check_swap import SWAP, SWAP_SHA, COUNT, validate
    rows=json.loads(SWAP.read_text())
    assert meter.digest(SWAP)==SWAP_SHA
    assert len({r['history'] for r in rows}) == COUNT
    assert len({key(b) for r in rows for b in validate(r)}) == 2*COUNT
    with pytest.raises(ValueError):
        validate(dict(rows[0], moves=rows[0]['moves'][::-1]))
