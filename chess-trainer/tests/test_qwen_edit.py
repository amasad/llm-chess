"""Adversarial small cases for the offline weight-edit experiments."""
import chess
import numpy as np
import pytest

from chess_trainer import qwen_edit_screen as s, qwen_edit_audit as audit
from chess_trainer import qwen_edit_readout as q
from chess_trainer.qwen_edit_choices import summarize


def test_pinned_defender_does_not_rescue_the_piece():
    # After Bd5? cxd5 the e4 pawn appears to defend d5 but is pinned.
    b = chess.Board("4r2k/8/2p5/8/4P3/1B6/8/4K3 w - - 0 1")
    start = b.fen()
    assert s.capture(b, b.parse_uci("b3d5")) == (3, "c6d5")
    assert b.fen() == start and not b.move_stack
    b.remove_piece_at(chess.E8)
    assert s.capture(b, b.parse_uci("b3d5")) is None


def test_count_capture_gain_and_preserve_game_history():
    b = chess.Board()
    for u in "e2e4 e7e5 d1h5 b8c6".split():
        b.push_uci(u)
    history = b.move_stack.copy()
    assert s.capture(b, b.parse_uci("h5e5")) == (8, "c6e5")
    assert b.move_stack == history
    assert s.capture(b, b.parse_uci("h5f7")) == (8, "e8f7")
    assert b.move_stack == history


def test_screen_requires_both_absolute_count_and_precision():
    def example(loss):
        return dict(before=dict(cp=120), after=dict(cp=120-loss), taken=dict(cp=120-loss),
                    reply="b7b6", witness="b7b6", outcome="win")
    bad, good = example(300), example(50)
    assert not audit.summarize([bad]*19)["advance"]
    assert not audit.summarize([bad]*20+[good]*21)["advance"]
    assert audit.summarize([bad]*20+[good]*20)["advance"]


def test_one_competing_row_equals_full_vocabulary_replay():
    rng = np.random.default_rng(1)
    x = q.bf16(rng.normal(size=(10, 16)))
    w = q.bf16(rng.normal(size=(64, 16)))
    old = w[51].copy()
    logits = q.bf16(x @ w.T).astype("f8")
    z = np.logaddexp.reduce(logits, axis=1)
    logs = np.column_stack([logits[:, 1]-z, z, logits[:, 51]])
    bundled = x, old, logs, np.array([5, 5]), np.array([1, 1])
    new = q.bf16(rng.normal(size=16))
    out = np.vstack(q.scores(bundled, np.stack([old, new])))
    w[51] = new
    updated = q.bf16(x @ w.T).astype("f8")
    exact = updated[:, 1]-np.logaddexp.reduce(updated, axis=1)
    np.testing.assert_allclose(out[:, 0], out[:, 1], atol=1e-9)
    np.testing.assert_allclose(out[:, 2], exact.reshape(2, 5).sum(1), atol=1e-9)
    with pytest.raises(ValueError, match="saturated"):
        q.partition_change(z, z, z)


def test_holdout_targets_cannot_change_the_row():
    rng = np.random.default_rng(77)
    # A small-width fixture with the same sample boundary.
    x = rng.normal(size=(2050, 2, 8)) + 5
    cp = rng.normal(size=(2050, 2))*300
    z = rng.normal(size=(2050, 2))
    _, first = q.solve(x, z, cp)
    cp[2048:] = 700
    x[2048:] = -2000
    z[2048:] = 900
    _, second = q.solve(x, z, cp)
    np.testing.assert_array_equal(first, second)


def test_spoiled_offer_is_not_a_rescue():
    row = dict(played="a", before=dict(cp=150, pv="a"), after=dict(cp=105))
    record = dict(choices=dict(original="a", edit="b", rule="a", random="a", shuffled="a"),
                  flagged=["a"], loss={"a": 45, "b": 300})
    result = summarize([row], [record])["edit"]
    assert result["net"] == -1 and result["spoiled_offer"] == 1


def test_absolute_fit_leaves_held_labels_and_prefixes_out():
    from chess_trainer.qwen_edit_local import solve
    rng = np.random.default_rng(3)
    x = rng.normal(size=(2050, 2, 5, 8))
    cp = rng.normal(size=(2050, 2))*300
    stop = rng.normal(size=8)
    first = solve(x, cp, stop)
    x[2048:] += 90
    cp[2048:] *= -1
    np.testing.assert_array_equal(first, solve(x, cp, stop))
    assert not np.array_equal(first[0], first[1])


def test_short_rook_edit_ignores_long_mate_distances():
    from chess_trainer.qwen_edit_rook import solve
    rng = np.random.default_rng(5)
    h = rng.normal(size=(300, 64))
    old = q.bf16(rng.normal(scale=.05, size=(2, 64)))
    labels = rng.choice([-1, 0, 2, 8, 16, 18, 24, 32], size=300)
    before = solve(h, old, labels)
    h[labels > 16] *= 1e6
    labels[labels > 16] = 26
    np.testing.assert_array_equal(before, solve(h, old, labels))
    np.testing.assert_array_equal(before[-1, 0], -before[-1, 1])


def test_paired_counts_do_not_double_count_close_changes():
    from chess_trainer.qwen_edit_confirm import compare, ARMS
    def case(a, b):
        return {"choices": {arm: "b" if arm == "edit" else "a" for arm in ARMS},
                "loss": {"a": a, "b": b}}
    data = [case(302, 298), case(40, 350), case(420, 380), case(10, 10)]
    result = compare([{}]*len(data), data)["edit"]
    assert result["better"] == 2 and result["worse"] == 1
    assert result["rescued"] == result["created"] == 1
    assert result["net"] == 0 and result["p"] == 1


def test_direct_successor_holdout_is_not_a_five_ply_holdout():
    from types import SimpleNamespace
    from chess_trainer.qwen_edit_coverage import fit_mask
    g = SimpleNamespace(white=np.array([[1, 2], [3, 3], [3, 3], [4, 4], [4, 4]]),
                        black=np.array([[1, 2], [3, 5], [3, 5], [4, 4], [4, 4]]))
    d = np.array([0, 24, 26, -1, 22])
    mask, counts = fit_mask(g, np.array([0]), d)
    assert mask.tolist() == [False, False, False, False, True]
    assert counts["direct_overlap"] == 0 and counts["fitted_leaves"] == 1
