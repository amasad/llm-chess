"""Reproduce the blocker verdict from committed evidence, with no API calls.

``--verify-traces`` additionally checks local copies of the activation
archives and regenerates all seven weight pairs from discovery games.
This is deliberately separate from replaying the transformer on a GPU.
"""
import argparse
import json
import chess
import numpy as np
from . import inkling_block_data as data
from . import inkling_block_fit as fit
from .inkling_block_stats import compare, summarize, shortcut
from .inkling_pass_controls import audit as previous_controls


FROZEN_SHA = '060c29659a0a469102a2ff55a890f84bd1c0f12b4c8577e9eb24c9a3f23640de'
EVIDENCE_SHA = 'e0248ae7d98786b2548184916a109301f3d0b2146c331a838e2ce768c723c181'
TRANSFER_SHA = '1dae5bac813e326fd716745b9de76aeda04a5124c81b75281c31b3fcccd00a7f'
DEPTHS = ('embedding', 'before_loop', 'mid_pass3', 'end_pass3', 'last', 'all')


def read_pinned(path, expected):
    if data.digest(path) != expected:
        raise ValueError(f'changed evidence: {path.name}')
    return json.loads(path.read_text())


def matched(row_norms):
    _, random, actual = row_norms[:3]
    return actual > 0 and abs(random / actual - 1) < .002


def check_edits(frozen):
    if (frozen['names'] != fit.NAMES or frozen['pack'] != data.GAMES
            or frozen['fit'] != data.digest(data.receipt('fit'))
            or frozen['source'] != data.digest(data.GPU.parent/'chess_trainer'/'inkling_block_fit.py')
            or not all(matched(frozen['changes'][k]) for k in ('rows', 'queries'))):
        raise ValueError('wrong discovery set, method or sham')


def verify_traces(frozen, scores):
    """Expensive path: confirm byte identity, then re-fit without June."""
    if data.digest(data.DELTA) != frozen['delta']:
        raise ValueError('wrong delta')
    trained = fit.design(data.trace('fit'))
    with np.load(data.DELTA, allow_pickle=False) as stored:
        for key, value in trained.items():
            np.testing.assert_array_equal(stored[key], value)
    blind = data.trace('blind')
    np.testing.assert_allclose(blind['scores'][:, 1], scores[:, 0, 0], atol=1e-5, rtol=0)
    weights = []
    for j in (0, 2):
        _, att = fit.mix(blind, trained['queries'][j])
        weights.append(att.mean(0).tolist())
    return weights


def interventions(swaps, scores):
    if swaps.shape != (768, 2, 6) or not np.isfinite(swaps).all() or (swaps > 0).any():
        raise ValueError('bad patch bank')
    # The paired move ends in the same token; swapping just that token's
    # embedding must do nothing. Swapping everything must reverse the boards.
    native = scores[:, [0, 2], 0]
    other = native.reshape(-1, 2, 2, 2)[:, ::-1].reshape(native.shape)
    if (not np.allclose(swaps[:, :, 0], native, atol=1e-5, rtol=0)
            or not np.allclose(swaps[:, :, -1], other, atol=1e-5, rtol=0)):
        raise ValueError('no-op or whole-bank swap failed')
    return {
        label: {name: fit.count(swaps[:, j, k]) for k, name in enumerate(DEPTHS)}
        for j, label in enumerate(('original', 'edit'))
    }


def shortcuts(rows, scores):
    """Stronger post-hoc controls: use two destinations, never the king."""
    squares = [(chess.parse_square(d[2:]), chess.parse_square(m[2:]))
               for row in rows for d in row['defenses'] for m in row['moves']]
    heuristics = {
        'fewer_matches': shortcut(rows).ravel(),
        'not_aligned': np.array([-int(bool(chess.ray(a, b))) for a, b in squares]),
        'farther': np.array([chess.square_distance(a, b) for a, b in squares]),
    }
    original, edit = [fit.paired(scores[:, i, 0]) for i in (0, 2)]
    output = {}
    for name, values in heuristics.items():
        margin = fit.paired(values)
        tied = margin == 0
        output[name] = dict(correct=int((margin > 0).sum()), ties=int(tied.sum()),
                            expected_rate=float(np.mean((margin > 0) + .5*tied)),
                            original_on_ties=int((original[tied] > 0).sum()),
                            edited_on_ties=int((edit[tied] > 0).sum()))
    return output


def transfer(frozen):
    raw = read_pinned(data.ROOT/'inkblock_transfer.json', TRANSFER_SHA)
    _, blocked, groups, evidence = previous_controls()
    n = len(groups)
    values = np.asarray(raw['scores'])
    if (raw['edits'] != frozen['delta'] or any(raw['drift'].values())
            or raw['source'] != data.digest(data.GPU/'inkling_block_transfer.py')
            or values.shape != (4*n, 2) or not np.isfinite(values).all()):
        raise ValueError('transfer not comparable')
    before, after = values.T
    np.testing.assert_array_equal(before, np.asarray(evidence['logp']).reshape(-1, 2)[:, 1])
    draws = np.random.default_rng(551).integers(n, size=(20000, n))
    # Exploratory only. These 18 existing pairs have a different physical
    # blocker on each noncheck; it was the king, not a blocker, that moved.
    subset = {name: fit.count(v.reshape(-1, 4)[blocked].ravel())
              for name, v in [('original', before), ('edit', after)]}
    return dict(original=fit.count(before), edit=fit.count(after),
                change=compare(after, before, draws), n=n,
                blocked_nonchecks=dict(n=int(blocked.sum()), **subset))


def audit(full=False):
    frozen = read_pinned(data.FROZEN, FROZEN_SHA)
    check_edits(frozen)
    raw = read_pinned(data.ROOT/'inkblock_measurements.json', EVIDENCE_SHA)
    if (raw['input'] != json.loads(data.receipt('blind').read_text())['sha']
            or raw['edits'] != frozen['delta']
            or raw['source'] != data.digest(data.GPU/'inkling_block_replay.py')):
        raise ValueError('wrong confirmation archive, intervention or worker')
    rows = data.games('blind')
    scores = np.asarray(raw['scores'])
    report = summarize(scores, rows, frozen['names'])
    report['swaps'] = interventions(np.asarray(raw['swaps']), scores)
    report['shortcuts'] = shortcuts(rows, scores)
    report['king_swap'] = transfer(frozen)
    if full:
        report['mixing'] = verify_traces(frozen, scores)
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--verify-traces', action='store_true')
    result = audit(parser.parse_args().verify_traces)
    print(json.dumps(result, indent=2, allow_nan=False))
