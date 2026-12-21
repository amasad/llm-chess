"""Offline paired analysis. Each sample group is one game, never four moves."""
import json
import numpy as np

from .inkling_eval import BOOK, ROOT, digest, MODEL, TOKEN_SHA
from .inkling_mate_pairs import PACK, N, boards, key
from .inkling_mate_readout import (IDS, METER_IDS, METER_SHA, MARKERS, ARMS, PACK_SHA, SHA, PARENT,
                                    GAIN, CHECK, decode)


def contrast(x):
    """(target minus foil on mating board) minus same on alternative."""
    return x[:, 0, 0] - x[:, 0, 1] - x[:, 1, 0] + x[:, 1, 1]


def direction(train):
    gram = train.T @ train
    ridge = np.eye(train.shape[1]) * (.1 * np.diag(gram).mean())
    return np.linalg.solve(gram + ridge, train.T)


def probe(x):
    d = contrast(x)
    fit = direction(d[:128])
    w = fit @ np.ones(128)
    s = x[128:] @ w
    null = np.random.default_rng(926).choice([-1, 1], size=(128, 10000))
    counts = (d[128:] @ (fit @ null) > 0).sum(axis=0)
    observed = (contrast(s) > 0).sum()
    print('null range', np.percentile(counts,[2.5,50,97.5]), 'tail',
          round((1 + (counts >= observed).sum())/10001, 5))
    return s


def positive(v):
    k, n = int((v > 0).sum()), len(v)
    p = k/n
    a = 1.96**2/n
    center = (p + .5*a)/(1+a)
    half = np.sqrt(a*(p*(1-p)+.25*a))/(1+a)
    return f'{k}/{n} ({p:.1%}, 95% {center-half:.1%} to {center+half:.1%}, ties={sum(v==0)})'


def summary(label, values):
    m = values[:, :, 0] - values[:, :, 1]
    diff = values[:, 0] - values[:, 1]
    c = contrast(values)
    print(label, 'interaction', positive(c), 'median', round(float(np.median(c)),4),
          'target > foil actual/alt', *(m>0).sum(axis=0),
          'actual > alt target/foil', *(diff>0).sum(axis=0))


def load():
    if digest(PACK) != PACK_SHA:
        raise ValueError('pack changed')
    rows = json.loads(PACK.read_text())
    if len(rows) != N or len({key(b) for r in rows for b in boards(r)}) != 2*N:
        raise ValueError('duplicate board')
    for arm in ARMS:
        d = json.loads((ROOT/f'inkmate_{arm}.json').read_text())
        meta = d['identity']
        ids = {'base':MARKERS, 'parent':IDS, 'meter':METER_IDS}[arm]
        if (meta['model'] != MODEL or meta['arm'] != arm or meta['tokenizer'] != TOKEN_SHA or
                meta['ids'] != ids or meta['pack'] != PACK_SHA or meta['protocol'] != 'uci-pgn-v1' or
                meta['parent'] != (None if arm == 'base' else PARENT['path']) or
                meta['adapter'] != {'parent':SHA, 'meter':METER_SHA, 'base':None}[arm]):
            raise ValueError('wrong evidence')
        data = np.asarray(d['scores'], dtype=float)
        if data.shape != (N, 8, 5+len(ids)) or not np.isfinite(data).all():
            raise ValueError('incomplete evidence')
        yield data.reshape(N,2,2,2,-1)


def main():
    parent, meter, base = load()
    z, error, stable = decode(parent, meter)
    print('checksum RMS, expected SD, stability max', np.sqrt(np.mean(error**2)),
          np.std(GAIN*(z@CHECK)), np.max(np.abs(stable)))
    rows = json.loads(PACK.read_text())
    side = np.array([1 if boards(r)[0].turn else -1 for r in rows])
    print('test games, White to move:',(side[128:]==1).sum())
    for name, data in [('base',base), ('100k',parent)]:
        markers = data[:,1,0,0,-2:]
        print(name, 'PGN mate called over check', (markers[:,0]>markers[:,1]).sum(),
              'median check-to-mate ratio',np.median(np.exp(markers[:,1]-markers[:,0])))
        summary(name+' move', data[:,0,:,:,:5].sum(axis=-1))
        for j, style in enumerate(('UCI','PGN')):
            summary(name+' '+style+' #/+', data[:,j,:,:,-2] - data[:,j,:,:,-1])
    for j, style in enumerate(('UCI', 'PGN')):
        summary(style+' probe', probe(z[:,j]))
        # Exploratory positive control. Whose turn it is can be read from
        # the prompt itself. This is not evidence for chess reasoning.
        x = z[:,j,0].mean(axis=1)
        fit = direction(x[:128])
        scores = x[128:] @ (fit @ side[:128])
        print(style, 'side-to-move control',positive(scores * side[128:]))
    print('cumulative token reservations', sum(x[2] for x in json.loads(BOOK.read_text()))/1e6)


if __name__ == '__main__':
    main()
