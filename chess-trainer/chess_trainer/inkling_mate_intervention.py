"""A controlled rank-one edit to the two PGN punctuation rows only.

Increase the raw `#` vs `+` margin on a typical actual mating move. This is
intended to test for suppressed output vs missing specificity, not to improve
playing strength. A useful repair would have to spare nonmating checks.
"""
import json
import os
import shutil
import sys

import numpy as np
import tinker
from safetensors import safe_open

from .inkling_edit import EXPORT, WEIGHTS, sampler, upload, verify
from .inkling_eval import DIR, ROOT, MODEL, reserve, tokenizer, write, digest
from .inkling_mate_pairs import PACK, boards
from .inkling_mate_readout import (B_NAME, PACK_SHA, MARKERS, prompt, submit,
                                   collect, decode, PARENT, SHA)
from .inkling_mate_audit import load, contrast
from .run_status import RunStatus

STUDY = ROOT/'inkmate_shift.json'
PINS = {'parent':'ce9af41e6ca87e8d71fc53619230122883ced1d8b83db30ed33bd3e8b50ec8aa',
        'meter':'a75a1cd10cd9d1d609759e5ca6e7f91134789f2d3dd0ed7b25c4abc9f6e10b1d',
        'base':'df9549b2ac51ba9ebd875b8eb95cfb9f838066d29eebed39e3cba5d8c9832f38'}


def prepare():
    if any(digest(ROOT/f'inkmate_{k}.json') != v for k,v in PINS.items()):
        raise ValueError('paired evidence changed')
    parent, meter, _ = load()
    p, m = parent[:,1], meter[:,1]
    z, _, _ = decode(parent, meter)
    z = z[:,1]
    log_z = 30 - np.maximum(m[..., -3], m[..., -2]) + m[..., -1] - p[..., -2]
    logits = p[..., -2:] + log_z[..., None]
    if not np.isfinite(logits).all() or np.max(np.abs(logits)) >= 30:
        raise ValueError('cannot invert saturated marker')
    raw = 30 * np.arctanh(logits/30)
    return z, raw


def correction(z, raw):
    # Only the first half contributes to parameter choice. Equal and
    # opposite updates have minimum joint norm for a given difference.
    examples = z[:128,0,0]
    d = examples.mean(axis=0)
    d = d / np.linalg.norm(d)
    if np.any(examples@d <= 0):
        raise ValueError('opposing fit directions')
    gap = raw[:128,0,0,1] - raw[:128,0,0,0]
    d *= np.median(gap/(examples@d))
    return np.stack([d, -d])/2


def build(delta):
    verify()
    folder = DIR/'mate_shift'
    folder.mkdir(exist_ok=True)
    dest = folder/WEIGHTS
    shutil.copyfile(EXPORT/WEIGHTS, dest)
    with dest.open('r+b') as f:
        header = json.loads(f.read(int.from_bytes(f.read(8),'little')))
        offset = f.tell() + header[B_NAME]['data_offsets'][0]
        for token, vector in zip(MARKERS, delta, strict=True):
            f.seek(offset + token*64)
            old = np.frombuffer(f.read(64), dtype='<f4')
            f.seek(offset + token*64)
            f.write((old + vector).astype('<f4').tobytes())
    with safe_open(EXPORT/WEIGHTS, framework='np') as a, safe_open(dest, framework='np') as b:
        diff = b.get_tensor(B_NAME) - a.get_tensor(B_NAME)
        np.testing.assert_allclose(diff[MARKERS], delta, atol=2e-8)
        if np.count_nonzero(diff) != 32:
            raise ValueError('unexpected edit')
        print('edited vs original two-row norm', np.linalg.norm(diff)/np.linalg.norm(a.get_tensor(B_NAME)[MARKERS]))
    return folder


def predicted(z, raw, delta):
    logits = 30*np.tanh((raw + z @ delta.T)/30)
    return logits[...,0] - logits[...,1]


def meta(delta):
    return dict(model=MODEL, parent=PARENT['path'], original=SHA, pack=PACK_SHA,
                inputs=PINS, test_start=128, delta=delta.tolist(), sdk='0.43.0')


def run(rs=None):
    z, raw = prepare()
    delta = correction(z,raw)
    folder = build(delta)
    sha = digest(folder/WEIGHTS)
    data = json.loads(STUDY.read_text()) if STUDY.exists() else dict(identity=meta(delta), sha=sha, results=[])
    if data['identity'] != meta(delta) or data['sha'] != sha or data['identity']['sdk'] != tinker.__version__:
        raise ValueError('different intervention')
    scores = data['results']
    rows = json.loads(PACK.read_text())[128:]
    limit = 1 if rs is None else len(rows)
    if len(scores) >= limit:
        return
    svc = tinker.ServiceClient()
    client = sampler(svc, upload(tinker.RestClient(), folder, 'mate_shift'))
    if client.get_base_model() != MODEL:
        raise ValueError('wrong model')
    tok = tokenizer()
    while len(scores) < limit:
        i = len(scores)
        batch = rows[i:min(limit, i+24 if i else 1)]
        tokens = [prompt(tok, b, row[k], 'pgn') for row in batch
                  for b in boards(row) for k in ('target','foil')]
        reserve('inkmate-intervention',sum(len(p)+5 for p in tokens),.15)
        futures = [submit(client,p,MARKERS) for p in tokens]
        out = [collect(f,len(p),MARKERS)[-2:] for f,p in zip(futures,tokens,strict=True)]
        scores.extend(np.asarray(out).reshape(-1,2,2,2).tolist())
        observed = np.asarray(scores)
        margin = observed[...,0] - observed[...,1]
        pred = predicted(z[128:128+len(scores)],raw[128:128+len(scores)],delta)
        rms = np.sqrt(np.mean((pred-margin)**2))
        print(len(scores), 'margin prediction RMS', rms, flush=True)
        if not np.isfinite(rms) or rms > .2:
            raise ValueError('predictions failed')
        write(STUDY,data)
        if rs:
            rs.update(step=len(scores), phase='PGN marker odds')


def audit():
    z, raw = prepare()
    delta = correction(z,raw)
    data = json.loads(STUDY.read_text())
    if data['identity'] != meta(delta):
        raise ValueError('wrong study')
    scored = np.asarray(data['results'])
    if scored.shape != (128,2,2,2) or not np.isfinite(scored).all():
        raise ValueError('missing marker scores')
    z, raw = z[128:], raw[128:]
    before = predicted(z,raw,np.zeros_like(delta))
    pred = predicted(z,raw,delta)
    margin = scored[...,0] - scored[...,1]
    rms = np.sqrt(np.mean((pred-margin)**2))
    if rms > .2:
        raise ValueError('meter prediction drift')
    for name, x in [('before',before),('simulated',pred),('after',margin)]:
        print(name, 'preferred # counts', (x>0).sum(axis=0), 'interaction', (contrast(x)>0).sum())
    print('RMS',rms, 'agreement', ((pred>0)==(margin>0)).sum(), 'of',margin.size)
    rng = np.random.default_rng(51)
    random = rng.normal(size=(16,2000))
    random *= np.linalg.norm(delta[0])/np.linalg.norm(random,axis=0)
    bias = z @ random
    # Include random directions with exactly the same rank and norm. These
    # are *simulated* controls, not an additional 2000 uploaded networks.
    null = 30*(np.tanh((raw[...,0,None]+bias)/30)-np.tanh((raw[...,1,None]-bias)/30))
    print('random interaction 95% range',np.percentile((contrast(null)>0).sum(0),[2.5,97.5]))
    print('false calls', (margin[:,0,1]>0).sum()+(margin[:,1]>0).sum(), 'of 384')


if __name__ == '__main__':
    if sys.argv[1:] == ['canary']:
        run()
    elif sys.argv[1:] == ['evaluate'] and os.getenv('LANE_ARM_FILE'):
        rs = RunStatus('inkmateshift',kind='bench',total_steps=128,phase='loading')
        try:
            run(rs)
            audit()
            rs.finish(step=128,note='two-row intervention tested')
        except Exception as exc:
            rs.fail(type(exc).__name__)
            raise
    elif not sys.argv[1:]:
        audit()
    else:
        raise SystemExit('use canary, armed evaluate or no arguments for offline audit')
