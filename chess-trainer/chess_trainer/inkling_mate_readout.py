"""Measure the trained output adapter's 16-dimensional bottleneck.

For a *fixed input*, changing B in the untied last projection does not
change h. The log odds of two vocabulary ids are their logit difference:
softmax normalization cancels, even if the added probes have large logits.
After undoing the final logit softcap, changing one row by d therefore
measures d @ (alpha/r A h). We use 16 coordinate directions, a held-out
linear combination for validation and two saturated calibration anchors.
This measures the adapter input after A, not hidden states within the loop.
"""
import json
import os
import shutil
import sys

import chess
import numpy as np
import tinker

from .inkling_edit import EXPORT, PARENT, SHA, WEIGHTS, sampler, upload, verify
from .inkling_eval import DIR, ROOT, MODEL, TOKEN_SHA, core, digest, model_input, reserve, tokenizer, write
from .inkling_mate_pairs import PACK, boards
from .run_status import RunStatus

PACK_SHA = '523fba600afd5a5502b46b468235949aa497487bf23e769609ca4cc62d0a23cf'
METER_SHA = '1f28863e35d92851370f81f3aff2ac911085c56a5d2c23d89f3f1b87cefb3821'
B_NAME = 'language_model.lm_head.lora_B.weight'
GAIN = 0.125
MARKERS = [2, 10]  # '#' and '+' in this exact tokenizer
REFERENCE = 10018
IDS = list(range(10001, REFERENCE)) + [REFERENCE] + MARKERS
CHECK = np.array([1, -1, 1, 1, -1, 1, -1, -1, 1, 1, -1, -1, -1, 1, 1, -1]) / 4
PROBES = GAIN * np.vstack((np.eye(16), CHECK))
# An isolated copy only. Opposite large perturbations should saturate
# the 30*tanh(logit/30) output in both directions on every forward pass.
# Check that directly, not via a fitted estimate of the log partition.
ANCHOR = np.zeros(16)
ANCHOR[11] = 256
DELTA = np.vstack((PROBES, ANCHOR, -ANCHOR))
METER_IDS = list(range(10001, 10020)) + [2]
ARMS = ('parent', 'meter', 'base')


def instrument():
    verify()
    parity = json.loads((ROOT/'inkedit_parity.json').read_text())
    if not parity['passed'] or parity['parent'] != PARENT['path'] or parity['sha'] != SHA:
        raise ValueError('round trip not verified')
    folder = DIR/'mate_calibrated'
    folder.mkdir(exist_ok=True)
    out = folder/WEIGHTS
    shutil.copyfile(EXPORT/WEIGHTS, out)
    with out.open('r+b') as f:
        h = json.loads(f.read(int.from_bytes(f.read(8), 'little')))
        item = h[B_NAME]
        if item['dtype'] != 'F32' or item['shape'] != [201024, 16]:
            raise ValueError('unexpected output projection')
        offset = f.tell() + item['data_offsets'][0] + IDS[0]*16*4
        f.seek(offset)
        old = np.frombuffer(f.read(DELTA.size*4), dtype='<f4').reshape(DELTA.shape)
        f.seek(offset)
        f.write((old + DELTA).astype('<f4').tobytes())
    return folder


def prompt(tok, b, u, style):
    m = chess.Move.from_uci(u)
    if style == 'uci':
        p = tok.encode(core.render_prompt(b, perception=False)).ids
        c = tok.encode(core.render_completion(m)).ids
        if len(c) != 5 or c[-1] != 198:
            raise ValueError('token boundary')
        return p + c
    if style != 'pgn':
        raise ValueError('unknown style')
    # Render only the move stem: no result, termination, check/mate
    # punctuation, or subsequent moves. Both candidates have the same
    # stem on both boards. The last dummy token is *predicted*, not seen.
    san = b.root().variation_san([*b.move_stack, m]).rstrip('+#')
    return tok.encode(san).ids + [198]


def targets(length, ids):
    # The SDK's dense -1 example is rejected by the service. Send only
    # the row predicting the final prompt token as sparse CSR instead.
    n = len(ids)
    return tinker.types.TensorData(data=ids, dtype='int64', shape=[length-1, n],
                                  sparse_crow_indices=[0]*(length-1) + [n],
                                  sparse_col_indices=list(range(n)))


def submit(client, tokens, ids):
    return client.sample(prompt=model_input(tokens), num_samples=1,
                         sampling_params=tinker.types.SamplingParams(max_tokens=1, seed=372),
                         include_prompt_logprobs=True, target_prompt_logprobs=targets(len(tokens), ids))


def collect(future, length, ids):
    result = future.result(timeout=90)
    tail = np.asarray(result.prompt_logprobs[-5:], dtype=float)
    z = result.target_prompt_logprobs
    td = targets(length, ids)
    if (z is None or z.shape != td.shape or z.sparse_crow_indices != td.sparse_crow_indices
            or z.sparse_col_indices != td.sparse_col_indices or len(z.data) != len(ids)
            or tail.shape != (5,) or not np.isfinite(np.r_[tail, z.data]).all()):
        raise ValueError('invalid score or sparse index')
    return [*tail.tolist(), *z.data]


def wave(client, tok, rows, arm):
    # Per game: UCI then PGN; within each, mate board then alternate;
    # within each position, the target then an ordinary checking foil.
    jobs = [prompt(tok, b, r[k], style) for r in rows for style in ('uci','pgn')
            for b in boards(r) for k in ('target','foil')]
    reserve('inkmate-'+arm, sum(len(p) + 5 for p in jobs), .15)
    ids = {'parent': IDS, 'meter': METER_IDS, 'base': MARKERS}[arm]
    futures = [submit(client, p, ids) for p in jobs]
    out = [collect(f, len(p), ids) for f,p in zip(futures, jobs, strict=True)]
    return [out[i:i+8] for i in range(0, len(out), 8)]


def decode(parent, meter):
    # Measure both log partitions. The two anchors are not part of the
    # original model. The unchanged # row connects its partition to ours.
    parent = np.asarray(parent, float)
    meter = np.asarray(meter, float)
    high = np.maximum(meter[..., -3], meter[..., -2])
    low = np.minimum(meter[..., -3], meter[..., -2])
    saturation_error = 60 - (high - low)
    if (not np.isfinite(saturation_error).all() or
            np.max(np.abs(saturation_error)) > .001):
        raise ValueError('anchors not saturated')
    log_z = 30 - high
    log_z_parent = log_z + meter[..., -1] - parent[..., -2]
    before = parent[..., 5:22] + log_z_parent[..., None]
    after = meter[..., 5:22] + log_z[..., None]
    if np.max(np.abs([before, after])) >= 29.99:
        raise ValueError('probe row saturated')
    diff = 30 * (np.arctanh(after/30) - np.arctanh(before/30))
    z = diff[..., :16]/GAIN
    predicted = GAIN * (z @ CHECK)
    errors = diff[..., 16] - predicted
    # The predicted tail token is also unedited, allowing an independent
    # check of the reconstructed log partition.
    untouched = meter[..., 4] + log_z - parent[..., 4] - log_z_parent
    if (not np.isfinite([errors, untouched]).all() or np.max(np.abs(untouched)) > .05
            or np.std(predicted) < .02 or np.sqrt(np.mean(errors**2)) > .1 * np.std(predicted)):
        raise ValueError('meter validation failed')
    return z, errors, untouched


def run(arm, limit):
    if arm not in ARMS or digest(PACK) != PACK_SHA or tinker.__version__ != '0.43.0':
        raise ValueError('instrument mismatch')
    tok = tokenizer()
    if [tok.encode(s).ids for s in ('#','+')] != [[2],[10]]:
        raise ValueError('tokenizer changed')
    rows = json.loads(PACK.read_text())
    if not 1 <= limit <= len(rows) or (limit > 1 and not os.getenv('LANE_ARM_FILE')):
        raise ValueError('explicit arm required')
    folder = instrument() if arm == 'meter' else None
    sha = digest(folder/WEIGHTS) if folder else (SHA if arm == 'parent' else None)
    if arm == 'meter' and sha != METER_SHA:
        raise ValueError('instrumented weights changed')
    dest = ROOT/f'inkmate_{arm}.json'
    identity = dict(model=MODEL, adapter=sha, arm=arm, parent=PARENT['path'] if sha else None,
                    pack=PACK_SHA, tokenizer=TOKEN_SHA, ids={'parent': IDS, 'meter': METER_IDS, 'base': MARKERS}[arm], sdk=tinker.__version__,
                    protocol='uci-pgn-v1')
    doc = json.loads(dest.read_text()) if dest.exists() else dict(identity=identity, scores=[])
    if doc['identity'] != identity:
        raise ValueError('stale evidence')
    scores = doc['scores']
    if len(scores) >= limit:
        return scores
    svc = tinker.ServiceClient()
    if folder:
        client = sampler(svc, upload(tinker.RestClient(), folder, 'mate_calibrated'))
    else:
        config = dict(model_path=PARENT['path']) if sha else dict(base_model=MODEL)
        client = svc.create_sampling_client(**config).result(timeout=90)
    if client.get_base_model() != MODEL:
        raise ValueError('model mismatch')
    while len(scores) < limit:
        i = len(scores)
        scores.extend(wave(client, tok, rows[i:min(i+12 if i else 1, limit)], arm))
        if arm == 'meter':
            ref = json.loads((ROOT/'inkmate_parent.json').read_text())['scores']
            try:
                decode(ref[:len(scores)], scores)
            except ValueError:
                write(DIR/'calibration_failed.json', scores)
                raise
        write(dest, doc)
        if limit > 1:
            status.update(step=ARMS.index(arm)*limit + len(scores), phase=arm)
    return scores


if __name__ == '__main__':
    if sys.argv[1:] == ['canary']:
        ref, meter = [run(arm, 1) for arm in ARMS[:2]]
        z, error, stable = decode(ref, meter)
        print('signal range', z.min(), z.max(), 'checksum rms', np.sqrt(np.mean(error**2)),
              'untouched max', np.abs(stable).max())
    elif sys.argv[1:] == ['evaluate'] and os.getenv('LANE_ARM_FILE'):
        status = RunStatus('inkmate', kind='bench', total_steps=3*256, phase='setup')
        try:
            for arm in ARMS:
                run(arm, 256)
            status.finish(note='Three paired readouts archived', step=768)
        except Exception as exc:
            status.fail(type(exc).__name__)
            raise
    else:
        raise SystemExit('specify canary or armed evaluate')
