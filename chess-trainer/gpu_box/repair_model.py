"""Attention tracing in the pinned Qwen3-8B forward, on a disposable GPU.

Keep the verified forward unchanged. Two small taps at the SDPA result
and residual boundary are the ONLY differences. Fail if the pinned source
or tap sites change. No intervention ever consults the labels except the
explicit diagnostic swaps, which do not participate in a playing arm.
"""
import inspect
import json
from pathlib import Path

import torch
import numpy as np

import qwen_edit_model as model
from qwen_edit_trace import tree

DEPTHS = (3, 7, 11, 15, 19, 23, 27, 31, 35)
DEVICE = "cuda"


def instrument():
    if model.sha(model.__file__) != "286eef6c3453aeaeaf2ee0fb2d1256a0c64d00cb96bce7babdb891b77519d135":
        raise ValueError("re-verify the model forward")
    src = inspect.getsource(model.forward)
    for prior, updated in (
        ("mask=None):", "mask=None, tap=None):"),
        ("        x = x + F.linear(out", "        tap.head(layer, out)\n        x = x + F.linear(out"),
        ('    return rms(x, "model.norm")',
         '        tap.stream(layer, x)\n    return rms(x, "model.norm")'),
    ):
        if src.count(prior) != 1:
            raise ValueError("ambiguous tap")
        src = src.replace(prior, updated)
    scope = {}
    exec(compile(src, "instrumented_forward", "exec"), scope)
    return scope["forward"]


forward = instrument()


def projection(w, layer):
    return w[f"model.layers.{layer}.self_attn.o_proj"]


def edit(w, loc, gain):
    """Change 128 columns of one 4096×4096 projection globally, then restore.

    Weight multiplication is rounded to BF16 before *any* tokens are read.
    Scaling the activation instead could round differently on every input.
    """
    from contextlib import contextmanager

    @contextmanager
    def change():
        if loc is None:
            yield
            return
        layer, head = loc
        view = projection(w, layer)[:, head*128:(head+1)*128]
        assert tuple(view.shape) == (4096, 128)
        prior = view.clone()
        try:
            view.copy_(prior.float()*gain)
            yield
        finally:
            view.copy_(prior)
    return change()


def fork(p, tails):
    """Share the actual rank-prediction token, not two approximate copies.

    Different offsets in a masked BF16 attention tile can round differently
    even with identical histories. Only the two *rank* tokens branch.
    """
    a, b = tails
    assert len(a) == len(b) == 5 and a[:3] == b[:3] and a[3] != b[3]
    prompt = p + a[:3]
    ids, pos, mask, _ = tree(prompt, [a[3:], b[3:]])
    shared = list(range(len(p)-1, len(prompt)))
    return ids, pos, mask, shared+[len(prompt)]+shared+[len(prompt)+1]


def batch(rows, crossed=False):
    trees = [(fork if crossed else tree)(p, tails) for p, tails in rows]
    size = (max(len(t[0]) for t in trees)+15)//16*16
    ids = np.zeros((len(rows), size), dtype=np.int64)
    pos = np.zeros_like(ids)
    allowed = np.zeros((len(rows), 1, size, size), dtype=bool)
    idx = []
    for i, (tokens, positions, mask, predict) in enumerate(trees):
        n = len(tokens)
        ids[i, :n], pos[i, :n] = tokens, positions
        allowed[i, 0, :n, :n] = mask
        allowed[i, 0, n:, 0] = True
        idx.extend([j+size*i for j in predict])
    return [torch.from_numpy(z).cuda() for z in (ids, pos, allowed)], torch.tensor(idx, device=DEVICE)


def logp(w, y, target):
    pieces = []
    for i in range(0, len(y), 512):
        logits = (y[i:i+512] @ w["lm_head"].T).float()
        val = logits.gather(1, target[i:i+512, None]).flatten()
        pieces.append(val - logits.logsumexp(1))
    return torch.cat(pieces)


def labels(rows):
    return torch.tensor([t for _, cs in rows for c in cs for t in c], device=DEVICE)


class Tap:
    def __init__(self, w, idx, tokens, trace=False, swap=None):
        self.w, self.trace, self.swap = w, trace, swap
        self.depth, self.h, self.contrast = [], [], []
        self.index = idx.view(-1, 2, 5)
        self.size = len(self.index)
        self.rows = torch.arange(self.size, device=DEVICE)
        if trace:
            ranks = tokens.view(-1, 2, 5)[:, :, 3]
            # Offered safe option is Y on A, X on B.
            self.sign = (1 - 2*(self.rows % 2))[:, None]
            diff = w["lm_head"][ranks].float().diff(dim=1).squeeze(1)
            self.read = diff*self.sign*w["model.norm"].float()

    def head(self, layer, out):
        if self.swap and layer == self.swap[0]:
            h = self.swap[1]
            t = self.index[:, 0, 3] % out.size(2)
            z = out[self.rows, h, t].clone()
            out[self.rows, h, t] = z[self.rows ^ 1]
        if self.trace:
            t = self.index[:, 0, 3] % out.size(2)
            values = out[self.rows, :, t].float()
            direction = self.read @ projection(self.w, layer).float()
            self.h.append((values * direction.view_as(values)).sum(-1))

    def stream(self, layer, x):
        if not self.trace:
            return
        v = x.flatten(0, 1)[self.index[:, 0, 3]].float()
        self.rms = (v.square().mean(-1, keepdim=True) + 1e-6).sqrt()
        self.depth.append(((v / self.rms) * self.read).sum(-1))
        if layer in DEPTHS:
            # At the next token (newline) Qwen has seen the complete move.
            z = x.flatten(0, 1)[self.index[:, :, 4]].float()
            z = torch.nn.functional.rms_norm(z, (z.size(-1),), eps=1e-6)
            c = z.diff(dim=1).squeeze(1)*self.sign
            self.contrast.append(c.view(-1, 2, c.size(-1)).mean(1))

    def record(self):
        return dict(
            direct=torch.stack(self.h, 1)/self.rms[:, :, None],
            lens=torch.stack(self.depth, 1),
            contrast=torch.stack(self.contrast, 1).half(),
        )


def paired(w, rows, trace=False, swap=None, check=False):
    if len(rows) % 2:
        raise ValueError("incomplete pair")
    data = {}
    for offset in range(0, len(rows), 24):
        part = rows[offset:offset+24]
        tensors, idx = batch(part, crossed=True)
        target = labels(part)
        tap = Tap(w, idx, target, trace, swap)
        y = forward(w, *tensors, tap=tap).flatten(0, 1)[idx]
        if check and not offset:
            reference = model.forward(w, *tensors).flatten(0, 1)[idx]
            if not torch.equal(y, reference):
                raise ValueError("instrumentation changed output")
        lp = logp(w, y, target).view(len(part), 2, 5)
        if not torch.allclose(lp[:, 0, :3], lp[:, 1, :3], atol=1e-5, rtol=0):
            raise ValueError("prefix divergence")
        for k, v in dict(lp=lp, **(tap.record() if trace else {})).items():
            data.setdefault(k, []).append(v.cpu().numpy())
    return {k: np.concatenate(v) for k, v in data.items()}


def ordinary(w, rows):
    score = []
    for start in range(0, len(rows), 12):
        part = rows[start:start+12]
        tensors, idx = batch(part)
        y = model.forward(w, *tensors).flatten(0, 1)[idx]
        score.append(logp(w, y, labels(part)).cpu().numpy())
    return np.concatenate(score)


def inputs(key):
    path = Path(key+".json")
    spec = json.loads(Path("repair_inputs.json").read_text())
    if model.sha(path) != spec["inputs"][key]:
        raise ValueError(key+" inputs changed")
    return json.loads(path.read_text())
