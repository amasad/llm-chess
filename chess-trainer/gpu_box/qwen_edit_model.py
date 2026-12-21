"""Disposable, read-only Qwen3-8B replay. No model library or provider client.

The host downloads only public shards. The workspace supplies the sealed
sampler export and token lists, never a trainer or a registry. See the
Qwen3 reference implementation for the split-half RoPE convention.
"""
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import mmap
import os
from pathlib import Path
import time
from urllib import request


REV = "b968826d9c46dd6066d109eabc6255188de91218"
BASE = [
    (3996250744, "31d6a825ae35f11fb85b195b4c42c146c051e446433125a215336abdf95cbf5f"),
    (3993160032, "5991236cea6fe21f3d43cab0f0e84448734fbbe0789816202989f2ddc9d18282"),
    (3959604768, "c5185c4794be2d8a9784d5753c9922db38df478ce11f9ed0b415b7304d896836"),
    (3187841392, "b5ee7de71fbf17db3d5704e0c8f2bc7d005ca9e1d7ca2aeb19827b0cfcaa917a"),
    (1244659840, "20c2d6366ab85c90786ccdd829cd2b9e7d30ef3b2ebbb998280e7e4014b542ff"),
]
SHARDS = {f"model-{i:05d}-of-00005.safetensors": v for i, v in enumerate(BASE, 1)}
SHA = {k: v[1] for k, v in SHARDS.items()}
SHA.update({
    "config.json": "f7c4eadfbbf522470667b797a3c89be2524832d2d599797248dc304fff447c30",
    "adapter_config.json": "38d4a95151b851bbc1dbbedfdeb20fa8665d285e48689d9b6071d112a845400b",
    "adapter_model.safetensors": "93a41acf3f1055f7b4e1b913525a4be4ab76f41ddacc313ca0fa9e026b84fcf2",
})


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(8 << 20), b""):
            h.update(block)
    return h.hexdigest()


def check(name):
    if sha(name) != SHA[name]:
        raise ValueError("incorrect input: " + name)


def fetch(name, size):
    if Path(name).exists():
        check(name)
        return
    chunk = 32 << 20
    url = f"https://huggingface.co/Qwen/Qwen3-8B/resolve/{REV}/{name}"
    with open(name+".tmp", "wb") as f:
        def get(start):
            end = min(start+chunk, size)-1
            for attempt in range(4):
                try:
                    req = request.Request(url, headers={"Range": f"bytes={start}-{end}"})
                    with request.urlopen(req, timeout=50) as resp:
                        if (resp.status != 206 or
                                resp.headers.get("Content-Range") != f"bytes {start}-{end}/{size}"):
                            raise ValueError("wrong range")
                        block = resp.read(chunk+1)
                        if len(block) != end-start+1 or os.pwrite(f.fileno(), block, start) != len(block):
                            raise ValueError("incomplete range")
                    return
                except Exception as e:
                    if attempt == 3:
                        raise RuntimeError(f"{name} at {start}: {type(e).__name__}") from None
                    time.sleep(2**attempt)
        with ThreadPoolExecutor(10) as pool:
            list(pool.map(get, range(0, size, chunk)))
    if sha(name+".tmp") != SHA[name]:
        raise ValueError("wrong shard")
    os.replace(name+".tmp", name)
    print("verified", name, flush=True)


def tensors(path, dtype, prefix=""):
    import torch
    with open(path, "rb") as f:
        mem = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_COPY)
        start = 8 + int.from_bytes(mem[:8], "little")
        for name, meta in json.loads(mem[8:start]).items():
            if name == "__metadata__":
                continue
            if not name.startswith(prefix) or meta["dtype"] != dtype:
                raise ValueError("unsupported tensor " + name)
            a, b = meta["data_offsets"]
            yield name[len(prefix):], torch.frombuffer(
                memoryview(mem)[start+a:start+b],
                dtype=torch.bfloat16 if dtype == "BF16" else torch.float32
            ).view(meta["shape"])


def load():
    import torch
    for name in SHA:
        check(name)
    torch.backends.cuda.matmul.allow_tf32 = False
    adapter = dict(tensors("adapter_model.safetensors", "F32", "base_model.model."))
    config = json.loads(Path("adapter_config.json").read_text())
    scale = config["lora_alpha"] / config["r"]
    weights = {}
    merged = 0
    for path in SHARDS:
        for key, tensor in tensors(path, "BF16"):
            name = key.removesuffix(".weight")
            mod = "model.unembed_tokens" if name == "lm_head" else name
            weight = tensor.cuda()
            if mod+".lora_A.weight" in adapter:
                a, b = (adapter.pop(mod+".lora_"+k+".weight").cuda() for k in "AB")
                # Keep the residual stream BF16. Form each effective weight
                # once in float32, chunking the large untied output matrix.
                for i in range(0, len(b), 8192):
                    sl = slice(i, i+8192)
                    weight[sl].copy_(torch.addmm(weight[sl].float(), b[sl], a, alpha=scale))
                merged += 1
            weights[name] = weight
    if adapter or merged != 253 or len(weights) != 399:
        raise ValueError(f"projection inventory: {merged}, {len(weights)}")
    return weights


def forward(w, tokens, positions, mask=None):
    import torch
    import torch.nn.functional as F
    x = w["model.embed_tokens"][tokens]
    freq = 1. / (1e6 ** (torch.arange(0, 128, 2, device=x.device).float()/128))
    angle = (positions.unsqueeze(-1)*freq).repeat(1, 1, 2).unsqueeze(1)
    co, si = angle.cos().to(x.dtype), angle.sin().to(x.dtype)

    def rms(z, name):
        return F.rms_norm(z.float(), (z.shape[-1],), eps=1e-6).to(z.dtype) * w[name]

    def rotate(z):
        a, b = z.chunk(2, dim=-1)
        return z*co + torch.cat((-b, a), dim=-1)*si

    for layer in range(36):
        base = f"model.layers.{layer}."
        y = rms(x, base+"input_layernorm")
        attn = base+"self_attn."
        def proj(key):
            u = F.linear(y, w[attn+key+"_proj"])
            return u.view(*y.shape[:2], -1, 128).transpose(1, 2)
        q = rotate(rms(proj("q"), attn+"q_norm"))
        k = rotate(rms(proj("k"), attn+"k_norm"))
        v = proj("v")
        out = F.scaled_dot_product_attention(q, k.repeat_interleave(4, 1), v.repeat_interleave(4, 1),
                                            attn_mask=mask, is_causal=mask is None)
        x = x + F.linear(out.transpose(1, 2).reshape_as(x), w[attn+"o_proj"])
        y = rms(x, base+"post_attention_layernorm")
        gate = F.silu(F.linear(y, w[base+"mlp.gate_proj"]))
        x = x + F.linear(gate * F.linear(y, w[base+"mlp.up_proj"]), w[base+"mlp.down_proj"])
    return rms(x, "model.norm")


if __name__ == "__main__":
    for path, (size, _) in SHARDS.items():
        fetch(path, size)
