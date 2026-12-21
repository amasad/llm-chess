"""
train_fp.py -- full-parameter SFT on a rented GPU box (task #548/#571, RAWLIT-FP)
==================================================================================

Runs ON the Lambda box (never in the workspace). torchrun + FSDP full-shard,
bf16 mixed precision, gradient checkpointing, constant LR, loss on completion
tokens only, **file order** (trainer shuffle OFF -- the stage boundary must be
real; see docs/research/RAWLIT_FP_PREREG.md).

    torchrun --nproc_per_node=8 train_fp.py \\
        --data ~/data/rawlit_dataset_s1000000.jsonl \\
        --expect-sha 7a76b3a3... \\
        --init Qwen/Qwen3-8B \\
        --out ~/out/fp_control \\
        --lr 2e-5 --global-batch 128 --micro-batch 8 --max-len 2048 \\
        --save-every 600

Order contract: DistributedSampler(shuffle=False, drop_last=True) makes each
optimizer step consume one CONTIGUOUS block of `global_batch` file rows
(rank-strided within the block), so "file order at step granularity" holds and
a resume from `rows_consumed` is exact.

Exact-resume checkpoints (task #571):
  Every --save-every optimizer steps, ALL ranks collaborate to write a sharded
  FSDP checkpoint (model + optimizer + scheduler) via PyTorch Distributed
  Checkpointing (torch.distributed.checkpoint / DCP).  Additionally each rank
  writes its own per-rank RNG file; rank-0 writes the cursor and manifest.

  Layout:
    <out>/ckpt_step{N}/
      model/              DCP shards  (all ranks write)
      optim/              DCP shards  (all ranks write)
      scheduler.json      LambdaLR state (rank-0)
      cursor.json         step, rows, config, corpus identity (rank-0)
      rng_rank{R}.json    per-rank RNG state  (rank R writes its own)
      manifest.json       recursive sha256 of every file (rank-0, written after
                          all other files are on disk)
      DONE                atomic marker (rank-0, written last)

  Manifest schema:
    {
      "schema_version": 1,
      "step": <int>,
      "world_size": <int>,
      "data_sha256": "<hex>",
      "files": { "<rel_path>": {"size": <int>, "sha256": "<hex>"}, ... }
    }

  The cross-corpus warm-start path is removed from the full-weight path.
  Resume fails closed on:
    - missing DONE marker
    - missing or corrupt manifest.json / cursor.json
    - any manifest validation error (missing/corrupt/size-mismatched files)
    - any extra non-DONE/non-manifest file NOT listed in the manifest
    - unsafe relative paths (../)
    - empty DCP directories or missing DCP .metadata file
    - missing cursor.json / scheduler.json / rng_rank0..world-1.json
    - world-size mismatch  (required; missing world_size = ineligible)
    - corpus sha256 mismatch  (required; missing = ineligible)
    - training config mismatch (lr, global_batch, max_len, init, micro_batch,
      betas, weight_decay, lora_rank, scheduler_type)
"""
from __future__ import annotations

import argparse
import base64
import functools
import hashlib
import json
import os
import pickle
import re
import shutil
import signal
import threading
import time
from typing import Any

# ── deferred torch imports so pure helpers are importable without torch ────────
try:
    import torch
    import torch.distributed as dist
    from torch.distributed.fsdp import (FullyShardedDataParallel as FSDP,
                                        FullStateDictConfig, MixedPrecision,
                                        StateDictType)
    from torch.distributed.fsdp.wrap import transformer_auto_wrap_policy
    from torch.utils.data import DataLoader, Dataset, DistributedSampler, Subset
    _TORCH_AVAILABLE = True
except ImportError:
    _TORCH_AVAILABLE = False

# ──────────────────────────────────────────────────────────────────────────────
# Pure helpers  (importable without NCCL / model downloads / torch)
# ──────────────────────────────────────────────────────────────────────────────

MANIFEST_SCHEMA_VERSION = 1
SCHEDULER_TYPE = "LambdaLR_constant"   # the only scheduler this trainer uses


def write_json_atomic(path: str, value: Any, *, indent: int | None = None) -> None:
    """Write strict JSON through a same-directory atomic rename."""
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        f.write(json.dumps(value, indent=indent, allow_nan=False))
        f.write("\n")
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def runtime_fingerprint() -> dict:
    """Deterministic runtime fingerprint recorded in the cursor.

    Captures the versions of the libraries whose serialization / numerics
    affect exact-resume correctness (torch, transformers, CUDA, python).
    On a fresh box these must match the checkpoint's fingerprint, otherwise
    silent drift (e.g. an optimizer state-dict schema change, a kernel numeric
    change) could corrupt an "exact" resume.  Pure/importable: degrades
    gracefully when a library is absent (records None), so it can run in the
    workspace for tests without torch.
    """
    import platform
    fp: dict[str, Any] = {
        "python": platform.python_version(),
    }
    try:
        import torch as _t
        fp["torch"] = _t.__version__
        fp["cuda"] = getattr(_t.version, "cuda", None)
        try:
            fp["cudnn"] = _t.backends.cudnn.version()
        except Exception:
            fp["cudnn"] = None
    except ImportError:
        fp["torch"] = None
        fp["cuda"] = None
        fp["cudnn"] = None
    try:
        import transformers as _tr
        fp["transformers"] = _tr.__version__
    except ImportError:
        fp["transformers"] = None
    for module_name, key in (
        ("tokenizers", "tokenizers"),
        ("safetensors", "safetensors"),
        ("huggingface_hub", "huggingface_hub"),
    ):
        try:
            module = __import__(module_name)
            fp[key] = module.__version__
        except ImportError:
            fp[key] = None
    return fp


def check_runtime_fingerprint(cursor_fp: dict, current_fp: dict) -> None:
    """Fail closed if the runtime fingerprint drifted since the checkpoint.

    Only compares keys that are present and non-None in BOTH fingerprints, so
    a checkpoint written by an older producer that recorded fewer keys still
    validates on what it can; but any concrete mismatch is fatal.
    """
    if not isinstance(cursor_fp, dict):
        raise SystemExit(
            "RESUME RUNTIME FAILURE: cursor runtime_fingerprint missing or "
            "malformed -- exact resume requires a recorded runtime fingerprint"
        )
    mismatches = []
    for key in (
        "python", "torch", "cuda", "cudnn", "transformers",
        "tokenizers", "safetensors", "huggingface_hub",
    ):
        ckpt_val = cursor_fp.get(key)
        cur_val = current_fp.get(key)
        if ckpt_val is None or cur_val is None:
            continue
        if ckpt_val != cur_val:
            mismatches.append(f"{key}: ckpt={ckpt_val!r} vs current={cur_val!r}")
    if mismatches:
        raise SystemExit(
            "RESUME RUNTIME DRIFT -- refusing to resume (fresh-box drift could "
            "corrupt an exact resume):\n  " + "\n  ".join(mismatches)
        )


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _safe_relpath(rel: str) -> bool:
    """Return True iff *rel* is a safe relative path (no .. components, not abs)."""
    if os.path.isabs(rel):
        return False
    parts = rel.replace("\\", "/").split("/")
    return not any(p == ".." for p in parts)


def build_manifest(directory: str, *, step: int = 0, world_size: int = 0,
                   data_sha256: str = "") -> dict:
    """Recursively collect file entries for every file under *directory*,
    excluding manifest.json and DONE.

    Returns the full manifest document (schema_version, step, world_size,
    data_sha256, files dict).  The files sub-dict maps relative paths to
    {size, sha256}.
    """
    files: dict[str, dict] = {}
    skip = {"manifest.json", "DONE"}
    for root, dirs, filenames in os.walk(directory):
        dirs.sort()
        for fn in sorted(filenames):
            if fn in skip:
                continue
            abs_path = os.path.join(root, fn)
            rel_path = os.path.relpath(abs_path, directory)
            files[rel_path] = {
                "size": os.path.getsize(abs_path),
                "sha256": sha256_file(abs_path),
            }
    return {
        "schema_version": MANIFEST_SCHEMA_VERSION,
        "step": step,
        "world_size": world_size,
        "data_sha256": data_sha256,
        "files": files,
    }


def validate_manifest(directory: str, manifest: dict,
                      world_size: int = 0) -> list[str]:
    """Full bidirectional validation of *manifest* against *directory*.

    Checks:
      1. schema_version present and == MANIFEST_SCHEMA_VERSION
      2. Every file in manifest["files"] exists on disk with matching size+sha256
      3. Every file on disk (excluding DONE/manifest.json) is listed in manifest
      4. Unsafe relative paths (../) are rejected
      5. DCP directories (model/, optim/) must exist and contain .metadata
      6. Required sidecar files present: cursor.json, scheduler.json,
         rng_rank0..world_size-1.json  (only checked when world_size > 0)

    Returns list of error strings (empty = OK).
    """
    errors: list[str] = []

    # 1. schema
    if manifest.get("schema_version") != MANIFEST_SCHEMA_VERSION:
        errors.append(
            f"SCHEMA: schema_version={manifest.get('schema_version')!r} "
            f"!= expected {MANIFEST_SCHEMA_VERSION}"
        )

    files_map = manifest.get("files", {})
    if not isinstance(files_map, dict):
        errors.append("SCHEMA: 'files' key missing or not a dict")
        return errors

    # 2. every manifest entry is safe and present on disk
    for rel_path, meta in files_map.items():
        if not _safe_relpath(rel_path):
            errors.append(f"UNSAFE_PATH: {rel_path!r}")
            continue
        abs_path = os.path.join(directory, rel_path)
        if not os.path.exists(abs_path):
            errors.append(f"MISSING: {rel_path}")
            continue
        actual_size = os.path.getsize(abs_path)
        if actual_size != meta.get("size"):
            errors.append(
                f"SIZE_MISMATCH: {rel_path} "
                f"expected={meta.get('size')} actual={actual_size}"
            )
            continue
        actual_sha = sha256_file(abs_path)
        if actual_sha != meta.get("sha256"):
            errors.append(
                f"SHA256_MISMATCH: {rel_path} "
                f"expected={str(meta.get('sha256', ''))[:16]}... "
                f"actual={actual_sha[:16]}..."
            )

    # 3. every on-disk file is listed in manifest (completeness)
    skip_names = {"manifest.json", "DONE"}
    for root, dirs, filenames in os.walk(directory):
        dirs.sort()
        for fn in sorted(filenames):
            if fn in skip_names:
                continue
            abs_path = os.path.join(root, fn)
            rel_path = os.path.relpath(abs_path, directory)
            if rel_path not in files_map:
                errors.append(f"UNLISTED_FILE: {rel_path}")

    # 4. DCP directories must exist and have .metadata
    for dcp_dir in ("model", "optim"):
        dcp_abs = os.path.join(directory, dcp_dir)
        if not os.path.isdir(dcp_abs):
            errors.append(f"DCP_DIR_MISSING: {dcp_dir}/")
            continue
        if not any(f == ".metadata" for f in os.listdir(dcp_abs)):
            errors.append(f"DCP_NO_METADATA: {dcp_dir}/.metadata missing")

    # 5. required sidecar files
    for required in ("cursor.json", "scheduler.json"):
        if required not in files_map:
            errors.append(f"REQUIRED_MISSING: {required} not in manifest")

    # 6. per-rank RNG files
    ws = world_size or manifest.get("world_size", 0)
    if ws > 0:
        for r in range(ws):
            rng_key = f"rng_rank{r}.json"
            if rng_key not in files_map:
                errors.append(f"REQUIRED_MISSING: {rng_key} not in manifest")

    # 7. A cursor-declared final HF export is part of the checkpoint contract.
    cursor_path = os.path.join(directory, "cursor.json")
    try:
        with open(cursor_path) as f:
            cursor = json.load(f)
    except (OSError, json.JSONDecodeError):
        cursor = {}
    if cursor.get("hf_exported"):
        for required in (
                "hf_export/config.json",
                "hf_export/export_provenance.json",
                "hf_export/EXPORT_DONE"):
            if required not in files_map:
                errors.append(
                    f"HF_EXPORT_MISSING: {required} not in manifest")

    return errors


# ──────────────────────────────────────────────────────────────────────────────
# RNG capture / restore  (requires torch; mandatory on resume)
# ──────────────────────────────────────────────────────────────────────────────


def capture_rng_state(rank: int = 0) -> dict:
    """Capture per-rank RNG states.

    Captures:
      - python random state
      - torch CPU state
      - CUDA state for the *current* device only (index = rank % cuda_count).
        Storing only this device's state avoids cross-device confusion when
        restoring on an identically-mapped rank.
      - numpy state (if available)

    The captured dict is JSON-serialisable via base64-encoded pickles.
    """
    import random
    state: dict[str, Any] = {"rank": rank}

    state["python"] = base64.b64encode(pickle.dumps(random.getstate())).decode()

    cpu_state = torch.get_rng_state()
    state["torch_cpu"] = base64.b64encode(cpu_state.numpy().tobytes()).decode()

    if torch.cuda.is_available():
        dev_idx = rank % torch.cuda.device_count()
        cs = torch.cuda.get_rng_state(dev_idx)
        state["torch_cuda_device"] = dev_idx
        state["torch_cuda"] = base64.b64encode(cs.numpy().tobytes()).decode()

    try:
        import numpy as np
        state["numpy"] = base64.b64encode(pickle.dumps(np.random.get_state())).decode()
    except ImportError:
        pass

    return state


def restore_rng_state(state: dict, rank: int = 0) -> None:
    """Restore RNG state from dict produced by capture_rng_state.

    Validates that the stored rank matches the restoring rank.  If the stored
    CUDA device index does not match the current rank's device, raises
    SystemExit (fail-closed).

    Raises SystemExit on:
      - rank mismatch
      - missing torch_cpu key
      - missing torch_cuda key when CUDA is available
      - CUDA device index mismatch
    """
    import random

    stored_rank = state.get("rank")
    if stored_rank is not None and stored_rank != rank:
        raise SystemExit(
            f"RNG RANK MISMATCH: file has rank={stored_rank}, "
            f"restoring rank={rank}"
        )

    if "python" not in state:
        raise SystemExit("RNG CORRUPT: missing 'python' key")
    if "torch_cpu" not in state:
        raise SystemExit("RNG CORRUPT: missing 'torch_cpu' key")

    py_state = pickle.loads(base64.b64decode(state["python"]))
    random.setstate(py_state)

    cpu_bytes = base64.b64decode(state["torch_cpu"])
    cpu_tensor = torch.ByteTensor(list(cpu_bytes))
    torch.set_rng_state(cpu_tensor)

    if torch.cuda.is_available():
        if "torch_cuda" not in state:
            raise SystemExit("RNG CORRUPT: missing 'torch_cuda' key")
        expected_dev = rank % torch.cuda.device_count()
        stored_dev = state.get("torch_cuda_device")
        if stored_dev is not None and stored_dev != expected_dev:
            raise SystemExit(
                f"RNG CUDA DEVICE MISMATCH: stored device={stored_dev}, "
                f"current rank {rank} maps to device={expected_dev}"
            )
        cuda_bytes = base64.b64decode(state["torch_cuda"])
        cuda_tensor = torch.ByteTensor(list(cuda_bytes))
        torch.cuda.set_rng_state(cuda_tensor, expected_dev)

    if "numpy" in state:
        try:
            import numpy as np
            np_state = pickle.loads(base64.b64decode(state["numpy"]))
            np.random.set_state(np_state)
        except ImportError:
            pass


# ──────────────────────────────────────────────────────────────────────────────
# Fresh-optimizer state initialization  (requires torch; used before DCP load)
# ──────────────────────────────────────────────────────────────────────────────


def init_fresh_adam_state(opt) -> None:
    """Materialize zero Adam state for every trainable parameter, in place.

    A freshly-constructed AdamW optimizer has NO per-parameter state entries
    (they are created lazily on the first .step()).  FSDP.optim_state_dict()
    therefore returns an EMPTY template, into which dcp.load() cannot place the
    checkpoint's `exp_avg` / `exp_avg_sq` moments -- the load silently drops
    the optimizer moments and the "exact" resume is wrong.

    This helper asks AdamW itself to materialize its lazy state with one
    zero-gradient step, then resets every state value to zero.  Letting the
    installed PyTorch create the state is important on CUDA: depending on the
    fused/capturable/foreach mode, AdamW's scalar ``step`` belongs on either
    CPU or the parameter device.  Hand-constructing it can pass CPU tests and
    still fail on the rented GPU.

    The resulting state matches what AdamW creates on its first step:
        state[p] = {
            "step":        tensor(0.),   (or scalar 0 for the fused/foreach path)
            "exp_avg":     zeros_like(p),
            "exp_avg_sq":  zeros_like(p),
        }
    (amsgrad adds "max_exp_avg_sq"; this trainer uses amsgrad=False.)

    It does NOT run a forward/backward, does NOT consume an RNG stream, and
    resets step and moments to zero.  With mandatory weight_decay=0 a
    zero-gradient AdamW step leaves model weights bit-identical.  Grads are
    cleared before return.  After population it verifies every trainable param
    has exp_avg / exp_avg_sq / step.

    weight_decay is 0 for this trainer, so no decoupled decay is applied here
    (and none would be, since we never call step()).
    """
    trainable = []
    needs_materialization = False
    for group in opt.param_groups:
        if float(group.get("weight_decay", 0.0)) != 0.0:
            raise RuntimeError(
                "init_fresh_adam_state requires weight_decay=0 so its "
                "zero-gradient materialization step cannot change weights")
        for p in group["params"]:
            if p.requires_grad:
                trainable.append(p)
                if "exp_avg" not in opt.state.get(p, {}):
                    needs_materialization = True

    if needs_materialization:
        for p in trainable:
            p.grad = torch.zeros_like(p, memory_format=torch.preserve_format)
        opt.step()

    # Reset every template value.  DCP overwrites these immediately, but zero
    # values make the helper idempotent and prevent stale partial state.
    for p in trainable:
        st = opt.state[p]
        if torch.is_tensor(st.get("step")):
            st["step"].zero_()
        else:
            st["step"] = 0
        st["exp_avg"].zero_()
        st["exp_avg_sq"].zero_()
        if "max_exp_avg_sq" in st:
            st["max_exp_avg_sq"].zero_()

    # Clear any grads so a template build never leaks gradient into a step.
    opt.zero_grad(set_to_none=True)

    # Verify the state is now complete for every trainable param.
    missing = []
    for group in opt.param_groups:
        for p in group["params"]:
            if not p.requires_grad:
                continue
            st = opt.state[p]
            for key in ("step", "exp_avg", "exp_avg_sq"):
                if key not in st:
                    missing.append(key)
    if missing:
        raise SystemExit(
            "init_fresh_adam_state FAILED: optimizer state still missing "
            f"keys after initialization: {sorted(set(missing))}"
        )


# ──────────────────────────────────────────────────────────────────────────────
# Resume compatibility check  (pure, no torch required)
# ──────────────────────────────────────────────────────────────────────────────

# Fields that MUST be present in a valid exact-resume cursor.
_REQUIRED_CURSOR_FIELDS = {
    "step", "rows_consumed", "data_sha256", "world_size",
    "lr", "global_batch", "micro_batch", "max_len", "init",
    "init_revision", "betas", "weight_decay", "lora_rank", "scheduler_type",
    "data_n_rows", "runtime_fingerprint", "export_final_hf", "hf_exported",
}


def check_resume_compatibility(cursor: dict, args, data_sha: str,
                                world: int) -> None:
    """Fail closed on any incompatibility between cursor and current run.

    Required fields missing from cursor → ineligible (old weights-only ckpts).
    Mismatch on any bound field → SystemExit.
    """
    # All required fields must be present; their absence marks an ineligible ckpt.
    missing = _REQUIRED_CURSOR_FIELDS - set(cursor.keys())
    if missing:
        raise SystemExit(
            f"RESUME INELIGIBLE: cursor missing required fields: "
            f"{sorted(missing)} -- this checkpoint is not an exact-resume "
            f"checkpoint (old weights-only format is no longer accepted)"
        )

    # Corpus identity: non-negotiable
    if cursor["data_sha256"] != data_sha:
        raise SystemExit(
            f"RESUME IDENTITY FAILURE: checkpoint corpus sha256 "
            f"{cursor['data_sha256'][:16]}... != current {data_sha[:16]}... "
            f"-- cross-corpus warm-starts are not supported on the full-weight path"
        )

    # World size: FSDP shards are rank-count-specific
    if cursor["world_size"] != world:
        raise SystemExit(
            f"RESUME WORLD-SIZE FAILURE: checkpoint world_size="
            f"{cursor['world_size']} but current world_size={world}"
        )

    # Training config: every bound field must match
    bound = [
        ("lr",             args.lr),
        ("global_batch",   args.global_batch),
        ("micro_batch",    args.micro_batch),
        ("max_len",        args.max_len),
        ("init",           args.init),
        ("init_revision",  getattr(args, "init_revision", None)),
        ("betas",          list(getattr(args, "betas", [0.9, 0.95]))),
        ("weight_decay",   getattr(args, "weight_decay", 0.0)),
        ("lora_rank",      getattr(args, "lora_rank", 0)),
        ("export_final_hf", bool(getattr(args, "export_final_hf", False))),
        ("scheduler_type", SCHEDULER_TYPE),
    ]
    mismatches = []
    for field, current in bound:
        ckpt_val = cursor[field]
        if ckpt_val != current:
            mismatches.append(
                f"{field}: ckpt={ckpt_val!r} vs current={current!r}"
            )
    if mismatches:
        raise SystemExit(
            "RESUME CONFIG MISMATCH -- refusing to resume:\n  " +
            "\n  ".join(mismatches)
        )

    # Runtime fingerprint: fresh-box drift (torch/transformers/CUDA version
    # changes) can silently corrupt an "exact" resume; fail closed.
    check_runtime_fingerprint(cursor["runtime_fingerprint"],
                              runtime_fingerprint())

    # data_n_rows: number of rows the corpus had when the checkpoint was saved;
    # prevents reusing a checkpoint against a truncated corpus.
    if "data_n_rows" in cursor and hasattr(args, "_data_n_rows"):
        if cursor["data_n_rows"] != args._data_n_rows:
            raise SystemExit(
                f"RESUME DATA ROW COUNT MISMATCH: "
                f"ckpt={cursor['data_n_rows']} current={args._data_n_rows}"
            )


# ──────────────────────────────────────────────────────────────────────────────
# Watchdog / stall detector  (pure timeout logic, testable without NCCL)
# ──────────────────────────────────────────────────────────────────────────────

# Hard kill timeout: if no touch() in this many seconds, write a failure marker
# and os._exit().  Set to 0 to disable.
_WATCHDOG_KILL_SECS = int(os.environ.get("FP_WATCHDOG_KILL_SECS", "1800"))
# Warn (log only) threshold.
_WATCHDOG_WARN_SECS = int(os.environ.get("FP_WATCHDOG_WARN_SECS", "300"))
# Heartbeat every N microbatches.
_HEARTBEAT_EVERY = int(os.environ.get("FP_HEARTBEAT_EVERY", "10"))


def _watchdog_deadline_exceeded(last_t: float, now: float,
                                 kill_secs: float) -> bool:
    """Pure: return True iff now - last_t > kill_secs (and kill_secs > 0)."""
    return kill_secs > 0 and (now - last_t) > kill_secs


def _watchdog_warn_exceeded(last_t: float, now: float,
                             warn_secs: float) -> bool:
    """Pure: return True iff now - last_t > warn_secs (and warn_secs > 0)."""
    return warn_secs > 0 and (now - last_t) > warn_secs


class WatchdogThread:
    """Daemon thread that kills the process if touch() stops being called.

    touch() must be called on every microbatch and around checkpointing.
    The watchdog fires _write_failure_marker() then os._exit(1) if the
    deadline elapses without a touch().  This is the hard stall detection path.
    """

    def __init__(self, rank: int, out_dir: str,
                 kill_secs: float = _WATCHDOG_KILL_SECS,
                 warn_secs: float = _WATCHDOG_WARN_SECS):
        self.rank = rank
        self.out_dir = out_dir
        self.kill_secs = kill_secs
        self.warn_secs = warn_secs
        self._last_touch = time.time()
        self._lock = threading.Lock()
        self._stopped = False
        if kill_secs > 0:
            t = threading.Thread(target=self._run, daemon=True)
            t.start()

    def touch(self) -> None:
        with self._lock:
            self._last_touch = time.time()

    def stop(self) -> None:
        with self._lock:
            self._stopped = True

    def _run(self) -> None:
        while True:
            # Sleep interval: small enough to detect the deadline promptly,
            # but at least 0.01s to avoid busy-looping.
            interval = max(0.01, min(1.0, self.kill_secs / 10))
            time.sleep(interval)
            with self._lock:
                if self._stopped:
                    return
                last = self._last_touch
            now = time.time()
            elapsed = now - last
            if _watchdog_warn_exceeded(last, now, self.warn_secs):
                print(
                    f"[watchdog rank={self.rank}] no touch for {elapsed:.0f}s "
                    f"(warn_secs={self.warn_secs})",
                    flush=True,
                )
            if _watchdog_deadline_exceeded(last, now, self.kill_secs):
                self._write_failure_marker(elapsed)
                print(
                    f"[watchdog rank={self.rank}] HARD STALL: "
                    f"{elapsed:.0f}s > kill_secs={self.kill_secs}; "
                    f"calling os._exit(1)",
                    flush=True,
                )
                os._exit(1)

    def _write_failure_marker(self, elapsed: float) -> None:
        try:
            os.makedirs(self.out_dir, exist_ok=True)
            path = os.path.join(self.out_dir, "STALL_FAILURE")
            with open(path, "w") as f:
                json.dump({"rank": self.rank, "elapsed_secs": elapsed,
                           "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ",
                                                time.gmtime())}, f)
        except Exception:
            pass


# ──────────────────────────────────────────────────────────────────────────────
# Dataset & collation  (require torch; only used inside main())
# ──────────────────────────────────────────────────────────────────────────────

_DatasetBase = Dataset if _TORCH_AVAILABLE else object


class JsonlSFT(_DatasetBase):  # type: ignore[misc]
    def __init__(self, path: str, tokenizer, max_len: int):
        self.rows = [json.loads(ln) for ln in open(path) if ln.strip()]
        self.tok = tokenizer
        self.max_len = max_len

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        r = self.rows[i]
        p = self.tok.encode(r["prompt"], add_special_tokens=False)
        c = self.tok.encode(r["completion"], add_special_tokens=False)
        c = c + [self.tok.eos_token_id]
        ids = (p + c)[: self.max_len]
        labels = ([-100] * len(p) + c)[: self.max_len]
        return {"input_ids": ids, "labels": labels}


def collate(batch, pad_id: int):
    n = max(len(b["input_ids"]) for b in batch)
    ids = torch.full((len(batch), n), pad_id, dtype=torch.long)
    labels = torch.full((len(batch), n), -100, dtype=torch.long)
    mask = torch.zeros((len(batch), n), dtype=torch.long)
    for j, b in enumerate(batch):
        L = len(b["input_ids"])
        ids[j, :L] = torch.tensor(b["input_ids"])
        labels[j, :L] = torch.tensor(b["labels"])
        mask[j, :L] = 1
    return ids, labels, mask


# ──────────────────────────────────────────────────────────────────────────────
# Exact-resume checkpoint: save
# ──────────────────────────────────────────────────────────────────────────────


def save_ckpt(model, opt, scheduler, tokenizer, config,
              out_dir: str, step: int, rows_consumed: int,
              data_sha: str, data_n_rows: int, args,
              rank: int, world: int, *, export_hf: bool = False) -> None:
    """Write an exact-resume, FSDP-native sharded checkpoint.

    Layout (relative to <out_dir>/ckpt_step{step}/):
      model/            DCP shards
      optim/            DCP shards
      scheduler.json    LambdaLR.state_dict()
      cursor.json       step, rows, config, corpus identity
      rng_rank{R}.json  per-rank RNG (each rank writes its own)
      hf_export/        final-only BF16 Hugging Face shards (when requested)
      manifest.json     recursive sha256 manifest + schema (rank-0)
      DONE              atomic marker (rank-0, written last)
    """
    import torch.distributed.checkpoint as dcp

    tmp = f"{out_dir}/.tmp_ckpt_step{step}"
    final = f"{out_dir}/ckpt_step{step}"

    if rank == 0:
        shutil.rmtree(tmp, ignore_errors=True)
        os.makedirs(os.path.join(tmp, "model"), exist_ok=True)
        os.makedirs(os.path.join(tmp, "optim"), exist_ok=True)
    dist.barrier()

    # ── model shards ──────────────────────────────────────────────────────────
    with FSDP.state_dict_type(model, StateDictType.SHARDED_STATE_DICT):
        model_state = model.state_dict()
    dcp.save({"model": model_state},
             checkpoint_id=os.path.join(tmp, "model"))

    # ── optimizer shards (no rank-0 gather) ───────────────────────────────────
    with FSDP.state_dict_type(model, StateDictType.SHARDED_STATE_DICT):
        opt_state = FSDP.optim_state_dict(model, opt)
    dcp.save({"optim": opt_state},
             checkpoint_id=os.path.join(tmp, "optim"))

    # ── final-only inference export ───────────────────────────────────────────
    # This is intentionally inside the checkpoint transaction: the final DONE
    # marker cannot appear until export files and their hashes are complete.
    if export_hf:
        full_cfg = FullStateDictConfig(offload_to_cpu=True, rank0_only=True)
        with FSDP.state_dict_type(
                model, StateDictType.FULL_STATE_DICT, full_cfg):
            full_state = model.state_dict()
        if rank == 0:
            hf_dir = os.path.join(tmp, "hf_export")
            os.makedirs(hf_dir, exist_ok=True)
            for key in list(full_state):
                value = full_state[key]
                if torch.is_tensor(value) and value.is_floating_point():
                    full_state[key] = value.to(dtype=torch.bfloat16)
            config.torch_dtype = "bfloat16"
            model.module.save_pretrained(
                hf_dir,
                state_dict=full_state,
                safe_serialization=True,
                max_shard_size="5GB",
            )
            tokenizer.save_pretrained(hf_dir)
            export_files = build_manifest(hf_dir)["files"]
            write_json_atomic(
                os.path.join(hf_dir, "export_provenance.json"),
                {
                    "schema_version": 1,
                    "source_step": step,
                    "source_rows_consumed": rows_consumed,
                    "source_data_sha256": data_sha,
                    "dtype": "bfloat16",
                    "format": "huggingface_safetensors",
                    "files_before_provenance": export_files,
                    "runtime_fingerprint": runtime_fingerprint(),
                },
                indent=1,
            )
            open(os.path.join(hf_dir, "EXPORT_DONE"), "w").close()
            del full_state
        dist.barrier()

    # ── per-rank RNG (mandatory) ───────────────────────────────────────────────
    rng_state = capture_rng_state(rank=rank)
    with open(os.path.join(tmp, f"rng_rank{rank}.json"), "w") as f:
        json.dump(rng_state, f)

    dist.barrier()  # all ranks write RNG before rank-0 builds manifest

    # ── rank-0 only: scheduler, cursor, HF files, manifest, DONE ─────────────
    if rank == 0:
        # scheduler
        with open(os.path.join(tmp, "scheduler.json"), "w") as f:
            json.dump({"scheduler_type": SCHEDULER_TYPE,
                       "state_dict": scheduler.state_dict()}, f, indent=1)

        # cursor
        cursor = {
            "step":                step,
            "rows_consumed":       rows_consumed,
            "data_sha256":         data_sha,
            "data_n_rows":         data_n_rows,
            "lr":                  args.lr,
            "global_batch":        args.global_batch,
            "micro_batch":         args.micro_batch,
            "max_len":             args.max_len,
            "init":                args.init,
            "init_revision":       getattr(args, "init_revision", None),
            "world_size":          world,
            "betas":               list(getattr(args, "betas", [0.9, 0.95])),
            "weight_decay":        getattr(args, "weight_decay", 0.0),
            "lora_rank":           getattr(args, "lora_rank", 0),
            "export_final_hf":      bool(
                getattr(args, "export_final_hf", False)),
            "hf_exported":          bool(export_hf),
            "scheduler_type":      SCHEDULER_TYPE,
            "runtime_fingerprint": runtime_fingerprint(),
            "saved_utc":           time.strftime("%Y-%m-%dT%H:%M:%SZ",
                                                 time.gmtime()),
        }
        with open(os.path.join(tmp, "cursor.json"), "w") as f:
            json.dump(cursor, f, indent=1)

        # HF config / tokenizer (non-LoRA; for inference convenience)
        if not getattr(args, "lora_rank", 0):
            config.save_pretrained(tmp)
            tokenizer.save_pretrained(tmp)

        # manifest (includes all files now on disk, including rng_rank*.json)
        manifest = build_manifest(
            tmp,
            step=step,
            world_size=world,
            data_sha256=data_sha,
        )
        with open(os.path.join(tmp, "manifest.json"), "w") as f:
            json.dump(manifest, f, indent=1)

        # atomic rename, then DONE last
        shutil.rmtree(final, ignore_errors=True)
        os.replace(tmp, final)
        open(os.path.join(final, "DONE"), "w").close()
        print(f"[ckpt] saved {final} (step {step}, rows {rows_consumed})",
              flush=True)

    dist.barrier()


def prune_complete_checkpoints(out_dir: str, keep: int) -> list[str]:
    """Remove oldest complete local checkpoints, retaining the newest `keep`.

    In-flight `.tmp_ckpt_*` directories and incomplete checkpoints are never
    touched. This is operational disk retention only; it does not alter the
    optimizer trajectory or checkpoint cadence.
    """
    if keep <= 0:
        return []
    found: list[tuple[int, str]] = []
    for name in os.listdir(out_dir):
        match = re.fullmatch(r"ckpt_step(\d+)", name)
        if not match:
            continue
        path = os.path.join(out_dir, name)
        if os.path.isdir(path) and os.path.isfile(os.path.join(path, "DONE")):
            found.append((int(match.group(1)), path))
    found.sort()
    removed = []
    for _, path in found[:-keep]:
        shutil.rmtree(path)
        removed.append(path)
    return removed


# ──────────────────────────────────────────────────────────────────────────────
# Exact-resume checkpoint: load
# ──────────────────────────────────────────────────────────────────────────────


def load_ckpt(model, opt, scheduler, ckpt_dir: str, args,
              data_sha: str, rank: int, world: int) -> tuple[int, int]:
    """Load an exact-resume checkpoint.  Returns (start_step, start_rows).

    Fails closed on every listed condition in the module docstring.
    """
    import torch.distributed.checkpoint as dcp

    # 1. DONE marker
    if not os.path.exists(os.path.join(ckpt_dir, "DONE")):
        raise SystemExit(
            f"RESUME FAILED: {ckpt_dir}/DONE absent -- "
            f"checkpoint is incomplete or in-flight"
        )

    # 2. manifest present and parseable
    manifest_path = os.path.join(ckpt_dir, "manifest.json")
    if not os.path.exists(manifest_path):
        raise SystemExit(
            f"RESUME FAILED: {ckpt_dir}/manifest.json missing -- "
            f"old weights-only checkpoint is ineligible for exact resume"
        )
    try:
        with open(manifest_path) as f:
            manifest = json.load(f)
    except json.JSONDecodeError as e:
        raise SystemExit(f"RESUME FAILED: manifest.json corrupt: {e}")

    # 3. full manifest validation (bidirectional, DCP dirs, required files)
    errors = validate_manifest(ckpt_dir, manifest, world_size=world)
    if errors:
        raise SystemExit(
            f"RESUME FAILED: manifest validation errors in {ckpt_dir}:\n  " +
            "\n  ".join(errors[:20]) +
            (f"\n  ... ({len(errors) - 20} more)" if len(errors) > 20 else "")
        )

    # 4. cursor present, parseable, compatible
    cursor_path = os.path.join(ckpt_dir, "cursor.json")
    try:
        with open(cursor_path) as f:
            cursor = json.load(f)
    except (OSError, json.JSONDecodeError) as e:
        raise SystemExit(f"RESUME FAILED: cursor.json unreadable: {e}")

    check_resume_compatibility(cursor, args, data_sha, world)

    start_step = cursor["step"]
    start_rows = cursor["rows_consumed"]

    # 5. load model shards  (dcp.load mutates state_dict in place, returns None)
    with FSDP.state_dict_type(model, StateDictType.SHARDED_STATE_DICT):
        model_state = model.state_dict()
    dcp.load({"model": model_state},
             checkpoint_id=os.path.join(ckpt_dir, "model"))
    # model_state is now populated in-place; apply it
    with FSDP.state_dict_type(model, StateDictType.SHARDED_STATE_DICT):
        model.load_state_dict(model_state)

    # 6. load optimizer shards
    #    Documented FSDP flow:
    #      a. materialize fresh zero optimizer state so the template has the
    #         exp_avg / exp_avg_sq / step entries dcp.load must fill (a freshly
    #         constructed AdamW has EMPTY lazy state -- an empty template drops
    #         the checkpoint moments and the "exact" resume is wrong).
    #      b. get sharded optim state dict (now a fully-shaped template)
    #      c. dcp.load into it (mutates in place, returns None)
    #      d. FSDP.optim_state_dict_to_load(model, opt, loaded_osd) → local_osd
    #      e. opt.load_state_dict(local_osd)
    init_fresh_adam_state(opt)
    with FSDP.state_dict_type(model, StateDictType.SHARDED_STATE_DICT):
        sharded_osd = FSDP.optim_state_dict(model, opt)
    dcp.load({"optim": sharded_osd},
             checkpoint_id=os.path.join(ckpt_dir, "optim"))
    # sharded_osd now contains the loaded state; convert to local format
    with FSDP.state_dict_type(model, StateDictType.SHARDED_STATE_DICT):
        local_osd = FSDP.optim_state_dict_to_load(model, opt, sharded_osd)
    opt.load_state_dict(local_osd)

    # 7. scheduler state
    sched_path = os.path.join(ckpt_dir, "scheduler.json")
    try:
        with open(sched_path) as f:
            sched_doc = json.load(f)
        if sched_doc.get("scheduler_type") != SCHEDULER_TYPE:
            raise SystemExit(
                f"RESUME FAILED: scheduler_type mismatch: "
                f"stored={sched_doc.get('scheduler_type')!r} "
                f"expected={SCHEDULER_TYPE!r}"
            )
        scheduler.load_state_dict(sched_doc["state_dict"])
    except (OSError, json.JSONDecodeError) as e:
        raise SystemExit(f"RESUME FAILED: scheduler.json unreadable: {e}")

    # 8. per-rank RNG (mandatory -- missing/corrupt is fatal)
    rng_path = os.path.join(ckpt_dir, f"rng_rank{rank}.json")
    if not os.path.exists(rng_path):
        raise SystemExit(
            f"RESUME FAILED: {rng_path} missing -- "
            f"RNG state is mandatory for exact resume"
        )
    try:
        with open(rng_path) as f:
            rng_state = json.load(f)
    except json.JSONDecodeError as e:
        raise SystemExit(f"RESUME FAILED: {rng_path} corrupt: {e}")
    # restore_rng_state raises SystemExit on rank/device mismatch
    restore_rng_state(rng_state, rank=rank)

    if rank == 0:
        print(f"[resume] exact-resume from {ckpt_dir}: "
              f"step={start_step}, rows={start_rows}", flush=True)

    return start_step, start_rows


def resolve_model_source(args) -> tuple[str, dict]:
    """Decide where to load tokenizer/config/model-skeleton FROM.

    For a FRESH run: load from args.init (the HF hub id) at the PINNED
    args.init_revision, so the base weights are reproducible.

    For an EXACT RESUME: load tokenizer/config from the checkpoint's
    manifest-protected local files (the checkpoint dir), NOT by resolving the
    mutable args.init hub id again.  This guarantees the model skeleton the DCP
    weights are applied to is exactly the one that was saved, immune to a
    mutable tag or a hub-side change.  Weights come from DCP, so no HF weight
    fetch is needed on resume.

    Returns (source_path, from_pretrained_kwargs).
      - fresh:  (args.init, {"revision": args.init_revision})
      - resume: (ckpt_dir, {})   (local dir already pins the revision by bytes)
    """
    if getattr(args, "resume_from", ""):
        ckpt_dir = args.resume_from
        # The checkpoint must carry the HF config/tokenizer locally so we can
        # rebuild the skeleton without re-resolving the mutable hub id.
        if not os.path.exists(os.path.join(ckpt_dir, "config.json")):
            raise SystemExit(
                f"RESUME FAILED: {ckpt_dir}/config.json absent -- exact resume "
                f"requires the checkpoint's own HF config (manifest-protected); "
                f"re-resolving {args.init!r} from the hub is not permitted"
            )
        return ckpt_dir, {}
    kwargs: dict = {}
    if getattr(args, "init_revision", None):
        kwargs["revision"] = args.init_revision
    return args.init, kwargs


def validate_export_only_args(args) -> None:
    """Fail closed unless export-only is an exact-resume BF16 export.

    Export-only exists for a preregistered early-stop checkpoint that is already
    durable but was saved before the normal end-of-run HF gather.  It must never
    become a second training path: the mode requires an exact resume and the
    existing final-export flag, then main() returns immediately after rewriting
    the same step with ``hf_export/`` included.
    """
    if not bool(getattr(args, "export_only", False)):
        return
    if not getattr(args, "resume_from", ""):
        raise SystemExit(
            "--export-only requires --resume-from; fresh-model export is forbidden")
    if not bool(getattr(args, "export_final_hf", False)):
        raise SystemExit(
            "--export-only requires --export-final-hf")


# ──────────────────────────────────────────────────────────────────────────────
# main
# ──────────────────────────────────────────────────────────────────────────────


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--expect-sha", default="")
    ap.add_argument("--init", default="Qwen/Qwen3-8B")
    ap.add_argument("--init-revision", default=None,
                    help="Pinned HF revision (commit sha / tag) of the base "
                         "model.  Recorded in the cursor and enforced on "
                         "resume so a mutable tag cannot silently change the "
                         "base weights between save and resume.")
    ap.add_argument("--resume-from", default="")
    ap.add_argument("--out", required=True)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--global-batch", type=int, default=128)
    ap.add_argument("--micro-batch", type=int, default=8)
    ap.add_argument("--max-len", type=int, default=2048)
    ap.add_argument("--save-every", type=int, default=600)
    ap.add_argument(
        "--keep-checkpoints", type=int, default=0,
        help="retain only the newest N complete guest checkpoints (0 keeps all); "
             "in-flight/incomplete directories are never pruned")
    ap.add_argument("--max-steps", type=int, default=0,
                    help="stop after N optimizer steps (smoke runs)")
    ap.add_argument("--lora-rank", type=int, default=0,
                    help="0 = full-param; N = LoRA rank N on every linear "
                         "projection incl. lm_head (alpha=N, dropout 0, "
                         "base frozen) -- prereg step-2 amendment")
    ap.add_argument(
        "--export-final-hf", action="store_true",
        help="gather the final FSDP checkpoint to BF16 Hugging Face "
             "safetensors inside hf_export/ before final DONE")
    ap.add_argument(
        "--export-only", action="store_true",
        help="restore an exact checkpoint and write the same step with "
             "hf_export/; performs zero data iterations and optimizer steps")
    args = ap.parse_args()
    # Expose derived attributes used by compatibility checks
    args.betas = [0.9, 0.95]
    args.weight_decay = 0.0
    validate_export_only_args(args)

    dist.init_process_group("nccl")
    rank, world = dist.get_rank(), dist.get_world_size()
    torch.cuda.set_device(rank % torch.cuda.device_count())
    device = torch.device("cuda", rank % torch.cuda.device_count())

    accum = args.global_batch // (world * args.micro_batch)
    assert accum * world * args.micro_batch == args.global_batch, \
        "global batch must divide by world*micro"

    data_sha = sha256_file(args.data)
    if args.expect_sha and data_sha != args.expect_sha:
        raise SystemExit(f"CORPUS IDENTITY FAILURE: sha256 {data_sha[:16]} != "
                         f"expected {args.expect_sha[:16]} -- refusing to train")

    from transformers import (AutoConfig, AutoModelForCausalLM, AutoTokenizer)
    from transformers.models.qwen3.modeling_qwen3 import Qwen3DecoderLayer

    is_resume = bool(args.resume_from)
    base_src, hf_kwargs = resolve_model_source(args)
    tokenizer = AutoTokenizer.from_pretrained(base_src, **hf_kwargs)
    config = AutoConfig.from_pretrained(base_src, **hf_kwargs)

    if is_resume:
        # Exact resume: instantiate the skeleton from the checkpoint's own
        # config (manifest-protected).  Weights are applied later from DCP
        # shards, so we do NOT fetch base weights from the hub here.
        if rank == 0:
            print(f"[init] resume: building model skeleton from checkpoint "
                  f"config {base_src} (weights come from DCP)", flush=True)
        model = AutoModelForCausalLM.from_config(config,
                                                 torch_dtype=torch.float32)
    else:
        if rank == 0:
            rev = hf_kwargs.get("revision")
            print(f"[init] loading {base_src} "
                  f"(revision={rev!r}, fp32 master weights)", flush=True)
        model = AutoModelForCausalLM.from_pretrained(
            base_src, torch_dtype=torch.float32, **hf_kwargs)
    model.config.use_cache = False
    model.gradient_checkpointing_enable()

    if args.lora_rank:
        from peft import LoraConfig, get_peft_model
        target = sorted({
            name.rsplit(".", 1)[-1]
            for name, mod in model.named_modules()
            if isinstance(mod, torch.nn.Linear)
        })
        if rank == 0:
            print(f"[lora] rank {args.lora_rank} alpha {args.lora_rank} "
                  f"targets {target}", flush=True)
        model = get_peft_model(model, LoraConfig(
            r=args.lora_rank, lora_alpha=args.lora_rank, lora_dropout=0.0,
            bias="none", task_type="CAUSAL_LM", target_modules=target))
        model.enable_input_require_grads()

    model = FSDP(
        model,
        auto_wrap_policy=functools.partial(
            transformer_auto_wrap_policy,
            transformer_layer_cls={Qwen3DecoderLayer}),
        mixed_precision=MixedPrecision(param_dtype=torch.bfloat16,
                                       reduce_dtype=torch.float32),
        device_id=device,
        use_orig_params=True,
    )
    opt = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=args.lr, betas=(0.9, 0.95), weight_decay=0.0)

    # Constant LR scheduler (LambdaLR with identity lambda = constant schedule).
    # Calling scheduler.step() after each optimizer step keeps last_epoch in
    # sync with the optimizer step count so state_dict() is exact-resumable.
    scheduler = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda=lambda _: 1.0)

    # Load corpus and resolve row count (needed for compatibility check)
    ds = JsonlSFT(args.data, tokenizer, args.max_len)
    args._data_n_rows = len(ds)

    start_rows = 0
    start_step = 0
    if args.resume_from:
        start_step, start_rows = load_ckpt(
            model, opt, scheduler, args.resume_from, args,
            data_sha, rank, world)

    view = Subset(ds, range(start_rows, len(ds)))
    sampler = DistributedSampler(view, shuffle=False, drop_last=True)
    pad_id = tokenizer.pad_token_id or tokenizer.eos_token_id
    dl = DataLoader(view, batch_size=args.micro_batch, sampler=sampler,
                    num_workers=4,
                    collate_fn=functools.partial(collate, pad_id=pad_id))

    total_steps = start_step + len(view) // args.global_batch
    step, rows_consumed = start_step, start_rows
    tok_seen, t0, ema = 0, time.time(), None
    model.train()
    micro, opt_loss = 0, 0.0
    status_path = f"{args.out}/status.json"
    os.makedirs(args.out, exist_ok=True)
    if rank == 0:
        for marker in ("TRAINING_DONE", "FAILED"):
            try:
                os.remove(os.path.join(args.out, marker))
            except FileNotFoundError:
                pass

    watchdog = WatchdogThread(rank=rank, out_dir=args.out)
    final_export_started = None
    last_ex_per_h = None
    last_tok_per_h = None

    if args.export_only:
        final_export_started = time.time()
        if rank == 0:
            write_json_atomic(
                status_path,
                {"step": start_step, "total_steps": start_step,
                 "rows_consumed": start_rows,
                 "phase": "exporting_final_hf",
                 "export_started": final_export_started,
                 "ex_per_h": None, "tok_per_h": None,
                 "updated": time.time()})
        dist.barrier()
        save_ckpt(model, opt, scheduler, tokenizer, config,
                  args.out, start_step, start_rows,
                  data_sha, len(ds), args, rank, world, export_hf=True)
        dist.barrier()
        watchdog.stop()
        if rank == 0:
            write_json_atomic(
                status_path,
                {"step": start_step, "total_steps": start_step,
                 "rows_consumed": start_rows, "completed": True,
                 "phase": "awaiting_final_relay",
                 "export_started": final_export_started,
                 "ex_per_h": None, "tok_per_h": None,
                 "updated": time.time()})
            done_tmp = os.path.join(args.out, ".TRAINING_DONE.tmp")
            open(done_tmp, "w").close()
            os.replace(done_tmp, os.path.join(args.out, "TRAINING_DONE"))
            print(f"[export-only] completed step {start_step} with zero "
                  "optimizer steps", flush=True)
        dist.barrier()
        dist.destroy_process_group()
        return

    SAFE_TOKENS = int(os.environ.get("FP_SAFE_TOKENS", "16384"))
    for ids, labels, mask in dl:
        watchdog.touch()
        ids, labels, mask = (x.to(device, non_blocking=True)
                             for x in (ids, labels, mask))
        padded = torch.tensor([ids.shape[0] * ids.shape[1]], device=device)
        dist.all_reduce(padded, op=dist.ReduceOp.MAX)
        splits = 1
        while (ids.shape[0] // splits > 1
               and padded.item() // splits > SAFE_TOKENS):
            splits *= 2
        n = ids.shape[0]
        sub = max(1, n // splits)
        for j in range(0, n, sub):
            out = model(input_ids=ids[j:j + sub],
                        attention_mask=mask[j:j + sub],
                        labels=labels[j:j + sub])
            frac = (min(j + sub, n) - j) / n
            (out.loss * frac / accum).backward()
            opt_loss += out.loss.item() * frac / accum
        tok_seen += int(mask.sum())
        micro += 1

        # Heartbeat: status.json update every N microbatches (independent of
        # optimizer step cadence so checkpointing phases are also covered)
        if rank == 0 and _HEARTBEAT_EVERY > 0 and micro % _HEARTBEAT_EVERY == 0:
            write_json_atomic(
                status_path,
                {"step": step, "total_steps": total_steps,
                 "micro": micro, "updated": time.time()})

        if micro % accum:
            continue

        model.clip_grad_norm_(1.0)
        opt.step()
        scheduler.step()
        opt.zero_grad(set_to_none=True)
        step += 1
        rows_consumed += args.global_batch
        watchdog.touch()

        if rank == 0 and (step % 10 == 0 or step == start_step + 1):
            ema = opt_loss if ema is None else 0.95 * ema + 0.05 * opt_loss
            dt = time.time() - t0
            exh = (rows_consumed - start_rows) / dt * 3600
            tokh = tok_seen * world / dt * 3600
            last_ex_per_h = round(exh)
            last_tok_per_h = round(tokh)
            eta_h = (total_steps - step) * args.global_batch / max(exh, 1)
            print(f"[step {step}/{total_steps}] loss {opt_loss:.4f} "
                  f"(ema {ema:.4f}) {exh:,.0f} ex/h {tokh:,.0f} tok/h "
                  f"ETA {eta_h:.2f}h", flush=True)
            write_json_atomic(
                status_path,
                {"step": step, "total_steps": total_steps,
                 "loss": round(opt_loss, 4),
                 "loss_ema": round(ema, 4),
                 "ex_per_h": last_ex_per_h, "tok_per_h": last_tok_per_h,
                 "rows_consumed": rows_consumed,
                 "eta_hours": round(eta_h, 2),
                 "updated": time.time()})
        opt_loss = 0.0

        if step % args.save_every == 0 or step == total_steps or (
                args.max_steps and step - start_step >= args.max_steps):
            watchdog.touch()
            is_final_export = bool(
                args.export_final_hf and step == total_steps)
            if rank == 0 and is_final_export:
                final_export_started = time.time()
                write_json_atomic(
                    status_path,
                    {"step": step, "total_steps": total_steps,
                     "rows_consumed": rows_consumed,
                     "phase": "exporting_final_hf",
                     "export_started": final_export_started,
                     "ex_per_h": last_ex_per_h,
                     "tok_per_h": last_tok_per_h,
                     "updated": time.time()})
            dist.barrier()
            save_ckpt(model, opt, scheduler, tokenizer, config,
                      args.out, step, rows_consumed,
                      data_sha, len(ds), args, rank, world,
                      export_hf=is_final_export)
            if rank == 0 and args.keep_checkpoints:
                removed = prune_complete_checkpoints(
                    args.out, args.keep_checkpoints)
                for path in removed:
                    print(f"[ckpt] pruned old local {path}", flush=True)
            dist.barrier()
            watchdog.touch()
            if args.max_steps and step - start_step >= args.max_steps:
                break
            if step == total_steps:
                break

    if step % args.save_every and not (args.max_steps
                                       and step - start_step >= args.max_steps):
        watchdog.touch()
        dist.barrier()
        save_ckpt(model, opt, scheduler, tokenizer, config,
                  args.out, step, rows_consumed,
                  data_sha, len(ds), args, rank, world,
                  export_hf=bool(
                      args.export_final_hf and step == total_steps))
        if rank == 0 and args.keep_checkpoints:
            removed = prune_complete_checkpoints(
                args.out, args.keep_checkpoints)
            for path in removed:
                print(f"[ckpt] pruned old local {path}", flush=True)
        dist.barrier()

    watchdog.stop()
    if rank == 0:
        completed = step >= total_steps
        write_json_atomic(
            status_path,
            {"step": step, "total_steps": total_steps,
             "rows_consumed": rows_consumed, "completed": completed,
             "phase": (
                 "awaiting_final_relay"
                 if completed and args.export_final_hf else "complete"),
             "export_started": final_export_started,
             "ex_per_h": last_ex_per_h,
             "tok_per_h": last_tok_per_h,
             "updated": time.time()})
        if completed:
            done_tmp = os.path.join(args.out, ".TRAINING_DONE.tmp")
            open(done_tmp, "w").close()
            os.replace(done_tmp, os.path.join(args.out, "TRAINING_DONE"))
        print(f"[done] final step {step}, rows {rows_consumed}", flush=True)
    dist.barrier()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
