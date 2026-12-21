"""
exact_resume_smoke.py -- on-box exact-resume verification harness (task #571)
=============================================================================

Runs ON the GPU box during the paid smoke.  Proves that a save -> (relay
mirror -> provider termination -> fresh box relay pull) -> fresh-process
resume reproduces BIT-FOR-BIT the trajectory of an uninterrupted run, so the
exact-resume machinery (DCP model + optimizer moments, per-rank RNG,
scheduler, pinned revision, runtime fingerprint) is correct end-to-end.

It exercises the REAL train_fp.save_ckpt / train_fp.load_ckpt code paths on a
deterministic tiny model + tiny AdamW + LambdaLR + fixed data, under a true
2-rank torchrun + FSDP + DCP round trip.  The model is a plain nn.Module (not
HF); a tiny fake config/tokenizer writes deterministic minimal local files so
the save manifest is valid and the fresh box can rehydrate config/tokenizer.

WHY A DEDICATED HARNESS
-----------------------
A 2-rank FSDP + DCP round-trip cannot run in the Replit workspace (no NCCL,
no GPUs).  This harness is the fail-closed check that runs where those
resources exist.  It is intentionally small (a handful of optimizer steps) so
it costs pennies of paid GPU time.

WHAT IT COMPARES
----------------
Two runs from the SAME starting seed, SAME data, SAME config, SAME world size:

  A. UNINTERRUPTED (phase-reference): seed -> build tiny model/opt/sched ->
     train to `interrupt-at` (== K) -> call the REAL save_ckpt at step K ->
     continue uninterrupted to `steps` (== N) -> record post-K losses and full
     parameter + optimizer-moment digests at step N.

  B. RESUMED (phase-resume, FRESH torchrun process): build a FRESH tiny model /
     fresh AdamW / fresh LambdaLR -> call the REAL load_ckpt on the pulled
     checkpoint (step K) -> continue the SAME data cursor to step N -> record
     the same post-K loss sequence + digests at step N.

PASS  iff  loss_A[i] == loss_B[i] for every step i in (K, N]  AND
           param_digest_A == param_digest_B  AND
           opt_digest_A   == opt_digest_B     (exact match, no tolerance).

FAIL CLOSED: any mismatch, any missing artifact, any exception -> exit(1) and a
SMOKE_FAILURE marker is written.  The paid smoke workflow gates promotion on
exit code 0 AND on the evidence bundle being complete (see build_evidence).

MACHINE-READABLE ORCHESTRATION (paid smoke)
-------------------------------------------
The full cross-box sequence the paid smoke must run is emitted as explicit
commands by `orchestration_plan()` (also available via the `plan` subcommand):

  1. box A: phase-reference (produces ckpt_step{K} + reference.json)
  2. relay: mirror ckpt_step{K} to object storage (relay.py mirror)
  3. provider: terminate box A; confirm termination (instance id recorded)
  4. box B: relay pull ckpt_step{K} (relay.py pull)
  5. box B: phase-resume --resume-from <pulled ckpt> (produces resumed.json)
  6. box B: compare (exit 0 required)
  7. box B: evidence (assemble smoke_evidence.json; validated fail-closed)

USAGE (per phase):

  torchrun --nproc_per_node=2 exact_resume_smoke.py phase-reference \\
      --out <smoke_out> --steps 6 --interrupt-at 3 --seed 0

  torchrun --nproc_per_node=2 exact_resume_smoke.py phase-resume \\
      --out <smoke_out> --resume-from <smoke_out>/ckpt_step3 \\
      --steps 6 --seed 0

  python exact_resume_smoke.py compare --out <smoke_out>
  python exact_resume_smoke.py evidence --out <smoke_out> --require ...
  python exact_resume_smoke.py plan --out <smoke_out>

The compare / evidence / plan phases are pure-Python (no torch) and are
unit-testable in the workspace; the training phases require the box.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys


# ──────────────────────────────────────────────────────────────────────────────
# Pure comparison logic (workspace-testable, no torch)
# ──────────────────────────────────────────────────────────────────────────────

REFERENCE_FILE = "reference.json"   # from the uninterrupted run
RESUMED_FILE = "resumed.json"       # from the fresh-process resume
RESULT_FILE = "smoke_result.json"
EVIDENCE_FILE = "smoke_evidence.json"
FAILURE_MARKER = "SMOKE_FAILURE"

# Deterministic smoke model/config identity (recorded in the fake config so a
# resume validates the skeleton it rehydrates).
SMOKE_INIT_ID = "smoke/tiny-linear"
SMOKE_INIT_REVISION = "smoke-rev-0001"

# Fields the evidence bundle must contain to be considered complete.  These map
# directly onto the task's required evidence: instance ids, termination
# confirmation, relayed pointer/hash, runtime fingerprint, losses/digests,
# spend/throughput.
_REQUIRED_EVIDENCE_KEYS = (
    "reference_instance_id",
    "resume_instance_id",
    "termination_confirmed",
    "relayed_pointer",
    "relayed_manifest_sha256",
    "runtime_fingerprint",
    "reference",           # losses + digests from phase-reference
    "resumed",             # losses + digests from phase-resume
    "compare_result",      # the compare_runs() output (must be ok)
    "spend_usd",
    "throughput",
)


def _digest_floats(values) -> str:
    """Deterministic sha256 over a flat sequence of floats (as repr bytes)."""
    h = hashlib.sha256()
    for v in values:
        # repr of a python float round-trips exactly; use it for a stable digest
        h.update(repr(float(v)).encode())
        h.update(b",")
    return h.hexdigest()


def compare_runs(reference: dict, resumed: dict,
                 overlap_start: int) -> dict:
    """Compare an uninterrupted reference run with a resumed run.

    reference / resumed each look like:
      {
        "losses": {step: loss, ...},     # str keys (json) or int
        "param_digest": "<sha256>",
        "opt_digest": "<sha256>",
        "final_step": <int>,
      }

    overlap_start: the first step present in BOTH runs (the resumed run only
    produces losses from the resume point onward).

    Returns a result dict with "ok": bool and diagnostic fields.  Never
    raises; the caller decides how to fail.
    """
    result: dict = {"ok": True, "mismatches": []}

    ref_losses = {int(k): float(v) for k, v in reference.get("losses", {}).items()}
    res_losses = {int(k): float(v) for k, v in resumed.get("losses", {}).items()}

    # Determine the overlap window: steps present in both, >= overlap_start
    overlap = sorted(s for s in ref_losses
                     if s in res_losses and s >= overlap_start)
    if not overlap:
        result["ok"] = False
        result["mismatches"].append(
            f"NO_OVERLAP: no common steps >= {overlap_start} "
            f"(ref={sorted(ref_losses)}, res={sorted(res_losses)})"
        )
        return result

    result["overlap_steps"] = overlap
    for s in overlap:
        if ref_losses[s] != res_losses[s]:
            result["ok"] = False
            result["mismatches"].append(
                f"LOSS_MISMATCH step={s}: ref={ref_losses[s]!r} "
                f"res={res_losses[s]!r}"
            )

    # Digests must match exactly (no tolerance)
    for key in ("param_digest", "opt_digest"):
        rv = reference.get(key)
        sv = resumed.get(key)
        if rv is None or sv is None:
            result["ok"] = False
            result["mismatches"].append(f"MISSING_DIGEST {key}: ref={rv} res={sv}")
        elif rv != sv:
            result["ok"] = False
            result["mismatches"].append(
                f"DIGEST_MISMATCH {key}: ref={str(rv)[:16]}... "
                f"res={str(sv)[:16]}..."
            )

    if reference.get("final_step") != resumed.get("final_step"):
        result["ok"] = False
        result["mismatches"].append(
            f"FINAL_STEP_MISMATCH: ref={reference.get('final_step')} "
            f"res={resumed.get('final_step')}"
        )

    return result


def _write_failure(out_dir: str, reason: str) -> None:
    try:
        os.makedirs(out_dir, exist_ok=True)
        with open(os.path.join(out_dir, FAILURE_MARKER), "w") as f:
            json.dump({"reason": reason}, f)
    except Exception:
        pass


def run_compare(out_dir: str, overlap_start: int) -> int:
    """Load reference/resumed artifacts, compare, write result. Returns exit code."""
    ref_path = os.path.join(out_dir, REFERENCE_FILE)
    res_path = os.path.join(out_dir, RESUMED_FILE)

    for p in (ref_path, res_path):
        if not os.path.exists(p):
            _write_failure(out_dir, f"missing artifact: {p}")
            print(f"[smoke] FAIL: missing {p}", flush=True)
            return 1

    try:
        with open(ref_path) as f:
            reference = json.load(f)
        with open(res_path) as f:
            resumed = json.load(f)
    except (OSError, json.JSONDecodeError) as e:
        _write_failure(out_dir, f"unreadable artifact: {e}")
        print(f"[smoke] FAIL: {e}", flush=True)
        return 1

    # If overlap_start not given, derive it from the reference's interrupt step.
    if overlap_start <= 0:
        overlap_start = int(reference.get("interrupt_at", 0)) + 1

    result = compare_runs(reference, resumed, overlap_start)
    with open(os.path.join(out_dir, RESULT_FILE), "w") as f:
        json.dump(result, f, indent=1)

    if not result["ok"]:
        _write_failure(out_dir, "; ".join(result["mismatches"][:5]))
        print("[smoke] EXACT-RESUME FAIL:", flush=True)
        for m in result["mismatches"]:
            print(f"  {m}", flush=True)
        return 1

    print(f"[smoke] EXACT-RESUME PASS: {len(result['overlap_steps'])} "
          f"overlapping steps + digests match bit-for-bit", flush=True)
    return 0


# ──────────────────────────────────────────────────────────────────────────────
# Evidence bundle (workspace-testable, no torch)
# ──────────────────────────────────────────────────────────────────────────────


def validate_evidence(evidence: dict) -> list[str]:
    """Return a list of problems with the evidence bundle (empty = complete).

    Fail-closed contract: every required key must be present AND non-empty, the
    two instance ids must differ (proving a genuine cross-box resume), the
    termination must be confirmed, and the embedded compare_result must be ok.
    """
    problems: list[str] = []
    if not isinstance(evidence, dict):
        return ["evidence is not a dict"]

    for key in _REQUIRED_EVIDENCE_KEYS:
        if key not in evidence:
            problems.append(f"MISSING: {key}")
            continue
        val = evidence[key]
        if val is None or (isinstance(val, (str, list, dict)) and len(val) == 0):
            problems.append(f"EMPTY: {key}")

    ref_id = evidence.get("reference_instance_id")
    res_id = evidence.get("resume_instance_id")
    if ref_id and res_id and ref_id == res_id:
        problems.append(
            f"SAME_INSTANCE: reference and resume ran on the same instance "
            f"({ref_id!r}) -- a genuine cross-box resume is required"
        )

    if evidence.get("termination_confirmed") is not True:
        problems.append(
            "TERMINATION_NOT_CONFIRMED: termination_confirmed must be true"
        )

    for label in ("reference", "resumed"):
        artifact = evidence.get(label)
        has_losses = isinstance(artifact, dict) and isinstance(
            artifact.get("losses"), (dict, list))
        # `parameter_digest` is retained for older workspace-test fixtures;
        # production exact-resume artifacts use param_digest + opt_digest.
        has_digest = isinstance(artifact, dict) and any(
            isinstance(artifact.get(key), str) and artifact[key]
            for key in ("param_digest", "parameter_digest", "opt_digest")
        )
        if not has_losses or not has_digest:
            problems.append(
                f"{label.upper()}_INVALID: expected structured losses and digest"
            )

    cmp_res = evidence.get("compare_result")
    if not isinstance(cmp_res, dict) or cmp_res.get("ok") is not True:
        problems.append(
            "COMPARE_NOT_OK: embedded compare_result.ok is not true"
        )

    return problems


def build_evidence(out_dir: str, overrides: dict) -> dict:
    """Assemble the smoke evidence bundle from on-disk artifacts + overrides.

    On-disk artifacts (reference.json / resumed.json / smoke_result.json) supply
    losses, digests, runtime fingerprint and the compare result.  Cross-box
    facts that only the launcher knows (instance ids, termination confirmation,
    relayed pointer/hash, spend, throughput) come from *overrides*.

    Does not fail; returns whatever is assembled.  Use validate_evidence() to
    decide completeness.
    """
    evidence: dict = {}

    def _load(name):
        p = os.path.join(out_dir, name)
        if os.path.exists(p):
            try:
                with open(p) as f:
                    return json.load(f)
            except (OSError, json.JSONDecodeError):
                return None
        return None

    reference = _load(REFERENCE_FILE)
    resumed = _load(RESUMED_FILE)
    result = _load(RESULT_FILE)

    if reference is not None:
        evidence["reference"] = reference
        # Runtime fingerprint recorded by phase-reference is authoritative.
        if "runtime_fingerprint" in reference:
            evidence["runtime_fingerprint"] = reference["runtime_fingerprint"]
    if resumed is not None:
        evidence["resumed"] = resumed
    if result is not None:
        evidence["compare_result"] = result

    # Overrides win / fill cross-box facts.
    for k, v in (overrides or {}).items():
        evidence[k] = v

    return evidence


def run_evidence(out_dir: str, overrides: dict, strict: bool = True) -> int:
    """Build + (optionally) validate the evidence bundle. Returns exit code."""
    evidence = build_evidence(out_dir, overrides)
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, EVIDENCE_FILE), "w") as f:
        json.dump(evidence, f, indent=1)

    if not strict:
        print(f"[smoke] evidence written (not validated): "
              f"{os.path.join(out_dir, EVIDENCE_FILE)}", flush=True)
        return 0

    problems = validate_evidence(evidence)
    if problems:
        _write_failure(out_dir, "incomplete evidence: " + "; ".join(problems[:5]))
        print("[smoke] EVIDENCE INCOMPLETE:", flush=True)
        for p in problems:
            print(f"  {p}", flush=True)
        return 1

    print(f"[smoke] evidence complete: {os.path.join(out_dir, EVIDENCE_FILE)}",
          flush=True)
    return 0


# ──────────────────────────────────────────────────────────────────────────────
# Orchestration plan (workspace-testable, no torch)
# ──────────────────────────────────────────────────────────────────────────────


def orchestration_plan(out_dir: str, campaign: str = "fullweight2m",
                       arm: str = "smoke", nproc: int = 2,
                       steps: int = 6, interrupt_at: int = 3,
                       seed: int = 0) -> list[dict]:
    """Return the machine-readable cross-box smoke plan.

    Each entry: {"step": <int>, "where": <str>, "desc": <str>, "cmd": <str>}.
    The launcher executes them in order; every training step runs under
    torchrun with the SAME nproc on both boxes.
    """
    here = "python chess-trainer/gpu_box/exact_resume_smoke.py"
    tr = f"torchrun --nproc_per_node={nproc} " \
         f"chess-trainer/gpu_box/exact_resume_smoke.py"
    relay = "python chess-trainer/gpu_box/relay.py"
    ck = f"ckpt_step{interrupt_at}"
    return [
        {"step": 1, "where": "box_A", "desc": "uninterrupted reference run",
         "cmd": f"{tr} phase-reference --out {out_dir} --steps {steps} "
                f"--interrupt-at {interrupt_at} --seed {seed}"},
        {"step": 2, "where": "workspace_relay",
         "desc": "mirror the interrupt checkpoint to object storage",
         "cmd": f"{relay} relay --campaign {campaign} --arm {arm} "
                f"--host <box_A_ip> --once --keep-local"},
        {"step": 3, "where": "provider",
         "desc": "terminate box A and confirm termination "
                 "(record instance id + confirmation)",
         "cmd": "<provider terminate box_A>  # record reference_instance_id"},
        {"step": 4, "where": "box_B",
         "desc": "relay pull the interrupt checkpoint on the fresh box",
         "cmd": f"{relay} pull --campaign {campaign} --arm {arm} "
                f"--step {interrupt_at} --dest {out_dir}/{ck}"},
        {"step": 5, "where": "box_B",
         "desc": "fresh-process resume to the same final step",
         "cmd": f"{tr} phase-resume --out {out_dir} "
                f"--resume-from {out_dir}/{ck} --steps {steps} --seed {seed}"},
        {"step": 6, "where": "box_B", "desc": "compare (exit 0 required)",
         "cmd": f"{here} compare --out {out_dir}"},
        {"step": 7, "where": "box_B",
         "desc": "assemble + validate evidence bundle (fail-closed)",
         "cmd": f"{here} evidence --out {out_dir} "
                f"--reference-instance-id <A> --resume-instance-id <B> "
                f"--termination-confirmed --relayed-pointer <ptr> "
                f"--relayed-manifest-sha256 <sha> --spend-usd <usd> "
                f"--throughput <tok_per_s>"},
    ]


def run_plan(out_dir: str, **kwargs) -> int:
    plan = orchestration_plan(out_dir, **kwargs)
    print(json.dumps(plan, indent=1), flush=True)
    return 0


# ──────────────────────────────────────────────────────────────────────────────
# Deterministic tiny model / fake config+tokenizer / fixed data (require torch)
# ──────────────────────────────────────────────────────────────────────────────


def _build_torch_bits():
    """Import torch bits lazily so the pure phases stay importable without torch."""
    import torch
    import torch.nn as nn
    return torch, nn


class _FakeConfig:
    """Minimal HF-config-like object with save_pretrained writing a deterministic
    config.json (so save_ckpt's manifest is valid and a resume can rehydrate)."""

    def __init__(self, in_dim: int, hidden: int, vocab: int):
        self.in_dim = in_dim
        self.hidden = hidden
        self.vocab = vocab
        self.model_type = "smoke_tiny_linear"
        self.init_id = SMOKE_INIT_ID
        self.init_revision = SMOKE_INIT_REVISION

    def to_dict(self) -> dict:
        return {"model_type": self.model_type, "in_dim": self.in_dim,
                "hidden": self.hidden, "vocab": self.vocab,
                "init_id": self.init_id, "init_revision": self.init_revision}

    def save_pretrained(self, directory: str) -> None:
        os.makedirs(directory, exist_ok=True)
        with open(os.path.join(directory, "config.json"), "w") as f:
            json.dump(self.to_dict(), f, indent=1, sort_keys=True)

    @classmethod
    def from_pretrained(cls, directory: str) -> "_FakeConfig":
        with open(os.path.join(directory, "config.json")) as f:
            d = json.load(f)
        return cls(d["in_dim"], d["hidden"], d["vocab"])


class _FakeTokenizer:
    """Minimal tokenizer-like object with save_pretrained writing a deterministic
    tokenizer.json. Not used to tokenize (the smoke data is pre-tokenized)."""

    pad_token_id = 0
    eos_token_id = 1

    def save_pretrained(self, directory: str) -> None:
        os.makedirs(directory, exist_ok=True)
        with open(os.path.join(directory, "tokenizer.json"), "w") as f:
            json.dump({"pad_token_id": self.pad_token_id,
                       "eos_token_id": self.eos_token_id,
                       "kind": "smoke_fake_tokenizer"}, f, indent=1,
                      sort_keys=True)


def _make_tiny_model(config, seed: int):
    """Deterministically construct a tiny 2-layer MLP classifier.

    Seeding torch before construction makes the initial weights identical across
    the reference and resume processes (the resume then OVERWRITES them from the
    checkpoint; identical init just means the pre-load skeleton matches).
    """
    torch, nn = _build_torch_bits()
    torch.manual_seed(seed)

    class TinyMLP(nn.Module):
        def __init__(self, in_dim, hidden, vocab):
            super().__init__()
            self.fc1 = nn.Linear(in_dim, hidden)
            self.act = nn.Tanh()
            self.fc2 = nn.Linear(hidden, vocab)

        def forward(self, x, target=None):
            h = self.act(self.fc1(x))
            logits = self.fc2(h)
            loss = None
            if target is not None:
                loss = nn.functional.cross_entropy(logits, target)
            return logits, loss

    return TinyMLP(config.in_dim, config.hidden, config.vocab)


def _fixed_data(config, seed: int, n_rows: int):
    """Deterministic fixed dataset: (features, labels). Same on every process."""
    torch, _ = _build_torch_bits()
    g = torch.Generator().manual_seed(seed + 12345)
    x = torch.randn(n_rows, config.in_dim, generator=g)
    y = torch.randint(0, config.vocab, (n_rows,), generator=g)
    return x, y


def _batch_for_step(x, y, step: int, micro_batch: int, world: int, rank: int):
    """Deterministic contiguous block for optimizer `step` (0-based), rank-strided.

    Mirrors the trainer's file-order contract: each step consumes a contiguous
    block of `global_batch = world*micro_batch` rows; within the block, this
    rank takes a strided slice.  Wraps modulo dataset size so a short smoke can
    run more steps than rows.
    """
    global_batch = world * micro_batch
    n = x.shape[0]
    start = (step * global_batch) % n
    idx = [(start + i) % n for i in range(global_batch)]
    rank_idx = idx[rank::world]
    return x[rank_idx], y[rank_idx]


def _param_and_opt_digests(model, opt):
    """Return (param_digest, opt_digest) over all params/optimizer moments.

    Gathers full (unsharded) parameter and optimizer state on rank 0 so the
    digest is world-size-independent.  Requires torch + FSDP.  On non-zero ranks
    the gathered dicts are empty (rank0_only=True) and the digests over empty
    sequences are still deterministic/comparable (only rank 0 records evidence).
    """
    import torch
    from torch.distributed.fsdp import (FullyShardedDataParallel as FSDP,
                                        StateDictType, FullStateDictConfig,
                                        FullOptimStateDictConfig)

    cfg = FullStateDictConfig(offload_to_cpu=True, rank0_only=True)
    ocfg = FullOptimStateDictConfig(offload_to_cpu=True, rank0_only=True)
    with FSDP.state_dict_type(model, StateDictType.FULL_STATE_DICT, cfg, ocfg):
        msd = model.state_dict()
        osd = FSDP.optim_state_dict(model, opt)

    param_vals = []
    for k in sorted(msd.keys()):
        t = msd[k]
        if torch.is_tensor(t):
            param_vals.extend(t.detach().float().flatten().tolist())

    opt_vals = []
    state = osd.get("state", {}) if isinstance(osd, dict) else {}
    for pk in sorted(state.keys(), key=str):
        entry = state[pk]
        for mk in ("exp_avg", "exp_avg_sq"):
            t = entry.get(mk)
            if torch.is_tensor(t):
                opt_vals.extend(t.detach().float().flatten().tolist())

    return _digest_floats(param_vals), _digest_floats(opt_vals)


class _SmokeArgs:
    """Args object satisfying save_ckpt / check_resume_compatibility contracts."""

    def __init__(self, *, lr, global_batch, micro_batch, max_len, data_n_rows):
        self.lr = lr
        self.global_batch = global_batch
        self.micro_batch = micro_batch
        self.max_len = max_len
        self.init = SMOKE_INIT_ID
        self.init_revision = SMOKE_INIT_REVISION
        self.betas = [0.9, 0.95]
        self.weight_decay = 0.0
        self.lora_rank = 0
        self._data_n_rows = data_n_rows


# Fixed smoke hyperparameters (kept tiny; identical across both phases).
_SMOKE_IN_DIM = 16
_SMOKE_HIDDEN = 32
_SMOKE_VOCAB = 8
_SMOKE_ROWS = 64
_SMOKE_MICRO_BATCH = 4
_SMOKE_LR = 1e-2
_SMOKE_DATA_SHA = "smoke" + "0" * 59  # 64-char pseudo sha; identity is fixed


def _run_training_phase(args_ns, is_reference: bool) -> int:
    """Shared torch/FSDP training body for phase-reference and phase-resume.

    Returns an exit code.  Fails closed (writes SMOKE_FAILURE, exit 1) on any
    exception.
    """
    out_dir = args_ns.out
    steps = args_ns.steps
    interrupt_at = args_ns.interrupt_at
    seed = args_ns.seed
    resume_from = args_ns.resume_from

    try:
        import functools

        import torch
        import torch.distributed as dist
        from torch.distributed.fsdp import (FullyShardedDataParallel as FSDP,
                                            MixedPrecision)
        from torch.distributed.fsdp.wrap import size_based_auto_wrap_policy

        import train_fp

        dist.init_process_group("gloo" if not torch.cuda.is_available()
                                else "nccl")
        rank = dist.get_rank()
        world = dist.get_world_size()
        use_cuda = torch.cuda.is_available()
        if use_cuda:
            torch.cuda.set_device(rank % torch.cuda.device_count())
            device = torch.device("cuda", rank % torch.cuda.device_count())
        else:
            device = torch.device("cpu")

        global_batch = world * _SMOKE_MICRO_BATCH
        config = _FakeConfig(_SMOKE_IN_DIM, _SMOKE_HIDDEN, _SMOKE_VOCAB)
        tokenizer = _FakeTokenizer()

        # Seed EVERYTHING deterministically and identically on both phases so an
        # exact resume can reproduce the reference trajectory.
        import random
        random.seed(seed)
        torch.manual_seed(seed)
        if use_cuda:
            torch.cuda.manual_seed_all(seed)

        x, y = _fixed_data(config, seed, _SMOKE_ROWS)
        x, y = x.to(device), y.to(device)

        base_model = _make_tiny_model(config, seed).to(device)

        mp = (MixedPrecision(param_dtype=torch.bfloat16,
                             reduce_dtype=torch.float32)
              if use_cuda else None)
        model = FSDP(
            base_model,
            auto_wrap_policy=functools.partial(
                size_based_auto_wrap_policy, min_num_params=1),
            mixed_precision=mp,
            device_id=device if use_cuda else None,
            use_orig_params=True,
        )
        opt = torch.optim.AdamW(
            [p for p in model.parameters() if p.requires_grad],
            lr=_SMOKE_LR, betas=(0.9, 0.95), weight_decay=0.0)
        scheduler = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda=lambda _: 1.0)

        args = _SmokeArgs(lr=_SMOKE_LR, global_batch=global_batch,
                          micro_batch=_SMOKE_MICRO_BATCH, max_len=1,
                          data_n_rows=_SMOKE_ROWS)

        start_step = 0
        if not is_reference:
            if not resume_from:
                _fail(out_dir, rank, "phase-resume requires --resume-from")
                return 1
            start_step, _rows = train_fp.load_ckpt(
                model, opt, scheduler, resume_from, args,
                _SMOKE_DATA_SHA, rank, world)
            if start_step != interrupt_at and interrupt_at:
                # interrupt_at is informational for resume; the true resume point
                # is the checkpoint's own step.
                pass

        losses: dict[int, float] = {}

        def _train_one_step(step_idx: int) -> float:
            model.train()
            bx, by = _batch_for_step(x, y, step_idx, _SMOKE_MICRO_BATCH,
                                     world, rank)
            opt.zero_grad(set_to_none=True)
            _logits, loss = model(bx, by)
            loss.backward()
            opt.step()
            scheduler.step()
            # All-reduce the loss to a world-consistent scalar so both phases
            # record the SAME number regardless of rank.
            lt = loss.detach().float()
            dist.all_reduce(lt, op=dist.ReduceOp.SUM)
            return float(lt.item() / world)

        if is_reference:
            # Train up to the interrupt step, save, then continue to the end.
            for s in range(start_step, steps):
                step_no = s + 1  # 1-based optimizer step
                lval = _train_one_step(s)
                # Record only post-K losses (the overlap window).
                if step_no > interrupt_at:
                    losses[step_no] = lval
                if step_no == interrupt_at:
                    dist.barrier()
                    train_fp.save_ckpt(
                        model, opt, scheduler, tokenizer, config,
                        out_dir, interrupt_at,
                        rows_consumed=interrupt_at * global_batch,
                        data_sha=_SMOKE_DATA_SHA, data_n_rows=_SMOKE_ROWS,
                        args=args, rank=rank, world=world)
                    dist.barrier()
        else:
            # Resume: continue from the checkpoint's step to the same end.
            for s in range(start_step, steps):
                step_no = s + 1
                lval = _train_one_step(s)
                if step_no > start_step:  # every step after resume is in overlap
                    losses[step_no] = lval

        param_digest, opt_digest = _param_and_opt_digests(model, opt)

        if rank == 0:
            artifact = {
                "phase": "reference" if is_reference else "resumed",
                "losses": {str(k): v for k, v in sorted(losses.items())},
                "param_digest": param_digest,
                "opt_digest": opt_digest,
                "final_step": steps,
                "interrupt_at": interrupt_at,
                "start_step": start_step,
                "world_size": world,
                "seed": seed,
                "runtime_fingerprint": train_fp.runtime_fingerprint(),
            }
            name = REFERENCE_FILE if is_reference else RESUMED_FILE
            os.makedirs(out_dir, exist_ok=True)
            with open(os.path.join(out_dir, name), "w") as f:
                json.dump(artifact, f, indent=1)
            print(f"[smoke] wrote {name} "
                  f"(steps {sorted(losses)}, "
                  f"param_digest={param_digest[:12]}...)", flush=True)

        dist.barrier()
        dist.destroy_process_group()
        return 0

    except SystemExit as e:
        _fail(out_dir, getattr(args_ns, "_rank", -1), f"SystemExit: {e}")
        return 1
    except Exception as e:  # noqa: BLE001
        import traceback
        traceback.print_exc()
        _fail(out_dir, getattr(args_ns, "_rank", -1), f"exception: {e}")
        return 1


def _fail(out_dir: str, rank, reason: str) -> None:
    # Only rank 0 (or unknown rank) writes the marker to avoid clobbering.
    if rank in (0, -1, None):
        _write_failure(out_dir, reason)
    print(f"[smoke] FAIL (rank={rank}): {reason}", flush=True)


# ──────────────────────────────────────────────────────────────────────────────
# CLI
# ──────────────────────────────────────────────────────────────────────────────


def _add_train_args(p):
    p.add_argument("--out", required=True)
    p.add_argument("--steps", type=int, required=True)
    p.add_argument("--interrupt-at", type=int, default=0)
    p.add_argument("--resume-from", default="")
    p.add_argument("--seed", type=int, default=0)


def _validate_train_args(args, is_reference: bool) -> str:
    """Return an error string if args are invalid, else empty string."""
    if args.steps <= 0:
        return "--steps must be > 0"
    if is_reference:
        if args.interrupt_at <= 0:
            return "phase-reference requires --interrupt-at > 0"
        if args.interrupt_at >= args.steps:
            return ("phase-reference requires --interrupt-at < --steps "
                    "(need at least one post-checkpoint step to compare)")
    else:
        if not args.resume_from:
            return "phase-resume requires --resume-from"
    return ""


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description="Exact-resume smoke harness")
    sub = ap.add_subparsers(dest="phase", required=True)

    cmp_p = sub.add_parser("compare", help="Compare reference vs resumed (no torch)")
    cmp_p.add_argument("--out", required=True)
    cmp_p.add_argument("--overlap-start", type=int, default=0)

    ref_p = sub.add_parser("phase-reference",
                           help="Uninterrupted reference run (torchrun; box)")
    _add_train_args(ref_p)

    res_p = sub.add_parser("phase-resume",
                           help="Fresh-process resume run (torchrun; box)")
    _add_train_args(res_p)

    ev_p = sub.add_parser("evidence", help="Assemble + validate evidence bundle")
    ev_p.add_argument("--out", required=True)
    ev_p.add_argument("--reference-instance-id", default="")
    ev_p.add_argument("--resume-instance-id", default="")
    ev_p.add_argument("--termination-confirmed", action="store_true")
    ev_p.add_argument("--relayed-pointer", default="")
    ev_p.add_argument("--relayed-manifest-sha256", default="")
    ev_p.add_argument("--spend-usd", type=float, default=None)
    ev_p.add_argument("--throughput", default="")
    ev_p.add_argument("--no-strict", action="store_true",
                      help="write evidence without fail-closed validation")

    plan_p = sub.add_parser("plan", help="Emit the cross-box orchestration plan")
    plan_p.add_argument("--out", required=True)
    plan_p.add_argument("--campaign", default="fullweight2m")
    plan_p.add_argument("--arm", default="smoke")
    plan_p.add_argument("--nproc", type=int, default=2)
    plan_p.add_argument("--steps", type=int, default=6)
    plan_p.add_argument("--interrupt-at", type=int, default=3)
    plan_p.add_argument("--seed", type=int, default=0)

    args = ap.parse_args(argv)

    if args.phase == "compare":
        sys.exit(run_compare(args.out, args.overlap_start))

    if args.phase == "plan":
        sys.exit(run_plan(args.out, campaign=args.campaign, arm=args.arm,
                          nproc=args.nproc, steps=args.steps,
                          interrupt_at=args.interrupt_at, seed=args.seed))

    if args.phase == "evidence":
        overrides = {
            "reference_instance_id": args.reference_instance_id,
            "resume_instance_id": args.resume_instance_id,
            "termination_confirmed": bool(args.termination_confirmed),
            "relayed_pointer": args.relayed_pointer,
            "relayed_manifest_sha256": args.relayed_manifest_sha256,
            "spend_usd": args.spend_usd,
            "throughput": args.throughput,
        }
        sys.exit(run_evidence(args.out, overrides,
                              strict=not args.no_strict))

    # Training phases (box only).
    is_reference = args.phase == "phase-reference"
    err = _validate_train_args(args, is_reference)
    if err:
        _write_failure(args.out, err)
        print(f"[smoke] FAIL: {err}", flush=True)
        sys.exit(2)

    try:
        import torch  # noqa: F401
        _ = torch.__version__
    except Exception:
        _write_failure(args.out,
                       "torch unavailable -- run this phase on the GPU box")
        print("[smoke] FAIL: torch unavailable; run this phase on the box",
              flush=True)
        sys.exit(1)

    sys.exit(_run_training_phase(args, is_reference))


if __name__ == "__main__":
    main()
