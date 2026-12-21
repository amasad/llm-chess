"""
train_lane_probe -- does CONCURRENT training actually scale on our provider?
============================================================================

Task #465, step 1. Parallel arm training is only worth building if two
training runs at once actually finish faster than the same two runs back to
back. Prior work found the provider *latency*-bound rather than capacity-bound
(pipelining one run's calls 3->12 deep bought ~4.5x), which predicts that
independent runs should overlap well -- but "predicts" is not "measured", and
the whole point of this probe is to replace a guess with a number.

PRE-REGISTERED BAR (written before any run; do not edit after seeing results)
----------------------------------------------------------------------------
Metric: AGGREGATE throughput = (total examples trained across lanes) /
(wall-clock from the first lane's first step to the last lane's last step),
in examples/hour. Per-lane throughput is reported too, but the decision is
made on the aggregate, because that is what a campaign's wall-clock feels.

* Two lanes must reach **>= 1.5x** the one-lane aggregate to justify a default
  cap of 2. (A perfect scale-up is 2.0x; 1.5x means concurrency wins clearly
  while leaving room for the provider's own jitter. Below that, the arms are
  mostly queueing behind each other and serial is honest.)
* Three lanes must reach **>= 1.25x the two-lane aggregate** to raise the
  default to 3. Otherwise the cap stays at 2 even if 3 lanes is not *worse*:
  extra concurrency that buys nothing only adds failure surface.
* If two lanes do not clear their bar, ``TRAIN_LANES`` stays at **1** and the
  measured verdict is the deliverable (the task's stated out-of-scope
  outcome).
* Guard against a degenerate read: if a lane's own throughput at 2 lanes falls
  below **40%** of its one-lane throughput, note it -- the arms are fighting,
  and a campaign would see distorted per-arm timing even if the aggregate
  looks fine.

What one lane does
------------------
The same shape of work the real trainer does, minus everything that is not
provider throughput: build ``batch`` datums of fixed length, submit
``forward_backward`` + ``optim_step``, and keep ``SFT_PIPELINE_DEPTH`` batches
in flight (an unpipelined probe measures round-trip latency instead of
throughput and can even invert the ranking). Client creation and tokenizer
fetch happen before the clock starts. Synthetic fixed-length token ids are
used on purpose: every lane then does *identical* work, so a difference
between phases is the provider, not the data.

Run::

    PYTHONPATH=chess-trainer python -m chess_trainer.train_lane_probe

Env:
  PROBE_STEPS        optimizer steps per lane      (default 12)
  PROBE_BATCH        examples per step             (default 32)
  PROBE_PROMPT_TOK   prompt tokens per example     (default 192)
  PROBE_COMP_TOK     completion tokens per example (default 16)
  PROBE_LANES        lane counts to test           (default 1,2,3)

Each phase's numbers are persisted under ``docs/research/.probe/`` as soon as
it finishes, and every invocation re-reads whatever phases already exist
before applying the bar. So the phases can be run one per command
(``PROBE_LANES=1``, then ``2``, then ``3``) -- which is how they get run here,
because a detached long-running probe gets silently reaped.
"""

from __future__ import annotations

import json
import os
import random
import subprocess
import sys
import time
from collections import deque

RESEARCH = os.path.normpath(os.path.join(
    os.path.dirname(__file__), "..", "docs", "research"))
REPORT_JSON = os.path.join(RESEARCH, "train_lane_probe.json")

# The bar, in machine-checkable form. Kept next to the prose above so a report
# can never quietly disagree with what was pre-registered.
BAR = {
    "metric": "aggregate examples/hour across concurrent lanes",
    "two_lane_min_speedup_vs_one": 1.5,
    "three_lane_min_speedup_vs_two": 1.25,
    "per_lane_floor_fraction_at_two": 0.40,
    "fallback_lane_cap_if_unmet": 1,
}


def _env_int(name: str, default: int) -> int:
    raw = os.environ.get(name)
    return int(raw) if raw and raw.strip() else default


# --------------------------------------------------------------------------- #
# One lane
# --------------------------------------------------------------------------- #
def run_lane(out_path: str) -> dict:
    """Train a fixed synthetic job and report this lane's throughput."""
    from chess_trainer.config import CONFIG
    from chess_trainer.tinker_io import (await_future, build_sft_datum_from_ids,
                                         make_training_client, types)

    steps = _env_int("PROBE_STEPS", 12)
    batch = _env_int("PROBE_BATCH", 32)
    p_tok = _env_int("PROBE_PROMPT_TOK", 192)
    c_tok = _env_int("PROBE_COMP_TOK", 16)
    depth = max(1, CONFIG.sft_pipeline_depth)

    rng = random.Random(0)
    vocab = 100_000
    datums = [
        build_sft_datum_from_ids([rng.randrange(1, vocab) for _ in range(p_tok)],
                                 [rng.randrange(1, vocab) for _ in range(c_tok)])
        for _ in range(batch)
    ]
    adam = types.AdamParams(learning_rate=1e-5, beta1=0.9, beta2=0.95, eps=1e-8)

    setup_t0 = time.time()
    client = make_training_client(CONFIG)
    client.get_tokenizer()            # the shared cache the parent pre-warms
    setup_secs = time.time() - setup_t0

    pending: deque = deque()
    t0 = time.time()
    first_step_done: float | None = None
    for step in range(steps):
        fb = client.forward_backward(datums, loss_fn="cross_entropy")
        opt = client.optim_step(adam)
        pending.append((step, fb, opt))
        while len(pending) >= depth:
            i, f, o = pending.popleft()
            await_future(f, "forward_backward")
            await_future(o, "optim_step")
            if first_step_done is None:
                first_step_done = time.time()
    while pending:
        i, f, o = pending.popleft()
        await_future(f, "forward_backward")
        await_future(o, "optim_step")
        if first_step_done is None:
            first_step_done = time.time()
    secs = time.time() - t0

    examples = steps * batch
    tokens = examples * (p_tok + c_tok)
    rec = {
        "pid": os.getpid(),
        "steps": steps, "batch": batch, "pipeline_depth": depth,
        "tokens_per_example": p_tok + c_tok,
        "setup_secs": round(setup_secs, 1),
        "train_secs": round(secs, 2),
        "examples": examples,
        "tokens": tokens,
        "examples_per_hour": round(examples / (secs / 3600.0)),
        "tokens_per_hour": round(tokens / (secs / 3600.0)),
        "started_ts": t0,
        "finished_ts": t0 + secs,
    }
    with open(out_path, "w") as f:
        json.dump(rec, f, indent=2)
    print(f"[lane] {rec['examples_per_hour']:,} ex/h "
          f"({rec['train_secs']}s for {examples} examples, setup "
          f"{rec['setup_secs']}s)")
    return rec


# --------------------------------------------------------------------------- #
# The probe
# --------------------------------------------------------------------------- #
def _phase(n: int, tmpdir: str) -> dict:
    """Run ``n`` lanes at once; return the phase's per-lane + aggregate numbers."""
    outs = [os.path.join(tmpdir, f"lane_{n}_{i}.json") for i in range(n)]
    logs = [os.path.join(tmpdir, f"lane_{n}_{i}.log") for i in range(n)]
    procs = []
    print(f"\n--- phase: {n} concurrent lane(s) ---", flush=True)
    t0 = time.time()
    for out, log in zip(outs, logs):
        fh = open(log, "w")
        procs.append((subprocess.Popen(
            [sys.executable, "-u", "-m", "chess_trainer.train_lane_probe",
             "--worker", out],
            stdout=fh, stderr=subprocess.STDOUT), fh))
    for p, fh in procs:
        rc = p.wait()
        fh.close()
        if rc != 0:
            tail = open(fh.name).read()[-1500:]
            raise SystemExit(f"probe lane exited {rc}:\n{tail}")
    phase_secs = time.time() - t0

    lanes = [json.load(open(o)) for o in outs]
    # Aggregate over the CONCURRENT window: first lane's start to last lane's
    # finish. (Using each lane's own seconds would flatter concurrency by
    # ignoring the stagger.)
    span = max(l["finished_ts"] for l in lanes) - min(l["started_ts"] for l in lanes)
    examples = sum(l["examples"] for l in lanes)
    tokens = sum(l["tokens"] for l in lanes)
    rec = {
        "lanes": n,
        "phase_wall_secs": round(phase_secs, 2),
        "concurrent_span_secs": round(span, 2),
        "aggregate_examples_per_hour": round(examples / (span / 3600.0)),
        "aggregate_tokens_per_hour": round(tokens / (span / 3600.0)),
        "per_lane_examples_per_hour": [l["examples_per_hour"] for l in lanes],
        "mean_lane_examples_per_hour": round(
            sum(l["examples_per_hour"] for l in lanes) / n),
        "mean_setup_secs": round(sum(l["setup_secs"] for l in lanes) / n, 1),
    }
    print(f"    aggregate {rec['aggregate_examples_per_hour']:,} ex/h over "
          f"{rec['concurrent_span_secs']}s; per-lane "
          f"{rec['per_lane_examples_per_hour']}", flush=True)
    # PROBE_SUFFIX marks a REPEAT of a phase (an ordering control). Suffixed
    # records are reported but never scored -- the bar is applied to one
    # canonical measurement per lane count.
    suffix = os.environ.get("PROBE_SUFFIX", "")
    rec["repeat"] = bool(suffix)
    with open(os.path.join(tmpdir, f"phase_{n}{suffix}.json"), "w") as f:
        json.dump(rec, f, indent=2)
    return rec


def _load_phases(tmpdir: str) -> tuple[dict[int, dict], list[dict]]:
    """Phases measured by earlier invocations (one phase per command).

    Returns ``(scored, repeats)`` -- ``phase_<n>.json`` is the canonical
    measurement for ``<n>`` lanes; ``phase_<n><suffix>.json`` is a repeat kept
    as a control.
    """
    scored: dict[int, dict] = {}
    repeats: list[dict] = []
    for name in sorted(os.listdir(tmpdir)) if os.path.isdir(tmpdir) else []:
        if not (name.startswith("phase_") and name.endswith(".json")):
            continue
        rec = json.load(open(os.path.join(tmpdir, name)))
        stem = name[len("phase_"):-len(".json")]
        (scored.__setitem__(int(rec["lanes"]), rec) if stem.isdigit()
         else repeats.append(rec))
    return scored, repeats


def verdict(phases: dict[int, dict]) -> dict:
    """Apply the pre-registered bar to the measured phases."""
    one, two, three = phases.get(1), phases.get(2), phases.get(3)
    out: dict = {"bar": BAR}
    if not (one and two):
        out["lane_cap"] = BAR["fallback_lane_cap_if_unmet"]
        out["reason"] = "the 1- and 2-lane phases are both required"
        return out

    s2 = two["aggregate_examples_per_hour"] / one["aggregate_examples_per_hour"]
    out["two_lane_speedup"] = round(s2, 2)
    per_lane_floor = (min(two["per_lane_examples_per_hour"])
                      / one["mean_lane_examples_per_hour"])
    out["two_lane_worst_lane_fraction"] = round(per_lane_floor, 2)
    out["two_lane_lanes_fighting"] = per_lane_floor < BAR[
        "per_lane_floor_fraction_at_two"]

    if s2 < BAR["two_lane_min_speedup_vs_one"]:
        out["lane_cap"] = BAR["fallback_lane_cap_if_unmet"]
        out["reason"] = (
            f"two lanes reached {s2:.2f}x aggregate, below the pre-registered "
            f"{BAR['two_lane_min_speedup_vs_one']}x bar -- concurrent training "
            "does not scale on this provider, so the cap stays serial")
        return out

    out["lane_cap"] = 2
    out["reason"] = (f"two lanes reached {s2:.2f}x aggregate throughput, "
                     f"clearing the {BAR['two_lane_min_speedup_vs_one']}x bar")
    if three:
        s3 = (three["aggregate_examples_per_hour"]
              / two["aggregate_examples_per_hour"])
        out["three_lane_speedup_vs_two"] = round(s3, 2)
        if s3 >= BAR["three_lane_min_speedup_vs_two"]:
            out["lane_cap"] = 3
            out["reason"] += (f"; three lanes added another {s3:.2f}x, clearing "
                              f"{BAR['three_lane_min_speedup_vs_two']}x")
        else:
            out["reason"] += (f"; three lanes added only {s3:.2f}x (bar "
                              f"{BAR['three_lane_min_speedup_vs_two']}x), so "
                              "the default stays at 2")
    return out


def main() -> None:
    if len(sys.argv) > 2 and sys.argv[1] == "--worker":
        run_lane(sys.argv[2])
        return

    from chess_trainer import train_lanes

    counts = [int(t) for t in
              os.environ.get("PROBE_LANES", "1,2,3").split(",") if t.strip()]
    tmpdir = os.path.join(RESEARCH, ".probe")
    os.makedirs(tmpdir, exist_ok=True)

    print("=" * 78)
    print("CONCURRENT-TRAINING PROBE (task #465)")
    print(f"  bar: {json.dumps(BAR)}")
    print(f"  phases: {counts} lanes; "
          f"{_env_int('PROBE_STEPS', 12)} steps x {_env_int('PROBE_BATCH', 32)} "
          "examples per lane")
    print("=" * 78, flush=True)

    # Warm the shared tokenizer cache ONCE, before any fan-out: cold
    # concurrent lanes would otherwise race N identical fetches, and the
    # 1-lane phase would look artificially good by comparison.
    train_lanes.warm_tokenizer()

    for n in counts:
        _phase(n, tmpdir)
    phases, repeats = _load_phases(tmpdir)
    phases = dict(sorted(phases.items()))
    report = {
        "task": 465,
        "bar_preregistered": BAR,
        "job": {"steps": _env_int("PROBE_STEPS", 12),
                "batch": _env_int("PROBE_BATCH", 32),
                "prompt_tokens": _env_int("PROBE_PROMPT_TOK", 192),
                "completion_tokens": _env_int("PROBE_COMP_TOK", 16)},
        "phases": {str(k): v for k, v in phases.items()},
        "repeats": repeats,
        "verdict": verdict(phases),
    }
    os.makedirs(RESEARCH, exist_ok=True)
    with open(REPORT_JSON, "w") as f:
        json.dump(report, f, indent=2, allow_nan=False)
        f.write("\n")

    v = report["verdict"]
    print("\n" + "=" * 78)
    print(f"  phases on record: {sorted(phases)}")
    for n, p in phases.items():
        print(f"  {n} lane(s): {p['aggregate_examples_per_hour']:>8,} ex/h "
              f"aggregate | per-lane {p['per_lane_examples_per_hour']}")
    print(f"  VERDICT: TRAIN_LANES={v['lane_cap']} -- {v['reason']}")
    print("=" * 78)
    print(f"[probe] wrote {os.path.relpath(REPORT_JSON, os.getcwd())}")


if __name__ == "__main__":
    main()
