"""Unattended experiment loop: launch -> monitor -> evaluate -> stop -> record.

One experiment is a JSON spec in ``chess-trainer/experiments/queue/``. The loop
(hosted by a Lane Runner arm, so a reaped process resumes on the next workflow
restart) takes specs in name order and, for each one:

1. **Launch.** Runs the spec's module as a child process with the spec's env.
2. **Monitor.** Polls the child's run-status document. Spend is metered from
   the ladder's live ``scoring_tokens`` counter at the spec's price per million
   tokens, times a safety factor. A stalled status document (no update for
   ``stall_minutes``) counts as a hang.
3. **Stop.** The child is terminated when the metered spend reaches the
   spec's cap, when the global mission ledger would exceed its ceiling, when
   it stalls, or when its wall-clock limit is reached.
4. **Evaluate and record.** The child's result file, the stop reason and the
   metered spend are written to ``experiments/results/<name>.json``. The spend
   is appended to the mission ledger, and the spec moves to ``done/``.

Nothing here can launch work whose cost is unbounded: a spec without a
positive ``cap_usd`` is rejected before launch, and the cap is reserved
against the ledger ceiling before the child starts.
"""
from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent          # chess-trainer/
WORKSPACE = ROOT.parent
EXP = ROOT / "experiments"
QUEUE = EXP / os.environ.get("EXPERIMENT_QUEUE", "queue")  # one queue per runner
DONE, RESULTS = EXP / "done", EXP / "results"
LEDGER = ROOT / "docs" / "research" / "plateau_mission" / "spend_ledger.jsonl"
CEILING_USD = float(os.environ.get("MISSION_CEILING_USD", "900"))  # $100 shutdown margin under $1,000
POLL = float(os.environ.get("EXPERIMENT_POLL_SECONDS", "30"))


def _now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def ledger_total() -> float:
    """Committed spend: settled amounts where present, else the reservation."""
    total = 0.0
    if LEDGER.exists():
        for line in LEDGER.read_text().splitlines():
            if line.strip():
                row = json.loads(line)
                total += float(row.get("settled_usd", row.get("reserved_usd", 0.0)))
    return total


def _append_ledger(row: dict) -> None:
    LEDGER.parent.mkdir(parents=True, exist_ok=True)
    with LEDGER.open("a") as f:
        f.write(json.dumps(row, sort_keys=True) + "\n")


def _status(run_id: str) -> dict:
    try:
        return json.loads((ROOT / "artifacts" / "runs" / f"{run_id}.json").read_text())
    except (FileNotFoundError, json.JSONDecodeError):
        return {}


def _write(path: Path, doc: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(doc, indent=2, sort_keys=True) + "\n")
    tmp.replace(path)


def run_one(spec_path: Path) -> dict:
    spec = json.loads(spec_path.read_text())
    name = spec["name"]
    cap = float(spec.get("cap_usd", 0))
    if cap <= 0:
        raise SystemExit(f"{name}: refusing a spec without a positive cap_usd")
    price = float(spec.get("usd_per_million_tokens", 0.0))
    factor = float(spec.get("safety_factor", 1.5))
    run_id = spec["env"]["RUN_ID"]
    committed = ledger_total()
    if committed + cap > CEILING_USD:
        result = {"name": name, "stop_reason": "refused_budget", "committed_usd": committed,
                  "cap_usd": cap, "ceiling_usd": CEILING_USD, "finished_at": _now()}
        _write(RESULTS / f"{name}.json", result)
        spec_path.replace(DONE / spec_path.name)
        return result

    print(f"[loop] launch {name} (cap ${cap:.2f}; ledger ${committed:.2f}/{CEILING_USD:.0f})", flush=True)
    env = dict(os.environ, PYTHONPATH=str(ROOT), **{k: str(v) for k, v in spec["env"].items()})
    started = time.time()
    child = subprocess.Popen([sys.executable, "-u", "-m", spec["module"]], cwd=str(WORKSPACE),
                             env=env, start_new_session=True)
    stop_reason, metered = None, 0.0
    wall_limit = float(spec.get("max_hours", 24)) * 3600
    stall = float(spec.get("stall_minutes", 30)) * 60
    while child.poll() is None:
        time.sleep(POLL)
        st = _status(run_id)
        tokens = float(st.get("scoring_tokens") or 0)
        # GPU controllers report their own bounded spend (hours x price) directly.
        metered = max(tokens * price / 1e6 * factor, float(st.get("metered_usd") or 0))
        age = time.time() - float(st.get("updated_ts") or started)
        if metered >= cap:
            stop_reason = "cap_reached"
        elif committed + metered > CEILING_USD:
            stop_reason = "mission_ceiling"
        elif age > stall and time.time() - started > stall:
            stop_reason = "stalled"
        elif time.time() - started > wall_limit:
            stop_reason = "wall_clock"
        if stop_reason:
            print(f"[loop] stopping {name}: {stop_reason}", flush=True)
            os.killpg(child.pid, signal.SIGTERM)
            try:
                child.wait(timeout=60)
            except subprocess.TimeoutExpired:
                os.killpg(child.pid, signal.SIGKILL)
            break
    rc = child.wait()
    st = _status(run_id)
    metered = max(metered, float(st.get("scoring_tokens") or 0) * price / 1e6 * factor,
                  float(st.get("metered_usd") or 0))
    outcome = None
    rp = spec["env"].get("ELO_RESULT_PATH") or spec["env"].get("RESULT_PATH")
    if rp and (WORKSPACE / rp).exists():
        outcome = json.loads((WORKSPACE / rp).read_text())
    result = {
        "name": name, "hypothesis": spec.get("hypothesis"), "exit_code": rc,
        "stop_reason": stop_reason or ("completed" if rc == 0 else "child_failed"),
        "run_state": st.get("state"), "error": st.get("error"),
        "metered_usd": round(metered, 2), "cap_usd": cap,
        "wall_hours": round((time.time() - started) / 3600, 2),
        "rating": (outcome or {}).get("display") or (outcome or {}).get("elo"),
        "result": outcome, "finished_at": _now(),
    }
    if outcome and spec.get("compare_to"):
        # Evaluation step: gain vs the named baseline result, with the frozen
        # bootstrap interval, so a finished run lands with its verdict.
        base = WORKSPACE / spec["compare_to"]
        if base.exists():
            from chess_trainer.ladder_gain import gain

            result["gain_vs_baseline"] = gain(outcome, json.loads(base.read_text()))
            result["baseline"] = spec["compare_to"]
        else:
            result["gain_vs_baseline"] = f"baseline missing: {spec['compare_to']}"
    _write(RESULTS / f"{name}.json", result)
    _append_ledger({"ts": _now(), "item": name, "provider": spec.get("provider", "none"),
                    "settled_usd": round(metered, 2), "basis": "metered tokens x price x safety factor"})
    spec_path.replace(DONE / spec_path.name)
    print(f"[loop] {name}: {result['stop_reason']}, rating {result['rating']}, ${metered:.2f}", flush=True)
    return result


def main() -> int:
    for d in (QUEUE, DONE, RESULTS):
        d.mkdir(parents=True, exist_ok=True)
    arm = os.environ.get("LANE_ARM_FILE")
    while True:
        specs = sorted(QUEUE.glob("*.json"))
        if not specs:
            print("[loop] queue empty -- done", flush=True)
            return 0
        if arm and not Path(arm).exists():
            return 4
        # A spec may name files it needs (e.g. a checkpoint another queue is
        # training). The queue keeps its order: wait for the head spec.
        need = [r for r in json.loads(specs[0].read_text()).get("requires", [])
                if not (WORKSPACE / r).exists()]
        if need:
            print(f"[loop] {specs[0].stem} waiting for {need}", flush=True)
            time.sleep(max(POLL, 120))
            continue
        run_one(specs[0])


if __name__ == "__main__":
    raise SystemExit(main())
