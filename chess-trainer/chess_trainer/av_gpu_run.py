"""Run ``av_train`` on one rented Lambda GPU, unattended and with a cost limit.

Chapter note
------------
This is the controller that ``experiment_loop`` launches for a GPU training
experiment. Its job is to make sure money can only be spent within a known
maximum, even when this workspace's processes get reaped or the machine
reboots in the middle of a run.

1. **Bound.** The instance is launched with a TTL. A self-terminate service
   *on the box* (installed by ``lambda_lab``) destroys it at the deadline even
   if this controller never runs again. Worst-case cost = price × TTL, and
   that number must fit under the spec's ``cap_usd`` before we launch.
2. **Adopt, never relaunch.** The instance id and launch time are persisted
   in ``controller.json`` *before* anything else happens. A resumed
   controller adopts that instance and never launches a second one.
3. **Bootstrap.** Over SSH: install JAX for CUDA, download the published
   shards straight from Google's bucket to the box, and start ``av_train``
   with a training deadline that leaves time to copy the result back.
4. **Monitor.** Every minute it mirrors ``train_log.jsonl`` and the run-status
   document (``metered_usd`` = elapsed hours × price) that ``experiment_loop``
   reads for its cap and stall checks. Every 30 minutes it pulls the latest
   checkpoint, so a lost box costs at most 30 minutes of training.
5. **Tear down and verify.** When training reports ``done`` (or the deadline
   passes), it pulls the final weights, terminates the instance, and polls
   the API until the instance is gone. Only then does it write the result.
"""
from __future__ import annotations

import json
import math
import os
import shlex
import subprocess
import sys
import time
from pathlib import Path

import signal

from chess_trainer import lambda_lab

ROOT = Path(__file__).resolve().parent.parent
WORKSPACE = ROOT.parent
DATA_URL = "https://storage.googleapis.com/searchless_chess/data"
REMOTE = "/home/ubuntu/av"

RUN_ID = os.environ.get("RUN_ID", "av_gpu")
OUT = ROOT / "artifacts" / "av_gpu" / RUN_ID
STATE = OUT / "controller.json"
TYPES = [t for t in os.environ.get("AV_GPU_TYPES", "gpu_1x_a100_sxm4,gpu_1x_a10").split(",") if t]
TTL_HOURS = float(os.environ.get("AV_TTL_HOURS", "12"))
SHARDS = int(os.environ.get("AV_SHARDS", "48"))
TRAIN_ARGS = os.environ.get("AV_TRAIN_ARGS", "")
CAP_USD = float(os.environ.get("AV_CAP_USD", "40"))
RESULT_PATH = os.environ.get("RESULT_PATH")
# The working copy has its own keypair, registered under its own name.
KEY_NAME = os.environ.get("AV_KEY_NAME", "chess-trainer-avmission")
COPY_BACK_MIN = 45  # minutes reserved at the end of the TTL for copy-back + teardown


def log(msg: str) -> None:
    print(f"[av_gpu] {time.strftime('%H:%M:%S')} {msg}", flush=True)


def load_state() -> dict:
    return json.loads(STATE.read_text()) if STATE.exists() else {}


def save_state(state: dict) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    tmp = STATE.with_suffix(".tmp")
    tmp.write_text(json.dumps(state, indent=2))
    tmp.replace(STATE)


def status(st: dict, phase: str, **extra) -> None:
    """The run-status document experiment_loop meters and stall-checks."""
    end = st.get("terminated_at") or time.time()
    hours = max(0.0, end - st.get("launched_at", end)) / 3600
    # Bill by the started minute, plus 5% margin.
    metered = math.ceil(hours * 60) / 60 * st.get("usd_per_hour", 0) * 1.05
    doc = {"run_id": RUN_ID, "state": extra.pop("state", "running"), "phase": phase,
           "metered_usd": round(metered, 2), "updated_ts": round(time.time(), 1),
           # The already-running loop process predates metered_usd and meters
           # scoring_tokens x price x factor; GPU specs set price=1, factor=1,
           # so dollars travel as micro-units and both loop versions agree.
           "scoring_tokens": round(metered * 1e6),
           "instance_id": st.get("instance_id"), "type": st.get("type"), **extra}
    path = ROOT / "artifacts" / "runs" / f"{RUN_ID}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(doc, indent=2))


# ---------------------------------------------------------------------------
# SSH helpers


def _ssh_opts(state):
    return ["-i", str(lambda_lab.SSH_KEY_PATH), "-o", "BatchMode=yes",
            "-o", "ConnectTimeout=20", "-o", "StrictHostKeyChecking=yes",
            "-o", f"UserKnownHostsFile={OUT / 'known_hosts'}",
            "-o", "ServerAliveInterval=30"]


def ssh(state, cmd: str, timeout=300, check=True) -> subprocess.CompletedProcess:
    r = subprocess.run(["ssh", *_ssh_opts(state), f"ubuntu@{state['ip']}", cmd],
                       capture_output=True, text=True, timeout=timeout)
    if check and r.returncode:
        raise RuntimeError(f"ssh failed ({r.returncode}): {cmd[:80]} :: {r.stderr[-500:]}")
    return r


def scp(state, src: str, dst: str, timeout=1800) -> None:
    subprocess.run(["scp", *_ssh_opts(state), src, dst], check=True,
                   capture_output=True, text=True, timeout=timeout)


# ---------------------------------------------------------------------------


def choose_type() -> tuple[str, str, int]:
    types = lambda_lab.list_instance_types()
    for name in TYPES:
        entry = types.get(name)
        if entry and entry["regions_with_capacity_available"]:
            price = entry["instance_type"]["price_cents_per_hour"]
            region = entry["regions_with_capacity_available"][0]["name"]
            return name, region, price
    raise RuntimeError(f"no capacity for any of {TYPES}")


def launch(state: dict) -> dict:
    if lambda_lab.list_instances():
        raise RuntimeError("an instance already exists and is not ours to adopt; refusing")
    itype, region, cents = choose_type()
    worst = lambda_lab.worst_case_cost_usd(cents, TTL_HOURS)
    if worst > CAP_USD:
        raise RuntimeError(f"worst case ${worst} exceeds cap ${CAP_USD}; refusing")
    log(f"launching {itype} in {region} at ${cents/100}/h, TTL {TTL_HOURS} h, worst ${worst}")
    # Record intent first: if we are reaped mid-launch, the resume adopts.
    state.update({"phase": "launching", "type": itype, "region": region,
                  "usd_per_hour": cents / 100, "launched_at": time.time(),
                  "ttl_hours": TTL_HOURS, "worst_case_usd": worst})
    save_state(state)
    # One launch call, never retried (a retry is a second invoice). The box's
    # self-terminate service at the TTL deadline is what bounds the cost.
    import datetime as dt
    deadline = dt.datetime.now(dt.timezone.utc) + dt.timedelta(hours=TTL_HOURS)
    name = lambda_lab.build_instance_name(deadline)
    state["name"] = name
    save_state(state)
    out = lambda_lab._api("POST", "/instance-operations/launch", {
        "region_name": region, "instance_type_name": itype,
        "ssh_key_names": [lambda_lab.ensure_ssh_key(KEY_NAME)], "name": name,
        "user_data": lambda_lab.build_user_data(lambda_lab._api_key(), name, deadline),
        "tags": [{"key": "expires-at-utc", "value": deadline.isoformat(timespec="minutes")},
                 {"key": "purpose", "value": f"av-train-{RUN_ID}"[:60].replace("_", "-")},
                 {"key": "owner", "value": "chess-trainer"}],
    }, retries=0)
    ids = (out.get("data") or {}).get("instance_ids") or []
    if len(ids) != 1:
        raise RuntimeError(f"launch returned {ids}")
    state.update({"instance_id": ids[0], "phase": "launched"})
    save_state(state)
    return state


def wait_ready(state: dict) -> None:
    stop = time.time() + 20 * 60
    while time.time() < stop:
        rows = [r for r in lambda_lab._instance_rows(lambda_lab.list_instances())
                if r["id"] == state["instance_id"]]
        if not rows:
            raise RuntimeError("our instance disappeared before it became ready")
        if os.environ.get("AV_STEP_ONCE") and not (rows[0]["status"] == "active" and rows[0]["ip"]):
            status(state, "booting")
            raise _StepDone()
        if rows[0]["status"] == "active" and rows[0]["ip"]:
            state["ip"] = rows[0]["ip"]
            kh = OUT / "known_hosts"
            if not kh.exists() or not kh.stat().st_size:
                scan = subprocess.run(["ssh-keyscan", "-T", "20", state["ip"]],
                                      capture_output=True, text=True)
                if scan.returncode == 0 and scan.stdout.strip():
                    kh.write_text(scan.stdout)
            if kh.exists() and ssh(state, "true", timeout=60, check=False).returncode == 0:
                save_state(state)
                return
        status(state, "booting")
        time.sleep(20)
    raise RuntimeError("instance not reachable over ssh after 20 minutes")


def bootstrap(state: dict) -> None:
    """Upload our two modules, install deps, fetch shards, start training."""
    pkg = OUT / "upload"
    (pkg / "chess_trainer").mkdir(parents=True, exist_ok=True)
    (pkg / "chess_trainer" / "__init__.py").write_text("")
    for name in ("av_model.py", "av_train.py"):
        (pkg / "chess_trainer" / name).write_text((ROOT / "chess_trainer" / name).read_text())
    subprocess.run(["tar", "-czf", str(OUT / "upload.tgz"), "-C", str(pkg), "chess_trainer"],
                   check=True)
    ssh(state, f"mkdir -p {REMOTE}/data")
    scp(state, str(OUT / "upload.tgz"), f"ubuntu@{state['ip']}:{REMOTE}/upload.tgz")

    train_deadline = state["launched_at"] + TTL_HOURS * 3600 - COPY_BACK_MIN * 60
    shard_urls = " ".join(
        f"{DATA_URL}/train/action_value-{i:05d}-of-02148_data.bag" for i in range(SHARDS))
    script = f"""set -e
cd {REMOTE}
tar -xzf upload.tgz
if [ ! -x venv/bin/python ]; then
  python3 -m venv venv || (sudo apt-get update -qq && sudo apt-get install -y -qq python3-venv && python3 -m venv venv)
  venv/bin/pip install -q --upgrade pip
  venv/bin/pip install -q "jax[cuda12]==0.4.38" dm-haiku==0.0.14 optax==0.2.4 chess==1.11.2 "numpy<2.2"
fi
venv/bin/python -c "import jax; d=jax.devices(); print(d); assert d[0].platform=='gpu'"
cd data
[ -f test.bag ] || curl -sS -o test.bag {DATA_URL}/test/action_value_data.bag
for u in {shard_urls}; do f=$(basename $u); [ -f $f ] || echo $u; done | xargs -r -P 16 -n 1 curl -sS -O
ls *of-02148_data.bag | wc -l
cd ..
echo BOOT_OK
exec venv/bin/python -u -m chess_trainer.av_train --data 'data/action_value-*.bag' \
  --test data/test.bag --out out --deadline {train_deadline:.0f} {TRAIN_ARGS} \
  > train.out 2>&1 < /dev/null
"""
    (OUT / "bootstrap.sh").write_text(script)
    scp(state, str(OUT / "bootstrap.sh"), f"ubuntu@{state['ip']}:{REMOTE}/bootstrap.sh")
    status(state, "bootstrapping")
    # Detached on the box: a reaped controller must not kill setup or training.
    # Every stream redirected, or ssh waits on the background job's stdout.
    ssh(state, f"cd {REMOTE}; nohup setsid bash -c 'bash bootstrap.sh || echo BOOT_FAILED' "
               f"> boot.log 2>&1 < /dev/null &", timeout=120)
    log("bootstrap started on the box (boot.log)")
    state["phase"] = "training"
    state["train_deadline"] = train_deadline
    save_state(state)


def pull(state: dict, final=False) -> None:
    for n in ("train_log.jsonl", "state.json", "latest.npz"):
        try:
            scp(state, f"ubuntu@{state['ip']}:{REMOTE}/out/{n}", str(OUT / n))
        except subprocess.CalledProcessError:
            pass
    try:
        scp(state, f"ubuntu@{state['ip']}:{REMOTE}/train.out", str(OUT / "train.out"))
    except subprocess.CalledProcessError:
        pass


def monitor(state: dict) -> dict:
    last_pull = 0.0
    while True:
        r = ssh(state, f"tail -n 1 {REMOTE}/out/train_log.jsonl 2>/dev/null; "
                       f"grep -q BOOT_FAILED {REMOTE}/boot.log && echo BOOTFAIL; "
                       f"pgrep -f 'bootstrap.sh|chess_trainer.av_train' >/dev/null "
                       f"&& echo ALIVE || echo DEAD",
                timeout=120, check=False)
        lines = r.stdout.strip().splitlines()
        if "BOOTFAIL" in lines:
            scp(state, f"ubuntu@{state['ip']}:{REMOTE}/boot.log", str(OUT / "boot.log"))
            raise RuntimeError("bootstrap failed on the box; see boot.log")
        alive = bool(lines) and lines[-1] == "ALIVE"
        last = {}
        if len(lines) >= 2:
            try:
                last = json.loads(lines[-2])
            except json.JSONDecodeError:
                pass
        status(state, "training", step=last.get("step"), loss=last.get("loss"),
               last_event=last.get("event"))
        if time.time() - last_pull > 30 * 60:
            pull(state)
            last_pull = time.time()
        if last.get("event") == "done":
            return last
        if r.returncode == 0 and not alive:
            pull(state)
            raise RuntimeError("trainer died; see train.out")
        if os.environ.get("AV_STEP_ONCE"):
            raise _StepDone()
        if time.time() > state["launched_at"] + TTL_HOURS * 3600 - 20 * 60:
            log("near TTL without a done event; pulling the last checkpoint")
            return last
        time.sleep(60)


class _StepDone(Exception):
    """AV_STEP_ONCE: one monitor pass for supervised stepping, no teardown."""


def teardown(state: dict) -> None:
    iid = state.get("instance_id")
    if not iid:
        return
    try:
        lambda_lab._api("POST", "/instance-operations/terminate", {"instance_ids": [iid]})
    except Exception as exc:
        log(f"first terminate call failed: {exc}")
    state["terminated_at"] = state.get("terminated_at") or time.time()
    save_state(state)
    for attempt in range(10):
        rows = [r for r in lambda_lab._instance_rows(lambda_lab.list_instances()) if r["id"] == iid]
        if not rows or rows[0]["status"] in ("terminated",):
            state["terminated_at"] = state.get("terminated_at") or time.time()
            state["teardown_verified"] = True
            save_state(state)
            log("teardown verified: instance gone from the API listing")
            return
        if rows[0]["status"] != "terminating":
            try:
                lambda_lab._api("POST", "/instance-operations/terminate", {"instance_ids": [iid]})
            except Exception as exc:  # keep polling; the on-box TTL is the backstop
                log(f"terminate call failed: {exc}")
        state["terminated_at"] = state.get("terminated_at") or time.time()
        save_state(state)
        time.sleep(30)
    log("WARNING: termination not yet visible; the on-box TTL service is the backstop")


def main() -> int:
    # experiment_loop stops us with SIGTERM; turn it into an exception so the
    # finally-block tears the instance down instead of leaving it to the TTL.
    def _term(signum, frame):
        raise SystemExit(f"signal {signum}")
    signal.signal(signal.SIGTERM, _term)
    OUT.mkdir(parents=True, exist_ok=True)
    state = load_state()
    if state.get("result_written"):
        log("already finished")
        return 0
    try:
        state.pop("_stepping", None)
        if not state.get("instance_id"):
            if state.get("phase") == "launching":
                # Reaped mid-launch: adopt whatever we launched, never launch again.
                mine = [r for r in lambda_lab._instance_rows(lambda_lab.list_instances())
                        if r["name"] == state.get("name")]
                if len(mine) != 1:
                    raise RuntimeError("interrupted launch is ambiguous; refusing to relaunch")
                state.update({"instance_id": mine[0]["id"], "name": mine[0]["name"]})
                save_state(state)
            else:
                state = launch(state)
        if not state.get("terminated_at"):
            try:
                wait_ready(state)
                if state.get("phase") != "training":
                    bootstrap(state)
                final = monitor(state)
            except _StepDone:
                log("step-once: exiting without teardown")
                state["_stepping"] = True
                return 0
            pull(state, final=True)
            state["final"] = final
            save_state(state)
    except (Exception, SystemExit) as exc:
        log(f"error: {exc!r}")
        state["error"] = repr(exc)
        save_state(state)
    finally:
        if (state.get("instance_id") and not state.get("teardown_verified")
                and not state.get("_stepping")):
            teardown(state)

    ok = (OUT / "latest.npz").exists() and not state.get("error")
    result = {"run_id": RUN_ID, "checkpoint": str((OUT / "latest.npz").relative_to(WORKSPACE)),
              "final_eval": state.get("final"), "type": state.get("type"),
              "usd_per_hour": state.get("usd_per_hour"), "error": state.get("error"),
              "teardown_verified": state.get("teardown_verified", False)}
    status(state, "finished", state="succeeded" if ok else "failed", **{
        k: v for k, v in result.items() if k in ("error",)})
    if RESULT_PATH:
        p = WORKSPACE / RESULT_PATH
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(result, indent=2))
    state["result_written"] = True
    save_state(state)
    log(f"finished ok={ok}")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
