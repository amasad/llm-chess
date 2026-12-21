"""Paid two-box exact-resume and production-shape smoke for fullweight2m.

This controller deliberately owns the smoke boxes rather than asking an
operator to splice together commands.  It records provider ids, relay
manifests, real checkpoint comparison, Qwen3-8B throughput, final HF export
through durable relay, and provider-rate runtime cost in the evidence artifact
required by :mod:`fullweight2m_run`.

It launches one box at a time.  Any error after a launch terminates the active
instance and requires it to disappear from Lambda's live listing before the
error can escape.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import shutil
import subprocess
import sys
import time
import uuid
from pathlib import Path

from chess_trainer.pointer_file import write_json_atomic

from chess_trainer import fullweight2m_run as campaign

NAME = campaign.NAME
ART = Path(campaign.ART)
GPU_BOX = Path(__file__).resolve().parent.parent / "gpu_box"
LOCAL = ART / "fullweight2m_smoke_work"
FAILURES_DIR = ART / "fullweight2m_smoke_failures"


class SmokeFailure(RuntimeError):
    """A paid-smoke condition that must fail closed."""


def _json_remote(provider, host: str, path: str) -> dict:
    rc, out = provider.ssh(host, f"cat {path}")
    if rc:
        raise SmokeFailure(f"could not read {path} from {host}: {out[-400:]}")
    try:
        return json.loads(out)
    except json.JSONDecodeError as exc:
        raise SmokeFailure(f"invalid JSON at {path}: {out[-400:]}") from exc


def _json_remote_command(provider, host: str, command: str) -> dict:
    rc, out = provider.ssh(host, command)
    if rc:
        raise SmokeFailure(f"remote JSON command failed: {out[-400:]}")
    try:
        return json.loads(out)
    except json.JSONDecodeError as exc:
        raise SmokeFailure(f"remote JSON command returned invalid JSON: {out[-400:]}") from exc


def _wait_active(provider, instance_id: str, *, timeout_s: float) -> str:
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        row = provider.status(instance_id)
        if not row.get("present"):
            raise SmokeFailure(f"smoke instance {instance_id} disappeared while booting")
        if row.get("status") == "active" and row.get("ip"):
            return str(row["ip"])
        time.sleep(20)
    raise SmokeFailure(f"smoke instance {instance_id} did not reach active+IP")


def _terminate(provider, instance_id: str, *, reason: str) -> dict:
    """Provider terminate + listing-absence proof; OS shutdown is not accepted."""
    provider.terminate(instance_id)
    checked = ""
    for _ in range(60):
        checked = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        if provider.listing_absent(instance_id):
            return {
                "instance_id": instance_id,
                "reason": reason,
                "confirmed_by": "lambda_api_listing_absent",
                "listing_checked_at": checked,
            }
        time.sleep(5)
    raise SmokeFailure(
        f"termination UNCONFIRMED for {instance_id}; it may still be billing")


def _terminate_or_confirm_absent(provider, instance_id: str, *, reason: str) -> dict:
    """Return provider termination proof, including an already-expired TTL box."""
    checked = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    if provider.listing_absent(instance_id):
        return {
            "instance_id": instance_id,
            "reason": reason,
            "confirmed_by": "lambda_api_listing_absent",
            "listing_checked_at": checked,
        }
    return _terminate(provider, instance_id, reason=reason)


def _setup(provider, host: str) -> None:
    rc, out = provider.ssh(host, "mkdir -p ~/out ~/data ~/gpu_box")
    if rc:
        raise SmokeFailure(f"smoke mkdir failed: {out[-400:]}")
    provider.scp(host, str(GPU_BOX), "~/", recursive=True)
    rc, out = provider.ssh(host, "bash ~/gpu_box/bootstrap.sh")
    if rc or "bootstrap OK" not in out:
        raise SmokeFailure(f"smoke runtime bootstrap failed: {out[-800:]}")


def _relay_once(host: str, arm: str, *, expected_step: int) -> dict:
    """Synchronously mirror exactly the complete newest checkpoint."""
    if str(GPU_BOX) not in sys.path:
        sys.path.insert(0, str(GPU_BOX))
    import relay  # type: ignore
    if relay.list_checkpoints(NAME, arm):
        raise SmokeFailure(
            f"refusing a pre-existing relay arm {arm!r}; pointer freshness is required")
    command = [
        sys.executable, str(GPU_BOX / "relay.py"), "relay",
        "--host", host, "--arm", arm, "--campaign", NAME,
        "--once", "--keep-local",
    ]
    completed = subprocess.run(command, text=True, capture_output=True)
    if completed.returncode:
        raise SmokeFailure(
            f"relay failed for {arm}: {(completed.stdout + completed.stderr)[-1200:]}")
    entries = relay.list_checkpoints(NAME, arm)
    if len(entries) != 1 or int(relay._step(entries[0]["ckpt"])) != expected_step:
        raise SmokeFailure(
            f"relay did not create exactly expected {arm}/ckpt_step{expected_step}")
    return entries[0]


def _copy_from_box(provider, host: str, remote: str, local: Path) -> None:
    local.parent.mkdir(parents=True, exist_ok=True)
    from chess_trainer import lambda_lab
    result = subprocess.run(
        ["scp", "-i", str(lambda_lab.SSH_KEY_PATH),
         "-o", "StrictHostKeyChecking=no", "-o", "ConnectTimeout=20",
         f"ubuntu@{host}:{remote}", str(local)],
        text=True, capture_output=True,
    )
    if result.returncode:
        raise SmokeFailure(f"copy from smoke box failed: {result.stderr[-400:]}")


def _copy_to_box(provider, host: str, local: Path, remote: str,
                 *, recursive: bool = False) -> None:
    provider.scp(host, str(local), remote, recursive=recursive)


def _remote_run(provider, host: str, command: str, *, label: str) -> str:
    rc, out = provider.ssh(host, command)
    if rc:
        raise SmokeFailure(f"{label} failed (rc={rc}): {out[-1600:]}")
    return out


def _write_probe_rows(dest: Path) -> str:
    """Create a fixed 128-row prefix solely for the one-step performance probe."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    with open(campaign.CORPUS_PATH, "rb") as source, open(dest, "wb") as out:
        for index, line in enumerate(source):
            if index >= campaign.BATCH:
                break
            out.write(line)
    with open(dest, "rb") as f:
        if sum(1 for _ in f) != campaign.BATCH:
            raise SmokeFailure("production probe fixture is not exactly 128 rows")
    return hashlib.sha256(dest.read_bytes()).hexdigest()


def _runtime_cost(price_cents: int, lifetimes: list[tuple[float, float]]) -> float:
    """Provider-rate reconciliation for each observed instance lifetime."""
    elapsed = sum(max(0.0, ended - started) for started, ended in lifetimes)
    return round(elapsed * price_cents / 100.0 / 3600.0, 4)


def _probe_metrics(status: dict) -> tuple[float, float]:
    """Extract immutable proof of a completed production-shape probe."""
    export_started = status.get("export_started")
    ex_per_h = status.get("ex_per_h")
    if (not isinstance(export_started, (int, float))
            or not math.isfinite(export_started) or export_started <= 0):
        raise SmokeFailure("production probe did not record export_started")
    if (not isinstance(ex_per_h, (int, float))
            or not math.isfinite(ex_per_h) or ex_per_h <= 0):
        raise SmokeFailure(f"production probe missing ex_per_h: {ex_per_h!r}")
    return float(export_started), float(ex_per_h)


def run(args: argparse.Namespace) -> int:
    """Execute the paid smoke.  The caller must set a finite self-terminate TTL."""
    ttl = float(args.ttl_hours)
    if not (0.25 <= ttl <= 24):
        raise SystemExit("--ttl-hours must be in [0.25, 24]")
    os.environ["FW2M_LAMBDA_TTL_HOURS"] = str(ttl)
    # The shared default key name can belong to another workspace.  Use a
    # dedicated remote key name while retaining this workspace's private key.
    os.environ.setdefault("LAMBDA_LAB_SSH_KEY_NAME", "fullweight2m-smoke")
    # campaign defaults are import-time values; its provider reads the module
    # constant when it computes Lambda's self-termination deadline.
    campaign.LAMBDA_TTL = ttl

    if Path(campaign.SMOKE_PATH).exists():
        raise SystemExit(f"refusing to overwrite existing smoke evidence: {campaign.SMOKE_PATH}")
    LOCAL.mkdir(parents=True, exist_ok=True)
    run_id = f"smoke-{int(time.time())}-{uuid.uuid4().hex[:8]}"
    smoke_arm = run_id
    probe_arm = f"{run_id}-probe"
    probe_rows = LOCAL / "production_probe_128.jsonl"
    probe_sha = _write_probe_rows(probe_rows)

    provider = campaign._default_provider()
    from chess_trainer import lambda_lab
    quote = lambda_lab.quote_instance_type(args.instance_type, args.region)
    price_cents = int(quote["price_cents_per_hour"])
    requested_cents = int(round(float(args.instance_usd_per_hour) * 100))
    if requested_cents != price_cents:
        raise SmokeFailure(
            f"caller price ${requested_cents / 100:.2f}/hr differs from live Lambda "
            f"quote ${price_cents / 100:.2f}/hr; refusing paid smoke")
    plan = {"instance_type": args.instance_type, "instance_price_cents": price_cents}
    launched: list[dict] = []
    starts: dict[str, float] = {}
    lifetimes: list[tuple[float, float]] = []
    completed_ids: set[str] = set()
    a_term: dict | None = None
    b_term: dict | None = None

    def launch_box(role: str) -> tuple[dict, str]:
        launch_started = time.time()
        launch = provider.launch(plan, args.region, 8)
        instance_id = launch.get("instance_id")
        if not instance_id:
            raise SmokeFailure(f"{role} launch returned no instance id")
        launched.append(launch)
        starts[str(instance_id)] = launch_started
        host = _wait_active(provider, instance_id, timeout_s=args.boot_timeout_s)
        _setup(provider, host)
        return launch, host

    try:
        # Box A: actual DCP/FSDP state save for a tiny deterministic trajectory.
        box_a, host_a = launch_box("reference")
        ref_out = f"~/out/{smoke_arm}"
        _remote_run(
            provider, host_a,
            "cd ~/gpu_box && torchrun --nproc_per_node=2 exact_resume_smoke.py "
            f"phase-reference --out {ref_out} --steps 6 --interrupt-at 3 --seed 0",
            label="reference exact-resume phase",
        )
        _copy_from_box(provider, host_a, f"{ref_out}/reference.json",
                       LOCAL / "reference.json")
        relayed = _relay_once(host_a, smoke_arm, expected_step=3)
        relayed_key = str(relayed.get("key") or "")
        local_manifest = (ART / "gpu_relay" / NAME / smoke_arm
                          / "ckpt_step3" / "manifest.json")
        if not local_manifest.exists():
            raise SmokeFailure("relay did not retain the source checkpoint manifest")
        relayed_manifest = hashlib.sha256(local_manifest.read_bytes()).hexdigest()
        if not relayed_key or not relayed_manifest:
            raise SmokeFailure("relay pointer or manifest digest is missing")
        a_term = _terminate(provider, box_a["instance_id"], reason="smoke_reference_complete")
        lifetimes.append((starts[box_a["instance_id"]], time.time()))
        completed_ids.add(str(box_a["instance_id"]))

        # Box B: restored checkpoint, separate provider id and fresh torchrun.
        box_b, host_b = launch_box("resume_and_probe")
        restore = LOCAL / "restore_step3"
        if restore.exists():
            shutil.rmtree(restore)
        if str(GPU_BOX) not in sys.path:
            sys.path.insert(0, str(GPU_BOX))
        import relay  # type: ignore
        relay.pull_checkpoint(NAME, smoke_arm, 3, str(restore))
        _remote_run(
            provider, host_b, f"mkdir -p ~/out/{smoke_arm}",
            label="resume output staging",
        )
        _copy_to_box(provider, host_b, restore, f"~/out/{smoke_arm}/ckpt_step3",
                     recursive=True)
        _copy_to_box(provider, host_b, LOCAL / "reference.json",
                     f"~/out/{smoke_arm}/reference.json")
        _remote_run(
            provider, host_b,
            "cd ~/gpu_box && torchrun --nproc_per_node=2 exact_resume_smoke.py "
            f"phase-resume --out ~/out/{smoke_arm} "
            f"--resume-from ~/out/{smoke_arm}/ckpt_step3 "
            "--steps 6 --seed 0",
            label="fresh-box resume phase",
        )
        _copy_from_box(provider, host_b, f"~/out/{smoke_arm}/resumed.json",
                       LOCAL / "resumed.json")
        compare = subprocess.run(
            [sys.executable, str(GPU_BOX / "exact_resume_smoke.py"), "compare",
             "--out", str(LOCAL)],
            text=True, capture_output=True,
        )
        if compare.returncode:
            raise SmokeFailure(f"exact trajectory comparison failed: {compare.stdout[-1200:]}")
        compare_result = json.loads((LOCAL / "smoke_result.json").read_text())

        # Same box, production shape: Qwen3-8B, full FSDP, batch/sequence/8 GPUs,
        # one optimizer step followed by the final BF16 gather and durable relay.
        _copy_to_box(provider, host_b, probe_rows, "~/data/fw2m_probe.jsonl")
        t0 = time.time()
        probe_out = _remote_run(
            provider, host_b,
            "cd ~/gpu_box && torchrun --nproc_per_node=8 train_fp.py "
            "--data ~/data/fw2m_probe.jsonl --expect-sha " + probe_sha + " "
            f"--init {campaign.BASE_MODEL} --init-revision {campaign.BASE_REVISION} "
            f"--out ~/out/{probe_arm} --lr 2e-5 --global-batch 128 "
            "--micro-batch 8 --max-len 2048 --save-every 1 --max-steps 1 "
            "--lora-rank 0 --export-final-hf",
            label="Qwen3-8B production-shape probe",
        )
        status = _json_remote(provider, host_b, f"~/out/{probe_arm}/status.json")
        export_started, ex_per_h = _probe_metrics(status)
        runtime_fp = _json_remote_command(
            provider, host_b,
            "python3 -c 'import sys,json;sys.path.insert(0,\"/home/ubuntu/gpu_box\");"
            "import train_fp;print(json.dumps(train_fp.runtime_fingerprint()))'",
        )
        probe_relay = _relay_once(host_b, probe_arm, expected_step=1)
        final_export_seconds = time.time() - export_started
        if final_export_seconds <= 0:
            raise SmokeFailure("non-positive final export/relay measurement")
        b_term = _terminate_or_confirm_absent(
            provider, box_b["instance_id"], reason="smoke_complete")
        lifetimes.append((starts[box_b["instance_id"]], time.time()))
        completed_ids.add(str(box_b["instance_id"]))

        evidence = {
            "reference_instance_id": box_a["instance_id"],
            "resume_instance_id": box_b["instance_id"],
            "termination_confirmed": True,
            "termination_reference": a_term,
            "termination_resume": b_term,
            "relayed_pointer": relayed_key,
            "relayed_manifest_sha256": relayed_manifest,
            "smoke_arm": smoke_arm,
            "probe_arm": probe_arm,
            "runtime_fingerprint": runtime_fp,
            "reference": json.loads((LOCAL / "reference.json").read_text()),
            "resumed": json.loads((LOCAL / "resumed.json").read_text()),
            "compare_result": compare_result,
            "spend_usd": _runtime_cost(price_cents, lifetimes),
            "spend_basis": "live provider quote × local pre-launch through confirmed termination",
            "provider_quote": quote,
            "throughput": f"{ex_per_h} rows/hour",
            "throughput_probe": {
                "model": campaign.BASE_MODEL,
                "revision": campaign.BASE_REVISION,
                "global_batch": campaign.BATCH,
                "max_seq_len": campaign.MAX_SEQ,
                "full_param": True,
                "lora_rank": 0,
                "gpu_count": 8,
                "rows_per_hour": float(ex_per_h),
                "final_export_seconds": final_export_seconds,
                "probe_relay_pointer": probe_relay.get("key"),
            },
            "smoke_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "probe_command_tail": probe_out[-4000:],
        }
        if final_export_seconds <= 0 or not compare_result.get("ok"):
            raise SmokeFailure("smoke result is not eligible")
        write_json_atomic(campaign.SMOKE_PATH, evidence)
        print(json.dumps({
            "smoke": "PASS",
            "evidence": campaign.SMOKE_PATH,
            "spend_usd": evidence["spend_usd"],
            "rows_per_hour": ex_per_h,
            "final_export_seconds": round(final_export_seconds, 1),
        }, indent=2))
        return 0
    except Exception as failure:
        # Never leave either paid box running.  Preserve the original failure
        # unless termination itself is unconfirmed, which is more urgent.
        cleanup_error = None
        for launch in reversed(launched):
            instance_id = launch.get("instance_id")
            if not instance_id or provider.listing_absent(instance_id):
                continue
            try:
                _terminate(provider, instance_id, reason="smoke_failure_cleanup")
            except Exception as exc:  # pragma: no cover - live-provider path
                cleanup_error = exc
        if cleanup_error:
            raise SmokeFailure(f"smoke failed and cleanup is UNCONFIRMED: {cleanup_error}")
        # A failed smoke has real provider cost too.  Persist a standalone,
        # immutable reconciliation receipt rather than overwriting the eligible
        # smoke evidence path used by preflight.
        ended = time.time()
        receipt = {
            "campaign": NAME,
            "run_id": run_id,
            "receipt_id": run_id,
            "failure": f"{type(failure).__name__}: {failure}",
            "provider_quote": quote,
            "launched_instance_ids": [
                launch.get("instance_id") for launch in launched
                if launch.get("instance_id")
            ],
            "termination_confirmed": True,
            "termination_reference": a_term,
            "termination_resume": b_term,
            "spend_usd": _runtime_cost(
                price_cents,
                lifetimes + [(starts[str(launch["instance_id"])], ended)
                 for launch in launched
                 if launch.get("instance_id")
                 and str(launch["instance_id"]) in starts
                 and str(launch["instance_id"]) not in completed_ids],
            ),
            "spend_basis": (
                "live provider quote × local pre-launch through confirmed cleanup"
            ),
            "recorded_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        }
        FAILURES_DIR.mkdir(parents=True, exist_ok=True)
        write_json_atomic(FAILURES_DIR / f"{run_id}.json", receipt)
        raise


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--instance-type", default="gpu_8x_a100_80gb_sxm4")
    ap.add_argument("--instance-usd-per-hour", type=float, required=True)
    ap.add_argument("--region", required=True)
    ap.add_argument("--ttl-hours", type=float, default=2.0)
    ap.add_argument("--boot-timeout-s", type=float, default=900.0)
    args = ap.parse_args(argv)
    return run(args)


if __name__ == "__main__":
    raise SystemExit(main())