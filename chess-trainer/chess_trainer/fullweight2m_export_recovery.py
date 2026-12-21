"""Restart-safe zero-step HF export for the fullweight2m early-stop checkpoint.

The preregistered degradation stop can occur after an ordinary exact-resume
checkpoint is durable but before the normal end-of-run ``hf_export/`` gather.
This recovery rents the same sealed Lambda shape only to restore that checkpoint
and run ``train_fp.py --export-only``.  It never iterates the dataset or applies
an optimizer step.

Run only through the generic Lane Runner so its arm survives workspace reboots::

    python -m chess_trainer.fullweight2m_export_recovery \
        --region us-midwest-1 --step 8750
"""

from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

from chess_trainer import fullweight2m_run as run


EXPORT_ARM = "one_arm_full_param_export"
REMOTE_EXPORT_OUT = f"~/out/{EXPORT_ARM}"
REMOTE_RESTORE = "~/out/fullweight2m/restored_step8750"
LOCAL_SOURCE = (
    "chess-trainer/artifacts/"
    "fullweight2m_final_checkpoint_step8750_export_source"
)
EXPORT_TERMINATION = (
    "chess-trainer/artifacts/fullweight2m_export_termination.json"
)
GPU_COUNT = 8
POLL_SECONDS = 60
CAPACITY_POLL_SECONDS = 300
UPLOAD_EVAL_AND_CONTINGENCY_USD = 100.0


def build_export_only_command(
    plan: dict,
    corpus_report: dict,
    *,
    gpu_count: int,
    resume_from: str,
    out_dir: str = REMOTE_EXPORT_OUT,
) -> dict:
    """Build the sealed trainer command with only export mode added."""
    if not resume_from:
        raise ValueError("export-only command requires an exact resume directory")
    command = run.build_trainer_command(
        plan,
        corpus_report,
        gpu_count=gpu_count,
        resume_from=resume_from,
    )
    argv = list(command["argv"])
    out_i = argv.index("--out") + 1
    argv[out_i] = out_dir
    argv.append("--export-only")
    return {
        **command,
        "argv": argv,
        "out_dir": out_dir,
        "status_path": f"{out_dir}/status.json",
        "shell": " ".join(run._shq(arg) for arg in argv),
        "export_only": True,
    }


def _relay_module():
    gpu_box = Path(__file__).resolve().parent.parent / "gpu_box"
    if str(gpu_box) not in sys.path:
        sys.path.insert(0, str(gpu_box))
    import relay  # type: ignore

    return relay


def _read_campaign() -> dict:
    return run._read_json(run.CAMPAIGN_PATH) or {}


def _write_recovery(**updates) -> dict:
    campaign = _read_campaign()
    recovery = dict(campaign.get("export_recovery") or {})
    recovery.update(updates)
    run._update_campaign(export_recovery=recovery)
    return recovery


def _source_is_valid(step: int) -> dict:
    root = Path(LOCAL_SOURCE)
    if not (root / "DONE").is_file():
        raise SystemExit(
            f"[export-recovery] source checkpoint is not restored: {root}/DONE")
    try:
        cursor = json.loads((root / "cursor.json").read_text())
        manifest = json.loads((root / "manifest.json").read_text())
    except (OSError, json.JSONDecodeError) as exc:
        raise SystemExit(
            f"[export-recovery] source checkpoint metadata unreadable: {exc}")
    if int(cursor.get("step") or -1) != step:
        raise SystemExit(
            f"[export-recovery] source step {cursor.get('step')} != {step}")
    plan = run._read_json(run.RUN_PLAN_PATH) or {}
    if cursor.get("data_sha256") != plan.get("corpus_sha256"):
        raise SystemExit("[export-recovery] source corpus identity mismatch")
    if cursor.get("hf_exported") is not False:
        raise SystemExit(
            "[export-recovery] source already claims an HF export; refusing "
            "an ambiguous recovery")
    relay = _relay_module()
    if not relay._local_checkpoint_shape_complete(str(root)):
        raise SystemExit("[export-recovery] source checkpoint shape invalid")
    expected_key = f"{run.NAME}/{run.REMOTE_ARM}/ckpt_step{step}"
    entries = [
        entry
        for entry in relay.list_checkpoints(run.NAME, run.REMOTE_ARM)
        if entry.get("key") == expected_key
    ]
    if len(entries) != 1:
        raise SystemExit(
            "[export-recovery] source is not bound to exactly one sealed "
            f"training checkpoint pointer: {expected_key}")
    entry = entries[0]
    if not entry.get("exact_resume") or not isinstance(entry.get("files"), dict):
        raise SystemExit(
            "[export-recovery] sealed source pointer lacks exact-resume hashes")
    if not relay._verified_local_restore(entry, str(root)):
        raise SystemExit(
            "[export-recovery] source restore receipt does not match the "
            "sealed checkpoint pointer")
    errors = relay.validate_local_manifest(str(root), entry["files"])
    if errors:
        raise SystemExit(
            "[export-recovery] source checkpoint bytes differ from the sealed "
            "pointer:\n  " + "\n  ".join(errors[:10]))
    return cursor


def _latest_export_checkpoint(step: int) -> dict | None:
    relay = _relay_module()
    for entry in reversed(relay.list_checkpoints(run.NAME, EXPORT_ARM)):
        if relay._step(entry.get("ckpt", "")) == step:
            return entry
    return None


def _start_relay(host: str) -> subprocess.Popen:
    relay_py = Path(__file__).resolve().parent.parent / "gpu_box" / "relay.py"
    log_path = Path(run.ART) / "fullweight2m_export_relay.log"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    log = open(log_path, "a", buffering=1)
    proc = subprocess.Popen(
        [
            sys.executable,
            str(relay_py),
            "relay",
            "--host",
            host,
            "--arm",
            EXPORT_ARM,
            "--campaign",
            run.NAME,
            "--interval",
            "60",
        ],
        stdout=log,
        stderr=subprocess.STDOUT,
    )
    time.sleep(1)
    if proc.poll() is not None:
        raise RuntimeError(
            f"export relay exited immediately with rc={proc.returncode}")
    return proc


def _remote_export_status(provider, host: str) -> dict | None:
    rc, out = provider.ssh(
        host,
        f"cat {REMOTE_EXPORT_OUT}/status.json 2>/dev/null; "
        f"echo '---'; test -f {REMOTE_EXPORT_OUT}/TRAINING_DONE && echo DONE; "
        f"echo '---'; cat {REMOTE_EXPORT_OUT}/FAILED 2>/dev/null",
    )
    if rc != 0 and "---" not in out:
        return None
    parts = out.split("---")
    try:
        status = json.loads(parts[0]) if parts[0].strip() else {}
    except json.JSONDecodeError:
        status = {}
    return {
        **status,
        "done": bool(len(parts) > 1 and parts[1].strip()),
        "failed": (parts[2].strip() if len(parts) > 2 else ""),
    }


def _confirm_termination(provider, instance_id: str, *, reason: str) -> dict:
    provider.terminate(instance_id)
    for _ in range(180):
        if provider.listing_absent(instance_id):
            checked = run._now_iso()
            evidence = {
                "instance_id": instance_id,
                "terminated_at": checked,
                "confirmed_by": "lambda_api_listing_absent",
                "listing_checked_at": checked,
                "reason": reason,
            }
            run._write_json(EXPORT_TERMINATION, evidence)
            return evidence
        time.sleep(5)
    raise SystemExit(
        f"[export-recovery] TERMINATE UNCONFIRMED for {instance_id}; "
        "provider still lists the billing instance")


def _reconcile_export_spend(instance: dict, evidence: dict) -> dict:
    campaign = _read_campaign()
    recovery = dict(campaign.get("export_recovery") or {})
    existing = recovery.get("spend")
    if isinstance(existing, dict) and existing.get("instance_id") == instance["instance_id"]:
        return existing
    start = float(instance["provider_start_epoch"])
    stop = run._parse_epoch(evidence["listing_checked_at"])
    if stop is None or stop < start:
        raise SystemExit("[export-recovery] invalid provider timing evidence")
    price_cents = int(instance["price_cents"])
    hours = (stop - start) / 3600.0
    usd = hours * price_cents / 100.0
    spend = {
        "instance_id": instance["instance_id"],
        "provider_start_epoch": start,
        "provider_absence_confirmed_at": evidence["listing_checked_at"],
        "billed_hours_conservative": round(hours, 10),
        "billed_usd_conservative": round(usd, 4),
    }
    recovery["spend"] = spend
    run._update_campaign(
        billed_external_usd=round(
            float(campaign.get("billed_external_usd") or 0.0) + usd, 4),
        export_recovery=recovery,
    )
    return spend


def _terminate_and_record(provider, instance: dict, reason: str) -> dict:
    evidence = _confirm_termination(
        provider, instance["instance_id"], reason=reason)
    spend = _reconcile_export_spend(instance, evidence)
    _write_recovery(
        state="complete" if reason == "export_relay_complete" else "failed",
        stop_reason=reason,
        termination_evidence=evidence,
        spend=spend,
        finished_at=run._now_iso(),
    )
    run._update_campaign(state="terminated")
    return evidence


def _bootstrap_export(
    provider,
    *,
    host: str,
    plan: dict,
    corpus_report: dict,
    step: int,
) -> dict:
    repo = Path(__file__).resolve().parent.parent
    gpu_box_local = repo / "gpu_box"

    rc, out = provider.ssh(
        host,
        f"mkdir -p {REMOTE_EXPORT_OUT} ~/data ~/gpu_box ~/out/fullweight2m",
    )
    if rc != 0:
        raise RuntimeError(f"remote mkdir failed: {out[-500:]}")
    provider.scp(host, str(gpu_box_local), "~/", recursive=True)
    provider.scp(host, run.CORPUS_PATH, run.REMOTE_DATA)

    rc, out = provider.ssh(host, f"bash {run.REMOTE_CODE}/bootstrap.sh")
    if rc != 0 or "bootstrap OK" not in out:
        raise RuntimeError(f"pinned bootstrap failed: {out[-800:]}")

    fingerprint_cmd = (
        f"cd {run.REMOTE_CODE} && python3 -c "
        "\"import json,train_fp; "
        "print(json.dumps(train_fp.runtime_fingerprint(),sort_keys=True))\""
    )
    rc, out = provider.ssh(host, fingerprint_cmd)
    try:
        live_fingerprint = json.loads(out.strip().splitlines()[-1])
    except (IndexError, json.JSONDecodeError):
        live_fingerprint = None
    if rc != 0 or live_fingerprint != plan.get("runtime_fingerprint"):
        raise RuntimeError(
            "runtime fingerprint differs from the paid smoke: "
            f"{live_fingerprint!r}")

    rc, out = provider.ssh(
        host, f"sha256sum {run.REMOTE_DATA} | cut -d' ' -f1")
    box_sha = out.strip().split()[0] if out.strip() else ""
    if rc != 0 or box_sha != plan["corpus_sha256"]:
        raise RuntimeError(
            f"remote corpus SHA {box_sha!r} != sealed identity")

    provider.ssh(host, f"rm -rf {REMOTE_RESTORE}")
    provider.scp(host, LOCAL_SOURCE, REMOTE_RESTORE, recursive=True)
    verify = (
        f"cd {run.REMOTE_CODE} && python3 -c "
        f"\"import json,train_fp; p='{REMOTE_RESTORE.replace('~', '/home/ubuntu')}'; "
        "m=json.load(open(p+'/manifest.json')); "
        f"e=train_fp.validate_manifest(p,m,world_size={GPU_COUNT}); "
        f"c=json.load(open(p+'/cursor.json')); "
        f"assert not e and c['step']=={step} and "
        f"c['data_sha256']=='{plan['corpus_sha256']}'; print('RESTORE_OK')\""
    )
    rc, out = provider.ssh(host, verify)
    if rc != 0 or "RESTORE_OK" not in out:
        raise RuntimeError(f"remote checkpoint validation failed: {out[-800:]}")

    command = build_export_only_command(
        plan,
        corpus_report,
        gpu_count=GPU_COUNT,
        resume_from=REMOTE_RESTORE,
    )
    launch = (
        f"cd {run.REMOTE_CODE} && rm -rf {REMOTE_EXPORT_OUT} && "
        f"mkdir -p {REMOTE_EXPORT_OUT} && "
        f"nohup setsid -f bash -c '{command['shell']}; "
        f"code=$?; if [ $code -ne 0 ]; then echo $code > "
        f"{REMOTE_EXPORT_OUT}/FAILED; fi' "
        f"</dev/null > {REMOTE_EXPORT_OUT}/train.log 2>&1 & "
        "pid=$!; disown; echo STARTED $pid; exit 0"
    )
    rc, out = provider.ssh(host, launch)
    if rc != 0 or "STARTED" not in out:
        raise RuntimeError(f"export-only launch failed: {out[-800:]}")
    _write_recovery(
        state="exporting",
        export_started_at=run._now_iso(),
        remote_out=REMOTE_EXPORT_OUT,
        command=command,
        source_step=step,
        source_rows=step * run.BATCH,
        optimizer_steps_applied=0,
    )
    shutil.rmtree(LOCAL_SOURCE)
    receipt = LOCAL_SOURCE + ".verified.json"
    try:
        os.remove(receipt)
    except FileNotFoundError:
        pass
    print(
        f"[export-recovery] export-only trainer started on {host}; "
        "local 92GB source removed after remote validation",
        flush=True,
    )
    return command


def _adopt_or_bootstrap(
    provider,
    *,
    host: str,
    plan: dict,
    corpus_report: dict,
    step: int,
) -> None:
    recovery = (_read_campaign().get("export_recovery") or {})
    if recovery.get("export_started_at"):
        return
    status = _remote_export_status(provider, host)
    if status and (
        status.get("phase") in ("exporting_final_hf", "awaiting_final_relay")
        or status.get("done")
    ):
        _write_recovery(
            state="exporting",
            export_started_at=run._now_iso(),
            source_step=step,
            source_rows=step * run.BATCH,
            optimizer_steps_applied=0,
            adopted_remote_export=True,
        )
        return
    _source_is_valid(step)
    _bootstrap_export(
        provider,
        host=host,
        plan=plan,
        corpus_report=corpus_report,
        step=step,
    )


def _wait_for_capacity(provider, plan: dict, region: str) -> dict:
    while True:
        rows = provider.inventory()
        entry = rows.get(plan["instance_type"]) or {}
        regions = set(entry.get("regions") or [])
        price = entry.get("price_cents_per_hour")
        if region in regions:
            if int(price or 0) != int(plan["instance_price_cents"]):
                raise SystemExit(
                    "[export-recovery] live price differs from sealed plan")
            return entry
        print(
            f"[export-recovery] exact capacity unavailable in {region}; "
            f"waiting {CAPACITY_POLL_SECONDS}s without a launch",
            flush=True,
        )
        time.sleep(CAPACITY_POLL_SECONDS)


def run_recovery(*, region: str, step: int) -> int:
    campaign = _read_campaign()
    plan = run._read_json(run.RUN_PLAN_PATH) or {}
    corpus_report = run._read_json(run.REPORT_PATH) or {}
    if campaign.get("stop_reason") != "degradation_stop":
        raise SystemExit(
            "[export-recovery] only the preregistered degradation stop is eligible")
    if campaign.get("state") != "terminated":
        raise SystemExit(
            "[export-recovery] training provider termination must be confirmed")
    if int(campaign.get("final_checkpoint_step") or 0) != step:
        raise SystemExit("[export-recovery] requested step is not the sealed stop point")
    run.assert_provider_termination_evidence(
        run._read_json(f"{run.ART}/{run.NAME}_termination.json") or {})
    run.verify_default_unchanged(campaign["serving_default_snapshot"])

    provider = run._default_provider()
    recovery = dict(campaign.get("export_recovery") or {})
    instance = recovery.get("instance")
    if not instance:
        if not _source_is_valid(step):
            raise SystemExit("[export-recovery] source validation failed")
        if not provider.listing_absent("__inventory_probe__"):
            raise SystemExit("[export-recovery] provider inventory probe failed")
        from chess_trainer import lambda_lab

        existing = lambda_lab.list_instances()
        if existing:
            raise SystemExit(
                "[export-recovery] provider inventory is not empty; refusing "
                "to stack an export box")
        quote = _wait_for_capacity(provider, plan, region)
        ttl_hours = float(run.LAMBDA_TTL)
        worst_export = (
            int(quote["price_cents_per_hour"]) / 100.0 * ttl_hours)
        projected = (
            float(campaign.get("billed_external_usd") or 0.0)
            + worst_export
            + UPLOAD_EVAL_AND_CONTINGENCY_USD
        )
        if not math.isfinite(projected) or projected > run.HARD_CAP + 1e-9:
            raise SystemExit(
                f"[export-recovery] budget block: worst all-in ${projected:.2f}")
        launched_at = time.time()
        instance = provider.launch(plan, region, GPU_COUNT)
        instance.update(
            provider_start_epoch=launched_at,
            launched_at=run._now_iso(),
            price_cents=int(quote["price_cents_per_hour"]),
            purpose="zero_step_hf_export",
        )
        _write_recovery(
            state="launched",
            instance=instance,
            source_step=step,
            optimizer_steps_applied=0,
            worst_case_all_in_usd=round(projected, 4),
        )
        print(
            f"[export-recovery] launched exactly one export-only instance "
            f"{instance['instance_id']}",
            flush=True,
        )

    instance_id = instance["instance_id"]
    status = provider.status(instance_id)
    if not status.get("present"):
        if not recovery.get("termination_evidence"):
            raise SystemExit(
                "[export-recovery] recorded export instance vanished before completion")
        host = instance.get("ip")
        if not host:
            raise SystemExit(
                "[export-recovery] terminated export instance has no recorded IP")
    else:
        host = status.get("ip")
        if status.get("status") != "active" or not host:
            host = run._poll_active_ip(
                provider,
                instance_id,
                now_fn=time.time,
                sleep_fn=time.sleep,
                timeout_s=900,
            )
            instance["ip"] = host
            _write_recovery(instance=instance)

    try:
        _adopt_or_bootstrap(
            provider,
            host=host,
            plan=plan,
            corpus_report=corpus_report,
            step=step,
        )
        relay_proc = _start_relay(host)
        measured_export = float(plan.get("final_export_seconds") or 0.0)
        while True:
            provider_status = provider.status(instance_id)
            recovery_now = dict(
                (_read_campaign().get("export_recovery") or {}))
            termination_evidence = recovery_now.get("termination_evidence")
            provider_present = bool(provider_status.get("present"))
            if not provider_present and not termination_evidence:
                raise RuntimeError(
                    "export provider vanished before relay completion")
            if relay_proc.poll() is not None:
                raise RuntimeError(
                    f"export relay exited rc={relay_proc.returncode}")
            remote = (
                _remote_export_status(provider, host)
                if provider_present
                else None
            )
            if remote and remote.get("failed"):
                raise RuntimeError(
                    f"export-only trainer failed rc={remote['failed']}")
            if remote and remote.get("phase") == "exporting_final_hf":
                started = run._parse_epoch(remote.get("export_started"))
                if (
                    measured_export > 0
                    and started is not None
                    and time.time() > started + measured_export * 1.5
                ):
                    raise RuntimeError("export-only BF16 gather exceeded deadline")
            latest = _latest_export_checkpoint(step)
            if latest is not None:
                if provider_present and remote and not remote.get("done"):
                    raise RuntimeError(
                        "export checkpoint mirrored before TRAINING_DONE evidence")
                relay_proc.terminate()
                if provider_present:
                    evidence = _terminate_and_record(
                        provider, instance, "export_relay_complete")
                else:
                    evidence = termination_evidence
                    if not isinstance(evidence, dict):
                        raise RuntimeError(
                            "provider is absent without termination evidence")
                run.verify_default_unchanged(
                    _read_campaign()["serving_default_snapshot"])
                _write_recovery(
                    state="complete",
                    checkpoint_entry=latest,
                    checkpoint_step=step,
                    optimizer_steps_applied=0,
                    termination_evidence=evidence,
                    stop_reason="export_relay_complete",
                    finished_at=run._now_iso(),
                )
                run._update_campaign(state="terminated")
                print(
                    f"[export-recovery] durable HF export complete at step {step}; "
                    "provider absence confirmed",
                    flush=True,
                )
                return 0
            local_dir = (
                Path(run.ART)
                / "gpu_relay"
                / run.NAME
                / EXPORT_ARM
                / f"ckpt_step{step}"
            )
            if (
                provider_present
                and _relay_module()._local_checkpoint_shape_complete(
                    str(local_dir))
            ):
                evidence = _confirm_termination(
                    provider,
                    instance_id,
                    reason="local_export_complete_object_mirror_in_progress",
                )
                spend = _reconcile_export_spend(instance, evidence)
                _write_recovery(
                    state="mirroring_after_termination",
                    termination_evidence=evidence,
                    spend=spend,
                    local_export_verified=True,
                    optimizer_steps_applied=0,
                )
                run._update_campaign(state="terminated")
                provider_present = False
            elapsed = time.time() - float(instance["provider_start_epoch"])
            accrued = elapsed * int(instance["price_cents"]) / 100.0 / 3600.0
            projected = (
                float(_read_campaign().get("billed_external_usd") or 0.0)
                + accrued
                + UPLOAD_EVAL_AND_CONTINGENCY_USD
            )
            if projected > run.HARD_CAP + 1e-9:
                raise RuntimeError("export recovery reached the all-in spend cap")
            time.sleep(POLL_SECONDS)
    except BaseException as exc:
        try:
            if provider.status(instance_id).get("present"):
                _terminate_and_record(
                    provider, instance, f"export_recovery_failed:{type(exc).__name__}")
        finally:
            raise


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--region", required=True)
    parser.add_argument("--step", type=int, required=True)
    args = parser.parse_args(argv)
    return run_recovery(region=args.region, step=args.step)


if __name__ == "__main__":
    raise SystemExit(main())