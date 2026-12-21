"""
gcp.gpu_report -- can this project actually start a GPU, and where?
====================================================================

::

    PYTHONPATH=chess-trainer python -m chess_trainer.gcp.gpu_report
    PYTHONPATH=chess-trainer python -m chess_trainer.gcp.gpu_report --accelerator a100
    PYTHONPATH=chess-trainer python -m chess_trainer.gcp.gpu_report --json

Strictly read-only. It answers the three questions that decide whether
:mod:`gpu_lab` can do anything at all, in the order they can block you:

1. **Is the Compute Engine API enabled?** A brand-new project has it off, and
   every call fails with the same 403 until somebody turns it on.
2. **Which zones stock the accelerator?** Availability is per-zone, not
   per-region, and the set changes over time. We ask Google rather than
   hardcoding a list that will rot.
3. **What is the GPU quota?** This is the one that surprises people. A fresh
   project's GPU quota is **zero** in every region, so the first VM creation
   fails with a quota error that reads like a bug. Quota is also *per accelerator
   and per region*, and Spot VMs draw on a separate preemptible quota -- so we
   report the specific number that matters and, when it is zero, print the exact
   request to file.

Nothing here creates, modifies or costs anything.
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict, dataclass, field
from typing import Any

from chess_trainer.gcp import catalog
from chess_trainer.gcp.wif import WifError, credentials_and_project

#: Quota metrics that are global rather than regional.
GLOBAL_GPU_METRIC = "GPUS_ALL_REGIONS"


@dataclass
class QuotaLine:
    region: str
    metric: str
    limit: float
    usage: float

    @property
    def available(self) -> float:
        return self.limit - self.usage


@dataclass
class Readiness:
    project_id: str
    accelerator_key: str
    accelerator_type: str
    compute_api_enabled: bool = False
    compute_api_error: str = ""
    zones: list[str] = field(default_factory=list)
    global_limit: float | None = None
    spot_quota: list[QuotaLine] = field(default_factory=list)
    on_demand_quota: list[QuotaLine] = field(default_factory=list)

    @property
    def best_spot_region(self) -> QuotaLine | None:
        usable = [q for q in self.spot_quota if q.available >= 1]
        return max(usable, key=lambda q: q.available) if usable else None

    @property
    def best_on_demand_region(self) -> QuotaLine | None:
        usable = [q for q in self.on_demand_quota if q.available >= 1]
        return max(usable, key=lambda q: q.available) if usable else None

    @property
    def ready(self) -> bool:
        return bool(
            self.compute_api_enabled
            and self.zones
            and (self.best_spot_region or self.best_on_demand_region)
        )


# ---------------------------------------------------------------------------
# Probes
# ---------------------------------------------------------------------------
def _is_service_disabled(exc: Exception) -> bool:
    """Distinguish 'the API is switched off' from 'you lack permission'.

    Both arrive as HTTP 403. Google marks the first with a ``SERVICE_DISABLED``
    reason (older responses said ``accessNotConfigured``), and the message names
    the activation URL. Getting this wrong sends the user to fix IAM when they
    actually need to enable an API, so it is worth the explicit check.
    """
    text = f"{exc}"
    return any(
        marker in text
        for marker in ("SERVICE_DISABLED", "accessNotConfigured", "has not been used in project")
    )


def gather(project_id: str, credentials: Any, accelerator: catalog.Accelerator) -> Readiness:
    """Run every read-only probe and return the collected picture."""
    from google.api_core import exceptions as gexc
    from google.cloud import compute_v1

    report = Readiness(
        project_id=project_id,
        accelerator_key=accelerator.key,
        accelerator_type=accelerator.accelerator_type,
    )

    projects = compute_v1.ProjectsClient(credentials=credentials)

    # 1 + 3a: one call answers "is the API on?" and gives the global GPU cap.
    try:
        project = projects.get(project=project_id)
        report.compute_api_enabled = True
        for quota in project.quotas:
            if quota.metric == GLOBAL_GPU_METRIC:
                report.global_limit = float(quota.limit)
    except gexc.GoogleAPICallError as exc:
        report.compute_api_enabled = not _is_service_disabled(exc)
        report.compute_api_error = f"{type(exc).__name__}: {exc}"
        if not report.compute_api_enabled:
            return report  # Nothing else can succeed; stop and report clearly.

    # 2: which zones stock this accelerator right now.
    try:
        accel_client = compute_v1.AcceleratorTypesClient(credentials=credentials)
        pages = accel_client.aggregated_list(project=project_id)
        zones: set[str] = set()
        for scope, scoped in pages:
            for item in getattr(scoped, "accelerator_types", []) or []:
                if item.name == accelerator.accelerator_type:
                    zones.add(scope.split("/", 1)[-1])
        report.zones = sorted(zones)
    except gexc.GoogleAPICallError as exc:
        report.compute_api_error = report.compute_api_error or f"zone lookup failed: {exc}"

    # 3b: per-region quota for this accelerator, spot and on-demand.
    try:
        regions = compute_v1.RegionsClient(credentials=credentials)
        for region in regions.list(project=project_id):
            for quota in region.quotas:
                if quota.metric == accelerator.spot_quota_metric:
                    report.spot_quota.append(
                        QuotaLine(region.name, quota.metric, float(quota.limit), float(quota.usage))
                    )
                elif quota.metric == accelerator.quota_metric:
                    report.on_demand_quota.append(
                        QuotaLine(region.name, quota.metric, float(quota.limit), float(quota.usage))
                    )
    except gexc.GoogleAPICallError as exc:
        report.compute_api_error = report.compute_api_error or f"quota lookup failed: {exc}"

    report.spot_quota.sort(key=lambda q: (-q.available, q.region))
    report.on_demand_quota.sort(key=lambda q: (-q.available, q.region))
    return report


# ---------------------------------------------------------------------------
# Rendering
# ---------------------------------------------------------------------------
def quota_request_text(
    report: Readiness, accelerator: catalog.Accelerator, *, region: str, spot: bool, amount: int
) -> str:
    """The exact quota increase to file, written so it can be followed verbatim."""
    metric = accelerator.spot_quota_metric if spot else accelerator.quota_metric
    return "\n".join(
        [
            f"  Console   https://console.cloud.google.com/iam-admin/quotas"
            f"?project={report.project_id}",
            f"  Filter    Service = Compute Engine API,  Metric = {metric}",
            f"  Metric id {accelerator.cloud_quotas_metric(spot=spot)}",
            f"  Region    {region}",
            f"  Increase  0  ->  {amount}   ({'Spot' if spot else 'on-demand'}"
            f" {accelerator.accelerator_type})",
        ]
    )


def render(report: Readiness, accelerator: catalog.Accelerator) -> str:
    lines: list[str] = []
    out = lines.append

    out(f"GPU readiness -- project {report.project_id}")
    out(f"target: {accelerator.accelerator_type} ({accelerator.vram_gb}GB) "
        f"on {accelerator.machine_type} -- {accelerator.note}")
    out("")

    # 1. API
    if report.compute_api_enabled:
        out("[ok]   Compute Engine API is enabled")
    else:
        out("[BLOCK] Compute Engine API is NOT enabled")
        out(f"        {report.compute_api_error}")
        out("        Enable it with:")
        out(f"          gcloud services enable compute.googleapis.com --project={report.project_id}")
        out("")
        out("Nothing else can be checked until the API is on.")
        return "\n".join(lines)

    # 2. Zones
    if report.zones:
        preview = ", ".join(report.zones[:12])
        more = f"  (+{len(report.zones) - 12} more)" if len(report.zones) > 12 else ""
        out(f"[ok]   {accelerator.accelerator_type} offered in {len(report.zones)} zones")
        out(f"        {preview}{more}")
    else:
        out(f"[BLOCK] no zone offers {accelerator.accelerator_type} in this project")
    out("")

    # 3. Quota
    if report.global_limit is not None:
        marker = "ok" if report.global_limit >= 1 else "BLOCK"
        out(f"[{marker}]{' ' * (2 if marker == 'ok' else 0)} "
            f"global GPUS_ALL_REGIONS limit: {report.global_limit:g}")

    spot_best = report.best_spot_region
    if spot_best:
        out(f"[ok]   Spot quota available: {spot_best.available:g} "
            f"{accelerator.spot_quota_metric} in {spot_best.region}")
    else:
        out(f"[BLOCK] Spot quota is zero everywhere ({accelerator.spot_quota_metric})")

    ondemand_best = report.best_on_demand_region
    if ondemand_best:
        out(f"[ok]   On-demand quota available: {ondemand_best.available:g} "
            f"{accelerator.quota_metric} in {ondemand_best.region}")
    else:
        out(f"[note] On-demand quota is zero everywhere ({accelerator.quota_metric})")

    out("")
    if report.ready:
        zone_hint = ""
        if spot_best:
            zone = next((z for z in report.zones if z.startswith(spot_best.region + "-")), None)
            zone_hint = f" --zone {zone}" if zone else ""
        out("READY. Launch one with:")
        out(f"  PYTHONPATH=chess-trainer python -m chess_trainer.gcp.gpu_lab create \\")
        out(f"      --accelerator {accelerator.key}{zone_hint} --ttl 60")
        out(f"  (spot, about ${accelerator.spot_usd_hr:.2f}/hr -- "
            f"{catalog.PRICE_SNAPSHOT})")
    else:
        out("NOT READY. File this quota request:")
        out("")
        region = (
            spot_best.region
            if spot_best
            else (report.zones[0].rsplit("-", 1)[0] if report.zones else "us-central1")
        )
        out(quota_request_text(report, accelerator, region=region, spot=True, amount=accelerator.gpus))
        out("")
        out("  Notes: Spot VMs draw on the PREEMPTIBLE_* quota, so raising the")
        out("  on-demand metric alone will not unblock a spot launch. New projects")
        out("  and projects without billing history are often refused on the first")
        out("  ask; a one-GPU request in a common region is the one most likely to")
        out("  be granted.")
        if report.global_limit is not None and report.global_limit < 1:
            out("")
            out(f"  GPUS_ALL_REGIONS is also {report.global_limit:g}; raise that too or the")
            out("  per-region grant will not take effect.")

    return "\n".join(lines)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m chess_trainer.gcp.gpu_report",
        description="Read-only GPU readiness report for the federated GCP project.",
    )
    parser.add_argument(
        "--accelerator",
        default=catalog.DEFAULT_ACCELERATOR,
        choices=sorted(catalog.ACCELERATORS),
        help=f"which GPU to check (default: {catalog.DEFAULT_ACCELERATOR})",
    )
    parser.add_argument("--project", default=None)
    parser.add_argument("--config", default=None, help="path to the WIF credential config JSON")
    parser.add_argument("--json", action="store_true", help="machine-readable output")
    args = parser.parse_args(argv)

    accelerator = catalog.get(args.accelerator)
    try:
        from chess_trainer.gcp.wif import load_credential_config

        cfg = load_credential_config(args.config)
        credentials, project_id = credentials_and_project(cfg, project=args.project)
    except WifError as exc:
        print(f"{exc}", file=sys.stderr)
        return 2

    report = gather(project_id, credentials, accelerator)

    if args.json:
        payload: dict[str, Any] = asdict(report)
        payload["ready"] = report.ready
        print(json.dumps(payload, indent=2, default=str))
    else:
        print(render(report, accelerator))
    return 0 if report.ready else 1


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
