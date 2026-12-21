"""
gcp.gpu_lab -- rent a GPU for an experiment, and never forget it is running
============================================================================

::

    PYTHONPATH=chess-trainer python -m chess_trainer.gcp.gpu_lab status
    PYTHONPATH=chess-trainer python -m chess_trainer.gcp.gpu_lab create --ttl 60
    PYTHONPATH=chess-trainer python -m chess_trainer.gcp.gpu_lab create --dry-run
    PYTHONPATH=chess-trainer python -m chess_trainer.gcp.gpu_lab stop   NAME --zone Z
    PYTHONPATH=chess-trainer python -m chess_trainer.gcp.gpu_lab delete NAME --zone Z

The failure mode this is built against
--------------------------------------
The expensive mistake with cloud GPUs is never the experiment -- it is the VM
that stayed up afterwards. An A100 left running over a long weekend costs more
than every training run this project has done. Nobody plans that; they just
close the laptop.

So the design rule here is: **a VM created by this tool cannot outlive its
TTL, even if this workspace disappears.** Three mechanisms, in decreasing order
of trustworthiness:

1. ``scheduling.maxRunDuration`` with ``instanceTerminationAction=DELETE``.
   This is enforced by Google's control plane, not by us and not by the guest
   OS. Once the VM is created the deadline exists independently of this
   workspace, this repo, and the network. If everything else here is broken,
   this still fires. It *deletes* rather than stops, so the boot disk stops
   billing too.
2. A guest-side ``shutdown -h`` scheduled at boot, a couple of minutes before
   the hard deadline, so the machine powers down cleanly.
3. A label carrying the expiry timestamp, so ``status`` can show a countdown and
   a human can spot an outlier.

There is deliberately **no flag to disable the TTL**. ``--ttl`` only chooses how
long, within a ceiling. An option to turn the safety off is an option somebody
will use at 2am.

Spot by default
---------------
Spot VMs cost roughly a third of on-demand and can be reclaimed by Google at
any time. For experiments that is the right trade, and it is a second cost
ceiling. ``--on-demand`` exists for when capacity is refused, and says so
loudly.

Image choice
------------
We boot a Deep Learning VM image from Google's ``deeplearning-platform-release``
project. Those images ship the NVIDIA driver, CUDA and PyTorch already
installed. On a plain Ubuntu image you spend the first ten minutes of a rented
GPU installing drivers -- paying GPU rates to run apt. We resolve an image
*family* rather than pinning a build, so the image stays current, and we try a
short preference list because families do get retired.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import sys
import time
from dataclasses import dataclass
from typing import Any

from chess_trainer.gcp import catalog
from chess_trainer.gcp.wif import WifError, credentials_and_project

#: Every VM this tool creates carries this label. ``status`` uses it to tell
#: "ours" from anything else in the project.
MANAGED_LABEL = "managed-by"
MANAGED_VALUE = "chess-trainer-gpu-lab"

#: TTL bounds, in minutes. The ceiling is a policy choice: a day is long enough
#: for any experiment we would run from a workspace, and short enough that the
#: worst-case forgotten-VM bill stays survivable.
DEFAULT_TTL_MINUTES = 60
MIN_TTL_MINUTES = 5
MAX_TTL_MINUTES = 24 * 60

#: Deep Learning VM image families, most preferred first.
IMAGE_PROJECT = "deeplearning-platform-release"
IMAGE_FAMILIES = (
    "pytorch-latest-gpu",
    "common-cu124-ubuntu-2204-py310",
    "common-cu123-py310",
    "common-gpu-debian-11-py310",
)

DEFAULT_DISK_GB = 100


class LabError(RuntimeError):
    """A problem the user can act on."""


# ---------------------------------------------------------------------------
# Building the request
# ---------------------------------------------------------------------------
def startup_script(ttl_minutes: int) -> str:
    """Guest-side backstop shutdown, scheduled the moment the VM boots.

    This is layer 2 of the auto-shutdown. It matters when the guest is healthy
    but the workload has hung: a clean power-off a little before the hard
    deadline avoids losing whatever the job flushed to disk. We schedule it 2
    minutes early so it runs *before* the control plane deletes the VM.
    """
    guest_minutes = max(1, ttl_minutes - 2)
    return (
        "#!/bin/bash\n"
        "# Installed by chess_trainer.gcp.gpu_lab -- guest-side TTL backstop.\n"
        "# The authoritative deadline is scheduling.maxRunDuration on the\n"
        "# instance; this is a clean-shutdown layer in front of it.\n"
        f"shutdown -h +{guest_minutes} "
        f'"gpu_lab TTL of {ttl_minutes} minutes reached" || true\n'
    )


def resolve_image(credentials: Any, families: tuple[str, ...] = IMAGE_FAMILIES) -> tuple[str, str]:
    """Return ``(self_link, family)`` for the first Deep Learning family that resolves."""
    from google.api_core import exceptions as gexc
    from google.cloud import compute_v1

    images = compute_v1.ImagesClient(credentials=credentials)
    errors: list[str] = []
    for family in families:
        try:
            image = images.get_from_family(project=IMAGE_PROJECT, family=family)
            return image.self_link, family
        except gexc.GoogleAPICallError as exc:
            errors.append(f"{family}: {type(exc).__name__}")
    raise LabError(
        "Could not resolve any Deep Learning VM image family.\n  " + "\n  ".join(errors)
    )


def build_instance(
    *,
    name: str,
    zone: str,
    accelerator: catalog.Accelerator,
    ttl_minutes: int,
    image_link: str,
    spot: bool,
    disk_gb: int,
    expires_at: int,
) -> Any:
    """Assemble the Compute Engine instance resource, safety rails included."""
    from google.cloud import compute_v1

    scheduling = compute_v1.Scheduling(
        provisioning_model="SPOT" if spot else "STANDARD",
        # Spot instances can never live-migrate, so maintenance must terminate.
        on_host_maintenance="TERMINATE",
        automatic_restart=False,
        # THE safety rail: a control-plane deadline that outlives this workspace.
        max_run_duration=compute_v1.Duration(seconds=ttl_minutes * 60),
        # DELETE, not STOP -- a stopped VM still bills for its boot disk.
        instance_termination_action="DELETE",
    )

    instance = compute_v1.Instance(
        name=name,
        machine_type=f"zones/{zone}/machineTypes/{accelerator.machine_type}",
        scheduling=scheduling,
        disks=[
            compute_v1.AttachedDisk(
                boot=True,
                auto_delete=True,
                initialize_params=compute_v1.AttachedDiskInitializeParams(
                    source_image=image_link,
                    disk_size_gb=disk_gb,
                    disk_type=f"zones/{zone}/diskTypes/pd-balanced",
                ),
            )
        ],
        network_interfaces=[
            compute_v1.NetworkInterface(
                network="global/networks/default",
                access_configs=[
                    compute_v1.AccessConfig(name="External NAT", type_="ONE_TO_ONE_NAT")
                ],
            )
        ],
        labels={
            MANAGED_LABEL: MANAGED_VALUE,
            "ttl-minutes": str(ttl_minutes),
            "expires-at-unix": str(expires_at),
            "accelerator": accelerator.key.replace(".", "-"),
        },
        metadata=compute_v1.Metadata(
            items=[
                compute_v1.Items(key="startup-script", value=startup_script(ttl_minutes)),
                # Deep Learning images install the driver on first boot when asked.
                compute_v1.Items(key="install-nvidia-driver", value="True"),
            ]
        ),
        # No service account attached on purpose: the VM is a compute sandbox and
        # has no business holding this project's credentials. Opt in explicitly
        # with --service-account if a job genuinely needs to read from GCS.
        service_accounts=[],
    )

    # Only the N1-attached accelerators take guestAccelerators. For g2/a2/a3 the
    # GPUs are part of the machine type and sending this field is an error.
    if accelerator.attach:
        instance.guest_accelerators = [
            compute_v1.AcceleratorConfig(
                accelerator_count=accelerator.gpus,
                accelerator_type=f"zones/{zone}/acceleratorTypes/{accelerator.accelerator_type}",
            )
        ]
    return instance


def clamp_ttl(minutes: int) -> int:
    if minutes < MIN_TTL_MINUTES:
        raise LabError(f"--ttl must be at least {MIN_TTL_MINUTES} minutes (got {minutes}).")
    if minutes > MAX_TTL_MINUTES:
        raise LabError(
            f"--ttl must be at most {MAX_TTL_MINUTES} minutes / 24h (got {minutes}). "
            "This ceiling is deliberate: it bounds what a forgotten VM can cost."
        )
    return minutes


# ---------------------------------------------------------------------------
# Reading the world back
# ---------------------------------------------------------------------------
@dataclass
class VmView:
    name: str
    zone: str
    status: str
    machine_type: str
    accelerators: str
    spot: bool
    created: str
    expires_at: int | None
    managed: bool
    disk_gb: int

    @property
    def age_hours(self) -> float | None:
        try:
            created = dt.datetime.fromisoformat(self.created)
        except (TypeError, ValueError):
            return None
        now = dt.datetime.now(dt.timezone.utc)
        if created.tzinfo is None:
            created = created.replace(tzinfo=dt.timezone.utc)
        return max(0.0, (now - created).total_seconds() / 3600.0)

    @property
    def usd_hr(self) -> float | None:
        return catalog.estimate_usd_hr(self.machine_type, spot=self.spot, disk_gb=self.disk_gb)

    @property
    def spent_so_far(self) -> float | None:
        rate, age = self.usd_hr, self.age_hours
        if rate is None or age is None or self.status != "RUNNING":
            return None
        return rate * age

    @property
    def remaining_minutes(self) -> float | None:
        if not self.expires_at:
            return None
        return (self.expires_at - time.time()) / 60.0


def _describe_accelerators(instance: Any) -> str:
    parts = [
        f"{a.accelerator_count}x{a.accelerator_type.rsplit('/', 1)[-1]}"
        for a in (instance.guest_accelerators or [])
    ]
    if parts:
        return ", ".join(parts)
    # g2/a2/a3 machines carry their GPUs implicitly; name them from the catalog.
    short = instance.machine_type.rsplit("/", 1)[-1]
    for accelerator in catalog.ACCELERATORS.values():
        if accelerator.machine_type.split("-", 1)[0] == short.split("-", 1)[0]:
            return f"{accelerator.gpus}x{accelerator.accelerator_type} (built in)"
    return "-"


def list_vms(credentials: Any, project_id: str, *, managed_only: bool = True) -> list[VmView]:
    """Every instance in the project, or just the ones this tool created.

    We filter in Python rather than with a server-side filter expression: label
    keys containing hyphens are awkward to quote in the Compute filter language,
    and the instance count in an experiment project is tiny.
    """
    from google.cloud import compute_v1

    client = compute_v1.InstancesClient(credentials=credentials)
    request = compute_v1.AggregatedListInstancesRequest(
        project=project_id, return_partial_success=True
    )
    views: list[VmView] = []
    for scope, scoped in client.aggregated_list(request=request):
        for instance in getattr(scoped, "instances", []) or []:
            labels = dict(instance.labels or {})
            managed = labels.get(MANAGED_LABEL) == MANAGED_VALUE
            if managed_only and not managed:
                continue
            expires_raw = labels.get("expires-at-unix")
            disk_gb = 0
            if instance.disks:
                disk_gb = int(getattr(instance.disks[0], "disk_size_gb", 0) or 0)
            views.append(
                VmView(
                    name=instance.name,
                    zone=scope.split("/", 1)[-1],
                    status=instance.status,
                    machine_type=instance.machine_type.rsplit("/", 1)[-1],
                    accelerators=_describe_accelerators(instance),
                    spot=(instance.scheduling.provisioning_model == "SPOT"),
                    created=instance.creation_timestamp,
                    expires_at=int(expires_raw) if (expires_raw or "").isdigit() else None,
                    managed=managed,
                    disk_gb=disk_gb,
                )
            )
    views.sort(key=lambda v: (v.zone, v.name))
    return views


def render_status(views: list[VmView], *, managed_only: bool) -> str:
    if not views:
        scope = "created by gpu_lab" if managed_only else "in this project"
        return (
            f"No instances {scope}. Nothing is running, nothing is billing.\n"
            + ("\nRun with --all to include VMs created outside this tool." if managed_only else "")
        )

    lines = [
        f"{'NAME':<26} {'ZONE':<16} {'STATUS':<11} {'GPUS':<26} "
        f"{'MODE':<9} {'TTL LEFT':<10} {'$/HR':<7} SPENT",
        "-" * 118,
    ]
    burn = 0.0
    for view in views:
        rate = view.usd_hr
        if rate is not None and view.status == "RUNNING":
            burn += rate
        if view.remaining_minutes is None:
            ttl = "-" if view.managed else "UNMANAGED"
        elif view.remaining_minutes <= 0:
            ttl = "expiring"
        else:
            ttl = f"{view.remaining_minutes:.0f}m"
        spent = view.spent_so_far
        lines.append(
            f"{view.name:<26} {view.zone:<16} {view.status:<11} {view.accelerators:<26} "
            f"{'spot' if view.spot else 'on-demand':<9} {ttl:<10} "
            f"{('$' + format(rate, '.2f')) if rate is not None else '?':<7} "
            f"{('$' + format(spent, '.2f')) if spent is not None else '-'}"
        )

    lines.append("")
    lines.append(f"Burn rate now: about ${burn:.2f}/hr ({catalog.PRICE_SNAPSHOT}).")
    unmanaged = [v for v in views if not v.managed]
    if unmanaged:
        lines.append(
            f"WARNING: {len(unmanaged)} instance(s) were not created by gpu_lab and carry "
            "no TTL. Nothing will shut them down automatically."
        )
    if managed_only:
        lines.append("Only gpu_lab-created VMs shown; use --all to see everything in the project.")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Commands
# ---------------------------------------------------------------------------
def _client_and_project(args: argparse.Namespace) -> tuple[Any, str]:
    from chess_trainer.gcp.wif import load_credential_config

    cfg = load_credential_config(args.config)
    return credentials_and_project(cfg, project=args.project)


def cmd_create(args: argparse.Namespace) -> int:
    from google.api_core import exceptions as gexc
    from google.cloud import compute_v1

    ttl = clamp_ttl(args.ttl)
    accelerator = catalog.get(args.accelerator)
    zone = args.zone or catalog.DEFAULT_ZONE
    name = args.name or f"gpu-lab-{accelerator.key}-{int(time.time()) % 100000}"
    spot = not args.on_demand
    expires_at = int(time.time()) + ttl * 60

    if args.dry_run:
        # Dry runs must not need credentials -- the point is to inspect the
        # request shape (and prove the TTL is in it) before spending anything.
        image_link = (
            f"projects/{IMAGE_PROJECT}/global/images/family/{IMAGE_FAMILIES[0]}  (unresolved: dry run)"
        )
    else:
        credentials, project_id = _client_and_project(args)
        image_link, family = resolve_image(credentials)
        print(f"image: {family} -> {image_link.rsplit('/', 1)[-1]}")

    instance = build_instance(
        name=name,
        zone=zone,
        accelerator=accelerator,
        ttl_minutes=ttl,
        image_link=image_link,
        spot=spot,
        disk_gb=args.disk_gb,
        expires_at=expires_at,
    )

    rate = accelerator.usd_hr(spot=spot) + args.disk_gb * catalog.DISK_USD_PER_GB_HOUR
    print(f"name        {name}")
    print(f"zone        {zone}")
    print(f"machine     {accelerator.machine_type}  ({accelerator.accelerator_type})")
    print(f"mode        {'SPOT' if spot else 'ON-DEMAND'}")
    print(f"ttl         {ttl} min -- hard delete at "
          f"{dt.datetime.fromtimestamp(expires_at, dt.timezone.utc):%Y-%m-%d %H:%M} UTC")
    print(f"est cost    ${rate:.2f}/hr, so at most ${rate * ttl / 60:.2f} for this TTL "
          f"({catalog.PRICE_SNAPSHOT})")

    if args.dry_run:
        print("\n--- instance resource (dry run, nothing created) ---")
        print(compute_v1.Instance.to_json(instance))
        return 0

    if not args.on_demand:
        print("\nSpot capacity can be refused; that is a normal outcome, not a bug.")

    client = compute_v1.InstancesClient(credentials=credentials)
    try:
        operation = client.insert(
            project=project_id, zone=zone, instance_resource=instance
        )
        operation.result(timeout=args.timeout)
    except gexc.GoogleAPICallError as exc:
        print(f"\ncreate failed: {type(exc).__name__}: {exc}", file=sys.stderr)
        print(
            "\nIf this mentions quota, run:\n"
            "  PYTHONPATH=chess-trainer python -m chess_trainer.gcp.gpu_report "
            f"--accelerator {accelerator.key}",
            file=sys.stderr,
        )
        return 1
    except Exception as exc:  # noqa: BLE001 -- operation timeout etc.
        print(f"\ncreate did not confirm in time: {type(exc).__name__}: {exc}", file=sys.stderr)
        print("Check `gpu_lab status` -- the VM may still be coming up.", file=sys.stderr)
        return 1

    print(f"\ncreated. ssh with:\n  gcloud compute ssh {name} --zone {zone} --project {project_id}")
    print(f"delete early (recommended) with:\n"
          f"  PYTHONPATH=chess-trainer python -m chess_trainer.gcp.gpu_lab delete {name} --zone {zone}")
    return 0


def cmd_stop(args: argparse.Namespace) -> int:
    from google.api_core import exceptions as gexc
    from google.cloud import compute_v1

    credentials, project_id = _client_and_project(args)
    client = compute_v1.InstancesClient(credentials=credentials)
    try:
        client.stop(project=project_id, zone=args.zone, instance=args.name).result(
            timeout=args.timeout
        )
    except gexc.GoogleAPICallError as exc:
        print(f"stop failed: {exc}", file=sys.stderr)
        return 1
    print(f"stopped {args.name}.")
    print(
        "Note: a stopped VM still bills for its boot disk, and stopping does NOT\n"
        "cancel the TTL -- the instance is still deleted at its deadline. If you\n"
        "are finished, `delete` is the cheaper verb."
    )
    return 0


def cmd_delete(args: argparse.Namespace) -> int:
    from google.api_core import exceptions as gexc
    from google.cloud import compute_v1

    credentials, project_id = _client_and_project(args)
    client = compute_v1.InstancesClient(credentials=credentials)
    try:
        client.delete(project=project_id, zone=args.zone, instance=args.name).result(
            timeout=args.timeout
        )
    except gexc.GoogleAPICallError as exc:
        print(f"delete failed: {exc}", file=sys.stderr)
        return 1
    print(f"deleted {args.name}. Boot disk went with it; billing for this VM has stopped.")
    return 0


def cmd_status(args: argparse.Namespace) -> int:
    credentials, project_id = _client_and_project(args)
    views = list_vms(credentials, project_id, managed_only=not args.all)
    if args.json:
        print(json.dumps([v.__dict__ for v in views], indent=2, default=str))
        return 0
    print(f"project {project_id}")
    print(render_status(views, managed_only=not args.all))
    return 0


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m chess_trainer.gcp.gpu_lab",
        description="Create, watch and destroy spot GPU VMs that cannot outlive their TTL.",
    )
    parser.add_argument("--project", default=None)
    parser.add_argument("--config", default=None, help="path to the WIF credential config JSON")
    parser.add_argument("--timeout", type=float, default=300.0, help="seconds to await an operation")
    sub = parser.add_subparsers(dest="command", required=True)

    p_create = sub.add_parser("create", help="create a spot GPU VM with a mandatory auto-shutdown")
    p_create.add_argument("--name", default=None)
    p_create.add_argument("--zone", default=None, help=f"default: {catalog.DEFAULT_ZONE}")
    p_create.add_argument(
        "--accelerator", default=catalog.DEFAULT_ACCELERATOR, choices=sorted(catalog.ACCELERATORS)
    )
    p_create.add_argument(
        "--ttl",
        type=int,
        default=DEFAULT_TTL_MINUTES,
        help=f"minutes before the VM is force-deleted "
        f"({MIN_TTL_MINUTES}-{MAX_TTL_MINUTES}, default {DEFAULT_TTL_MINUTES}). Cannot be disabled.",
    )
    p_create.add_argument("--disk-gb", type=int, default=DEFAULT_DISK_GB)
    p_create.add_argument(
        "--on-demand",
        action="store_true",
        help="use a standard (non-spot) VM -- roughly 3x the price; for when spot is refused",
    )
    p_create.add_argument(
        "--dry-run", action="store_true", help="print the instance resource and create nothing"
    )
    p_create.set_defaults(func=cmd_create)

    p_stop = sub.add_parser("stop", help="stop a VM (disk keeps billing; TTL still applies)")
    p_stop.add_argument("name")
    p_stop.add_argument("--zone", required=True)
    p_stop.set_defaults(func=cmd_stop)

    p_delete = sub.add_parser("delete", help="delete a VM and its boot disk")
    p_delete.add_argument("name")
    p_delete.add_argument("--zone", required=True)
    p_delete.set_defaults(func=cmd_delete)

    p_status = sub.add_parser("status", help="what is running, for how much longer, at what cost")
    p_status.add_argument("--all", action="store_true", help="include VMs not created by gpu_lab")
    p_status.add_argument("--json", action="store_true")
    p_status.set_defaults(func=cmd_status)

    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        return int(args.func(args))
    except (LabError, WifError) as exc:
        print(f"{exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
