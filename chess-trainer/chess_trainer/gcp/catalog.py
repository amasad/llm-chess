"""
gcp.catalog -- what GPUs we might rent, and what they cost
===========================================================

A tiny lookup table shared by :mod:`gpu_report` (which asks "can we get one?")
and :mod:`gpu_lab` (which asks "how do we ask for one safely?").

Two details here are easy to get wrong and expensive to discover at 3am:

**Not every GPU attaches to any machine.** The old accelerators (T4, V100, P100)
are *attached* to a general-purpose N1 machine via ``guestAccelerators``. The
newer ones are welded into a dedicated machine family -- L4 into ``g2-*``,
A100 into ``a2-*``, H100 into ``a3-*`` -- and for those you must **not** send
``guestAccelerators`` at all; you just pick the machine type and the GPUs come
with it. Sending both is a confusing API error. The ``attach`` flag below
encodes which world each accelerator lives in.

**Spot capacity uses a different quota.** A project can have plenty of
``NVIDIA_L4_GPUS`` and still be unable to start a Spot VM, because Spot draws on
``PREEMPTIBLE_NVIDIA_L4_GPUS``. Since this package is spot-first, the
preemptible metric is the one that usually needs raising.

Prices are **rough us-central1 estimates** used only to show a burn rate, so a
running VM has a number attached to it rather than being an abstraction. They
are not billing data. Check the real numbers at
https://cloud.google.com/compute/gpus-pricing
"""

from __future__ import annotations

from dataclasses import dataclass

#: Human reminder that the numbers below are estimates, and roughly when they
#: were written down.
PRICE_SNAPSHOT = "rough us-central1 estimates, snapshot 2026-08"

#: Persistent disk is small compared to the GPU but not zero: pd-balanced runs
#: about $0.10 per GB-month, which we amortise into an hourly figure.
DISK_USD_PER_GB_HOUR = 0.10 / 730.0


@dataclass(frozen=True)
class Accelerator:
    """One rentable GPU configuration."""

    key: str
    """Short name used on the command line, e.g. ``l4``."""

    accelerator_type: str
    """Compute API accelerator type, e.g. ``nvidia-l4``."""

    quota_metric: str
    """Legacy per-region quota metric, e.g. ``NVIDIA_L4_GPUS``."""

    machine_type: str
    """Default machine type to pair with this accelerator."""

    attach: bool
    """True when the GPU must be requested via ``guestAccelerators`` (N1 family)."""

    gpus: int
    """How many GPUs the default configuration yields."""

    vram_gb: int
    on_demand_usd_hr: float
    spot_usd_hr: float
    note: str = ""

    @property
    def spot_quota_metric(self) -> str:
        """Spot VMs consume the preemptible flavour of the quota."""
        return f"PREEMPTIBLE_{self.quota_metric}"

    def cloud_quotas_metric(self, *, spot: bool) -> str:
        """The lower-case metric id used by the Cloud Quotas console/API."""
        metric = self.spot_quota_metric if spot else self.quota_metric
        return f"compute.googleapis.com/{metric.lower()}"

    def usd_hr(self, *, spot: bool) -> float:
        return self.spot_usd_hr if spot else self.on_demand_usd_hr


#: The catalog, cheapest first. Deliberately short: these are the configurations
#: worth reaching for from this project, not everything Google sells.
ACCELERATORS: dict[str, Accelerator] = {
    a.key: a
    for a in (
        Accelerator(
            key="t4",
            accelerator_type="nvidia-tesla-t4",
            quota_metric="NVIDIA_T4_GPUS",
            machine_type="n1-standard-8",
            attach=True,
            gpus=1,
            vram_gb=16,
            on_demand_usd_hr=0.73,
            spot_usd_hr=0.20,
            note="cheapest; fine for inference and small experiments, no bf16",
        ),
        Accelerator(
            key="l4",
            accelerator_type="nvidia-l4",
            quota_metric="NVIDIA_L4_GPUS",
            machine_type="g2-standard-8",
            attach=False,
            gpus=1,
            vram_gb=24,
            on_demand_usd_hr=0.85,
            spot_usd_hr=0.28,
            note="default: best price/perf for 4B-class work, widely available on spot",
        ),
        Accelerator(
            key="a100",
            accelerator_type="nvidia-tesla-a100",
            quota_metric="NVIDIA_A100_GPUS",
            machine_type="a2-highgpu-1g",
            attach=False,
            gpus=1,
            vram_gb=40,
            on_demand_usd_hr=3.67,
            spot_usd_hr=1.47,
            note="40GB; real training capacity, scarce on spot",
        ),
        Accelerator(
            key="a100-80",
            accelerator_type="nvidia-a100-80gb",
            quota_metric="NVIDIA_A100_80GB_GPUS",
            machine_type="a2-ultragpu-1g",
            attach=False,
            gpus=1,
            vram_gb=80,
            on_demand_usd_hr=5.07,
            spot_usd_hr=2.03,
            note="80GB; scarce on spot, expect capacity refusals",
        ),
        Accelerator(
            key="h100",
            accelerator_type="nvidia-h100-80gb",
            quota_metric="NVIDIA_H100_GPUS",
            machine_type="a3-highgpu-8g",
            attach=False,
            gpus=8,
            vram_gb=80,
            on_demand_usd_hr=88.0,
            spot_usd_hr=35.0,
            note="sold only in 8-GPU blocks -- very expensive, read the TTL twice",
        ),
    )
}

#: What ``--accelerator`` defaults to.
DEFAULT_ACCELERATOR = "l4"

#: What ``--zone`` defaults to. us-central1-a stocks every accelerator above.
DEFAULT_ZONE = "us-central1-a"


def get(key: str) -> Accelerator:
    """Look up an accelerator by CLI key, with a helpful error."""
    try:
        return ACCELERATORS[key]
    except KeyError:
        raise KeyError(
            f"unknown accelerator {key!r}; choose one of: {', '.join(ACCELERATORS)}"
        ) from None


def by_accelerator_type(accelerator_type: str) -> Accelerator | None:
    """Reverse lookup, used when reporting on a VM we did not create."""
    for accelerator in ACCELERATORS.values():
        if accelerator.accelerator_type == accelerator_type:
            return accelerator
    return None


def estimate_usd_hr(machine_type: str, *, spot: bool, disk_gb: int = 0) -> float | None:
    """Best-effort hourly cost for a machine type, or ``None`` if unrecognised.

    Matching is by machine-type *prefix* so that, say, ``g2-standard-16`` is
    still recognised as an L4 machine even though the catalog only lists the
    8-vCPU variant. The estimate will be low in that case, which we say out loud
    wherever it is displayed.
    """
    short = machine_type.rsplit("/", 1)[-1]
    family = short.split("-", 1)[0]
    best: Accelerator | None = None
    for accelerator in ACCELERATORS.values():
        if accelerator.machine_type == short:
            best = accelerator
            break
        if accelerator.machine_type.split("-", 1)[0] == family and best is None:
            best = accelerator
    if best is None:
        return None
    return best.usd_hr(spot=spot) + disk_gb * DISK_USD_PER_GB_HOUR
