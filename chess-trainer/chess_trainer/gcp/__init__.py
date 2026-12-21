"""
chess_trainer.gcp -- keyless Google Cloud access and safe GPU experiments
=========================================================================

Three small modules, in the order you would use them:

``wif``
    Workload Identity Federation plumbing. Finds the credential config that
    ``gcloud iam workload-identity-pools create-cred-config`` produced, probes
    the local Replit identity endpoint, and proves Application Default
    Credentials (ADC) work end to end. No private key is ever stored.

``gpu_report``
    Read-only readiness check: is the Compute API on, which zones actually
    stock the accelerator we want, and what GPU quota does the project have?
    Prints the exact quota request to file when the answer is "zero".

``gpu_lab``
    A deliberately small launcher for **spot** GPU VMs that always carries a
    hard, GCP-enforced auto-shutdown, so a forgotten VM cannot quietly bill
    for days.

The safety rule shared by all three: **never log a token.** The identity
endpoint response and the resulting access tokens stay out of stdout, out of
logs, and out of the report files.
"""

from __future__ import annotations

__all__ = ["wif", "gpu_report", "gpu_lab"]
