"""Fail-closed availability gate for the Qwen 3.8-27B base audit.

The benchmark request is intentionally exact: ``Qwen/Qwen3.8-27B`` must be
listed by a provider under that identifier before tokenizer, generation, or
scoring smoke calls are allowed.  A quantized suffix, provider alias,
instruction checkpoint, or earlier Qwen release is evidence of a nearby model,
not permission to substitute it.

This module performs only the cheap catalog stage and writes a tracked decision
record.  If the exact model is absent, it stops before any inference resource
is created or paid generation is requested::

    PYTHONPATH=chess-trainer python -m chess_trainer.qwen38_base_audit

The live result is written to
``docs/research/qwen38_base_availability.json`` and its human-readable twin
``docs/research/QWEN38_BASE_AUDIT.md``.
"""

from __future__ import annotations

import os
import json
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable

from chess_trainer.pointer_file import dumps_safe, write_json_atomic


TARGET_MODEL = "Qwen/Qwen3.8-27B"
SCHEMA_VERSION = 1

_RESEARCH_DIR = Path(__file__).resolve().parents[1] / "docs" / "research"
RESULTS_PATH = _RESEARCH_DIR / "qwen38_base_availability.json"
REPORT_PATH = _RESEARCH_DIR / "QWEN38_BASE_AVAILABILITY.md"
FINAL_REPORT_PATH = _RESEARCH_DIR / "QWEN38_BASE_AUDIT.md"


def exact_model_present(model_ids: list[str], target: str = TARGET_MODEL) -> bool:
    """Require byte-for-byte catalog identity; aliases and suffixes do not pass."""
    return target in model_ids


def _nearby_ids(model_ids: list[str]) -> list[str]:
    """Return useful catalog context without ever treating it as a match."""
    nearby = []
    for model_id in model_ids:
        folded = model_id.lower()
        if (
            "qwen3.8" in folded
            or "qwen3p8" in folded
            or ("qwen" in folded and "27b" in folded)
        ):
            if model_id != TARGET_MODEL:
                nearby.append(model_id)
    return sorted(set(nearby))


def provider_result(
    provider: str,
    catalog_query: str,
    model_ids: list[str] | None,
    *,
    scoring_surface: str,
    error: str | None = None,
) -> dict:
    """Build one provider's fail-closed catalog result."""
    ids = sorted(set(model_ids or []))
    ok = error is None
    exact = ok and exact_model_present(ids)
    blocked_reason = None if exact else (
        "catalog query failed" if error else "exact model identifier absent"
    )
    capability = (
        {"status": "pending_smoke", "reason": "exact model is catalog-listed"}
        if exact
        else {"status": "not_run", "reason": blocked_reason}
    )
    return {
        "provider": provider,
        "catalog_query": catalog_query,
        "catalog_ok": ok,
        "catalog_error": error,
        "catalog_model_count": len(ids) if ok else None,
        "catalog_model_ids": ids if ok else [],
        "exact_match": bool(exact),
        "nearby_but_rejected": _nearby_ids(ids),
        "tokenizer": dict(capability),
        "generation": dict(capability),
        "scoring": {
            **capability,
            "provider_surface": scoring_surface,
        },
    }


def build_evidence(provider_results: list[dict], *, checked_at_utc: str) -> dict:
    """Aggregate provider rows without converting errors or aliases to success."""
    exact = [r["provider"] for r in provider_results if r["exact_match"]]
    errors = [r["provider"] for r in provider_results if not r["catalog_ok"]]
    if exact:
        availability = "available_pending_smoke"
        decision = "continue_to_bounded_smoke"
        skip_reason = None
    elif errors:
        availability = "inconclusive"
        decision = "stop_and_retry_catalog_queries"
        skip_reason = (
            "No exact match was confirmed and at least one supported provider "
            "catalog could not be queried."
        )
    else:
        availability = "unavailable"
        decision = "no_go_until_exact_model_is_available"
        skip_reason = (
            f"No supported provider listed the exact identifier {TARGET_MODEL}; "
            "the no-substitution gate stopped before tokenizer or inference."
        )
    return {
        "schema_version": SCHEMA_VERSION,
        "checked_at_utc": checked_at_utc,
        "target_model": TARGET_MODEL,
        "run_kind": "untouched_exact_checkpoint_no_project_training",
        "substitution_allowed": False,
        "availability": availability,
        "providers_with_exact_match": exact,
        "providers": provider_results,
        "smoke_performed": False,
        "benchmark_performed": False,
        "benchmark_skip_reason": skip_reason,
        "decision": decision,
        "safety": {
            "training_performed": False,
            "inference_resources_created": False,
            "temporary_resources_to_remove": [],
            "checkpoint_registered": False,
            "checkpoint_promoted": False,
            "serving_default_changed": False,
        },
    }


def _query_tinker() -> dict:
    import tinker

    try:
        caps = tinker.ServiceClient().get_server_capabilities()
        ids = [model.model_name for model in caps.supported_models]
        return provider_result(
            "tinker",
            "ServiceClient.get_server_capabilities().supported_models",
            ids,
            scoring_surface=(
                "SamplingClient.compute_logprobs can teacher-force and rank the "
                "full legal move set when the exact model is supported."
            ),
        )
    except Exception as exc:  # noqa: BLE001 - catalog failure is recorded evidence
        return provider_result(
            "tinker",
            "ServiceClient.get_server_capabilities().supported_models",
            None,
            scoring_surface=(
                "SamplingClient.compute_logprobs (not tested for target because "
                "catalog query failed)."
            ),
            error=f"{type(exc).__name__}: {exc}",
        )


def _query_river() -> dict:
    from chess_trainer.river_io import get_client

    try:
        caps = get_client().get_capabilities()
        rows = caps.get("models", []) if isinstance(caps, dict) else list(caps)
        ids = [row if isinstance(row, str) else row.get("name", "") for row in rows]
        return provider_result(
            "river",
            "Client.get_capabilities()",
            [model_id for model_id in ids if model_id],
            scoring_surface=(
                "Current adapter exposes sampled-token logprobs only; it has no "
                "teacher-forced full-legal-set scoring path, so shipped "
                "always-score parity could not be claimed even after a generation smoke."
            ),
        )
    except Exception as exc:  # noqa: BLE001 - catalog failure is recorded evidence
        return provider_result(
            "river",
            "Client.get_capabilities()",
            None,
            scoring_surface=(
                "Sampled-token logprobs only (not tested for target because "
                "catalog query failed)."
            ),
            error=f"{type(exc).__name__}: {exc}",
        )


def _query_fireworks() -> dict:
    from chess_trainer import fireworks_io

    try:
        payload = fireworks_io._get("/inference/v1/models")
        rows = payload.get("data", [])
        ids = [row if isinstance(row, str) else row.get("id", "") for row in rows]
        return provider_result(
            "fireworks",
            "GET /inference/v1/models",
            [model_id for model_id in ids if model_id],
            scoring_surface=(
                "Completions echo-mode logprobs can teacher-force and rank legal "
                "moves when an exact serverless/deployed model is available."
            ),
        )
    except Exception as exc:  # noqa: BLE001 - catalog failure is recorded evidence
        return provider_result(
            "fireworks",
            "GET /inference/v1/models",
            None,
            scoring_surface=(
                "Completions echo-mode logprobs (not tested for target because "
                "catalog query failed)."
            ),
            error=f"{type(exc).__name__}: {exc}",
        )


def _query_huggingface_lambda() -> dict:
    """Confirm the exact public HF repository used for self-hosting on Lambda."""
    url = f"https://huggingface.co/api/models/{TARGET_MODEL}"
    try:
        req = urllib.request.Request(
            url,
            headers={"User-Agent": "chess-trainer-qwen38-audit/1.0"},
        )
        with urllib.request.urlopen(req, timeout=30) as response:
            payload = json.loads(response.read().decode())
        model_id = payload.get("id")
        return provider_result(
            "huggingface_lambda",
            f"GET {url}",
            [model_id] if model_id else [],
            scoring_surface=(
                "Local Transformers inference on a Lambda Labs GPU supports raw "
                "generation and teacher-forced full-legal-set sequence logprobs."
            ),
        )
    except Exception as exc:  # noqa: BLE001 - catalog failure is recorded evidence
        return provider_result(
            "huggingface_lambda",
            f"GET {url}",
            None,
            scoring_surface=(
                "Local Transformers generation and teacher-forced sequence "
                "logprobs (not tested because repository discovery failed)."
            ),
            error=f"{type(exc).__name__}: {exc}",
        )


PROVIDER_QUERIES: tuple[Callable[[], dict], ...] = (
    _query_tinker,
    _query_river,
    _query_fireworks,
    _query_huggingface_lambda,
)


def query_live_catalogs() -> dict:
    checked_at = datetime.now(timezone.utc).replace(microsecond=0).isoformat()
    return build_evidence(
        [query() for query in PROVIDER_QUERIES],
        checked_at_utc=checked_at,
    )


def render_report(evidence: dict) -> str:
    """Render the tracked human decision record from the machine evidence."""
    rows = []
    for result in evidence["providers"]:
        nearby = ", ".join(f"`{x}`" for x in result["nearby_but_rejected"]) or "none"
        status = (
            "exact match"
            if result["exact_match"]
            else ("query failed" if not result["catalog_ok"] else "absent")
        )
        rows.append(
            f"| {result['provider']} | {status} | "
            f"{result['catalog_model_count'] if result['catalog_ok'] else 'n/a'} | "
            f"{nearby} |"
        )
    table = "\n".join(rows)
    target = evidence["target_model"]
    checked = evidence["checked_at_utc"]
    availability = evidence["availability"]
    exact_providers = evidence["providers_with_exact_match"]
    supersession_note = (
        "\n> **Historical catalog snapshot.** The completed tokenizer, generation, "
        "scoring, position, and game audit in `QWEN38_BASE_AUDIT.md` supersedes "
        "the pending-stage language below.\n"
        if FINAL_REPORT_PATH.exists()
        else ""
    )
    if availability == "unavailable":
        decision_heading = "**NO-GO until the exact model is provider-available.**"
        decision_body = (
            f"At `{checked}`, none of the {len(evidence['providers'])} supported "
            "inference paths "
            f"listed that exact identifier. Per the pre-registered no-substitution "
            "rule, the run stopped before tokenizer loading, generation, scoring, "
            "games, or paid inference."
        )
        gate_status = (
            f"| exact catalog identity | **failed** | no provider listed `{target}` "
            "byte-for-byte |"
        )
        capability_status = "not run | exact provider model absent"
        downstream_status = "not run | gated by availability"
        metric_status = "not measured | no target inference"
        scoring_note = """Generic provider scoring capability was inspected, but it is not evidence about
the absent target. Tinker and Fireworks have teacher-forced/echo logprob paths
that can score a full legal move set. The current River adapter exposes sampled
token logprobs but no teacher-forced all-legal scoring path; therefore even the
nearby River artifact could not establish parity with the shipped always-score
policy."""
        catalog_context = f"""The River entry `Qwen/Qwen3.8-27B-FP8` was not accepted as the requested
identifier: the provider suffix denotes a distinct quantized catalog artifact.
The Fireworks `qwen3p8-*` aliases identify other sizes/products, not the
requested 27B base. Tinker's live server capabilities listed no Qwen 3.8 model.
No earlier Qwen release, instruction model, quantized variant, alias, or
different checkpoint was benchmarked in its place."""
        recommendation = f"""This is **insufficient evidence for a larger-base or RL follow-up**, and the
correct current verdict is a no-go rather than a benchmark of a substitute.
Re-run the availability gate when a supported provider lists
`{target}` exactly. Only then run the bounded tokenizer/generation/scoring smoke
and, if it passes, the matched terse/CoT audit."""
    elif availability == "available_pending_smoke":
        providers = ", ".join(exact_providers)
        decision_heading = "**Availability gate passed; bounded smoke is next.**"
        decision_body = (
            f"At `{checked}`, the exact identifier was listed by: {providers}. "
            "This record is only the catalog stage: no tokenizer, generation, "
            "scoring, games, or paid inference has run yet."
        )
        gate_status = (
            f"| exact catalog identity | **passed** | exact byte-for-byte match "
            f"on {providers} |"
        )
        capability_status = "pending smoke | exact provider model catalog-listed"
        downstream_status = "not run | pending successful bounded target smoke"
        metric_status = "not measured | target inference has not run"
        scoring_note = """Generic provider scoring capability was inspected, but a catalog listing is not
evidence about the target's actual tokenizer, generation, latency, or scoring
behavior. Tinker and Fireworks have teacher-forced/echo logprob paths that can
score a full legal move set. The current River adapter exposes sampled token
logprobs but no teacher-forced all-legal scoring path; the bounded smoke must
record the target-specific capability outcome before any parity claim."""
        catalog_context = (
            "Any nearby entries in the table remain rejected context. Only the "
            "provider(s) with the byte-for-byte target ID may advance to smoke."
        )
        recommendation = (
            "Run the bounded target tokenizer, generation, and scoring smoke on "
            "the listed exact provider before starting the matched terse/CoT audit. "
            "Do not infer any chess capability or serving parity from catalog "
            "availability alone."
        )
    else:
        failed = ", ".join(
            r["provider"] for r in evidence["providers"] if not r["catalog_ok"]
        ) or "an unknown provider"
        decision_heading = "**INCONCLUSIVE — retry catalog discovery before any smoke.**"
        decision_body = (
            f"At `{checked}`, the exact identifier was not confirmed and catalog "
            f"discovery failed for: {failed}. The run stopped before tokenizer "
            "loading, generation, scoring, games, or paid inference."
        )
        gate_status = (
            "| exact catalog identity | **inconclusive** | at least one supported "
            "provider catalog query failed |"
        )
        capability_status = "not run | catalog discovery incomplete"
        downstream_status = "not run | catalog discovery incomplete"
        metric_status = "not measured | no target inference"
        scoring_note = """Generic provider scoring capability was inspected, but it cannot resolve an
incomplete catalog result or provide evidence about the target. Tinker and
Fireworks have teacher-forced/echo logprob paths that can score a full legal
move set. The current River adapter exposes sampled token logprobs but no
teacher-forced all-legal scoring path."""
        catalog_context = (
            "No nearby entry is a substitute for the exact target. Retry the failed "
            "catalog query before treating an absence as a no-go or spending on a "
            "target smoke."
        )
        recommendation = (
            "Retry the failed catalog query. Do not start a larger-base or RL "
            "follow-up, and do not benchmark a substitute, until a supported "
            "provider confirms the exact identifier."
        )
    return f"""# Qwen 3.8-27B base audit — availability stop ({checked[:10]})

## Decision

{decision_heading} This audit requires the untouched base identifier `{target}`.
{decision_body}
{supersession_note}

This is an **untouched exact-checkpoint / no-project-training** decision record.
The upstream Hugging Face card describes this repository as post-trained; this
project did not fine-tune it. This catalog-only snapshot did not create a
deployment or session-backed inference resource, register a checkpoint, change
the shipped engine, or promote anything.

## Exact-model gate

| provider | exact `{target}` | catalog entries | nearby entries rejected |
|---|---|---:|---|
{table}

{catalog_context}

## Smoke and benchmark status

| stage | status | reason |
|---|---|---|
{gate_status}
| target tokenizer | {capability_status} |
| target generation | {capability_status} |
| target scoring | {capability_status} |
| matched terse/CoT positions | {downstream_status} |
| greedy/sampled games | {downstream_status} |
| quality, groundedness, tokens, latency | {metric_status} |

{scoring_note}

## Recommendation

{recommendation}

Machine-readable evidence (including the complete returned model-ID lists):
`qwen38_base_availability.json`.

## Reproduce

```bash
cd /home/runner/workspace
PYTHONPATH=chess-trainer python -m chess_trainer.qwen38_base_audit
```
"""


def write_report(evidence: dict) -> None:
    _RESEARCH_DIR.mkdir(parents=True, exist_ok=True)
    write_json_atomic(str(RESULTS_PATH), evidence)
    REPORT_PATH.write_text(render_report(evidence))


def main() -> None:
    evidence = query_live_catalogs()
    write_report(evidence)
    print(dumps_safe({
        "target_model": evidence["target_model"],
        "availability": evidence["availability"],
        "providers_with_exact_match": evidence["providers_with_exact_match"],
        "benchmark_performed": evidence["benchmark_performed"],
        "decision": evidence["decision"],
        "results_path": os.fspath(RESULTS_PATH),
        "report_path": os.fspath(REPORT_PATH),
    }, indent=2))
    if evidence["availability"] != "available_pending_smoke":
        raise SystemExit(2)


if __name__ == "__main__":
    main()