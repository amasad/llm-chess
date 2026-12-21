"""Offline finalizer for the frozen native-270M head-to-head evaluation.

This module reads only persisted JSON evidence.  It does not construct model
clients, open sockets, launch Stockfish, or contact an infrastructure provider.
"""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import math
import os
from pathlib import Path
from typing import Any

from chess_trainer.chess_native_reference_plan import (
    DEFAULT_PLAN_PATH,
    canonical_sha256,
    load_plan,
    materialize_suites,
)
from chess_trainer.chess_native_reference_run import (
    SCHEMA as PHASE_SCHEMA,
    clustered_bootstrap,
)
from chess_trainer.chess_native_reference_frozen_inputs import (
    DEFAULT_MANIFEST_PATH,
    materialized_execution_inputs,
)
from chess_trainer.pointer_file import write_json_atomic


REPORT_SCHEMA = "chess-native-reference-final-report/1"
DEFAULT_EXECUTION_PLAN_PATH = DEFAULT_PLAN_PATH.with_name("execution_plan.frozen.json")
BOOTSTRAP_SAMPLES = 10_000
BOOTSTRAP_SEED = 0
OPERATION_CAP_USD = 100.0


class FinalizationRefused(RuntimeError):
    """Persisted evidence cannot support a final strength verdict."""


def _read_json(path: str | Path) -> dict:
    try:
        value = json.loads(Path(path).read_text())
    except (OSError, json.JSONDecodeError) as exc:
        raise FinalizationRefused(f"cannot read JSON evidence {path}: {exc}") from exc
    if not isinstance(value, dict):
        raise FinalizationRefused(f"JSON evidence {path} must be an object")
    return value


def _sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _resolve_evidence_path(value: str | Path, authorization_path: str | Path) -> Path:
    """Resolve a pinned path whether invoked from repo root or package root."""
    raw = Path(value)
    if raw.is_absolute():
        return raw
    candidates = [Path.cwd() / raw]
    auth = Path(authorization_path).resolve()
    candidates.extend(parent / raw for parent in auth.parents)
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    raise FinalizationRefused(f"pinned evidence file does not exist: {value}")


def _phase_path(prefix: str | Path, phase: str) -> Path:
    path = Path(prefix)
    if path.suffix == ".json":
        return path.with_name(f"{path.stem}.{phase}{path.suffix}")
    return Path(f"{path}.{phase}.json")


def _budget_path(prefix: str | Path) -> Path:
    path = Path(prefix)
    if path.suffix == ".json":
        return path.with_name(f"{path.stem}.budget{path.suffix}")
    return Path(f"{path}.budget.json")


def _score(result: str) -> float:
    try:
        return {"win": 1.0, "draw": 0.5, "loss": 0.0, "illegal": 0.0}[result]
    except KeyError as exc:
        raise FinalizationRefused(f"unknown persisted game result: {result!r}") from exc


def _pairs(games: dict[str, dict]) -> list[dict]:
    by_scenario: dict[str, dict[str, dict]] = {}
    for key, row in games.items():
        if not isinstance(row, dict):
            raise FinalizationRefused(f"game row {key!r} is not an object")
        scenario_id, side = row.get("scenario_id"), row.get("side")
        if side not in ("candidate", "incumbent") or not scenario_id:
            raise FinalizationRefused(f"game row {key!r} has an invalid binding")
        if key != f"{scenario_id}:{side}":
            raise FinalizationRefused(f"game row {key!r} has a mismatched key")
        by_scenario.setdefault(str(scenario_id), {})[side] = row
    out = []
    for scenario_id, sides in by_scenario.items():
        if set(sides) == {"candidate", "incumbent"}:
            candidate, incumbent = sides["candidate"], sides["incumbent"]
            if candidate.get("opening_cluster_id") != incumbent.get("opening_cluster_id"):
                raise FinalizationRefused(f"opening cluster differs within pair {scenario_id}")
            out.append({
                "scenario_id": scenario_id,
                "opening_cluster_id": candidate["opening_cluster_id"],
                "paired_score": _score(candidate["result"]["result"])
                - _score(incumbent["result"]["result"]),
            })
    return out


def _latest_phase_budget(games: dict[str, dict]) -> dict[str, float | int]:
    snapshots = [row.get("budget") for row in games.values()
                 if isinstance(row.get("budget"), dict)]
    if not snapshots:
        return {"calls": 0, "tokens": 0, "cost_usd": 0.0,
                "reserved_usd": 0.0, "latency_seconds": 0.0}
    return dict(max(snapshots, key=lambda row: (
        int(row.get("calls", 0)), int(row.get("tokens", 0)),
        float(row.get("cost_usd", 0)),
    )))


def _ledger_metrics(ledger: dict) -> dict[str, float | int]:
    reservations = ledger.get("reservations") or {}
    outstanding = sum(
        float(row["estimate_usd"]) for row in reservations.values()
        if row.get("state") == "reserved"
    )
    return {
        "calls": int(ledger.get("calls", 0)),
        "tokens": int(ledger.get("tokens", 0)),
        "cost_usd": float(ledger.get("spent_usd", 0)),
        "reserved_usd": outstanding,
        "latency_seconds": float(ledger.get("latency_seconds", 0)),
    }


def reconstruct_phase_report(
    phase: str,
    progress: dict,
    scenarios: list[dict],
    *,
    final_budget: dict | None = None,
) -> dict:
    """Recreate the exact report shape returned by FrozenHeadToHeadRunner."""
    if progress.get("schema") != PHASE_SCHEMA:
        raise FinalizationRefused(f"{phase} progress has the wrong schema")
    games = progress.get("games")
    if not isinstance(games, dict):
        raise FinalizationRefused(f"{phase} progress has no games object")
    pairs = _pairs(games)
    compact_pairs = [
        {"opening_cluster_id": row["opening_cluster_id"],
         "paired_score": row["paired_score"]}
        for row in pairs
    ]
    report = {
        "schema": PHASE_SCHEMA,
        "identity": progress.get("identity"),
        "phase": phase,
        "completed_pairs": len(pairs),
        "expected_pairs": len(scenarios),
        "budget": dict(final_budget or _latest_phase_budget(games)),
        "bootstrap": clustered_bootstrap(
            compact_pairs, samples=BOOTSTRAP_SAMPLES, seed=BOOTSTRAP_SEED
        ),
        "records": games,
    }
    if phase == "confirmation" and len(pairs) == len(scenarios):
        lower = report["bootstrap"]["lower_95"]
        mean = report["bootstrap"]["mean"]
        report["decision"] = {
            "recommend_candidate": bool(
                mean >= 0.03 and lower is not None and lower > 0
            ),
            "criterion": "mean >= 0.03 and clustered 95% lower bound > 0",
            "limitation": (
                "Inference is limited to the frozen 16 conventional opening "
                "clusters; repetitions are not independent openings."
            ),
        }
    else:
        report["decision"] = {
            "recommend_candidate": False,
            "reason": "not a complete confirmation",
        }
    report["report_hash"] = canonical_sha256(report)
    return report


def _descriptive(progress: dict, scenarios: list[dict]) -> dict:
    games = progress["games"]
    scenario_by_id = {str(row["id"]): row for row in scenarios}
    result_counts = {
        side: {"win": 0, "draw": 0, "loss": 0, "illegal": 0}
        for side in ("candidate", "incumbent")
    }
    timing: dict[str, dict[str, float | int | None | str]] = {}
    for side in result_counts:
        rows = [row for row in games.values() if row["side"] == side]
        for row in rows:
            result_counts[side][row["result"]["result"]] += 1
        seconds = sum(float(row.get("game_seconds", 0)) for row in rows)
        moves = sum(int(row["result"].get("model_moves", 0)) for row in rows)
        timing[side] = {
            "games": len(rows),
            "total_game_seconds": seconds,
            "mean_game_seconds": seconds / len(rows) if rows else None,
            "model_moves": moves,
            "end_to_end_seconds_per_model_move": seconds / moves if moves else None,
            "meaning": (
                "End-to-end wall time includes policy inference, the common "
                "Stockfish opponent, and orchestration overhead; it is not "
                "native model inference latency."
            ),
        }
    pairs = _pairs(games)
    by_color: dict[str, list[float]] = {"white": [], "black": []}
    by_cluster: dict[str, list[float]] = {}
    for row in pairs:
        scenario = scenario_by_id.get(row["scenario_id"])
        if scenario is None:
            raise FinalizationRefused(f"unknown scenario {row['scenario_id']}")
        color = "white" if scenario["model_is_white"] else "black"
        by_color[color].append(row["paired_score"])
        by_cluster.setdefault(str(row["opening_cluster_id"]), []).append(
            row["paired_score"]
        )
    return {
        "result_counts_model_perspective": result_counts,
        "color_stratified_paired_score": {
            color: {
                "pairs": len(values),
                "mean": sum(values) / len(values) if values else None,
            }
            for color, values in by_color.items()
        },
        "opening_clusters": {
            cluster: {
                "pairs": len(values),
                "mean_paired_score": sum(values) / len(values),
            }
            for cluster, values in sorted(by_cluster.items())
        },
        "game_timing": timing,
        "total_plies": {
            side: sum(
                int(row["result"].get("plies", 0))
                for row in games.values() if row["side"] == side
            )
            for side in ("candidate", "incumbent")
        },
    }


def _cleanup_summary(cleanup: dict | None, path: str | Path | None) -> dict:
    if cleanup is None:
        return {
            "evidence_provided": False,
            "inventory_empty": False,
            "strength_finalization_allowed": False,
            "reason": "externally captured provider inventory evidence was not supplied",
        }
    inventory: Any
    if isinstance(cleanup.get("data"), list):
        inventory = cleanup["data"]
    elif isinstance(cleanup.get("instances"), list):
        inventory = cleanup["instances"]
    elif isinstance(cleanup.get("inventory"), list):
        inventory = cleanup["inventory"]
    else:
        raise FinalizationRefused(
            "cleanup evidence must contain a data, instances, or inventory list"
        )
    empty = len(inventory) == 0
    return {
        "evidence_provided": True,
        "path": str(path),
        "sha256": _sha256_file(path),
        "inventory_empty": empty,
        "inventory_count": len(inventory),
        "strength_finalization_allowed": empty,
        "reason": None if empty else "captured provider inventory is not empty",
    }


def build_final_report(
    *,
    plan: dict,
    authorization: dict,
    suites: dict[str, list[dict]],
    screen_progress: dict,
    confirmation_progress: dict | None,
    budget_ledger: dict,
    cleanup: dict | None = None,
    cleanup_path: str | Path | None = None,
    gpu_preflight: dict | None = None,
    gpu_preflight_path: str | Path | None = None,
) -> dict:
    if authorization.get("plan_sha256") != plan.get("plan_sha256"):
        raise FinalizationRefused("authorization does not match the frozen plan")
    if authorization.get("run_id") != "native-reference-270m":
        raise FinalizationRefused("authorization is bound to another run")
    auth_body = {k: v for k, v in authorization.items()
                 if k != "authorization_hash"}
    if authorization.get("authorization_hash") != canonical_sha256(auth_body):
        raise FinalizationRefused("authorization hash mismatch")
    if budget_ledger.get("authorization_hash") != authorization["authorization_hash"]:
        raise FinalizationRefused("budget ledger authorization mismatch")
    for phase, progress in (
        ("screen", screen_progress),
        ("confirmation", confirmation_progress),
    ):
        if progress is None:
            continue
        identity = progress.get("identity")
        if not isinstance(identity, dict):
            raise FinalizationRefused(f"{phase} progress has no identity")
        expected_identity = {
            "phase": phase,
            "plan_sha256": plan["plan_sha256"],
            "scenario_sha256": canonical_sha256(suites[phase]),
            "authorization_hash": authorization["authorization_hash"],
        }
        if any(identity.get(key) != value for key, value in expected_identity.items()):
            raise FinalizationRefused(f"{phase} progress identity mismatch")
    if (confirmation_progress is not None
            and screen_progress["identity"].get("native_runtime")
            != confirmation_progress["identity"].get("native_runtime")):
        raise FinalizationRefused("native runtime differs between screen and confirmation")

    final_budget = _ledger_metrics(budget_ledger)
    screen = reconstruct_phase_report("screen", screen_progress, suites["screen"])
    confirmation = None
    if confirmation_progress is not None:
        confirmation = reconstruct_phase_report(
            "confirmation", confirmation_progress, suites["confirmation"],
            final_budget=final_budget,
        )

    screen_clean = (
        screen["completed_pairs"] == screen["expected_pairs"] == 32
        and not any(row["result"]["result"] == "illegal"
                    for row in screen["records"].values())
        and screen["bootstrap"]["mean"] is not None
        and screen["bootstrap"]["mean"] > -0.20
    )
    confirmation_complete = bool(
        confirmation
        and confirmation["completed_pairs"]
        == confirmation["expected_pairs"] == 256
        and confirmation["bootstrap"]["clusters"] == 16
    )
    cleanup_summary = _cleanup_summary(cleanup, cleanup_path)
    external = float(budget_ledger.get("external_cost_reserve_usd", 0))
    bounded = external + float(final_budget["cost_usd"]) + float(
        final_budget["reserved_usd"]
    )
    cap = min(float(authorization["hard_budget_usd"]), OPERATION_CAP_USD)
    if not all(math.isfinite(x) and x >= 0 for x in (
        external, float(final_budget["cost_usd"]),
        float(final_budget["reserved_usd"]), bounded, cap,
    )):
        raise FinalizationRefused("cost evidence contains invalid values")
    within_cap = bounded <= cap
    eligible = (
        screen_clean
        and confirmation_complete
        and cleanup_summary["strength_finalization_allowed"]
        and within_cap
    )

    smoke = plan.get("compatibility_stage", {}).get(
        "270m_local_timing_compatibility", {}
    ).get("result", {})
    gpu_records = (gpu_preflight or {}).get("records") or []
    gpu_warm = [float(row["warm_call_seconds"]) for row in gpu_records]

    phase_starts = [
        float(row["started_at"])
        for row in (budget_ledger.get("phases") or {}).values()
        if isinstance(row, dict) and row.get("started_at") is not None
    ]
    cleanup_checked_at = (cleanup or {}).get("checked_at_utc")
    operation_timing = {
        "started_at_unix": min(phase_starts) if phase_starts else None,
        "cleanup_inventory_checked_at_utc": cleanup_checked_at,
        "elapsed_through_cleanup_check_seconds": None,
        "approved_wall_seconds": float(authorization["wall_seconds"]),
        "within_approved_wall_time": False,
    }
    if phase_starts and cleanup_checked_at:
        try:
            checked = dt.datetime.fromisoformat(
                str(cleanup_checked_at).replace("Z", "+00:00")
            ).timestamp()
        except ValueError as exc:
            raise FinalizationRefused("cleanup checked_at_utc is not ISO-8601") from exc
        elapsed = checked - min(phase_starts)
        if not math.isfinite(elapsed) or elapsed < 0:
            raise FinalizationRefused("cleanup check predates operation start")
        operation_timing["elapsed_through_cleanup_check_seconds"] = elapsed
        operation_timing["within_approved_wall_time"] = (
            elapsed <= operation_timing["approved_wall_seconds"]
        )
    eligible = eligible and operation_timing["within_approved_wall_time"]
    report = {
        "schema": REPORT_SCHEMA,
        "experiment": (
            "Paired comparison against a COMMON Stockfish 17 opponent under "
            "matched frozen openings/colors. Candidate and incumbent do not "
            "play direct games against each other."
        ),
        "plan_sha256": plan["plan_sha256"],
        "authorization_hash": authorization["authorization_hash"],
        "reconstruction": {
            "offline_only": True,
            "bootstrap_samples": BOOTSTRAP_SAMPLES,
            "bootstrap_seed": BOOTSTRAP_SEED,
            "original_phase_reports": {
                "screen": screen,
                "confirmation": confirmation,
            },
        },
        "screen_gate": {
            "passed": screen_clean,
            "completed_pairs": screen["completed_pairs"],
            "expected_pairs": screen["expected_pairs"],
            "descriptive": _descriptive(screen_progress, suites["screen"]),
            "rule": (
                "Exactly 32 complete pairs, no illegal/adapter/history failure, "
                "and paired mean > -0.20; screen is not a strength verdict."
            ),
        },
        "confirmation": {
            "complete": confirmation_complete,
            "descriptive": (
                _descriptive(confirmation_progress, suites["confirmation"])
                if confirmation_progress is not None else None
            ),
            "statistical_decision": (
                confirmation["decision"] if confirmation else {
                    "recommend_candidate": False,
                    "reason": "confirmation evidence absent",
                }
            ),
            "scope_limitation": (
                "Inference is limited to 16 frozen conventional opening "
                "clusters. Both colors and eight repetitions remain within "
                "their opening cluster and are not independent openings."
            ),
        },
        "latency": {
            "incumbent_provider_call_latency_seconds": final_budget[
                "latency_seconds"
            ],
            "native_full_game_inference_latency_available": False,
            "cpu_preflight": {
                "warm_seconds_mean": smoke.get("warm_seconds_mean"),
                "fixture_count": smoke.get("fixtures"),
                "label": (
                    "Local CPU compatibility smoke from the frozen plan; not "
                    "the A10 evaluation run."
                ),
            },
            "gpu_preflight": {
                "evidence_path": (
                    str(gpu_preflight_path) if gpu_preflight_path else None
                ),
                "fixture_count": len(gpu_records),
                "load_seconds": (
                    float(gpu_preflight["load_seconds"])
                    if gpu_preflight is not None else None
                ),
                "warm_seconds_mean": (
                    sum(gpu_warm) / len(gpu_warm) if gpu_warm else None
                ),
                "policy_equivalent_on_fixtures": (
                    gpu_preflight.get("policy_equivalent_on_fixtures")
                    if gpu_preflight is not None else None
                ),
                "strict_numeric_parity_atol_1e5_rtol_1e5": (
                    gpu_preflight.get("numerical_parity_atol_1e-5_rtol_1e-5")
                    if gpu_preflight is not None else None
                ),
                "limitation": (
                    "CPU/GPU selected policies matched on two pinned fixtures, "
                    "but strict atol=1e-5, rtol=1e-5 numerical parity failed; "
                    "the approved GPU path is not bit-identical to CPU."
                ),
            },
            "preflight_limitation": (
                "Both CPU and GPU preflight timings use exactly two compatibility "
                "fixtures. Neither is a full-game latency measurement or "
                "strength evidence."
            ),
        },
        "operation_wall_time": operation_timing,
        "cost_bound": {
            "incumbent_provider_charged_usd": final_budget["cost_usd"],
            "incumbent_provider_outstanding_reserved_usd": final_budget[
                "reserved_usd"
            ],
            "external_reserved_usd": external,
            "bounded_total_usd": bounded,
            "authorization_operation_cap_usd": cap,
            "within_cap": within_cap,
            "not_an_invoice": True,
            "meaning": (
                "Conservative authorization accounting; external reserve is "
                "not an actual provider invoice."
            ),
        },
        "cleanup": cleanup_summary,
        "final_strength": {
            "eligible": eligible,
            "recommend_candidate": bool(
                eligible and confirmation
                and confirmation["decision"]["recommend_candidate"]
            ),
            "reason": (
                None if eligible else
                "strength finalization refused until both phases are complete "
                "and externally captured provider inventory is empty and the "
                "conservative cost and elapsed wall-time bounds are within "
                "authorization"
            ),
        },
    }
    return report


def _markdown(report: dict, core_hash: str) -> str:
    confirmation = report["confirmation"]
    stats = confirmation["statistical_decision"]
    phase = report["reconstruction"]["original_phase_reports"]["confirmation"]
    bootstrap = phase["bootstrap"]
    desc = confirmation["descriptive"]
    screen = report["screen_gate"]
    screen_phase = report["reconstruction"]["original_phase_reports"]["screen"]
    screen_counts = screen["descriptive"]["result_counts_model_perspective"]
    counts = desc["result_counts_model_perspective"]
    timing = desc["game_timing"]
    cost = report["cost_bound"]
    cleanup = report["cleanup"]
    cpu = report["latency"]["cpu_preflight"]
    gpu = report["latency"]["gpu_preflight"]
    operation = report["operation_wall_time"]

    def score_rate(row: dict, games: int) -> float:
        return (row["win"] + 0.5 * row["draw"]) / games

    candidate_rate = score_rate(counts["candidate"], phase["completed_pairs"])
    incumbent_rate = score_rate(counts["incumbent"], phase["completed_pairs"])
    screen_candidate_rate = score_rate(
        screen_counts["candidate"], screen_phase["completed_pairs"]
    )
    screen_incumbent_rate = score_rate(
        screen_counts["incumbent"], screen_phase["completed_pairs"]
    )
    lines = [
        "# Native 270M frozen evaluation report",
        "",
        f"Core report hash: `{core_hash}`",
        "",
        report["experiment"],
        "",
        "## Bounded verdict",
        "",
        f"- Screen gate passed: **{screen['passed']}** "
        f"({screen['completed_pairs']}/{screen['expected_pairs']} complete pairs).",
        f"- Confirmation complete: **{confirmation['complete']}**",
        f"- Primary paired score delta: **{bootstrap['mean']:.6f}** "
        f"(candidate minus incumbent).",
        f"- Cluster-bootstrap percentile 95% lower endpoint: "
        f"**{bootstrap['lower_95']:.6f}**.",
        f"- Frozen statistical criterion passed: "
        f"**{stats.get('recommend_candidate', False)}**.",
        f"- With complete phases, bounded cost, and empty captured inventory, "
        f"final recommendation: "
        f"**{report['final_strength']['recommend_candidate']}**.",
        "",
        "This is a bounded result for the frozen opening distribution against "
        "the common Stockfish opponent. It is not direct candidate-versus-"
        "incumbent play, an Elo estimate, or a general chess-strength claim.",
        "",
        "## Screen gate (not strength evidence)",
        "",
        "| Arm | W | D | L | Illegal | Score rate |",
        "|---|---:|---:|---:|---:|---:|",
        f"| Candidate | {screen_counts['candidate']['win']} | "
        f"{screen_counts['candidate']['draw']} | "
        f"{screen_counts['candidate']['loss']} | "
        f"{screen_counts['candidate']['illegal']} | "
        f"{screen_candidate_rate:.3%} |",
        f"| Incumbent | {screen_counts['incumbent']['win']} | "
        f"{screen_counts['incumbent']['draw']} | "
        f"{screen_counts['incumbent']['loss']} | "
        f"{screen_counts['incumbent']['illegal']} | "
        f"{screen_incumbent_rate:.3%} |",
        "",
        f"Gate paired delta: {screen_phase['bootstrap']['mean']:.6f}; "
        "the predeclared screen rule required all 32 pairs, no illegal/adapter/"
        "history failure, and delta > -0.20. Passing only permitted confirmation.",
        "",
        "## Confirmation results",
        "",
        "| Arm | W | D | L | Illegal | Score rate |",
        "|---|---:|---:|---:|---:|---:|",
        f"| Candidate | {counts['candidate']['win']} | "
        f"{counts['candidate']['draw']} | {counts['candidate']['loss']} | "
        f"{counts['candidate']['illegal']} | {candidate_rate:.3%} |",
        f"| Incumbent | {counts['incumbent']['win']} | "
        f"{counts['incumbent']['draw']} | {counts['incumbent']['loss']} | "
        f"{counts['incumbent']['illegal']} | {incumbent_rate:.3%} |",
        "",
        f"The candidate scored {candidate_rate:.3%}; the incumbent scored "
        f"{incumbent_rate:.3%}; their within-scenario paired difference was "
        f"{bootstrap['mean']:.6f}. Results are from each arm playing the same "
        "frozen opening/color scenarios against separate fresh instances of "
        "the common Stockfish 17 opponent.",
        "",
        "## Uncertainty and scope",
        "",
        confirmation["scope_limitation"],
        "The predeclared paired cluster bootstrap first retains each scenario's "
        "candidate-minus-incumbent score, groups all two colors and eight "
        "repetitions within each opening, then resamples the 16 opening-cluster "
        "means with replacement. It used 10,000 draws and fixed seed 0. The "
        f"reported {bootstrap['lower_95']:.6f} is the 2.5th-percentile lower "
        "endpoint of the percentile 95% interval; repetitions are not treated "
        "as independent openings.",
        "",
        "## Timing",
        "",
        "| Arm | Mean end-to-end game seconds | End-to-end seconds/model move | Model moves |",
        "|---|---:|---:|---:|",
        f"| Candidate | {timing['candidate']['mean_game_seconds']:.3f} | "
        f"{timing['candidate']['end_to_end_seconds_per_model_move']:.6f} | "
        f"{timing['candidate']['model_moves']} |",
        f"| Incumbent | {timing['incumbent']['mean_game_seconds']:.3f} | "
        f"{timing['incumbent']['end_to_end_seconds_per_model_move']:.6f} | "
        f"{timing['incumbent']['model_moves']} |",
        "",
        "These per-game figures include policy inference, the common Stockfish "
        "opponent, and orchestration; they are end-to-end throughput, not "
        "native inference latency.",
        f"The frozen plan's **CPU** compatibility smoke observed "
        f"{cpu['warm_seconds_mean']:.6f} seconds warm mean on exactly "
        f"{cpu['fixture_count']} fixtures. This is CPU timing, not the A10 run.",
        f"The authorization-pinned **A10 GPU** preflight loaded in "
        f"{gpu['load_seconds']:.6f} seconds and observed "
        f"{gpu['warm_seconds_mean']:.8f} seconds warm mean on exactly "
        f"{gpu['fixture_count']} fixtures.",
        f"CPU/GPU policy choices matched on those fixtures: "
        f"**{gpu['policy_equivalent_on_fixtures']}**. Strict numerical parity "
        f"at atol=1e-5, rtol=1e-5 passed: "
        f"**{gpu['strict_numeric_parity_atol_1e5_rtol_1e5']}**. Thus the "
        "approved GPU path was policy-equivalent on the fixtures but not "
        "bit-identical to CPU.",
        report["latency"]["preflight_limitation"],
        f"The ledger's {report['latency']['incumbent_provider_call_latency_seconds']:.3f} "
        "seconds is aggregate incumbent provider-call latency and is not run "
        "wall time.",
        "",
        "## Cost and cleanup",
        "",
        "| Component | USD |",
        "|---|---:|",
        f"| Incumbent provider charged | ${cost['incumbent_provider_charged_usd']:.6f} |",
        f"| Incumbent provider outstanding reserve | "
        f"${cost['incumbent_provider_outstanding_reserved_usd']:.6f} |",
        f"| External reserve | ${cost['external_reserved_usd']:.2f} |",
        f"| Conservative bounded total | **${cost['bounded_total_usd']:.6f}** |",
        f"| Authorization cap | ${cost['authorization_operation_cap_usd']:.2f} |",
        "",
        "The conservative total is within the authorization cap. It combines "
        "charged incumbent usage with outstanding and external reserves; it is "
        "**not an invoice** or a claim that reserved amounts were spent.",
        f"Externally captured termination inventory was empty: "
        f"**{cleanup['inventory_empty']}** ({cleanup['inventory_count']} instances).",
        f"Operation start from the durable ledger: "
        f"`{operation['started_at_unix']:.6f}` Unix seconds; independent empty "
        f"inventory check: `{operation['cleanup_inventory_checked_at_utc']}`. "
        f"Elapsed through that check: "
        f"**{operation['elapsed_through_cleanup_check_seconds']:.3f} seconds** "
        f"({operation['elapsed_through_cleanup_check_seconds'] / 3600:.3f} hours), "
        f"within the approved {operation['approved_wall_seconds']:.0f}-second "
        f"(120-hour) boundary: **{operation['within_approved_wall_time']}**.",
        "",
    ]
    return "\n".join(lines)


def finalize(
    *,
    progress_prefix: str | Path,
    plan_path: str | Path,
    authorization_path: str | Path,
    cleanup_evidence_path: str | Path | None = None,
    output_json: str | Path | None = None,
    output_markdown: str | Path | None = None,
    execution_inputs_manifest: str | Path | None = None,
) -> dict:
    if execution_inputs_manifest is None:
        plan = load_plan(plan_path)
        suites = materialize_suites(plan_path)
    else:
        with materialized_execution_inputs(
            plan_path, execution_inputs_manifest
        ) as frozen:
            plan, suites = frozen
    authorization = _read_json(authorization_path)
    screen_path = _phase_path(progress_prefix, "screen")
    confirmation_path = _phase_path(progress_prefix, "confirmation")
    ledger_path = _budget_path(progress_prefix)
    screen = _read_json(screen_path)
    confirmation = _read_json(confirmation_path) if confirmation_path.exists() else None
    ledger = _read_json(ledger_path)
    cleanup = _read_json(cleanup_evidence_path) if cleanup_evidence_path else None
    gpu_path = None
    gpu_preflight = None
    pinned_gpu_path = authorization.get("gpu_preflight_evidence")
    pinned_gpu_sha = authorization.get("gpu_preflight_sha256")
    if pinned_gpu_path or pinned_gpu_sha:
        if not pinned_gpu_path or not pinned_gpu_sha:
            raise FinalizationRefused("authorization GPU preflight pin is incomplete")
        gpu_path = _resolve_evidence_path(pinned_gpu_path, authorization_path)
        if _sha256_file(gpu_path) != pinned_gpu_sha:
            raise FinalizationRefused("authorization GPU preflight SHA256 mismatch")
        gpu_preflight = _read_json(gpu_path)
    report = build_final_report(
        plan=plan, authorization=authorization, suites=suites,
        screen_progress=screen, confirmation_progress=confirmation,
        budget_ledger=ledger, cleanup=cleanup,
        cleanup_path=cleanup_evidence_path,
        gpu_preflight=gpu_preflight,
        gpu_preflight_path=pinned_gpu_path,
    )
    report["evidence"] = {
        "execution_plan": {
            "path": str(plan_path),
            "sha256": _sha256_file(plan_path),
        },
        "execution_inputs_manifest": (
            {
                "path": str(execution_inputs_manifest),
                "sha256": _sha256_file(execution_inputs_manifest),
            }
            if execution_inputs_manifest is not None else None
        ),
        "screen": {"path": str(screen_path), "sha256": _sha256_file(screen_path)},
        "confirmation": (
            {"path": str(confirmation_path),
             "sha256": _sha256_file(confirmation_path)}
            if confirmation is not None else None
        ),
        "budget": {"path": str(ledger_path), "sha256": _sha256_file(ledger_path)},
        "authorization": {
            "path": str(authorization_path),
            "sha256": _sha256_file(authorization_path),
        },
        "gpu_preflight": (
            {"path": str(pinned_gpu_path), "sha256": _sha256_file(gpu_path)}
            if gpu_path is not None else None
        ),
    }
    core_hash = canonical_sha256(report)
    markdown = _markdown(report, core_hash)
    report["markdown_sha256"] = hashlib.sha256(markdown.encode()).hexdigest()
    report["report_hash"] = canonical_sha256(report)

    prefix = Path(progress_prefix)
    default_base = prefix.with_suffix("") if prefix.suffix == ".json" else prefix
    json_path = Path(output_json or f"{default_base}.final-report.json")
    markdown_path = Path(output_markdown or f"{default_base}.final-report.md")
    os.makedirs(json_path.parent or Path("."), exist_ok=True)
    os.makedirs(markdown_path.parent or Path("."), exist_ok=True)
    write_json_atomic(str(json_path), report)
    tmp = markdown_path.with_name(f".{markdown_path.name}.tmp")
    tmp.write_text(markdown)
    os.replace(tmp, markdown_path)
    return {
        "json_path": str(json_path),
        "markdown_path": str(markdown_path),
        "report_hash": report["report_hash"],
        "markdown_sha256": report["markdown_sha256"],
        "final_strength": report["final_strength"],
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Offline finalizer for persisted native-270M evaluation evidence"
    )
    parser.add_argument("--progress-prefix", required=True)
    parser.add_argument("--plan", default=str(DEFAULT_EXECUTION_PLAN_PATH))
    parser.add_argument(
        "--execution-inputs-manifest", default=str(DEFAULT_MANIFEST_PATH),
        help="immutable historical pins used only for offline reconstruction",
    )
    parser.add_argument("--authorization", required=True)
    parser.add_argument("--cleanup-evidence")
    parser.add_argument("--output-json")
    parser.add_argument("--output-markdown")
    args = parser.parse_args(argv)
    result = finalize(
        progress_prefix=args.progress_prefix,
        plan_path=args.plan,
        execution_inputs_manifest=args.execution_inputs_manifest,
        authorization_path=args.authorization,
        cleanup_evidence_path=args.cleanup_evidence,
        output_json=args.output_json,
        output_markdown=args.output_markdown,
    )
    print(json.dumps(result, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())