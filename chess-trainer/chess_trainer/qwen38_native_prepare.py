"""Offline preflight/freeze; public metadata only, never GPU allocation.

Run from the workspace root:
    PYTHONPATH=chess-trainer python -m chess_trainer.qwen38_native_prepare
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

from chess_trainer.pointer_file import write_json_atomic
from chess_trainer.qwen38_hf_eval import (
    MODEL_ID, MODEL_REVISION, PROVENANCE_MANIFEST_SHA256, file_sha256,
)
from chess_trainer.qwen38_native_protocol import CONDITIONS

ROOT = Path(__file__).resolve().parents[1]
EVIDENCE = ROOT / "docs/research/qwen38_native"
INTERFACE_HASHES = {
    "README.md": "57e4bdb258ee1a7d2635c5174ebd4e56abe392505cdb5f8bbb356b0dc4293641",
    "chat_template.jinja": "c3cf9e34abf4f9e36c2d72165aa9c132d3e2a725b6c2586aaa3a8af9d7a81041",
    "generation_config.json": "e70c136c1b78ddc1fb0905bac8e733a4dc448d4f852a5dd75143fffc70be550e",
}


def verify_upstream() -> dict:
    upstream = EVIDENCE / "upstream"
    catalog = json.loads((upstream / "upstream_revision.json").read_text())
    if catalog["id"] != MODEL_ID or catalog["sha"] != MODEL_REVISION:
        raise ValueError("upstream exact revision mismatch")
    entries = []
    for name, expected in INTERFACE_HASHES.items():
        data = (upstream / name).read_bytes()
        entry = next(r for r in catalog["siblings"] if r["rfilename"] == name)
        git_hash = hashlib.sha1(b"blob " + str(len(data)).encode() + b"\0" + data).hexdigest()
        if file_sha256(upstream / name) != expected or git_hash != entry["blobId"]:
            raise ValueError(f"upstream interface hash mismatch: {name}")
        entries.append(dict(path=name, sha256=expected, size_bytes=len(data),
                            upstream_git_blob_id=git_hash))
    return dict(model_id=MODEL_ID, model_revision=MODEL_REVISION, files=entries,
                original_weight_manifest_sha256=PROVENANCE_MANIFEST_SHA256,
                scope="supplement only; all original 24 files still verified")


def estimate(positions: int, rate: float, *, smoke: int = 3) -> dict:
    """Deliberately conservative bounds, not claimed native measurements."""
    calls = positions + smoke
    per_position_output = sum(c["max_new_tokens"] for c in CONDITIONS)
    output = calls * per_position_output
    # UTF-8 prompt bytes bound byte-level BPE tokens; 4096 checked by runner.
    # Full candidate sequences, not just cheap suffix tokens, count for scoring.
    generation_prompt_bound = calls * (len(CONDITIONS)-1) * 4096
    scoring_token_bound = calls * 218 * (4096 + 32)
    generation_hours = output / 10 / 3600
    scoring_hours = calls * 218 * 0.5 / 3600
    setup_hours, export_hours = 1.5, .5
    wall = (generation_hours + scoring_hours + setup_hours + export_hours) * 1.25
    return dict(
        positions=positions, inspected_smoke_positions=smoke,
        generation_calls=calls * (len(CONDITIONS)-1),
        scoring_positions=calls, max_completion_tokens=output,
        generation_prompt_token_bound=generation_prompt_bound,
        teacher_forced_total_token_bound=scoring_token_bound,
        weight_download_bytes=55_563_006_776,
        required_new_download=True, disk_reserve_gib=150, gpu_memory_gib=96,
        assumed_decode_tokens_per_second=10,
        decode_assumption="historical raw CoT ~11–12 tok/s; native UNMEASURED",
        assumed_seconds_per_scored_candidate=.5,
        scoring_assumption="conservative placeholder; exact microbatch smoke required",
        max_legal_candidates_per_position=218, max_prompt_tokens=4096,
        setup_download_hash_load_hours=setup_hours,
        artifact_export_teardown_hours=export_hours,
        generation_hours=generation_hours, scoring_hours=scoring_hours,
        conservative_inference_export_hours=(generation_hours + scoring_hours + export_hours) * 1.25,
        uncertainty_multiplier=1.25, conservative_wall_hours=wall,
        hourly_usd=rate, compute_estimate_usd=round(wall * rate, 2),
        noncompute_reserve_usd=2.0, all_in_estimate_usd=round(wall * rate + 2, 2),
        evaluation_label_cost_usd=0,
        evaluation_labels="cached Stockfish full legal-set labels; no new labels or paid judge",
        token_billing_usd=0, token_billing_reason="self-hosted; tokens cost GPU time, not an API tariff",
        optional_games_included=False,
        optional_games="NOT RUN; need full static gate and separately frozen per-arm/game token and cost bounds",
        feasible_under_single_24h_ttl=wall <= 24,
    )


def prepare() -> dict:
    manifest = verify_upstream()
    write_json_atomic(EVIDENCE / "interface_manifest.json", manifest)
    quote = json.loads((EVIDENCE / "resource_snapshot.json").read_text())
    rate = quote["instance_type"]["price_cents_per_hour"] / 100
    if rate <= 0:
        raise ValueError("invalid resource quote")
    preflight = dict(
        status="AWAITING_SEPARATE_SPENDING_APPROVAL", paid_execution=False,
        model_id=MODEL_ID, model_revision=MODEL_REVISION,
        conditions=CONDITIONS, current_quote=quote,
        smoke_only=estimate(0, rate),
        full_static_screen=estimate(120, rate),
        proposed_smoke_cap_usd=12, proposed_smoke_ttl_hours=4,
        smoke_max_compute_usd=round(4*rate, 2), noncompute_reserve_usd=2,
        approved_cap_usd=None,
        stage_policy="smoke first, inspect transcripts, reforecast, then seek separate batch approval",
        stop_rules=[
            "identity/template/tokenizer/stop mismatch: fail before batch",
            "2/3 or more native outputs hit their length limit: budget-limited, not general weakness",
            "no batch until smoke transcript hash and inspection decision are recorded",
            "no phase unless worst-case remaining time fits original absolute deadline and cap",
            "stop at cost/deadline even if the screen is incomplete; never silently extend",
            "full screen game gate: >=114/120 usable, mean<=150cp, median<=50cp, severe<=10%, length<=10%, p95<=30s",
            "format gains alone do not authorize training or games",
        ],
        teardown=dict(
            created_resources=[], current_burn_usd_per_hour=quote["status"]["burn_usd_per_hour"],
            verified_at_utc=quote["observed_at_utc"], state="NOT_REQUIRED_NO_RESOURCE_CREATED",
            required_on_execution="unique instance ID; API terminate then fresh status receipt; OS shutdown insufficient",
        ),
    )
    write_json_atomic(EVIDENCE / "preflight.json", preflight)
    files = [
        *sorted((ROOT / "chess_trainer").glob("qwen38_native*.py")),
        ROOT / "chess_trainer/qwen38_hf_eval.py",
        ROOT / "chess_trainer/chess_core.py",
        ROOT / "docs/research/qwen38_hf_provenance.json",
        EVIDENCE / "interface_manifest.json", EVIDENCE / "pack.json",
        EVIDENCE / "pack_manifest.json", EVIDENCE / "preflight.json",
    ]
    bundle = dict(model_id=MODEL_ID, model_revision=MODEL_REVISION,
                  files=[dict(path=str(p.relative_to(ROOT)), sha256=file_sha256(p))
                         for p in files])
    write_json_atomic(EVIDENCE / "bundle.json", bundle)
    return preflight


if __name__ == "__main__":
    result = prepare()
    print(json.dumps({k: result[k] for k in ("status", "smoke_only", "full_static_screen")}, indent=2))