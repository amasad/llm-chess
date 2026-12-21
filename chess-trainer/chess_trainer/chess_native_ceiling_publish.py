"""Crash-safe final evidence publication; retry bytes, never repeat the analysis."""
from __future__ import annotations

import gzip
import hashlib
import io
import json
import os
from pathlib import Path
import tarfile

from chess_trainer.pointer_file import write_json_atomic
from chess_trainer.chess_native_ceiling_report import (
    ROOT, OUT, DOCS, analysis_row, latency_summary, load_sealed, sha,
)
from chess_trainer.chess_native_ceiling_store import put_bytes


def publish_exact(pending: Path, final: Path, namespace: str):
    """Both pending and final invocations upload identical content, idempotently."""
    source = final if final.exists() else pending
    raw = source.read_bytes()
    if final.exists() and pending.exists() and pending.read_bytes() != raw:
        raise RuntimeError("pending/final report bytes disagree")
    receipt = put_bytes(raw, namespace)
    if receipt["sha"] != hashlib.sha256(raw).hexdigest() or receipt["bytes"] != len(raw):
        raise RuntimeError("final receipt mismatch")
    receipt_pending = final.with_suffix(".receipt.pending.json")
    write_json_atomic(str(receipt_pending), receipt)
    if not final.exists():
        os.replace(pending, final)
    os.replace(receipt_pending, final.with_suffix(".receipt.json"))
    return receipt


def archive_evidence(manifest):
    """A portable immutable bundle; excludes weights, SSH keys and credentials."""
    paths = {Path(manifest)}
    for directory in (OUT, DOCS):
        for path in directory.rglob("*"):
            if path.is_file() and path.suffix == ".json":
                paths.add(path)
    from chess_trainer.chess_native_ceiling_host import DEFAULT_LEDGER
    if DEFAULT_LEDGER.exists():
        paths.add(DEFAULT_LEDGER)
    binding = json.loads(Path(manifest).read_text())
    for item in [binding["authorization"], *binding["runner_pins"]]:
        paths.add(ROOT / item["path"])
    bundle = io.BytesIO()
    with gzip.GzipFile(fileobj=bundle, mode="wb", mtime=0) as compressor:
        with tarfile.open(fileobj=compressor, mode="w") as archive:
            for path in sorted(paths):
                raw = path.read_bytes()
                entry = tarfile.TarInfo(str(path.resolve().relative_to(ROOT.resolve())))
                entry.size, entry.mtime, entry.mode = len(raw), 0, 0o644
                archive.addfile(entry, io.BytesIO(raw))
    receipt = put_bytes(bundle.getvalue(), "native-ceiling/immutable-execution-bundle")
    write_json_atomic(str(DOCS / "execution_archive.json"), receipt)
    return receipt


def publish_final(manifest):
    from chess_trainer.chess_native_ceiling_host import validate_execution_manifest, host_state
    from chess_trainer.chess_native_ceiling_analysis import analyze_ceiling
    binding = validate_execution_manifest(manifest)
    budget = host_state()
    if not budget["hosts"] or any(h.get("state") != "terminated_verified" for h in budget["hosts"]):
        raise RuntimeError("independent paid-host teardown must precede publication")
    if budget["retained_usd"] > 25 or budget["retained_host_hours"] > 12:
        raise RuntimeError("approved host resource bound exceeded")
    cal, cal_hash = load_sealed("calibration")
    cand, cand_hash = load_sealed("candidate")
    if len(cal) != 704 or len(cand) != 512:
        raise RuntimeError("incomplete primary design; no final rating")
    final = DOCS / "execution_results.json"
    pending = DOCS / "execution_results.pending.json"
    if not final.exists() and not pending.exists():
        result = analyze_ceiling([analysis_row(r) for r in cal],
                                 [analysis_row(r) for r in cand], sealed=True)
        result.update(
            manifest_sha256=binding["manifest_sha256"],
            calibration_completion_sha256=cal_hash,
            candidate_completion_sha256=cand_hash,
            all_games_independently_replayed=True,
            latency=latency_summary(cand), host_accounting=budget,
            origin="External DeepMind Searchless Chess 270M; not improved Qwen or project-trained weights",
            cpu_reference_sha256=sha(OUT / "cpu_reference.json"),
            gpu_gate_sha256=sha(OUT / "gpu_gate.json"),
        )
        write_json_atomic(str(pending), result)
    current = json.loads((final if final.exists() else pending).read_text())
    if (current["manifest_sha256"] != binding["manifest_sha256"]
            or current["calibration_completion_sha256"] != cal_hash
            or current["candidate_completion_sha256"] != cand_hash):
        raise RuntimeError("pending final analysis binds different evidence")
    publish_exact(pending, final, "native-ceiling/final-report")
    archive_evidence(manifest)
    return current