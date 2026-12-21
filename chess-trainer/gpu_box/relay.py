"""
relay.py -- workspace-side checkpoint relay for GPU box trainings
=================================================================

The rented box cannot reach Replit Object Storage (sidecar auth is
workspace-only), so the workspace pulls each DONE checkpoint over scp and
mirrors it to Object Storage.  Run under a workflow (or repeatedly with
--once) while a box training is live; a TTL self-terminate then never loses
more than one checkpoint interval.

NEVER run this via nohup/setsid -- ad-hoc background relays get reaped.
Host on the `Lane Runner` workflow instead (task #560):

    printf '%s\\n' 'PYTHONPATH=chess-trainer python chess-trainer/gpu_box/relay.py --host <box-ip> --arm fp_control' \\
        > chess-trainer/artifacts/.arm-lane-gpu-relay

Generic multi-campaign support via --campaign (default: rawlitfp, backward-
compatible with all existing callers).

Campaign "fullweight2m" requires a producer manifest + DONE before mirroring
(rejects legacy weight-only checkpoints).  "rawlitfp" accepts legacy ckpts
but prefers the new format when available.

Per DONE ckpt_step{N}:
  scp -r  -> local tmp dir (inside artifacts/gpu_relay/...)
  check DONE exists locally
  validate producer manifest bytes if present (fullweight2m: required)
  upload all nested files with rel-path as object key suffix
  write manifest pointer ONLY after all files confirmed uploaded
  atomic rename local dir from tmp to final
  local copy deleted unless --keep-local

Pointer entry schema:
  {
    "schema_version": 1,
    "campaign": "...", "arm": "...", "ckpt": "ckpt_stepN",
    "prefix": "chess-trainer/gpu_ckpts/<campaign>/<arm>/<ckpt>/",
    "files": { "<rel>": {"size": <int>, "sha256": "<hex>"} },
    "exact_resume": <bool>,
    "cursor": { ... },
    "mirrored_utc": "..."
  }

Pull/restore:
  relay.py pull --campaign C --arm A --step N --dest <dir>
    Downloads to a temp dir, validates every sha256, validates embedded
    manifest, then renames to dest atomically. Touches DONE last.
    Never leaves a partial dest that looks complete.

Prune:
  Exact-resume checkpoints are NOT pruned until a newer one is fully mirrored.
"""
from __future__ import annotations

import argparse
import contextlib
import glob
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from typing import Callable, Optional

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from chess_trainer import object_store, pointer_file  # noqa: E402

REPO = os.path.join(os.path.dirname(__file__), "..")
MANIFEST = os.path.join(REPO, "gpu_weights.json")
SSH_KEY = os.path.join(REPO, "artifacts", "lambda", "lambda_lab_ed25519")
SSH = ["ssh", "-i", SSH_KEY, "-o", "StrictHostKeyChecking=no",
       "-o", "ConnectTimeout=20",
       "-o", "ServerAliveInterval=15", "-o", "ServerAliveCountMax=4"]

DEFAULT_CAMPAIGN = "rawlitfp"
POINTER_SCHEMA_VERSION = 1
SCP_STATUS_HEARTBEAT_SECONDS = 60

# Campaigns that *require* a producer manifest+DONE (exact-resume only).
# Any checkpoint lacking a manifest.json is rejected for these campaigns.
_EXACT_RESUME_REQUIRED = {"fullweight2m"}


# ──────────────────────────────────────────────────────────────────────────────
# Pure helpers  (no network, no object storage)
# ──────────────────────────────────────────────────────────────────────────────


def _sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _safe_relpath(rel: str) -> bool:
    """Return True iff *rel* is a safe relative path (no .. components, not abs)."""
    if os.path.isabs(rel):
        return False
    parts = rel.replace("\\", "/").split("/")
    return not any(p == ".." for p in parts)


def build_local_manifest(directory: str) -> dict:
    """Recursively collect {rel_path: {size, sha256}} for every file under
    *directory*, excluding manifest.json and DONE."""
    entries: dict[str, dict] = {}
    skip = {"manifest.json", "DONE"}
    for root, dirs, files in os.walk(directory):
        dirs.sort()
        for fn in sorted(files):
            if fn in skip:
                continue
            abs_path = os.path.join(root, fn)
            rel_path = os.path.relpath(abs_path, directory)
            entries[rel_path] = {
                "size": os.path.getsize(abs_path),
                "sha256": _sha256(abs_path),
            }
    return entries


def validate_local_manifest(directory: str, manifest: dict) -> list[str]:
    """Bidirectional: check every manifest entry against disk AND every
    on-disk file (excluding DONE/manifest.json) against the manifest.
    Also rejects unsafe relative paths."""
    errors: list[str] = []

    files_map = manifest if isinstance(manifest, dict) and "files" not in manifest \
        else manifest.get("files", manifest)

    # Forward: every listed entry must exist on disk with matching sha256
    for rel_path, meta in files_map.items():
        if not _safe_relpath(rel_path):
            errors.append(f"UNSAFE_PATH: {rel_path!r}")
            continue
        abs_path = os.path.join(directory, rel_path)
        if not os.path.exists(abs_path):
            errors.append(f"MISSING: {rel_path}")
            continue
        actual_size = os.path.getsize(abs_path)
        expected_size = meta.get("size") if isinstance(meta, dict) else None
        if expected_size is not None and actual_size != expected_size:
            errors.append(
                f"SIZE_MISMATCH: {rel_path} expected={expected_size} "
                f"actual={actual_size}"
            )
            continue
        expected_sha = meta.get("sha256") if isinstance(meta, dict) else meta
        if _sha256(abs_path) != expected_sha:
            errors.append(f"SHA256_MISMATCH: {rel_path}")

    # Reverse: every on-disk file must be listed
    skip_names = {"manifest.json", "DONE"}
    for root, dirs, filenames in os.walk(directory):
        dirs.sort()
        for fn in sorted(filenames):
            if fn in skip_names:
                continue
            abs_path = os.path.join(root, fn)
            rel_path = os.path.relpath(abs_path, directory)
            if rel_path not in files_map:
                errors.append(f"UNLISTED_FILE: {rel_path}")

    return errors


def check_manifest_complete(manifest: dict, local_dir: str) -> list[str]:
    """Return list of rel_paths in manifest that are absent from local_dir."""
    missing = []
    files_map = manifest if "files" not in manifest else manifest.get("files", manifest)
    for rel_path in files_map:
        if not os.path.exists(os.path.join(local_dir, rel_path)):
            missing.append(rel_path)
    return missing


def is_exact_resume_ckpt(local_dir: str) -> bool:
    """True if the local checkpoint directory has a manifest.json."""
    return os.path.exists(os.path.join(local_dir, "manifest.json"))


def _step(ck_name: str) -> int:
    return int(ck_name.rsplit("ckpt_step", 1)[1])


def _entry_key(campaign: str, arm: str, ck: str) -> str:
    return f"{campaign}/{arm}/{ck}"


def _object_key(campaign: str, arm: str, ck: str, rel_path: str) -> str:
    """Object storage key for a single file, preserving nested rel_path."""
    # Always use forward slashes in object keys regardless of OS
    rel_fwd = rel_path.replace("\\", "/")
    return f"chess-trainer/gpu_ckpts/{campaign}/{arm}/{ck}/{rel_fwd}"


def _manifest_db() -> dict:
    try:
        return json.load(open(MANIFEST))
    except (OSError, json.JSONDecodeError):
        return {}


# ──────────────────────────────────────────────────────────────────────────────
# Producer manifest validation
# ──────────────────────────────────────────────────────────────────────────────


PRODUCER_MANIFEST_SCHEMA_VERSION = 1


def _validate_exact_resume_structure(local_dir: str, manifest: dict) -> list[str]:
    """Structural checks required for exact-resume (fullweight2m) checkpoints.

    Beyond bidirectional file integrity, an exact-resume checkpoint must be
    STRUCTURALLY complete so that a fresh-box pull-and-resume can succeed:

      1. manifest schema_version == PRODUCER_MANIFEST_SCHEMA_VERSION
      2. manifest world_size present and > 0; matches a parseable cursor's
         world_size, and there are exactly world_size rng_rank{i}.json files
         (i = 0..world_size-1)
      3. manifest data_sha256 present and matches the cursor's data_sha256
      4. DCP shard directories model/ and optim/ each exist with a .metadata
      5. required sidecars present on disk: cursor.json, scheduler.json
      6. rng_rank0.json .. rng_rank{world_size-1}.json all present on disk

    Returns a list of error strings (empty = OK).
    """
    errors: list[str] = []

    # 1. schema version
    schema = manifest.get("schema_version")
    if schema != PRODUCER_MANIFEST_SCHEMA_VERSION:
        errors.append(
            f"SCHEMA: schema_version={schema!r} != expected "
            f"{PRODUCER_MANIFEST_SCHEMA_VERSION}"
        )

    files_map = manifest.get("files", {})
    if not isinstance(files_map, dict):
        errors.append("SCHEMA: manifest 'files' missing or not a dict")
        files_map = {}

    # Parse cursor (must be parseable for consistency checks)
    cursor: dict = {}
    cursor_path = os.path.join(local_dir, "cursor.json")
    if not os.path.exists(cursor_path):
        errors.append("REQUIRED_MISSING: cursor.json absent on disk")
    else:
        try:
            with open(cursor_path) as f:
                cursor = json.load(f)
        except (OSError, json.JSONDecodeError) as e:
            errors.append(f"CURSOR_CORRUPT: cursor.json unparseable: {e}")

    # 2. world_size present and consistent with cursor
    man_ws = manifest.get("world_size")
    if not isinstance(man_ws, int) or man_ws <= 0:
        errors.append(f"WORLD_SIZE: manifest world_size={man_ws!r} invalid")
        man_ws = 0
    cur_ws = cursor.get("world_size")
    if cursor and cur_ws != man_ws:
        errors.append(
            f"WORLD_SIZE_MISMATCH: manifest={man_ws} cursor={cur_ws!r}"
        )

    # 3. data_sha256 present and consistent
    man_sha = manifest.get("data_sha256")
    if not man_sha:
        errors.append("DATA_SHA: manifest data_sha256 missing")
    cur_sha = cursor.get("data_sha256")
    if cursor and man_sha and cur_sha != man_sha:
        errors.append(
            f"DATA_SHA_MISMATCH: manifest={str(man_sha)[:16]}... "
            f"cursor={str(cur_sha)[:16]}..."
        )

    # 4. DCP directories with .metadata
    for dcp_dir in ("model", "optim"):
        dcp_abs = os.path.join(local_dir, dcp_dir)
        if not os.path.isdir(dcp_abs):
            errors.append(f"DCP_DIR_MISSING: {dcp_dir}/")
            continue
        if not os.path.exists(os.path.join(dcp_abs, ".metadata")):
            errors.append(f"DCP_NO_METADATA: {dcp_dir}/.metadata missing")

    # 5. required sidecars on disk
    for required in ("cursor.json", "scheduler.json"):
        if not os.path.exists(os.path.join(local_dir, required)):
            errors.append(f"REQUIRED_MISSING: {required} absent on disk")

    # 6. per-rank RNG files 0..world_size-1
    if man_ws > 0:
        for r in range(man_ws):
            rng = f"rng_rank{r}.json"
            if not os.path.exists(os.path.join(local_dir, rng)):
                errors.append(f"REQUIRED_MISSING: {rng} absent on disk")
            if rng not in files_map:
                errors.append(f"REQUIRED_MISSING: {rng} not listed in manifest")

    return errors


def _validate_producer_manifest(local_dir: str,
                                 campaign: str) -> Optional[dict]:
    """Load and fully validate the producer manifest.

    Returns the manifest dict if valid/absent (None for absent on legacy
    campaigns).  Raises SystemExit on corrupt json, validation errors, or
    when the campaign requires a manifest but none is present.

    For exact-resume-required campaigns (e.g. fullweight2m), also enforces the
    full structural contract via _validate_exact_resume_structure so a legacy
    or partial checkpoint can never be mirrored.  rawlitfp keeps its legacy
    behavior (manifest optional; only bidirectional integrity when present).
    """
    manifest_path = os.path.join(local_dir, "manifest.json")
    if not os.path.exists(manifest_path):
        if campaign in _EXACT_RESUME_REQUIRED:
            raise SystemExit(
                f"[relay] campaign={campaign!r} requires an exact-resume "
                f"checkpoint (manifest.json) but none found in {local_dir}"
            )
        return None

    try:
        with open(manifest_path) as f:
            manifest = json.load(f)
    except json.JSONDecodeError as e:
        raise SystemExit(
            f"[relay] manifest.json in {local_dir} is corrupt: {e}"
        )

    # Use bidirectional validation (integrity of every listed / on-disk file)
    errors = validate_local_manifest(local_dir, manifest.get("files", manifest))

    # Exact-resume campaigns get the full structural contract enforced too.
    if campaign in _EXACT_RESUME_REQUIRED:
        errors = errors + _validate_exact_resume_structure(local_dir, manifest)

    if errors:
        raise SystemExit(
            f"[relay] producer manifest validation FAILED for {local_dir}:\n  " +
            "\n  ".join(errors[:10]) +
            (f"\n  ... ({len(errors) - 10} more)" if len(errors) > 10 else "")
        )
    return manifest


# ──────────────────────────────────────────────────────────────────────────────
# File collection
# ──────────────────────────────────────────────────────────────────────────────


def _collect_files_recursive(local_dir: str) -> list[str]:
    """Sorted list of relative paths for all files under *local_dir*,
    excluding DONE (manifest.json IS included so it gets uploaded)."""
    result = []
    for root, dirs, files in os.walk(local_dir):
        dirs.sort()
        for fn in sorted(files):
            if fn == "DONE":
                continue
            abs_path = os.path.join(root, fn)
            rel = os.path.relpath(abs_path, local_dir)
            if not _safe_relpath(rel):
                raise SystemExit(
                    f"[relay] unsafe relative path in checkpoint: {rel!r}"
                )
            result.append(rel)
    return sorted(result)


# ──────────────────────────────────────────────────────────────────────────────
# Mirror a single checkpoint
# ──────────────────────────────────────────────────────────────────────────────


@contextlib.contextmanager
def _periodic_status_heartbeat(
        callback: Callable[[], None] | None,
        interval_seconds: float = SCP_STATUS_HEARTBEAT_SECONDS):
    """Run the relay's status refresh while a blocking mirror is in flight."""
    if callback is None:
        yield
        return

    stop = threading.Event()

    def refresh() -> None:
        try:
            callback()
        except Exception as exc:
            # A transient status read must not corrupt or cancel a checkpoint
            # mirror.  The controller independently enforces guest freshness.
            print(f"[relay] status heartbeat failed: {exc}", flush=True)

    refresh()

    def worker() -> None:
        while not stop.wait(interval_seconds):
            refresh()

    thread = threading.Thread(
        target=worker, name="relay-status-heartbeat", daemon=True)
    thread.start()
    try:
        yield
    finally:
        stop.set()
        thread.join(timeout=max(1.0, interval_seconds))


def mirror_checkpoint(local_dir: str, campaign: str, arm: str,
                      ck: str, keep_local: bool,
                      status_heartbeat: Callable[[], None] | None = None) -> None:
    with _periodic_status_heartbeat(status_heartbeat):
        _mirror_checkpoint_payload(local_dir, campaign, arm, ck, keep_local)


def _mirror_checkpoint_payload(local_dir: str, campaign: str, arm: str,
                               ck: str, keep_local: bool) -> None:
    """Upload a locally-pulled checkpoint to object storage.

    Steps:
      1. DONE must be present locally (checked before calling).
      2. Validate producer manifest (bytes) before any upload.
         fullweight2m campaign: manifest required.
      3. Upload all files (including manifest.json) with nested rel keys.
      4. Reject any unsafe relative path.
      5. Write manifest pointer (with sizes + schema) ONLY after all uploads.
      6. DONE is not uploaded; it is implicit in the pointer entry.
    """
    # DONE must exist locally before we mirror
    if not os.path.exists(os.path.join(local_dir, "DONE")):
        raise SystemExit(
            f"[relay] DONE marker absent in {local_dir} -- "
            f"refusing to mirror an incomplete checkpoint"
        )

    entry_key = _entry_key(campaign, arm, ck)
    producer_manifest = _validate_producer_manifest(local_dir, campaign)
    producer_files = (
        producer_manifest.get("files", {})
        if isinstance(producer_manifest, dict)
        else {}
    )

    rel_files = _collect_files_recursive(local_dir)

    uploaded: dict[str, dict] = {}
    for rel_path in rel_files:
        abs_path = os.path.join(local_dir, rel_path)
        key = _object_key(campaign, arm, ck, rel_path)
        if not object_store.upload_file(abs_path, key):
            raise SystemExit(f"[relay] object storage push FAILED for {key}")
        # _validate_producer_manifest just hashed and verified every producer
        # payload byte. Reuse that trusted digest instead of rereading a
        # full-weight checkpoint shard after the upload. manifest.json itself
        # is intentionally outside the producer file map and remains tiny.
        producer_meta = producer_files.get(rel_path)
        trusted_sha = (
            producer_meta.get("sha256")
            if isinstance(producer_meta, dict)
            else None
        )
        uploaded[rel_path] = {
            "size": os.path.getsize(abs_path),
            "sha256": trusted_sha or _sha256(abs_path),
        }
        size_mb = os.path.getsize(abs_path) / 1e6
        print(f"  pushed {rel_path} ({size_mb:.1f} MB)", flush=True)

    # Read cursor
    cursor = {}
    cursor_path = os.path.join(local_dir, "cursor.json")
    if os.path.exists(cursor_path):
        try:
            with open(cursor_path) as f:
                cursor = json.load(f)
        except json.JSONDecodeError:
            pass

    # Write manifest pointer ONLY after all uploads confirmed
    man = _manifest_db()
    man[entry_key] = {
        "schema_version": POINTER_SCHEMA_VERSION,
        "campaign": campaign,
        "arm": arm,
        "ckpt": ck,
        "prefix": f"chess-trainer/gpu_ckpts/{campaign}/{arm}/{ck}/",
        "files": uploaded,          # includes sizes, not just sha256
        "exact_resume": producer_manifest is not None,
        "cursor": cursor,
        "mirrored_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    pointer_file.write_json_atomic(MANIFEST, man)
    print(f"[relay] mirrored {entry_key}", flush=True)

    if not keep_local:
        shutil.rmtree(local_dir, ignore_errors=True)


# ──────────────────────────────────────────────────────────────────────────────
# Remote probing
# ──────────────────────────────────────────────────────────────────────────────


def _remote_done(host: str, arm: str) -> list[str]:
    out = subprocess.run(
        SSH + [f"ubuntu@{host}", f"ls ~/out/{arm}/*/DONE 2>/dev/null"],
        capture_output=True, text=True)
    return sorted(os.path.basename(os.path.dirname(p))
                  for p in out.stdout.split())


def _pull_status(host: str, arm: str, campaign: str) -> None:
    out = subprocess.run(
        SSH + [f"ubuntu@{host}", f"cat ~/out/{arm}/status.json 2>/dev/null"],
        capture_output=True, text=True)
    if not out.stdout.strip():
        return
    try:
        st = json.loads(out.stdout)
    except json.JSONDecodeError:
        return
    from chess_trainer.run_status import RunStatus
    rs = RunStatus(f"{campaign}_{arm}", kind="sft",
                   total_steps=st.get("total_steps"))
    rs.update(step=st.get("step"), force=True,
              metrics={k: st[k] for k in
                       ("loss", "loss_ema", "ex_per_h", "tok_per_h",
                        "eta_hours") if k in st})


def _relay_progress_path(campaign: str, arm: str) -> str:
    return os.path.join(
        REPO, "artifacts", "gpu_relay", campaign, arm,
        ".relay_progress.json")


def _write_relay_progress(campaign: str, arm: str, *,
                          stage: str, checkpoint: str | None = None) -> None:
    """Publish relay liveness independently of pointer commit latency."""
    path = _relay_progress_path(campaign, arm)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    pointer_file.write_json_atomic(path, {
        "campaign": campaign,
        "arm": arm,
        "stage": stage,
        "checkpoint": checkpoint,
        "updated_at_epoch": time.time(),
        "updated_at": time.strftime(
            "%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    })


def _relay_heartbeat(host: str, arm: str, campaign: str, *,
                     stage: str, checkpoint: str | None = None) -> None:
    _write_relay_progress(
        campaign, arm, stage=stage, checkpoint=checkpoint)
    _pull_status(host, arm, campaign)


def _scp_checkpoint_with_status_heartbeat(
        host: str, arm: str, campaign: str, checkpoint: str,
        parent_dir: str) -> None:
    """Pull one large checkpoint without starving the run-status heartbeat.

    Full-weight checkpoints can take tens of minutes to cross the workspace
    relay.  A blocking subprocess.run made the standard status document look
    stale even while the guest trainer and transfer were healthy.  Keep the
    relay as the single status writer, but refresh from the guest while scp is
    in flight.
    """
    proc = subprocess.Popen(
        ["scp", "-r", "-q"] + SSH[1:] +
        [f"ubuntu@{host}:~/out/{arm}/{checkpoint}", parent_dir])
    _relay_heartbeat(
        host, arm, campaign, stage="pulling", checkpoint=checkpoint)
    while True:
        try:
            return_code = proc.wait(timeout=SCP_STATUS_HEARTBEAT_SECONDS)
            break
        except subprocess.TimeoutExpired:
            _relay_heartbeat(
                host, arm, campaign, stage="pulling",
                checkpoint=checkpoint)
    if return_code:
        _write_relay_progress(
            campaign, arm, stage="pull_failed", checkpoint=checkpoint)
        raise subprocess.CalledProcessError(return_code, proc.args)
    _write_relay_progress(
        campaign, arm, stage="pulled", checkpoint=checkpoint)


def _local_checkpoint_shape_complete(local_dir: str) -> bool:
    """Cheaply prove a previously-pulled checkpoint has its complete shape.

    scp may copy DONE before the large shards, so DONE alone is not a safe
    restart marker.  The producer manifest is copied with the checkpoint and
    pins every payload path and size.  Hash validation still happens inside
    mirror_checkpoint before any pointer commit; this predicate only prevents
    a rebooted relay from abandoning a complete local checkpoint or selecting
    an incomplete pull.
    """
    if not os.path.isfile(os.path.join(local_dir, "DONE")):
        return False
    manifest_path = os.path.join(local_dir, "manifest.json")
    try:
        with open(manifest_path) as f:
            manifest = json.load(f)
    except (FileNotFoundError, json.JSONDecodeError, OSError):
        return False
    files = manifest.get("files")
    if not isinstance(files, dict) or not files:
        return False
    expected = {str(path).replace("\\", "/") for path in files}
    actual = set()
    for root, _, names in os.walk(local_dir):
        for name in names:
            rel = os.path.relpath(
                os.path.join(root, name), local_dir).replace("\\", "/")
            if rel not in {"DONE", "manifest.json"}:
                actual.add(rel)
    if actual != expected:
        return False
    for rel_path, meta in files.items():
        expected_size = meta.get("size") if isinstance(meta, dict) else None
        if not isinstance(expected_size, int):
            return False
        try:
            if os.path.getsize(os.path.join(local_dir, rel_path)) != expected_size:
                return False
        except OSError:
            return False
    return True


def _complete_local_pending(parent_dir: str, campaign: str, arm: str,
                            manifest_db: dict, frontier: int) -> list[str]:
    """Return complete local checkpoints not yet committed to the pointer."""
    try:
        names = os.listdir(parent_dir)
    except FileNotFoundError:
        return []
    pending = []
    for ck in names:
        if not ck.startswith("ckpt_step"):
            continue
        try:
            step = _step(ck)
        except (TypeError, ValueError):
            continue
        if step <= frontier or _entry_key(campaign, arm, ck) in manifest_db:
            continue
        local_dir = os.path.join(parent_dir, ck)
        if os.path.isdir(local_dir) and _local_checkpoint_shape_complete(local_dir):
            pending.append(ck)
    return sorted(pending, key=_step)


# ──────────────────────────────────────────────────────────────────────────────
# relay_once: pull + mirror one cycle
# ──────────────────────────────────────────────────────────────────────────────


def relay_once(host: str, arm: str, keep_local: bool,
               campaign: str = DEFAULT_CAMPAIGN) -> int:
    _relay_heartbeat(host, arm, campaign, stage="scanning")
    man = _manifest_db()
    new = 0
    parent_dir = os.path.join(REPO, "artifacts", "gpu_relay", campaign, arm)
    os.makedirs(parent_dir, exist_ok=True)

    frontier = max(
        (_step(k.rsplit("/", 1)[1])
         for k in man if k.startswith(f"{campaign}/{arm}/")),
        default=-1,
    )

    # A workspace reboot can interrupt the upload after a full checkpoint was
    # already pulled.  Mirror that complete local checkpoint before spending
    # another 92 GB of disk and network on a newer pull.  The producer manifest
    # shape check rejects partial scp directories even when DONE arrived first.
    local_pending = _complete_local_pending(
        parent_dir, campaign, arm, man, frontier)
    if local_pending:
        ck = local_pending[-1]
        local = os.path.join(parent_dir, ck)
        print(f"[relay] recovering complete local {campaign}/{arm}/{ck} "
              "before remote pull", flush=True)
        _write_relay_progress(
            campaign, arm, stage="recovering_local", checkpoint=ck)
        try:
            mirror_checkpoint(
                local, campaign, arm, ck, keep_local,
                status_heartbeat=lambda: _relay_heartbeat(
                    host, arm, campaign, stage="mirroring",
                    checkpoint=ck))
        except SystemExit as e:
            _write_relay_progress(
                campaign, arm, stage="mirror_failed", checkpoint=ck)
            print(f"[relay] mirror FAILED for {ck}: {e}", flush=True)
            raise
        _write_relay_progress(
            campaign, arm, stage="mirrored", checkpoint=ck)
        _prune_storage(arm, campaign=campaign)
        _pull_status(host, arm, campaign)
        return 1

    done = _remote_done(host, arm)
    pending = [
        ck for ck in done
        if _entry_key(campaign, arm, ck) not in man and _step(ck) > frontier
    ]
    pending.sort(key=_step)
    if len(pending) > 1:
        print(f"[relay] {arm}: skipping {len(pending) - 1} older pending "
              f"ckpts, mirroring newest {pending[-1]}", flush=True)

    for ck in pending[-1:]:
        local = os.path.join(parent_dir, ck)

        print(f"[relay] pulling {campaign}/{arm}/{ck} ...", flush=True)
        _scp_checkpoint_with_status_heartbeat(
            host, arm, campaign, ck, parent_dir)

        # Wrap mirror in try/except; SystemExit from mirror failure must NOT
        # silently swallow the loop when run without --once.
        try:
            mirror_checkpoint(
                local, campaign, arm, ck, keep_local,
                status_heartbeat=lambda: _relay_heartbeat(
                    host, arm, campaign, stage="mirroring",
                    checkpoint=ck))
        except SystemExit as e:
            _write_relay_progress(
                campaign, arm, stage="mirror_failed", checkpoint=ck)
            print(f"[relay] mirror FAILED for {ck}: {e}", flush=True)
            raise  # re-raised; relay_once caller decides whether to continue

        new += 1
        _write_relay_progress(
            campaign, arm, stage="mirrored", checkpoint=ck)
        # Prune AFTER successful mirror so exact-resume ckpts survive until replaced.
        _prune_storage(arm, campaign=campaign)

    _pull_status(host, arm, campaign)
    return new


# ──────────────────────────────────────────────────────────────────────────────
# Pruning
# ──────────────────────────────────────────────────────────────────────────────


def _prune_storage(arm: str, keep: int = 2,
                   campaign: str = DEFAULT_CAMPAIGN) -> None:
    """Delete all but the newest `keep` ckpts for an arm from object storage.
    Never prune the newest exact-resume checkpoint until a newer one exists.
    Called only after a successful mirror so the newest is already present.
    """
    man = _manifest_db()
    entries = sorted(
        (k for k in man if k.startswith(f"{campaign}/{arm}/")),
        key=lambda k: _step(k.rsplit("/", 1)[1]),
    )
    doomed = entries[:-keep] if keep else entries
    if not doomed:
        return
    client = object_store._client()
    for k in doomed:
        prefix = man[k]["prefix"]
        for rel_path in man[k]["files"]:
            obj_key = prefix + rel_path.replace("\\", "/")
            try:
                client.delete(obj_key)
            except Exception as e:
                print(f"[relay] prune {k}/{rel_path} failed: {e}", flush=True)
        del man[k]
        print(f"[relay] pruned {k} from storage", flush=True)
    pointer_file.write_json_atomic(MANIFEST, man)


# ──────────────────────────────────────────────────────────────────────────────
# Pull / restore checkpoint from object storage (fresh-box restore)
# ──────────────────────────────────────────────────────────────────────────────


def _restore_receipt_path(dest: str) -> str:
    return os.path.abspath(dest).rstrip(os.sep) + ".verified.json"


def _pointer_entry_digest(entry: dict) -> str:
    payload = json.dumps(
        entry, sort_keys=True, separators=(",", ":"),
        allow_nan=False).encode()
    return hashlib.sha256(payload).hexdigest()


def _local_restore_stats(dest: str, files_map: dict) -> dict | None:
    expected = {p.replace("\\", "/") for p in files_map}
    actual = set()
    for root, _, names in os.walk(dest):
        for name in names:
            rel = os.path.relpath(os.path.join(root, name), dest).replace("\\", "/")
            if rel != "DONE":
                actual.add(rel)
    if actual != expected or not os.path.isfile(os.path.join(dest, "DONE")):
        return None
    stats = {}
    for rel_path, meta in files_map.items():
        path = os.path.join(dest, rel_path)
        try:
            st = os.stat(path)
        except FileNotFoundError:
            return None
        expected_size = meta.get("size") if isinstance(meta, dict) else None
        if expected_size is not None and st.st_size != expected_size:
            return None
        stats[rel_path] = {
            "size": st.st_size,
            "mtime_ns": st.st_mtime_ns,
            "inode": st.st_ino,
        }
    return stats


def _verified_local_restore(entry: dict, dest: str) -> bool:
    try:
        with open(_restore_receipt_path(dest)) as f:
            receipt = json.load(f)
    except (FileNotFoundError, json.JSONDecodeError, OSError):
        return False
    if receipt.get("pointer_entry_sha256") != _pointer_entry_digest(entry):
        return False
    stats = _local_restore_stats(dest, entry["files"])
    return stats is not None and stats == receipt.get("files")


def _write_restore_receipt(entry: dict, dest: str) -> None:
    stats = _local_restore_stats(dest, entry["files"])
    if stats is None:
        raise SystemExit(
            "[relay] refusing restore receipt: local checkpoint shape drifted")
    pointer_file.write_json_atomic(_restore_receipt_path(dest), {
        "schema_version": 1,
        "pointer_entry_sha256": _pointer_entry_digest(entry),
        "verified_at": time.strftime(
            "%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "files": stats,
    })


def _pull_temp_shape_complete(tmp_dir: str, files_map: dict) -> bool:
    """Return whether an interrupted object pull has every expected byte."""
    expected = {p.replace("\\", "/") for p in files_map}
    actual = set()
    for root, _, names in os.walk(tmp_dir):
        for name in names:
            actual.add(os.path.relpath(
                os.path.join(root, name), tmp_dir).replace("\\", "/"))
    if actual != expected:
        return False
    for rel_path, meta in files_map.items():
        expected_size = meta.get("size") if isinstance(meta, dict) else None
        if expected_size is None:
            continue
        try:
            if os.path.getsize(os.path.join(tmp_dir, rel_path)) != expected_size:
                return False
        except OSError:
            return False
    return True


def _recover_interrupted_pull(entry: dict, dest: str) -> bool:
    """Hash-verify and atomically adopt a complete sibling pull temp.

    A workspace disconnect can kill the controller after all large objects have
    downloaded but before the final rename/receipt. Reusing that complete temp
    avoids another ~92 GB transfer. Partial or hash-mismatched temps are never
    trusted and are removed before a fresh pull so they cannot consume relay
    headroom alongside the replacement.
    """
    parent = os.path.dirname(os.path.abspath(dest))
    candidates = sorted(
        (p for p in glob.glob(os.path.join(parent, ".pull_tmp_*"))
         if os.path.isdir(p)),
        key=lambda p: os.path.getmtime(p),
        reverse=True,
    )
    files_map = entry["files"]
    for tmp_dir in candidates:
        if not _pull_temp_shape_complete(tmp_dir, files_map):
            print(f"[relay] removing incomplete interrupted pull {tmp_dir}",
                  flush=True)
            shutil.rmtree(tmp_dir, ignore_errors=True)
            continue
        print(f"[relay] verifying complete interrupted pull {tmp_dir} ...",
              flush=True)
        valid = True
        for rel_path, meta in files_map.items():
            expected_sha = meta.get("sha256") if isinstance(meta, dict) else meta
            if _sha256(os.path.join(tmp_dir, rel_path)) != expected_sha:
                valid = False
                break
        if not valid:
            print(f"[relay] discarding hash-mismatched interrupted pull "
                  f"{tmp_dir}", flush=True)
            shutil.rmtree(tmp_dir, ignore_errors=True)
            continue
        manifest_local = os.path.join(tmp_dir, "manifest.json")
        if os.path.exists(manifest_local):
            with open(manifest_local) as f:
                producer_manifest = json.load(f)
            errors = validate_local_manifest(
                tmp_dir, producer_manifest.get("files", producer_manifest))
            if errors:
                raise SystemExit(
                    "[relay] interrupted pull passed pointer hashes but failed "
                    "producer manifest validation:\n  " +
                    "\n  ".join(errors[:10]))
        if os.path.exists(dest):
            shutil.rmtree(dest)
        os.rename(tmp_dir, dest)
        open(os.path.join(dest, "DONE"), "w").close()
        _write_restore_receipt(entry, dest)
        print(f"[relay] recovered interrupted pull atomically -> {dest}",
              flush=True)
        return True
    return False


def pull_checkpoint(campaign: str, arm: str, step: int, dest: str) -> None:
    """Download a checkpoint from object storage to *dest*.

    Process:
      1. Look up manifest entry.
      2. Download every file into a temp dir (same parent as dest).
      3. Validate every sha256 against the pointer entry.
      4. If manifest.json present, run bidirectional validation.
      5. Atomic rename temp dir to dest.
      6. Touch DONE last.

    Never leaves a partial dest that could be mistaken for a complete ckpt.
    """
    man = _manifest_db()
    ck = f"ckpt_step{step}"
    entry_key = _entry_key(campaign, arm, ck)
    if entry_key not in man:
        raise SystemExit(
            f"[relay] no manifest entry for {entry_key} -- "
            f"available: " +
            ", ".join(k for k in man if k.startswith(f"{campaign}/{arm}/"))
        )

    entry = man[entry_key]
    prefix = entry["prefix"]
    files_map = entry["files"]  # {rel: {size, sha256}} or {rel: sha256_str}
    for rel_path in files_map:
        if not _safe_relpath(rel_path):
            raise SystemExit(
                f"[relay] unsafe rel_path in pointer: {rel_path!r}")
    if _verified_local_restore(entry, dest):
        print(f"[relay] reusing verified local restore {dest}", flush=True)
        return

    dest_parent = os.path.dirname(os.path.abspath(dest))
    os.makedirs(dest_parent, exist_ok=True)
    if _recover_interrupted_pull(entry, dest):
        return

    # Download into a sibling temp dir (atomic rename at the end)
    tmp_fd, tmp_dir_marker = tempfile.mkstemp(dir=dest_parent,
                                               prefix=".pull_tmp_")
    os.close(tmp_fd)
    os.unlink(tmp_dir_marker)
    tmp_dir = tmp_dir_marker  # reuse name as dir
    os.makedirs(tmp_dir, exist_ok=True)

    try:
        print(f"[relay] pulling {entry_key} to {dest} ...", flush=True)

        for rel_path, meta in files_map.items():
            if not _safe_relpath(rel_path):
                raise SystemExit(
                    f"[relay] unsafe rel_path in pointer: {rel_path!r}"
                )
            expected_sha = meta.get("sha256") if isinstance(meta, dict) else meta
            rel_fwd = rel_path.replace("\\", "/")
            obj_key = prefix + rel_fwd
            local_path = os.path.join(tmp_dir, rel_path)
            os.makedirs(os.path.dirname(local_path), exist_ok=True)
            ok = object_store.download_file(obj_key, local_path)
            if not ok:
                raise SystemExit(
                    f"[relay] download FAILED for {obj_key}"
                )
            actual_sha = _sha256(local_path)
            if actual_sha != expected_sha:
                raise SystemExit(
                    f"[relay] SHA256 MISMATCH for {rel_path}: "
                    f"expected={str(expected_sha)[:16]}... "
                    f"actual={actual_sha[:16]}..."
                )
            print(f"  pulled {rel_path} OK", flush=True)

        # Bidirectional manifest validation if manifest.json was downloaded
        manifest_local = os.path.join(tmp_dir, "manifest.json")
        if os.path.exists(manifest_local):
            with open(manifest_local) as f:
                manifest = json.load(f)
            errors = validate_local_manifest(
                tmp_dir, manifest.get("files", manifest))
            if errors:
                raise SystemExit(
                    f"[relay] pulled checkpoint failed manifest validation:\n  " +
                    "\n  ".join(errors[:10])
                )

        # Atomic rename: dest must not already exist
        if os.path.exists(dest):
            shutil.rmtree(dest)
        os.rename(tmp_dir, dest)
        tmp_dir = None  # prevent cleanup

        # DONE last (after the rename so it's inside the final dest)
        open(os.path.join(dest, "DONE"), "w").close()
        _write_restore_receipt(entry, dest)
        print(f"[relay] restored {entry_key} to {dest}", flush=True)

    finally:
        if tmp_dir and os.path.exists(tmp_dir):
            shutil.rmtree(tmp_dir, ignore_errors=True)


# ──────────────────────────────────────────────────────────────────────────────
# List checkpoints
# ──────────────────────────────────────────────────────────────────────────────


def list_checkpoints(campaign: str, arm: Optional[str] = None) -> list[dict]:
    """List mirrored checkpoints for a campaign (optionally filtered by arm)."""
    man = _manifest_db()
    result = []
    for k, v in man.items():
        if not k.startswith(f"{campaign}/"):
            continue
        if arm and v.get("arm") != arm:
            continue
        result.append({"key": k, **v})
    result.sort(key=lambda e: _step(e["ckpt"]))
    return result


# ──────────────────────────────────────────────────────────────────────────────
# CLI
# ──────────────────────────────────────────────────────────────────────────────

TARGET_FILE = os.path.join(REPO, "artifacts", "gpu_relay_target.json")


def main() -> None:
    ap = argparse.ArgumentParser(
        description="Relay GPU box checkpoints to object storage")
    sub = ap.add_subparsers(dest="verb")

    relay_p = sub.add_parser("relay", help="Mirror checkpoints (default)")
    relay_p.add_argument("--host", default="")
    relay_p.add_argument("--arm", default="")
    relay_p.add_argument("--campaign", default=DEFAULT_CAMPAIGN)
    relay_p.add_argument("--once", action="store_true")
    relay_p.add_argument("--keep-local", action="store_true")
    relay_p.add_argument("--interval", type=int, default=300)

    pull_p = sub.add_parser("pull", help="Restore checkpoint from object storage")
    pull_p.add_argument("--campaign", default=DEFAULT_CAMPAIGN)
    pull_p.add_argument("--arm", required=True)
    pull_p.add_argument("--step", type=int, required=True)
    pull_p.add_argument("--dest", required=True)

    mirror_p = sub.add_parser(
        "mirror-local",
        help="Validate and mirror an already-pulled local checkpoint")
    mirror_p.add_argument("--campaign", default=DEFAULT_CAMPAIGN)
    mirror_p.add_argument("--arm", required=True)
    mirror_p.add_argument("--checkpoint", required=True)
    mirror_p.add_argument("--local-dir", required=True)
    mirror_p.add_argument(
        "--delete-local", action="store_true",
        help="Delete the local checkpoint only after a successful mirror")

    list_p = sub.add_parser("list", help="List mirrored checkpoints")
    list_p.add_argument("--campaign", default=DEFAULT_CAMPAIGN)
    list_p.add_argument("--arm", default="")

    # Legacy top-level flags (backward compat: relay.py --host X --arm Y)
    ap.add_argument("--host", default="")
    ap.add_argument("--arm", default="")
    ap.add_argument("--campaign", default=DEFAULT_CAMPAIGN)
    ap.add_argument("--once", action="store_true")
    ap.add_argument("--keep-local", action="store_true")
    ap.add_argument("--interval", type=int, default=300)

    args = ap.parse_args()
    verb = args.verb

    if verb == "pull":
        pull_checkpoint(args.campaign, args.arm, args.step, args.dest)
        return

    if verb == "mirror-local":
        mirror_checkpoint(
            args.local_dir,
            args.campaign,
            args.arm,
            args.checkpoint,
            keep_local=not args.delete_local,
        )
        return

    if verb == "list":
        entries = list_checkpoints(args.campaign, args.arm or None)
        if not entries:
            print(f"[relay] no checkpoints for campaign={args.campaign}"
                  + (f" arm={args.arm}" if args.arm else ""))
        for e in entries:
            exact = " [exact-resume]" if e.get("exact_resume") else ""
            print(f"  {e['key']}{exact}  step={_step(e['ckpt'])}"
                  f"  mirrored={e.get('mirrored_utc', '?')}")
        return

    # verb == "relay" or None (legacy top-level flags)
    campaign = args.campaign
    while True:
        if args.host:
            targets = [(args.host, args.arm)]
        else:
            try:
                t = json.load(open(TARGET_FILE))
                if "targets" in t:
                    targets = [(x["host"], x["arm"]) for x in t["targets"]]
                else:
                    targets = [(t["host"], a) for a in t.get("arms", [])]
            except (OSError, json.JSONDecodeError, KeyError):
                targets = []
                print("[relay] no valid target file; idle", flush=True)
        n = 0
        for host, arm in targets:
            try:
                n += relay_once(host, arm, args.keep_local, campaign=campaign)
            except SystemExit as e:
                # Transient mirror failure: log and continue (unless --once)
                print(f"[relay] {arm}@{host} SystemExit: {e}", flush=True)
                if args.once:
                    raise
            except Exception as e:
                print(f"[relay] {arm}@{host} failed: {e}", flush=True)
                if args.once:
                    raise
        if args.once:
            print(f"[relay] done ({n} new)")
            return
        time.sleep(args.interval)


if __name__ == "__main__":
    main()
