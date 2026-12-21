"""Strict offline reconstruction of the native evaluation's frozen inputs."""

from __future__ import annotations

from contextlib import contextmanager
import hashlib
import json
from pathlib import Path, PurePosixPath
import tarfile
import tempfile
from typing import Iterator

from chess_trainer.chess_native_reference_plan import (
    canonical_sha256,
    load_plan,
    materialize_suites,
)


DOCS_DIR = Path(__file__).resolve().parents[1] / "docs/research/chess_native_reference"
DEFAULT_MANIFEST_PATH = DOCS_DIR / "execution_inputs/manifest.json"


class FrozenExecutionInputsError(RuntimeError):
    """The immutable execution-input snapshot is incomplete or corrupted."""


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _safe_relative_path(value: str) -> Path:
    posix = PurePosixPath(value)
    if posix.is_absolute() or not posix.parts or any(
        part in ("", ".", "..") for part in posix.parts
    ):
        raise FrozenExecutionInputsError(f"unsafe frozen input path: {value!r}")
    return Path(*posix.parts)


@contextmanager
def materialized_execution_inputs(
    plan_path: str | Path,
    manifest_path: str | Path = DEFAULT_MANIFEST_PATH,
) -> Iterator[tuple[dict, dict[str, list[dict]]]]:
    """Verify and materialize exact historical pins for offline reporting only.

    The temporary tree is never added to ``sys.path`` and is not usable by the
    live runner. The normal plan loader performs its complete validation over
    the reconstructed tree, including every file pin and external file pin.
    """
    original_plan_path = Path(plan_path)
    try:
        plan_bytes = original_plan_path.read_bytes()
        plan_document = json.loads(plan_bytes)
        manifest = json.loads(Path(manifest_path).read_bytes())
    except (OSError, ValueError) as exc:
        raise FrozenExecutionInputsError(f"cannot read frozen inputs: {exc}") from exc
    if manifest.get("schema") != "native-reference-frozen-inputs/1":
        raise FrozenExecutionInputsError("unexpected frozen-input manifest schema")
    body = {key: value for key, value in plan_document.items() if key != "plan_sha256"}
    if plan_document.get("plan_sha256") != canonical_sha256(body):
        raise FrozenExecutionInputsError("frozen execution plan hash mismatch")
    if manifest.get("plan_sha256") != plan_document["plan_sha256"]:
        raise FrozenExecutionInputsError("manifest is bound to another execution plan")
    if manifest.get("plan_file_sha256") != _sha256(plan_bytes):
        raise FrozenExecutionInputsError("execution plan bytes do not match manifest")

    plan_pins = {
        row["path"]: row["sha256"] for row in plan_document.get("file_pins", [])
    }
    entries = manifest.get("files")
    if not isinstance(entries, list):
        raise FrozenExecutionInputsError("manifest files must be a list")
    manifest_rows = {}
    for row in entries:
        if not isinstance(row, dict) or not isinstance(row.get("path"), str):
            raise FrozenExecutionInputsError("invalid frozen-input manifest entry")
        path = row["path"]
        _safe_relative_path(path)
        if path in manifest_rows:
            raise FrozenExecutionInputsError(f"duplicate manifest path: {path}")
        manifest_rows[path] = row
    if set(manifest_rows) != set(plan_pins):
        raise FrozenExecutionInputsError("manifest paths do not exactly match plan file pins")
    for path, expected in plan_pins.items():
        if manifest_rows[path].get("sha256") != expected:
            raise FrozenExecutionInputsError(f"manifest hash differs from plan pin: {path}")

    manifest_file = Path(manifest_path)
    archive_name = manifest.get("archive")
    if not isinstance(archive_name, str):
        raise FrozenExecutionInputsError("manifest archive path is invalid")
    archive_relative = _safe_relative_path(archive_name)
    if len(archive_relative.parts) != 1:
        raise FrozenExecutionInputsError("manifest archive must be a sibling file")
    archive_path = manifest_file.parent / archive_relative
    try:
        archive_bytes = archive_path.read_bytes()
    except OSError as exc:
        raise FrozenExecutionInputsError(f"cannot read frozen-input archive: {exc}") from exc
    if _sha256(archive_bytes) != manifest.get("archive_sha256"):
        raise FrozenExecutionInputsError("frozen-input archive hash mismatch")

    with tempfile.TemporaryDirectory(prefix="native-reference-frozen-") as directory:
        root = Path(directory) / "chess-trainer"
        try:
            with tarfile.open(archive_path, mode="r:gz") as archive:
                members = archive.getmembers()
                names = [member.name for member in members]
                if len(names) != len(set(names)):
                    raise FrozenExecutionInputsError("duplicate frozen-input archive member")
                if set(names) != set(manifest_rows):
                    raise FrozenExecutionInputsError(
                        "archive members do not exactly match manifest"
                    )
                for member in members:
                    if not member.isfile() or member.issym() or member.islnk():
                        raise FrozenExecutionInputsError(
                            f"non-regular frozen-input member: {member.name}"
                        )
                    relative = _safe_relative_path(member.name)
                    stream = archive.extractfile(member)
                    if stream is None:
                        raise FrozenExecutionInputsError(
                            f"cannot read frozen-input member: {member.name}"
                        )
                    row = manifest_rows[member.name]
                    if member.size != row.get("bytes"):
                        raise FrozenExecutionInputsError(
                            f"frozen-input member mismatch: {member.name}"
                        )
                    data = stream.read(member.size + 1)
                    if len(data) != row.get("bytes") or _sha256(data) != row["sha256"]:
                        raise FrozenExecutionInputsError(
                            f"frozen-input member mismatch: {member.name}"
                        )
                    destination = root / relative
                    destination.parent.mkdir(parents=True, exist_ok=True)
                    destination.write_bytes(data)
        except (OSError, tarfile.TarError) as exc:
            raise FrozenExecutionInputsError(
                f"cannot materialize frozen-input archive: {exc}"
            ) from exc

        temporary_plan = (
            root / "docs/research/chess_native_reference/execution_plan.frozen.json"
        )
        temporary_plan.write_bytes(plan_bytes)
        plan = load_plan(temporary_plan)
        suites = materialize_suites(temporary_plan)
        for phase in ("screen", "confirmation"):
            expected = plan["suite_design"][phase]["scenario_sha256"]
            if canonical_sha256(suites[phase]) != expected:
                raise FrozenExecutionInputsError(
                    f"materialized {phase} scenario hash mismatch"
                )
        yield plan, suites